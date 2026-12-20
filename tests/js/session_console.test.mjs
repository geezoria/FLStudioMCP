/**
 * Frontend unit & integration tests for the real Session Console 2.0 script
 * (`src/fl_studio_mcp/assets/session_console.js`).
 *
 * Uses only Node.js built-ins (`node:test`, `node:assert/strict`, `node:vm`,
 * `node:fs`, `node:path`, `node:url`) — zero npm dependencies required.
 */

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const ASSETS_DIR = path.join(REPO_ROOT, "src", "fl_studio_mcp", "assets");

const JS_PATH = path.join(ASSETS_DIR, "session_console.js");
const HTML_PATH = path.join(ASSETS_DIR, "session_console.html");
const CSS_PATH = path.join(ASSETS_DIR, "session_console.css");

const JS_SOURCE = fs.readFileSync(JS_PATH, "utf8");
const HTML_SOURCE = fs.readFileSync(HTML_PATH, "utf8");
const CSS_SOURCE = fs.readFileSync(CSS_PATH, "utf8");

const PROTOCOL_VERSION = "2026-01-26";
const CONSOLE_URI = "ui://flmcp/session-console";
const DEFAULT_TOOLS = {
  refresh: "fl_session_console",
  diff: "project_version_diff",
  rollback: "project_version_rollback",
  morph: "plugin_patch_morph",
  checkpoint_rollback: "fl_rollback",
};
const V2_DEFAULT_TOOLS = {
  take_keep: "fl_take_keep",
  take_discard: "fl_take_discard",
  job_cancel: "fl_job_cancel",
};
const SYNC_DEFAULT_TOOLS = {
  sync_reload: "project_sync_handoff",
  sync_mark_reloaded: "project_sync_handoff",
};

// ---------------------------------------------------------------------------
// Lightweight DOM / Window / Audio / postMessage / Timer sandbox
// ---------------------------------------------------------------------------

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

class MockClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromClassName(cls) {
    this._set = new Set(String(cls || "").split(/\s+/).filter(Boolean));
  }
  _syncToClassName() {
    this._el._className = Array.from(this._set).join(" ");
  }
  add(...tokens) {
    for (const t of tokens) if (t) this._set.add(String(t));
    this._syncToClassName();
  }
  remove(...tokens) {
    for (const t of tokens) this._set.delete(String(t));
    this._syncToClassName();
  }
  contains(token) {
    return this._set.has(String(token));
  }
}

class MockElement {
  constructor(tag, doc, ns = null) {
    this.tag = String(tag).toLowerCase();
    this.tagName = String(tag).toUpperCase();
    this.namespaceURI = ns;
    this._doc = doc;
    this._className = "";
    this.classList = new MockClassList(this);
    this.id = "";
    this.textContent = "";
    this.title = "";
    this.value = "0";
    this.type = "";
    this.disabled = false;
    this.hidden = false;
    this.isContentEditable = false;
    this.dataset = {};
    this.style = {};
    this.children = [];
    this.parentNode = null;
    this.attrs = {};
    this.listeners = {};
    this.removedAttrs = [];
  }

  get className() {
    return this._className;
  }
  set className(val) {
    this._className = val == null ? "" : String(val);
    this.classList._syncFromClassName(this._className);
  }

  // Guard against any accidental HTML injection sink usage at runtime.
  get innerHTML() {
    throw new Error("XSS sink guard: innerHTML must not be read");
  }
  set innerHTML(_v) {
    throw new Error("XSS sink guard: innerHTML must not be assigned");
  }
  get outerHTML() {
    throw new Error("XSS sink guard: outerHTML must not be read");
  }
  set outerHTML(_v) {
    throw new Error("XSS sink guard: outerHTML must not be assigned");
  }
  insertAdjacentHTML() {
    throw new Error("XSS sink guard: insertAdjacentHTML must not be called");
  }

  setAttribute(name, value) {
    const k = String(name);
    const v = String(value);
    this.attrs[k] = v;
    if (k === "id") this.id = v;
    if (k === "class") this.className = v;
    if (k === "title") this.title = v;
    if (k === "value") this.value = v;
    if (k === "hidden") this.hidden = true;
    if (k === "src") this.src = v;
  }

  getAttribute(name) {
    const k = String(name);
    return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null;
  }

  removeAttribute(name) {
    const k = String(name);
    this.removedAttrs.push(k);
    delete this.attrs[k];
    if (k === "hidden") this.hidden = false;
    if (k === "src") this.src = "";
  }

  focus() {
    this._doc.activeElement = this;
  }

  appendChild(child) {
    if (child.parentNode && child.parentNode !== this) {
      const idx = child.parentNode.children.indexOf(child);
      if (idx >= 0) child.parentNode.children.splice(idx, 1);
    }
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  replaceChildren(...nodes) {
    for (const c of this.children) c.parentNode = null;
    this.children = [];
    for (const n of nodes) this.appendChild(n);
  }

  addEventListener(event, fn, opts) {
    const list = (this.listeners[event] = this.listeners[event] || []);
    list.push({ fn, once: Boolean(opts && typeof opts === "object" && opts.once) });
  }

  removeEventListener(event, fn) {
    const list = this.listeners[event];
    if (!list) return;
    this.listeners[event] = list.filter((entry) => entry.fn !== fn);
  }

  fire(event, extra = {}) {
    const list = (this.listeners[event] || []).slice();
    const ev = Object.assign(
      {
        type: event,
        target: this,
        defaultPrevented: false,
        preventDefault() {
          this.defaultPrevented = true;
        },
      },
      extra,
    );
    for (const entry of list) {
      if (entry.once) this.removeEventListener(event, entry.fn);
      entry.fn.call(this, ev);
    }
    return ev;
  }

  click() {
    if (this.disabled) return;
    this.fire("click");
  }
}

class MockAudioElement extends MockElement {
  constructor(doc) {
    super("audio", doc);
    this.controls = false;
    this.preload = "";
    this.src = "";
    this.paused = true;
    this.ended = false;
    this.loop = false;
    this.volume = 1.0;
    this.currentTime = 0;
    this.duration = 12;
    this.readyState = 4;
    this.playCalls = 0;
    this.pauseCalls = 0;
    this.loadCalls = 0;
    this.rejectPlay = null;
  }

  play() {
    this.playCalls += 1;
    if (this.rejectPlay) {
      return Promise.reject(this.rejectPlay);
    }
    this.paused = false;
    this.ended = false;
    this.fire("play");
    return Promise.resolve();
  }

  pause() {
    this.pauseCalls += 1;
    if (!this.paused) {
      this.paused = true;
      this.fire("pause");
    }
  }

  load() {
    this.loadCalls += 1;
  }

  simulateEnded() {
    this.currentTime = Number.isFinite(this.duration) ? this.duration : 12;
    this.ended = true;
    this.paused = true;
    this.fire("ended");
  }
}

class MockCanvas2DContext {
  constructor() {
    this.ops = [];
    this.fillStyle = "";
    this.strokeStyle = "";
    this.lineWidth = 1;
  }
  clearRect(x, y, w, h) {
    this.ops.push({ op: "clearRect", x, y, w, h });
  }
  fillRect(x, y, w, h) {
    this.ops.push({ op: "fillRect", x, y, w, h, fillStyle: this.fillStyle });
  }
  beginPath() {
    this.ops.push({ op: "beginPath" });
  }
  moveTo(x, y) {
    this.ops.push({ op: "moveTo", x, y });
  }
  lineTo(x, y) {
    this.ops.push({ op: "lineTo", x, y });
  }
  stroke() {
    this.ops.push({ op: "stroke", strokeStyle: this.strokeStyle, lineWidth: this.lineWidth });
  }
  setTransform(a, b, c, d, e, f) {
    this.ops.push({ op: "setTransform", a, b, c, d, e, f });
  }
}

class MockCanvasElement extends MockElement {
  constructor(doc) {
    super("canvas", doc);
    this.width = 600;
    this.height = 84;
    this._ctx2d = new MockCanvas2DContext();
  }
  setAttribute(name, value) {
    super.setAttribute(name, value);
    if (name === "width") this.width = Number(value) || 600;
    if (name === "height") this.height = Number(value) || 84;
  }
  getContext(type) {
    return type === "2d" ? this._ctx2d : null;
  }
  getBoundingClientRect() {
    return { left: 10, top: 0, width: this.width, height: this.height };
  }
}

function createMockEventSourceFactory(options = {}) {
  const { throwOnConstruct = false } = options;
  const instances = [];
  class MockEventSource {
    constructor(url) {
      if (throwOnConstruct) {
        throw new Error("EventSource blocked");
      }
      this.url = String(url);
      this.closed = false;
      this.readyState = 0;
      this.listeners = {};
      instances.push(this);
    }
    addEventListener(type, fn) {
      (this.listeners[type] = this.listeners[type] || []).push(fn);
    }
    close() {
      this.closed = true;
      this.readyState = 2;
    }
    emit(type, ev = {}) {
      if (type === "open") this.readyState = 1;
      for (const fn of (this.listeners[type] || []).slice()) {
        fn(ev);
      }
      const prop = this["on" + type];
      if (typeof prop === "function") prop(ev);
    }
  }
  return { MockEventSource, instances };
}

function makeTestWavDataUri(samples, sampleRate = 8000) {
  const dataBytes = samples.length * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(1, 22); // mono
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    buf.writeInt16LE(Math.round(clamped * 32767), 44 + i * 2);
  }
  return "data:audio/wav;base64," + buf.toString("base64");
}

/**
 * Parse every `<tag ... id="..." ...>` from the real `session_console.html`
 * so the sandbox DOM mirrors the exact IDs, tag names, and attributes shipped.
 */
function parseHtmlIds(html) {
  const specs = [];
  const tagRe = /<([a-z][a-z0-9-]*)\b([^>]*)>/gi;
  let match;
  while ((match = tagRe.exec(html)) !== null) {
    const tag = match[1].toLowerCase();
    const rawAttrs = match[2];
    const idMatch = /\bid="([^"]+)"/i.exec(rawAttrs);
    if (!idMatch) continue;
    const attrs = {};
    const attrRe = /([a-z][a-z0-9-]*)(?:="([^"]*)")?/gi;
    let am;
    while ((am = attrRe.exec(rawAttrs)) !== null) {
      attrs[am[1].toLowerCase()] = am[2] !== undefined ? am[2] : "";
    }
    specs.push({ tag, id: idMatch[1], attrs });
  }
  return specs;
}

const HTML_ELEMENT_SPECS = parseHtmlIds(HTML_SOURCE);

function collectTexts(el, out = []) {
  if (!el.children.length && el.textContent !== "") out.push(el.textContent);
  for (const child of el.children) collectTexts(child, out);
  return out;
}

function findElements(root, predicate, out = []) {
  for (const child of root.children) {
    if (predicate(child)) out.push(child);
    findElements(child, predicate, out);
  }
  return out;
}

function serializeHtml(el) {
  const attrs = Object.entries(el.attrs)
    .map(([k, v]) => ` ${k}="${escapeHtml(v)}"`)
    .join("");
  const cls = el.className && !el.attrs.class ? ` class="${escapeHtml(el.className)}"` : "";
  const inner = el.children.length
    ? el.children.map(serializeHtml).join("")
    : escapeHtml(el.textContent);
  return `<${el.tag}${cls}${attrs}>${inner}</${el.tag}>`;
}

const buttonsOf = (el) => el.children.filter((c) => c.tag === "button");
const audiosOf = (el) => el.children.filter((c) => c.tag === "audio");
const tick = () => new Promise((resolve) => setImmediate(() => setImmediate(resolve)));

/**
 * Boot the real `src/fl_studio_mcp/assets/session_console.js` inside an
 * isolated `node:vm` sandbox backed by the real `session_console.html` IDs.
 */
function createConsoleSandbox(options = {}) {
  const {
    initialState,
    useWindowInitialState = true,
    onToolCall = null,
    autoReplyInitialize = true,
    standaloneApi = null,
    standaloneGlobalKey = "__FLMCP_HTTP_API__",
    fetchImpl = null,
    eventSourceClass = null,
    visibilityState = "visible",
    randomFn = null,
    uint8ArrayClass = Uint8Array,
    devicePixelRatio = 1,
  } = options;

  const elements = new Map();
  const posted = [];
  const msgListeners = [];
  const keyListeners = [];
  const beforeUnloadListeners = [];
  const visibilityListeners = [];
  const resizeCallbacks = [];
  const resizeObservers = [];

  // Deterministic virtual timer queue (no real dangling timers in Node).
  let nowMs = 0;
  let nextTimerId = 1;
  const timers = new Map();

  function fakeSetTimeout(fn, delay = 0) {
    const id = nextTimerId++;
    timers.set(id, { id, fn, runAt: nowMs + Math.max(0, Number(delay) || 0) });
    return id;
  }

  function fakeClearTimeout(id) {
    if (id != null) timers.delete(id);
  }

  function advanceTimers(ms) {
    const target = nowMs + ms;
    while (true) {
      let next = null;
      for (const entry of timers.values()) {
        if (entry.runAt <= target && (!next || entry.runAt < next.runAt)) {
          next = entry;
        }
      }
      if (!next) break;
      timers.delete(next.id);
      nowMs = next.runAt;
      next.fn();
    }
    nowMs = target;
  }

  const documentObj = {
    body: null,
    documentElement: { scrollHeight: 480 },
    activeElement: null,
    visibilityState,
    addEventListener(ev, fn) {
      if (ev === "visibilitychange") visibilityListeners.push(fn);
    },
    write() {
      throw new Error("XSS sink guard: document.write must not be called");
    },
    writeln() {
      throw new Error("XSS sink guard: document.writeln must not be called");
    },
    createElement(tag) {
      const lower = String(tag).toLowerCase();
      if (lower === "audio") return new MockAudioElement(documentObj);
      if (lower === "canvas") return new MockCanvasElement(documentObj);
      return new MockElement(tag, documentObj);
    },
    createElementNS(ns, tag) {
      return new MockElement(tag, documentObj, ns);
    },
    getElementById(id) {
      if (id === "flmcp-initial-state") {
        if (useWindowInitialState) return null;
        return elements.get(id) || null;
      }
      if (!elements.has(id)) {
        throw new Error(`Unexpected getElementById("${id}") not present in session_console.html`);
      }
      return elements.get(id);
    },
  };
  documentObj.body = new MockElement("body", documentObj);

  // Hydrate all static elements declared in `session_console.html`.
  for (const spec of HTML_ELEMENT_SPECS) {
    if (spec.id === "flmcp-initial-state") {
      if (!useWindowInitialState) {
        const scriptEl = new MockElement("script", documentObj);
        scriptEl.id = spec.id;
        scriptEl.textContent = initialState === undefined ? "" : JSON.stringify(initialState);
        elements.set(spec.id, scriptEl);
      }
      continue;
    }
    const el =
      spec.tag === "audio"
        ? new MockAudioElement(documentObj)
        : spec.tag === "canvas"
          ? new MockCanvasElement(documentObj)
          : new MockElement(spec.tag, documentObj);
    for (const [k, v] of Object.entries(spec.attrs)) {
      el.setAttribute(k, v);
    }
    if (spec.id === "morph" && !("value" in spec.attrs)) el.value = "0";
    elements.set(spec.id, el);
  }

  const parentObj = {
    postMessage(msg, targetOrigin) {
      // Simulate real cross-frame structured clone (also verifies JSON-RPC payloads are pure JSON).
      const cloned = JSON.parse(JSON.stringify(msg));
      posted.push({ msg: cloned, targetOrigin });
      if (cloned.id == null) return;
      if (cloned.method === "ui/initialize") {
        if (!autoReplyInitialize) return;
        const reply = { jsonrpc: "2.0", id: cloned.id, result: { protocolVersion: PROTOCOL_VERSION } };
        Promise.resolve().then(() => deliverMessage(reply, parentObj));
        return;
      }
      if (cloned.method === "tools/call") {
        Promise.resolve()
          .then(() => (onToolCall ? onToolCall(cloned.params) : { structuredContent: { ok: true } }))
          .then((res) => {
            const payload =
              res && ("structuredContent" in res || "isError" in res || "content" in res || "rpcError" in res)
                ? res
                : { structuredContent: res || {} };
            const reply = payload.rpcError
              ? { jsonrpc: "2.0", id: cloned.id, error: payload.rpcError }
              : {
                  jsonrpc: "2.0",
                  id: cloned.id,
                  result: {
                    structuredContent: payload.structuredContent,
                    isError: Boolean(payload.isError),
                    content: payload.content,
                  },
                };
            deliverMessage(reply, parentObj);
          });
      }
    },
  };

  function deliverMessage(data, source = parentObj) {
    for (const fn of msgListeners.slice()) {
      fn({ source, data });
    }
  }

  const windowObj = {
    parent: parentObj,
    devicePixelRatio,
    addEventListener(ev, fn) {
      if (ev === "message") msgListeners.push(fn);
      if (ev === "keydown") keyListeners.push(fn);
      if (ev === "beforeunload") beforeUnloadListeners.push(fn);
    },
  };
  if (useWindowInitialState && initialState !== undefined) {
    windowObj.__INITIAL_STATE__ = initialState;
  }
  if (standaloneApi !== null) {
    windowObj[standaloneGlobalKey] = standaloneApi;
  }
  if (fetchImpl !== null) {
    windowObj.fetch = fetchImpl;
  }
  if (eventSourceClass !== null) {
    windowObj.EventSource = eventSourceClass;
  }

  class MockResizeObserver {
    constructor(cb) {
      this._cb = cb;
      this.observed = [];
      this.disconnected = false;
      this.disconnectCalls = 0;
      resizeCallbacks.push(cb);
      resizeObservers.push(this);
    }
    observe(target) {
      this.observed.push(target);
    }
    disconnect() {
      this.disconnected = true;
      this.disconnectCalls += 1;
    }
  }

  const sandboxMath = randomFn ? Object.assign(Object.create(Math), { random: randomFn }) : Math;
  const sandbox = {
    window: windowObj,
    document: documentObj,
    ResizeObserver: MockResizeObserver,
    setTimeout: fakeSetTimeout,
    clearTimeout: fakeClearTimeout,
    Promise,
    Map,
    WeakMap,
    Uint8Array: uint8ArrayClass,
    JSON,
    Math: sandboxMath,
    Number,
    String,
    Array,
    Object,
    Error,
    RegExp,
    isFinite,
    __PROTOCOL__: PROTOCOL_VERSION,
    __CONSOLE_URI__: CONSOLE_URI,
    __V2_TOOLS__: V2_DEFAULT_TOOLS,
    __SYNC_TOOLS__: SYNC_DEFAULT_TOOLS,
  };
  sandbox.globalThis = sandbox;

  const ctx = vm.createContext(sandbox);
  const script = new vm.Script(JS_SOURCE, { filename: "session_console.js" });
  script.runInContext(ctx);

  return {
    window: windowObj,
    document: documentObj,
    parent: parentObj,
    el(id) {
      return elements.get(id);
    },
    posted,
    toolCalls() {
      return posted
        .filter((entry) => entry.msg.method === "tools/call")
        .map((entry) => entry.msg.params);
    },
    pushToolResult(structuredContent, extra = {}) {
      deliverMessage({
        jsonrpc: "2.0",
        method: "ui/notifications/tool-result",
        params: Object.assign({ structuredContent }, extra),
      });
    },
    sendFromParent(msg) {
      deliverMessage(msg, parentObj);
    },
    sendFromForeignSource(msg) {
      deliverMessage(msg, { foreign: true });
    },
    key(keyName, extra = {}) {
      const ev = Object.assign(
        {
          key: keyName,
          target: { tagName: "BODY" },
          ctrlKey: false,
          metaKey: false,
          altKey: false,
          repeat: false,
          defaultPrevented: false,
          preventDefault() {
            this.defaultPrevented = true;
          },
        },
        extra,
      );
      for (const fn of keyListeners.slice()) fn(ev);
      return ev;
    },
    triggerResize(height = 612.4) {
      documentObj.documentElement.scrollHeight = height;
      for (const cb of resizeCallbacks) cb();
    },
    resizeObservers,
    advanceTimers,
    fireBeforeUnload() {
      for (const fn of beforeUnloadListeners.slice()) fn({ type: "beforeunload" });
    },
    setVisibility(nextState) {
      documentObj.visibilityState = nextState;
      for (const fn of visibilityListeners.slice()) fn({ type: "visibilitychange" });
    },
    pendingTimerCount() {
      return timers.size;
    },
    cleanup() {
      timers.clear();
    },
  };
}

// ---------------------------------------------------------------------------
// 1. Syntax & clean boot with initial state (`window.__INITIAL_STATE__`)
// ---------------------------------------------------------------------------

test("1. Syntax, asset integrity, and clean boot via window.__INITIAL_STATE__", async (t) => {
  // Valid standalone JS syntax and zero forbidden DOM/HTML injection sinks.
  assert.doesNotThrow(() => new vm.Script(JS_SOURCE, { filename: "session_console.js" }));
  assert.ok(!JS_SOURCE.includes("innerHTML"), "JS must never use innerHTML");
  assert.ok(!JS_SOURCE.includes("insertAdjacentHTML"), "JS must never use insertAdjacentHTML");
  assert.ok(!JS_SOURCE.includes("document.write"), "JS must never use document.write");
  assert.ok(!/\beval\s*\(/.test(JS_SOURCE), "JS must never call eval()");
  assert.ok(!/\bnew\s+Function\b/.test(JS_SOURCE), "JS must never use new Function");

  // External assets exist and are non-empty; HTML template has no external src/href.
  assert.ok(CSS_SOURCE.includes(":root{"), "CSS asset loaded");
  assert.ok(HTML_SOURCE.includes("{{CSP_META}}") && HTML_SOURCE.includes("{{JS}}"));
  assert.ok(!/\s(?:src|href)=/i.test(HTML_SOURCE), "HTML shell must not contain external src/href");

  const initialState = {
    project: { name: "Midnight Acid", bpm: 138.5, key: "F#", scale: "minor", path: "/studio/Acid.flp" },
    bridge: { connected: true, status: "FL Studio 2026 connected" },
    versions: [
      { id: "v0001", parent: null, label: "Initial sketch", created: "12:00", current: false },
      { id: "v0002", parent: "v0001", label: "Drop mix", created: "12:15", current: true, ops: 2 },
    ],
    energy: {
      sections: [{ name: "Intro", start_bar: 0, end_bar: 8 }, { name: "Drop", start_bar: 8, end_bar: 16 }],
      current: [{ bar: 0, lufs: -15 }, { bar: 8, lufs: -15 }, { bar: 8, lufs: -8 }, { bar: 16, lufs: -8 }],
      reference: [{ bar: 0, lufs: -14 }, { bar: 16, lufs: -9 }],
      target_lufs: -9,
      axis_unit: "bar",
    },
    meters: { lufs_integrated: -9.4, true_peak_db: -0.6, correlation: 0.78 },
    morph: { from: "warm", to: "bright", amount: 0.35, plugin: "Sytrus", index: 2, slot: -1, location: "channel" },
    journal: [{ id: "j1", time: "12:10", tool: "mixer_set_volume", summary: "Kick -2 dB", ok: true }],
  };

  const env = createConsoleSandbox({ initialState, useWindowInitialState: true });
  t.after(() => env.cleanup());

  await tick();

  assert.equal(env.el("project-name").textContent, "Midnight Acid");
  assert.equal(env.el("bpm").textContent, "138.5");
  assert.equal(env.el("key").textContent, "F# minor");
  assert.equal(env.el("bridge").textContent, "FL Studio 2026 connected");
  assert.ok(env.el("bridge").classList.contains("ok"));
  assert.equal(env.el("g-lufs").textContent, "-9.4");
  assert.equal(env.el("g-tp").textContent, "-0.6");
  assert.equal(env.el("g-corr").textContent, "0.78");
  assert.equal(env.el("morph").value, "35");
  assert.equal(env.el("morph-out").textContent, "35%");
  assert.equal(env.el("ab-panel").hidden, true);
  assert.equal(env.el("takes-panel").hidden, true);
  assert.equal(env.el("jobs-panel").hidden, true);
  assert.equal(env.el("versions").children.length, 2);

  // MCP Apps handshake: ui/initialize request followed by ui/notifications/initialized.
  assert.equal(env.posted[0].msg.method, "ui/initialize");
  assert.equal(env.posted[0].msg.params.protocolVersion, PROTOCOL_VERSION);
  assert.equal(env.posted[1].msg.method, "ui/notifications/initialized");

  // ResizeObserver posts ui/notifications/size-changed with ceil(scrollHeight).
  env.triggerResize(731.2);
  const sizeMsg = env.posted.find((p) => p.msg.method === "ui/notifications/size-changed");
  assert.ok(sizeMsg);
  assert.deepEqual(sizeMsg.msg.params, { height: 732 });

  // Host ping / teardown replies; foreign postMessage sources are ignored.
  env.sendFromParent({ jsonrpc: "2.0", id: 99, method: "ping" });
  env.sendFromParent({ jsonrpc: "2.0", id: 100, method: "ui/resource-teardown" });
  assert.ok(env.posted.some((p) => p.msg.id === 99 && p.msg.result));
  assert.ok(env.posted.some((p) => p.msg.id === 100 && p.msg.result));

  env.sendFromForeignSource({
    jsonrpc: "2.0",
    method: "ui/notifications/tool-result",
    params: { structuredContent: { resource_uri: CONSOLE_URI, project: { name: "SPOOFED" } } },
  });
  assert.equal(env.el("project-name").textContent, "Midnight Acid");
});

test("1b. Boots cleanly from #flmcp-initial-state script tag and from empty state", async (t) => {
  const fromScript = createConsoleSandbox({
    initialState: { project: { name: "Embedded JSON Project", bpm: 120 } },
    useWindowInitialState: false,
  });
  t.after(() => fromScript.cleanup());
  assert.equal(fromScript.el("project-name").textContent, "Embedded JSON Project");
  assert.equal(fromScript.el("bpm").textContent, "120");

  const empty = createConsoleSandbox({ initialState: undefined, useWindowInitialState: true });
  t.after(() => empty.cleanup());
  assert.equal(empty.el("project-name").textContent, "FL Studio session");
  assert.equal(empty.el("bpm").textContent, "–");
  assert.equal(empty.el("key").textContent, "–");
});

// ---------------------------------------------------------------------------
// 2. Compact vs flat tool call dispatch
// ---------------------------------------------------------------------------

test("2. Compact vs flat tool call dispatch (version_rollback, take_keep, take_discard, job_cancel)", async (t) => {
  function baseState(extra) {
    return Object.assign(
      {
        project: { name: "Dispatch Track", path: "/projects/Dispatch.flp" },
        versions: [
          { id: "v0001", parent: null, label: "Root", current: false },
          { id: "v0002", parent: "v0001", label: "Pre-drop", current: false },
        ],
        takes: [
          { take_id: "take-1", label: "Lead A", status: "pending" },
          { take_id: "take-2", label: "Lead B", status: "pending" },
        ],
        jobs: [{ job_id: "job-7", kind: "render", label: "Master Bounce", status: "running", progress: 0.4 }],
      },
      extra,
    );
  }

  // ---- Flat mode ----
  const flat = createConsoleSandbox({
    initialState: baseState({
      tools: {
        refresh: "fl_session_console",
        diff: "project_version_diff",
        rollback: "project_version_rollback",
        morph: "plugin_patch_morph",
        checkpoint_rollback: "fl_rollback",
        take_keep: "fl_take_keep",
        take_discard: "fl_take_discard",
        job_cancel: "fl_job_cancel",
      },
      tool_actions: {},
    }),
    onToolCall: () => ({ structuredContent: { ok: true } }),
  });
  t.after(() => flat.cleanup());
  await tick();

  // version_rollback (arm + confirm -> rollback + automatic quiet refresh)
  const flatRb = () => buttonsOf(flat.el("versions").children[1])[1];
  flatRb().click();
  flatRb().click();
  await tick();

  // take_keep
  buttonsOf(flat.el("takes").children[0])[0].click();
  await tick();

  // take_discard (arm + confirm)
  const flatDiscard = () => buttonsOf(flat.el("takes").children[1])[1];
  flatDiscard().click();
  flatDiscard().click();
  await tick();

  // job_cancel
  buttonsOf(flat.el("jobs").children[0])[0].click();
  await tick();

  assert.deepEqual(flat.toolCalls(), [
    { name: "project_version_rollback", arguments: { project_path: "/projects/Dispatch.flp", version_id: "v0002" } },
    { name: "fl_session_console", arguments: { project_path: "/projects/Dispatch.flp" } },
    { name: "fl_take_keep", arguments: { take_id: "take-1" } },
    { name: "fl_take_discard", arguments: { take_id: "take-2" } },
    { name: "fl_job_cancel", arguments: { job_id: "job-7" } },
  ]);

  // ---- Compact mode (`tools` + `tool_actions`) ----
  const compact = createConsoleSandbox({
    initialState: baseState({
      tools: {
        refresh: "fl_project",
        diff: "fl_project",
        rollback: "fl_project",
        morph: "fl_plugins",
        checkpoint_rollback: "fl_project",
        take_keep: "fl_project",
        take_discard: "fl_project",
        job_cancel: "fl_jobs",
      },
      tool_actions: {
        refresh: "session_console",
        diff: "version_diff",
        rollback: "version_rollback",
        morph: "patch_morph",
        checkpoint_rollback: "rollback",
        take_keep: "take_keep",
        take_discard: "take_discard",
        job_cancel: "cancel",
      },
    }),
    onToolCall: () => ({ structuredContent: { ok: true } }),
  });
  t.after(() => compact.cleanup());
  await tick();

  const compactRb = () => buttonsOf(compact.el("versions").children[1])[1];
  compactRb().click();
  compactRb().click();
  await tick();

  buttonsOf(compact.el("takes").children[0])[0].click();
  await tick();

  const compactDiscard = () => buttonsOf(compact.el("takes").children[1])[1];
  compactDiscard().click();
  compactDiscard().click();
  await tick();

  buttonsOf(compact.el("jobs").children[0])[0].click();
  await tick();

  assert.deepEqual(compact.toolCalls(), [
    {
      name: "fl_project",
      arguments: { action: "version_rollback", args: { project_path: "/projects/Dispatch.flp", version_id: "v0002" } },
    },
    {
      name: "fl_project",
      arguments: { action: "session_console", args: { project_path: "/projects/Dispatch.flp" } },
    },
    {
      name: "fl_project",
      arguments: { action: "take_keep", args: { take_id: "take-1" } },
    },
    {
      name: "fl_project",
      arguments: { action: "take_discard", args: { take_id: "take-2" } },
    },
    {
      name: "fl_jobs",
      arguments: { action: "cancel", args: { job_id: "job-7" } },
    },
  ]);

  // Switching compact -> flat drops stale `tool_actions` cleanly.
  compact.pushToolResult({
    resource_uri: CONSOLE_URI,
    project: { name: "Dispatch Track", path: "/projects/Dispatch.flp" },
    tools: { refresh: "fl_session_console", job_cancel: "fl_job_cancel" },
    tool_actions: {},
  });
  compact.el("refresh").click();
  await tick();
  assert.deepEqual(compact.toolCalls().at(-1), {
    name: "fl_session_console",
    arguments: { project_path: "/projects/Dispatch.flp" },
  });

  // Implicit COMPACT_ACTIONS fallback when `fl_project` is configured without explicit `tool_actions`.
  const implicit = createConsoleSandbox({
    initialState: baseState({
      tools: {
        refresh: "fl_project",
        rollback: "fl_project",
        take_keep: "fl_project",
        take_discard: "fl_project",
        job_cancel: "fl_project",
      },
    }),
    onToolCall: () => ({ structuredContent: { ok: true } }),
  });
  t.after(() => implicit.cleanup());
  await tick();
  buttonsOf(implicit.el("takes").children[0])[0].click();
  await tick();
  buttonsOf(implicit.el("jobs").children[0])[0].click();
  await tick();
  assert.deepEqual(implicit.toolCalls(), [
    { name: "fl_project", arguments: { action: "take_keep", args: { take_id: "take-1" } } },
    { name: "fl_project", arguments: { action: "job_cancel", args: { job_id: "job-7" } } },
  ]);
});

test("2b. Compact fl_flp dispatch (explicit tool_actions and implicit fallback for diff & rollback)", async (t) => {
  function versionState(extra) {
    return Object.assign(
      {
        project: { name: "FLP Router Track", path: "/projects/FlpRouter.flp" },
        versions: [
          { id: "v0001", parent: null, label: "Root", current: false },
          { id: "v0002", parent: "v0001", label: "Arrangement", current: false },
        ],
      },
      extra,
    );
  }

  // ---- Explicit `tool_actions` with `fl_flp` ----
  const explicitFlp = createConsoleSandbox({
    initialState: versionState({
      tools: {
        refresh: "fl_project",
        diff: "fl_flp",
        rollback: "fl_flp",
      },
      tool_actions: {
        refresh: "session_console",
        diff: "version_diff",
        rollback: "version_rollback",
      },
    }),
    onToolCall: () => ({ structuredContent: { ok: true, identical: true, version_a: "v0001", version_b: "v0002" } }),
  });
  t.after(() => explicitFlp.cleanup());
  await tick();

  buttonsOf(explicitFlp.el("versions").children[1])[0].click();
  await tick();
  const explicitRb = () => buttonsOf(explicitFlp.el("versions").children[1])[1];
  explicitRb().click();
  explicitRb().click();
  await tick();

  assert.deepEqual(explicitFlp.toolCalls(), [
    {
      name: "fl_flp",
      arguments: {
        action: "version_diff",
        args: { project_path: "/projects/FlpRouter.flp", version_a: "v0001", version_b: "v0002" },
      },
    },
    {
      name: "fl_flp",
      arguments: {
        action: "version_rollback",
        args: { project_path: "/projects/FlpRouter.flp", version_id: "v0002" },
      },
    },
    {
      name: "fl_project",
      arguments: {
        action: "session_console",
        args: { project_path: "/projects/FlpRouter.flp" },
      },
    },
  ]);

  // ---- Implicit COMPACT_ACTIONS fallback when `fl_flp` is configured without `tool_actions` ----
  const implicitFlp = createConsoleSandbox({
    initialState: versionState({
      tools: {
        refresh: "fl_project",
        diff: "fl_flp",
        rollback: "fl_flp",
      },
    }),
    onToolCall: () => ({ structuredContent: { ok: true, identical: true, version_a: "v0001", version_b: "v0002" } }),
  });
  t.after(() => implicitFlp.cleanup());
  await tick();

  buttonsOf(implicitFlp.el("versions").children[1])[0].click();
  await tick();
  const implicitRb = () => buttonsOf(implicitFlp.el("versions").children[1])[1];
  implicitRb().click();
  implicitRb().click();
  await tick();

  assert.deepEqual(implicitFlp.toolCalls(), [
    {
      name: "fl_flp",
      arguments: {
        action: "version_diff",
        args: { project_path: "/projects/FlpRouter.flp", version_a: "v0001", version_b: "v0002" },
      },
    },
    {
      name: "fl_flp",
      arguments: {
        action: "version_rollback",
        args: { project_path: "/projects/FlpRouter.flp", version_id: "v0002" },
      },
    },
    {
      name: "fl_project",
      arguments: {
        action: "session_console",
        args: { project_path: "/projects/FlpRouter.flp" },
      },
    },
  ]);
});

// ---------------------------------------------------------------------------
// 3. A/B Audio Audition Player
// ---------------------------------------------------------------------------

test("3a. A/B player: toggling pauses other deck, preserves position, and resets to 0 after ended", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      ab_audio: {
        label: "Master Chain",
        before_uri: "data:audio/wav;base64,UklGRg==",
        after_uri: "data:audio/wav;base64,UklGRh==",
        before_name: "pre.wav",
        after_name: "post.wav",
        before_lufs: -14.2,
        after_lufs: -9.8,
        before_tp_db: -1.4,
        after_tp_db: -0.5,
      },
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const deckA = env.el("ab-a");
  const deckB = env.el("ab-b");
  const btnA = env.el("ab-play-a");
  const btnB = env.el("ab-play-b");
  const btnToggle = env.el("ab-toggle");

  assert.equal(env.el("ab-panel").hidden, false);
  assert.equal(btnToggle.disabled, false);
  assert.equal(deckA.src, "data:audio/wav;base64,UklGRg==");
  assert.equal(deckB.src, "data:audio/wav;base64,UklGRh==");

  // Start A.
  btnA.click();
  assert.equal(deckA.paused, false);
  assert.equal(deckB.paused, true);
  assert.equal(btnA.textContent, "Pause A (Before)");
  assert.equal(btnA.getAttribute("aria-pressed"), "true");
  assert.ok(btnA.classList.contains("on"));

  // Toggle A -> B pauses A and seeks B to A's playback position.
  deckA.currentTime = 5.25;
  btnToggle.click();
  assert.equal(deckA.paused, true);
  assert.equal(deckB.paused, false);
  assert.equal(deckB.currentTime, 5.25);
  assert.equal(btnA.getAttribute("aria-pressed"), "false");
  assert.equal(btnB.getAttribute("aria-pressed"), "true");

  // Toggle B -> A clamps past A's duration to duration - 0.05.
  deckB.currentTime = 25;
  btnToggle.click();
  assert.equal(deckB.paused, true);
  assert.equal(deckA.paused, false);
  assert.ok(Math.abs(deckA.currentTime - 11.95) < 1e-6);

  // Ended event on A: UI updates to Play A, and next toggle to B resets B to 0!
  deckB.currentTime = 6.75;
  deckA.simulateEnded();
  assert.equal(btnA.textContent, "Play A (Before)");
  assert.equal(btnA.getAttribute("aria-pressed"), "false");

  btnToggle.click();
  assert.equal(deckA.paused, true);
  assert.equal(deckB.paused, false);
  assert.equal(deckB.currentTime, 0, "Toggle after ended deck must seek new deck to 0");

  // Ended event on B followed by replaying B directly also resets B to 0.
  deckB.simulateEnded();
  assert.equal(deckB.currentTime, 12);
  btnB.click();
  assert.equal(deckB.paused, false);
  assert.equal(deckB.currentTime, 0, "Replaying an ended deck must seek to 0");

  // Deferred one-shot seek when readyState < 1 waits for loadedmetadata.
  deckB.currentTime = 4.5;
  deckA.readyState = 0;
  deckA.duration = Number.NaN;
  deckA.currentTime = 0;
  btnToggle.click();
  assert.equal(deckA.currentTime, 0, "Must defer seek until loadedmetadata when readyState < 1");
  deckA.readyState = 1;
  deckA.duration = 12;
  deckA.fire("loadedmetadata");
  assert.equal(deckA.currentTime, 4.5);
  deckA.currentTime = 9.0;
  deckA.fire("loadedmetadata");
  assert.equal(deckA.currentTime, 9.0, "Deferred seek listener must be one-shot");

  // Keyboard shortcuts (`a`/`b`) respect focus target, modifiers, and repeat.
  env.key("b", { target: { tagName: "INPUT" } });
  env.key("b", { target: { tagName: "TEXTAREA" } });
  env.key("b", { target: { tagName: "DIV", isContentEditable: true } });
  env.key("b", { ctrlKey: true });
  env.key("b", { repeat: true });
  assert.equal(deckA.paused, false);
  assert.equal(deckB.paused, true);

  const keyEv = env.key("b");
  assert.equal(keyEv.defaultPrevented, true);
  assert.equal(deckA.paused, true);
  assert.equal(deckB.paused, false);

  // Blocked playback promise rejection reports an error toast gracefully.
  deckB.pause();
  deckA.rejectPlay = new Error("NotAllowedError");
  btnA.click();
  await tick();
  assert.ok(env.el("toast").textContent.includes("Playback blocked: NotAllowedError"));
  assert.ok(env.el("toast").classList.contains("err"));
});

test("3b. A/B player rejects unsafe non-data:audio/ and non-blob: audio URIs", async (t) => {
  const unsafeUris = [
    "https://evil.example/track.wav",
    "http://127.0.0.1/track.wav",
    "javascript:alert(1)",
    "data:text/html;base64,PHNjcmlwdD4=",
    "data:audio/",
    "data:audio/;base64,AAAA",
    "data:audio/wav;base64,",
    "data:audio/wav;base64,   ",
    "data:audio/wav;base64,<script>alert(1)</script>",
    "blob:",
    "blob:   ",
    "blob:https://app.local/has space",
  ];

  const env = createConsoleSandbox({
    initialState: {
      ab_audio: {
        before_uri: unsafeUris[0],
        after_uri: unsafeUris[1],
      },
    },
  });
  t.after(() => env.cleanup());

  assert.equal(env.el("ab-panel").hidden, true);
  assert.equal(env.el("ab-a").src, "");
  assert.equal(env.el("ab-b").src, "");

  for (const bad of unsafeUris) {
    env.pushToolResult({
      resource_uri: CONSOLE_URI,
      ab_audio: { before_uri: bad, after_uri: bad },
    });
    assert.equal(env.el("ab-panel").hidden, true, `Unsafe URI must be rejected: ${bad}`);
    assert.equal(env.el("ab-a").src, "", `Deck A src must stay empty for: ${bad}`);
    assert.equal(env.el("ab-b").src, "", `Deck B src must stay empty for: ${bad}`);
  }

  // Valid `data:audio/...` and `blob:` URIs are accepted cleanly.
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    ab_audio: {
      before_uri: "data:audio/x-wav;base64, UklGRg==\n",
      after_uri: "blob:null/550e8400-e29b-41d4-a716-446655440000",
    },
  });
  assert.equal(env.el("ab-panel").hidden, false);
  assert.equal(env.el("ab-a").src, "data:audio/x-wav;base64, UklGRg==\n");
  assert.equal(env.el("ab-b").src, "blob:null/550e8400-e29b-41d4-a716-446655440000");
  assert.equal(env.el("ab-toggle").disabled, false);
});

// ---------------------------------------------------------------------------
// 4. Takes Keep/Discard panel
// ---------------------------------------------------------------------------

test("4. Takes panel: fl_applied:false warning toast and unloadAudio on replace/remove", async (t) => {
  const replies = {
    fl_take_keep: [
      { ok: true, take_id: "t1", fl_applied: false, hint: "Saved take, but FL bridge is offline" },
      { ok: true, take_id: "t2", fl_applied: false },
    ],
    fl_take_discard: [
      { ok: true, take_id: "t3", fl_applied: false },
      { ok: true, take_id: "t4", fl_applied: true },
    ],
  };

  const env = createConsoleSandbox({
    initialState: {
      takes: [
        { take_id: "t1", label: "Hook A", audio_uri: "data:audio/wav;base64,AAAA", status: "pending" },
        { take_id: "t2", label: "Hook B", audio_uri: "data:audio/wav;base64,BBBB", status: "pending" },
        { take_id: "t3", label: "Hook C", audio_uri: "https://evil.example/bad.wav", status: "pending" },
        { take_id: "t4", label: "Hook D", status: "bogus_status" },
      ],
    },
    onToolCall(params) {
      const q = replies[params.name];
      return { structuredContent: q && q.length ? q.shift() : { ok: true } };
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const takeRows = () => env.el("takes").children;
  assert.equal(env.el("takes-panel").hidden, false);
  assert.equal(takeRows().length, 4);

  // Unsafe take audio URI dropped; unknown status normalized to pending (Keep + Discard).
  assert.equal(audiosOf(takeRows()[2]).length, 0);
  assert.deepEqual(buttonsOf(takeRows()[3]).map((b) => b.textContent), ["Keep", "Discard"]);

  const audio1 = audiosOf(takeRows()[0])[0];
  const audio2 = audiosOf(takeRows()[1])[0];

  // Keep t1 with fl_applied: false + explicit hint -> error toast (`toast(..., true)`).
  buttonsOf(takeRows()[0])[0].click();
  await tick();
  assert.equal(env.el("toast").textContent, "Saved take, but FL bridge is offline");
  assert.ok(env.el("toast").classList.contains("err"), "fl_applied:false must show warning/error toast");
  // Unchanged preview audio element is reused across re-render.
  assert.equal(audiosOf(takeRows()[0])[0], audio1);

  // Keep t2 with fl_applied: false + no hint -> fallback warning toast.
  buttonsOf(takeRows()[1])[0].click();
  await tick();
  assert.equal(env.el("toast").textContent, "Kept Hook B (not applied in FL Studio)");
  assert.ok(env.el("toast").classList.contains("err"));

  // Discard t3 (arm + confirm) with fl_applied: false -> fallback warning toast.
  buttonsOf(takeRows()[2])[1].click();
  buttonsOf(takeRows()[2])[1].click();
  await tick();
  assert.equal(env.el("toast").textContent, "Discarded Hook C (not applied in FL Studio)");
  assert.ok(env.el("toast").classList.contains("err"));

  // Discard t4 (arm + confirm) with fl_applied: true -> normal non-error toast.
  buttonsOf(takeRows()[3])[1].click();
  buttonsOf(takeRows()[3])[1].click();
  await tick();
  assert.equal(env.el("toast").textContent, "Discarded Hook D");
  assert.equal(env.el("toast").classList.contains("err"), false);

  // Start playing audio1, then replace t1's audio_uri -> unloadAudio called on old audio1.
  audio1.play();
  assert.equal(audio1.paused, false);
  const loadsBeforeReplace = audio1.loadCalls;
  const removesBeforeReplace = audio1.removedAttrs.filter((a) => a === "src").length;

  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    takes: [
      { take_id: "t1", label: "Hook A v2", audio_uri: "data:audio/wav;base64,CCCC", status: "pending" },
      { take_id: "t2", label: "Hook B", audio_uri: "data:audio/wav;base64,BBBB", status: "kept" },
    ],
  });

  assert.equal(audio1.paused, true, "Replaced take audio must be paused");
  assert.equal(audio1.src, "", "Replaced take audio src must be cleared");
  assert.equal(
    audio1.removedAttrs.filter((a) => a === "src").length,
    removesBeforeReplace + 1,
    "unloadAudio must call removeAttribute('src')",
  );
  assert.equal(audio1.loadCalls, loadsBeforeReplace + 1, "unloadAudio must call load()");

  const audio1New = audiosOf(takeRows()[0])[0];
  assert.notEqual(audio1New, audio1);
  assert.equal(audio1New.src, "data:audio/wav;base64,CCCC");
  // audio2 URI unchanged -> reused without unloadAudio.
  assert.equal(audiosOf(takeRows()[1])[0], audio2);

  // Start playing audio1New and audio2 (audio2 pauses audio1New), then remove takes -> both unloaded.
  audio1New.play();
  audio2.play();
  assert.equal(audio1New.paused, true, "Playing another take must pause the previous take");
  assert.equal(audio2.paused, false);

  const loads2BeforeRemove = audio2.loadCalls;
  const loads1NewBeforeRemove = audio1New.loadCalls;
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    takes: [],
  });

  assert.equal(env.el("takes-panel").hidden, true);
  assert.equal(audio2.paused, true, "Removed take audio must be paused");
  assert.equal(audio2.src, "", "Removed take audio src must be cleared");
  assert.ok(audio2.removedAttrs.includes("src"));
  assert.equal(audio2.loadCalls, loads2BeforeRemove + 1, "Removed take audio must call load()");
  assert.equal(audio1New.src, "");
  assert.equal(audio1New.loadCalls, loads1NewBeforeRemove + 1);
});

// ---------------------------------------------------------------------------
// 5. Background Jobs strip
// ---------------------------------------------------------------------------

test("5. Background jobs: fl_job_cancel refreshes jobs even on ok:false and toasts hint/reason/error", async (t) => {
  const cancelReplies = [
    {
      ok: false,
      reason: "Job already completed",
      jobs: [
        { job_id: "j1", kind: "stems", label: "Demucs Stems", status: "completed", progress: 1.0, message: "Ready" },
        { job_id: "j2", kind: "render", label: "Export WAV", status: "running", progress: 0.75 },
        { job_id: "j3", kind: "index", label: "Index Samples", status: "queued", progress: 0.1 },
      ],
    },
    {
      ok: false,
      hint: "Already stopped by user",
      job: { job_id: "j2", status: "cancelled", message: "Stopped" },
    },
    {
      ok: false,
      error: "Worker exited unexpectedly",
      job_id: "j3",
      status: "failed",
      error_detail: "exit 1",
    },
  ];

  const env = createConsoleSandbox({
    initialState: {
      jobs: [
        { job_id: "j1", kind: "stems", label: "Demucs Stems", status: "running", progress: 0.5 },
        { job_id: "j2", kind: "render", label: "Export WAV", status: "running", progress: 0.75 },
        { job_id: "j3", kind: "index", label: "Index Samples", status: "queued", progress: 0.1 },
      ],
    },
    onToolCall() {
      return { structuredContent: cancelReplies.shift() };
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const jobRows = () => env.el("jobs").children;
  assert.equal(env.el("jobs-panel").hidden, false);
  assert.equal(jobRows().length, 3);

  // 1) ok:false + `reason` + `jobs` array -> refreshes entire list, removes Cancel button on j1.
  buttonsOf(jobRows()[0])[0].click();
  await tick();
  assert.equal(env.el("toast").textContent, "Job already completed");
  assert.ok(env.el("toast").classList.contains("err"));
  assert.equal(buttonsOf(jobRows()[0]).length, 0, "Completed job must not retain Cancel button");
  assert.deepEqual(collectTexts(jobRows()[0]), ["Demucs Stems · stems", "completed", "Ready"]);

  // 2) ok:false + `hint` + single `job` object -> merges j2 to cancelled, shows hint in error toast.
  buttonsOf(jobRows()[1])[0].click();
  await tick();
  assert.equal(env.el("toast").textContent, "Already stopped by user");
  assert.ok(env.el("toast").classList.contains("err"));
  assert.equal(buttonsOf(jobRows()[1]).length, 0);
  assert.deepEqual(collectTexts(jobRows()[1]), ["Export WAV · render", "cancelled", "Stopped"]);

  // 3) ok:false + `error` + top-level job_id -> merges j3 to failed, shows error in error toast.
  buttonsOf(jobRows()[2])[0].click();
  await tick();
  assert.equal(env.el("toast").textContent, "Worker exited unexpectedly");
  assert.ok(env.el("toast").classList.contains("err"));
  assert.equal(buttonsOf(jobRows()[2]).length, 0);
  assert.deepEqual(collectTexts(jobRows()[2]), [
    "Index Samples · index",
    "failed",
    "Worker exited unexpectedly",
  ]);
});

test("5b. Background jobs: successful cancel marks cancelling & progressbar attributes stay accurate", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      jobs: [
        { job_id: "j9", kind: "stems", label: "Split Vocals", status: "running", progress: 0.64 },
      ],
    },
    onToolCall() {
      return { structuredContent: { ok: true, job_id: "j9", status: "running", message: "Stopping…" } };
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const row = () => env.el("jobs").children[0];
  const bar = () => row().children.find((c) => c.className === "bar");
  assert.equal(bar().getAttribute("role"), "progressbar");
  assert.equal(bar().getAttribute("aria-valuenow"), "64");
  assert.equal(bar().children[0].style.width, "64%");

  buttonsOf(row())[0].click();
  await tick();

  assert.equal(env.el("toast").textContent, "Cancel requested for Split Vocals");
  assert.equal(env.el("toast").classList.contains("err"), false);
  assert.equal(buttonsOf(row())[0].disabled, true);
  assert.deepEqual(collectTexts(row()), ["Split Vocals · stems", "running 64% · cancelling", "Cancel", "Stopping…"]);
});

// ---------------------------------------------------------------------------
// 6. Rich Musical Diff viewer & XSS safety
// ---------------------------------------------------------------------------

test("6. Rich Musical Diff renders automation_links & mixer_routing cleanly and escapes XSS payloads", async (t) => {
  const xssTrack = '<img src=x onerror=alert(1)>';
  const xssPattern = '</script><img src=x onerror=alert(1)>';
  const xssPlugin = '<svg onload=alert(2)>Limiter';

  const richDiffReply = {
    ok: true,
    identical: false,
    byte_identical: false,
    musically_identical: false,
    version_a: "v0001",
    version_b: "v0002",
    metadata: {
      tempo: { before: 124, after: 128 },
      title: { before: "Draft", after: xssTrack },
    },
    channels: { added: [{ index: 1, name: xssTrack }], removed: [], changed: [] },
    patterns: { added: [{ index: 2, name: xssPattern }], removed: [], changed: [] },
    mixer_tracks: { added: [{ index: 4, name: xssTrack }], removed: [], changed: [] },
    mixer_fx_slots: [
      {
        index: 4,
        name: xssTrack,
        before: [{ slot: 0, plugin: "Fruity Parametric EQ 2" }],
        after: [{ slot: 0, plugin: xssPlugin }],
        slots_added: [],
        slots_removed: [],
        plugins_changed: [0],
        states_changed: [],
      },
    ],
    mixer_routing: {
      added: [
        { src: 1, dst: 5, level: 0.5, sidechain: false },
        { src: 2, dst: 5, level: 0.0, sidechain: true },
      ],
      removed: [{ src: 1, dst: 0, level: null, sidechain: false }],
      changed: [
        {
          src: 3,
          dst: 0,
          changes: {
            sidechain: { before: false, after: true },
            level: { before: 0.8, after: 0.4 },
          },
        },
      ],
      added_count: 2,
      removed_count: 1,
      changed_count: 1,
    },
    automation_links: {
      added: [
        { source_kind: "automation_clip", channel_index: 4, kind: "mixer_volume", track: 1 },
        { source_kind: "automation_clip", channel_index: 6, kind: "channel_volume", channel: 2 },
      ],
      removed: [{ source_kind: "internal_controller", channel_index: null, kind: "tempo" }],
      changed: [
        {
          source_kind: "automation_clip",
          channel_index: 4,
          kind: "plugin_param",
          track: 1,
          slot: 0,
          param: 12,
          changes: { formula: { before: null, after: "1-Input" } },
        },
      ],
      added_count: 2,
      removed_count: 1,
      changed_count: 1,
    },
  };

  const env = createConsoleSandbox({
    initialState: {
      project: { name: xssTrack, path: "/studio/XSS.flp" },
      tools: DEFAULT_TOOLS,
      versions: [
        { id: "v0002", parent: "v0001", label: xssPattern, current: false },
      ],
    },
    onToolCall() {
      return { structuredContent: richDiffReply };
    },
  });
  t.after(() => env.cleanup());
  await tick();

  // Trigger Diff click.
  buttonsOf(env.el("versions").children[0])[0].click();
  await tick();

  const diffView = env.el("diff-view");
  assert.equal(diffView.hidden, false);

  const renderedTexts = collectTexts(diffView);
  assert.deepEqual(renderedTexts, [
    "v0001 → v0002",
    "Musical Changes",
    "Tempo",
    "124 → 128 (+4 BPM)",
    "title",
    `Draft → ${xssTrack}`,
    "Channels",
    `+1 added (${xssTrack})`,
    "Patterns",
    `+1 added (${xssPattern})`,
    "Mixer tracks",
    `+1 added (${xssTrack})`,
    "Mixer FX slots",
    "Insert 4",
    `${xssTrack}: slot 0: Fruity Parametric EQ 2 → ${xssPlugin}`,
    "Mixer routing",
    "Added",
    "Insert 1 → Insert 5 (50%), Insert 2 → Insert 5 (sidechain)",
    "Removed",
    "Insert 1 → Master",
    "Changed",
    "Insert 3 → Master (sidechain on, level 80% → 40%)",
    "Automation links",
    "Added",
    "Clip ch 4 → mixer volume (Insert 1), Clip ch 6 → channel volume (ch 2)",
    "Removed",
    "internal controller → tempo",
    "Changed",
    "Clip ch 4 → plugin param (Insert 1 slot 0 param 12) (formula)",
  ]);

  // Strict DOM-level XSS assertions: zero injected elements or event-handler attributes.
  const injectedTags = findElements(
    diffView,
    (node) => node.tag === "img" || node.tag === "script" || node.tag === "svg",
  );
  assert.equal(injectedTags.length, 0, "Malicious markup must never create DOM elements");

  const handlerAttrs = findElements(diffView, (node) =>
    Object.keys(node.attrs).some((k) => k.toLowerCase().startsWith("on")),
  );
  assert.equal(handlerAttrs.length, 0, "Malicious markup must never inject on* attributes");

  // Serialized HTML escapes every angle bracket safely.
  const serialized = serializeHtml(diffView);
  assert.ok(!serialized.includes("<img"), "Serialized diff HTML must not contain raw <img>");
  assert.ok(!serialized.includes("<svg"), "Serialized diff HTML must not contain raw <svg>");
  assert.ok(serialized.includes("&lt;img src=x onerror=alert(1)&gt;"));
  assert.ok(serialized.includes("&lt;/script&gt;&lt;img src=x onerror=alert(1)&gt;"));
});

// ---------------------------------------------------------------------------
// 7. Keyboard accessibility: two-step destructive actions & Escape disarm
// ---------------------------------------------------------------------------

test("7. Keyboard accessibility: two-step destructive actions disarm cleanly on Escape and timeout", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "A11y Track", path: "/studio/A11y.flp" },
      tools: DEFAULT_TOOLS,
      versions: [{ id: "v0002", parent: "v0001", label: "Drop", current: false }],
      takes: [{ take_id: "t1", label: "Lead Take", status: "pending" }],
    },
    onToolCall() {
      return {
        structuredContent: {
          ok: true,
          identical: false,
          version_a: "v0001",
          version_b: "v0002",
          metadata: { tempo: { before: 120, after: 125 } },
        },
      };
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const rollbackBtn = () => buttonsOf(env.el("versions").children[0])[1];
  const discardBtn = () => buttonsOf(env.el("takes").children[0])[1];
  const undoBtn = () => env.el("checkpoint");

  // Open diff-view first so we can verify Escape priority (disarm FIRST, close diff SECOND).
  buttonsOf(env.el("versions").children[0])[0].click();
  await tick();
  assert.equal(env.el("diff-view").hidden, false);
  const callsAfterDiff = env.toolCalls().length;

  // 1) Version Rollback: 1st click arms & keeps focus; Escape disarms without closing diff.
  rollbackBtn().focus();
  rollbackBtn().click();
  assert.equal(rollbackBtn().textContent, "Confirm?");
  assert.equal(rollbackBtn().getAttribute("aria-label"), "Confirm Rollback to v0002");
  assert.ok(rollbackBtn().classList.contains("armed"));
  assert.equal(env.document.activeElement, rollbackBtn(), "Focus must stay on rebuilt Rollback button");

  env.key("Escape");
  assert.equal(rollbackBtn().textContent, "Rollback");
  assert.equal(rollbackBtn().getAttribute("aria-label"), "Rollback to v0002");
  assert.equal(rollbackBtn().classList.contains("armed"), false);
  assert.equal(env.el("diff-view").hidden, false, "First Escape must disarm without closing diff");

  // 2) Second Escape closes diff when nothing is armed.
  env.key("Escape");
  assert.equal(env.el("diff-view").hidden, true);
  assert.equal(env.el("diff-view").children.length, 0);

  // 3) Take Discard: arm -> Escape disarms cleanly.
  discardBtn().focus();
  discardBtn().click();
  assert.equal(discardBtn().textContent, "Confirm?");
  assert.equal(discardBtn().getAttribute("aria-label"), "Confirm Discard Lead Take");
  assert.ok(discardBtn().classList.contains("armed"));
  assert.equal(env.document.activeElement, discardBtn());

  env.key("Escape");
  assert.equal(discardBtn().textContent, "Discard");
  assert.equal(discardBtn().getAttribute("aria-label"), "Discard Lead Take");
  assert.equal(discardBtn().classList.contains("armed"), false);

  // 4) Undo Last Action (#checkpoint): arm -> Escape disarms cleanly.
  undoBtn().click();
  assert.equal(undoBtn().textContent, "Confirm?");
  assert.equal(undoBtn().getAttribute("aria-label"), "Confirm Undo Last Action");
  assert.ok(undoBtn().classList.contains("armed"));

  env.key("Escape");
  assert.equal(undoBtn().textContent, "Undo Last Action");
  assert.equal(undoBtn().getAttribute("aria-label"), "Undo Last Action");
  assert.equal(undoBtn().classList.contains("armed"), false);

  // 5) Auto-disarm after 4000 ms timeout.
  rollbackBtn().click();
  assert.equal(rollbackBtn().textContent, "Confirm?");
  env.advanceTimers(4000);
  assert.equal(rollbackBtn().textContent, "Rollback");
  assert.equal(rollbackBtn().classList.contains("armed"), false);

  // Zero destructive tool calls were sent during any of these arm/cancel sequences.
  assert.equal(env.toolCalls().length, callsAfterDiff);
});

// ---------------------------------------------------------------------------
// 8. Live Sync Banner: states, XSS escaping, flat & compact dispatch, live updates
// ---------------------------------------------------------------------------

test("8. Live Sync Banner renders disk_ahead/in_sync, escapes XSS, dispatches flat & compact, and updates via applyToolResult", async (t) => {
  const xssName = '<img src=x onerror=alert(1)>Beat.flp';
  const xssSummary = '</script><svg onload=alert(2)>Added 808';
  const xssHint = 'Reopen <script>evil()</script> via File > Recent files';

  // 8a. Hidden cleanly when no sync state is provided.
  const noSync = createConsoleSandbox({
    initialState: { project: { name: "No Sync", path: "/studio/NoSync.flp" } },
  });
  t.after(() => noSync.cleanup());
  await tick();
  assert.equal(noSync.el("sync-banner").hidden, true);
  assert.ok(noSync.el("sync-banner").classList.contains("hidden"));

  // 8b. disk_ahead + XSS payloads + flat dispatch + live update via applyToolResult.
  const flatReplies = {
    reload_after_edit: {
      ok: true,
      reloaded: false,
      manual_reload_required: true,
      hint: "On Windows, reopen via File > Recent files, then click Mark Reloaded.",
      sync: {
        ok: true,
        state: "disk_ahead",
        project_name: xssName,
        project_path: "/studio/SyncBeat.flp",
        live_version_id: "v0001",
        disk_version_id: "v0002",
        commit_summary: xssSummary,
        can_auto_reopen: false,
        needs_reload: true,
        hint: xssHint,
      },
    },
    mark_reloaded: {
      ok: true,
      reloaded: true,
      hint: "Synced live baseline to v0002",
      sync: {
        ok: true,
        state: "in_sync",
        project_name: xssName,
        project_path: "/studio/SyncBeat.flp",
        live_version_id: "v0002",
        disk_version_id: "v0002",
        commit_summary: "",
        can_auto_reopen: false,
        needs_reload: false,
        hint: "In sync between FL Studio and disk.",
      },
    },
  };

  const flat = createConsoleSandbox({
    initialState: {
      project: { name: "SyncBeat", path: "/studio/SyncBeat.flp" },
      sync: {
        ok: true,
        state: "disk_ahead",
        project_name: xssName,
        project_path: "/studio/SyncBeat.flp",
        live_version_id: "v0001",
        disk_version_id: "v0002",
        commit_summary: xssSummary,
        can_auto_reopen: false,
        needs_reload: true,
        hint: xssHint,
      },
    },
    onToolCall(params) {
      const mode = params.arguments && params.arguments.mode;
      return { structuredContent: flatReplies[mode] || { ok: true } };
    },
  });
  t.after(() => flat.cleanup());
  await tick();

  assert.equal(flat.el("sync-banner").hidden, false);
  assert.equal(flat.el("sync-banner").classList.contains("hidden"), false);
  assert.ok(flat.el("sync-banner").classList.contains("sync-disk_ahead"));
  assert.equal(flat.el("sync-pill").textContent, "DISK AHEAD");
  assert.ok(flat.el("sync-pill").classList.contains("busy"));
  assert.equal(flat.el("sync-project").textContent, xssName);
  assert.equal(flat.el("sync-meta").textContent, `FL v0001 → Disk v0002 · ${xssSummary}`);
  assert.equal(flat.el("sync-hint").textContent, xssHint);
  assert.equal(flat.el("sync-actions").hidden, false);
  assert.equal(flat.el("btn-sync-reload").hidden, false);
  assert.equal(flat.el("btn-sync-ack").hidden, false);
  assert.equal(flat.el("btn-sync-reload").disabled, false);
  assert.equal(flat.el("btn-sync-ack").disabled, false);
  assert.equal(flat.el("btn-sync-reload").textContent, "Reload Steps");
  assert.equal(flat.el("btn-sync-ack").textContent, "Mark Reloaded");

  // XSS check: zero injected tags and escaped serialized output.
  for (const id of ["sync-project", "sync-meta", "sync-hint"]) {
    const node = flat.el(id);
    assert.equal(node.children.length, 0, `${id} must only render plain textContent`);
    const html = serializeHtml(node);
    assert.ok(!html.includes("<img"), `${id} must escape <img>`);
    assert.ok(!html.includes("<svg"), `${id} must escape <svg>`);
    assert.ok(!html.includes("<script>"), `${id} must escape <script>`);
  }

  // Click Reload Steps -> flat project_sync_handoff(mode="reload_after_edit")
  flat.el("btn-sync-reload").click();
  await tick();
  assert.deepEqual(flat.toolCalls().at(-1), {
    name: "project_sync_handoff",
    arguments: { mode: "reload_after_edit", project_path: "/studio/SyncBeat.flp" },
  });
  assert.ok(flat.el("toast").textContent.includes("File > Recent files"));
  assert.equal(flat.el("sync-pill").textContent, "DISK AHEAD");

  // Click Mark Reloaded -> flat project_sync_handoff(mode="mark_reloaded") + auto-transitions to IN SYNC!
  flat.el("btn-sync-ack").click();
  await tick();
  assert.deepEqual(flat.toolCalls().at(-1), {
    name: "project_sync_handoff",
    arguments: { mode: "mark_reloaded", project_path: "/studio/SyncBeat.flp" },
  });
  assert.equal(flat.el("sync-pill").textContent, "IN SYNC");
  assert.ok(flat.el("sync-pill").classList.contains("ok"));
  assert.ok(flat.el("sync-banner").classList.contains("sync-in_sync"));
  assert.equal(flat.el("sync-actions").hidden, true);
  assert.equal(flat.el("btn-sync-reload").hidden, true);
  assert.equal(flat.el("btn-sync-ack").hidden, true);

  // Live tool-result push from an offline commit updates banner immediately (without resource_uri).
  flat.pushToolResult({
    ok: true,
    version_id: "v0003",
    sync: {
      ok: true,
      state: "disk_ahead",
      project_name: "SyncBeat.flp",
      project_path: "/studio/SyncBeat.flp",
      live_version_id: "v0002",
      disk_version_id: "v0003",
      commit_summary: "New bridge section",
      can_auto_reopen: true,
      needs_reload: true,
      hint: "Reopen in FL Studio",
    },
  });
  assert.equal(flat.el("sync-pill").textContent, "DISK AHEAD");
  assert.equal(flat.el("btn-sync-reload").textContent, "Reopen in FL");
  assert.equal(flat.el("btn-sync-reload").hidden, false);

  // Other status labels render accurately: fl_dirty shows Save in FL Now; fl_closed/different_project hide actions.
  flat.pushToolResult({
    resource_uri: CONSOLE_URI,
    sync: { ok: true, state: "fl_dirty", project_name: "SyncBeat.flp", hint: "status fl_dirty" },
  });
  assert.equal(flat.el("sync-banner").hidden, false);
  assert.equal(flat.el("sync-pill").textContent, "FL DIRTY");
  assert.equal(flat.el("sync-actions").hidden, false);
  assert.equal(flat.el("btn-sync-save").hidden, false);
  assert.equal(flat.el("btn-sync-reload").hidden, true);
  assert.equal(flat.el("btn-sync-ack").hidden, true);

  for (const [st, expectedPill] of [
    ["fl_closed", "FL CLOSED"],
    ["different_project", "OTHER PROJECT"],
  ]) {
    flat.pushToolResult({
      resource_uri: CONSOLE_URI,
      sync: { ok: true, state: st, project_name: "SyncBeat.flp", hint: "status " + st },
    });
    assert.equal(flat.el("sync-banner").hidden, false);
    assert.equal(flat.el("sync-pill").textContent, expectedPill);
    assert.equal(flat.el("sync-actions").hidden, true);
  }

  // Full console refresh omitting `sync` hides the banner cleanly.
  flat.pushToolResult({ resource_uri: CONSOLE_URI, project: { name: "SyncBeat" } });
  assert.equal(flat.el("sync-banner").hidden, true);
  assert.ok(flat.el("sync-banner").classList.contains("hidden"));

  // 8c. Compact `fl_flp` dispatch (both explicit tool_actions and implicit COMPACT_ACTIONS fallback).
  for (const withExplicitActions of [true, false]) {
    const compact = createConsoleSandbox({
      initialState: {
        project: { name: "CompactSync", path: "/studio/Compact.flp" },
        tools: {
          sync_reload: "fl_flp",
          sync_mark_reloaded: "fl_flp",
        },
        tool_actions: withExplicitActions
          ? { sync_reload: "sync_handoff", sync_mark_reloaded: "sync_handoff" }
          : {},
        sync: {
          ok: true,
          state: "disk_ahead",
          project_name: "Compact.flp",
          project_path: "/studio/Compact.flp",
          can_auto_reopen: true,
          needs_reload: true,
          hint: "Disk ahead",
        },
      },
      onToolCall: () => ({ structuredContent: { ok: true, reloaded: true } }),
    });
    t.after(() => compact.cleanup());
    await tick();

    compact.el("btn-sync-reload").click();
    await tick();
    compact.el("btn-sync-ack").click();
    await tick();

    assert.deepEqual(compact.toolCalls(), [
      {
        name: "fl_flp",
        arguments: {
          action: "sync_handoff",
          args: { mode: "reload_after_edit", project_path: "/studio/Compact.flp" },
        },
      },
      {
        name: "fl_flp",
        arguments: {
          action: "sync_handoff",
          args: { mode: "mark_reloaded", project_path: "/studio/Compact.flp" },
        },
      },
    ]);
  }
});

test("8b. Top-level project_sync_status push updates banner (MR2-M1) and compact->flat resets stale tools (MR2-M5)", async (t) => {
  // MR2-M1: top-level sync status dict (no nested `sync` key, no `resource_uri`) from
  // `project_sync_status` or `sync_handoff(mode="status")` updates the sync banner cleanly.
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "TopLevelSync", path: "/studio/TopLevel.flp" },
    },
    onToolCall: () => ({ structuredContent: { ok: true, reloaded: true } }),
  });
  t.after(() => env.cleanup());
  await tick();

  assert.equal(env.el("sync-banner").hidden, true);

  // Top-level payload with known state + `needs_reload` updates banner to DISK AHEAD.
  env.pushToolResult({
    ok: true,
    state: "DISK_AHEAD",
    project_name: "TopLevel.flp",
    project_path: "/studio/TopLevel.flp",
    live_version_id: "v0001",
    disk_version_id: "v0002",
    commit_summary: "Top-level status push",
    can_auto_reopen: false,
    needs_reload: true,
    safe_to_edit_offline: false,
    hint: "Reopen TopLevel.flp in FL Studio",
  });
  assert.equal(env.el("sync-banner").hidden, false);
  assert.equal(env.el("sync-pill").textContent, "DISK AHEAD");
  assert.equal(env.el("sync-meta").textContent, "FL v0001 → Disk v0002 · Top-level status push");
  assert.equal(env.el("btn-sync-reload").hidden, false);

  // Unrelated tool payloads without sync markers or with unknown state or isError must NOT clobber `state.sync`.
  env.pushToolResult({ ok: true, state: "in_sync" }); // missing needs_reload / safe_to_edit_offline
  assert.equal(env.el("sync-pill").textContent, "DISK AHEAD");
  env.pushToolResult({ ok: true, state: "not_a_sync_state", needs_reload: false, safe_to_edit_offline: true });
  assert.equal(env.el("sync-pill").textContent, "DISK AHEAD");
  env.pushToolResult(
    { ok: false, state: "in_sync", needs_reload: false, safe_to_edit_offline: true },
    { isError: true },
  );
  assert.equal(env.el("sync-pill").textContent, "DISK AHEAD");

  // Top-level payload with `safe_to_edit_offline` alone also updates banner cleanly.
  env.pushToolResult({
    ok: true,
    state: "fl_dirty",
    project_name: "TopLevel.flp",
    project_path: "/studio/TopLevel.flp",
    safe_to_edit_offline: false,
    hint: "Save in FL Studio first",
  });
  assert.equal(env.el("sync-pill").textContent, "FL DIRTY");
  assert.equal(env.el("sync-actions").hidden, false);
  assert.equal(env.el("btn-sync-save").hidden, false);
  assert.equal(env.el("btn-sync-reload").hidden, true);
  assert.equal(env.el("btn-sync-ack").hidden, true);

  // MR2-M5: refreshing from compact mode (`fl_flp`) to flat mode with partial `data.tools`
  // must reset `state.tools` so stale `fl_flp` entries never leak into subsequent button calls.
  const switcher = createConsoleSandbox({
    initialState: {
      project: { name: "SwitchSync", path: "/studio/Switch.flp" },
      tools: {
        refresh: "fl_project",
        diff: "fl_flp",
        rollback: "fl_flp",
        sync_reload: "fl_flp",
        sync_mark_reloaded: "fl_flp",
      },
      tool_actions: {
        refresh: "session_console",
        diff: "version_diff",
        rollback: "version_rollback",
        sync_reload: "sync_handoff",
        sync_mark_reloaded: "sync_handoff",
      },
      sync: {
        ok: true,
        state: "disk_ahead",
        project_name: "Switch.flp",
        project_path: "/studio/Switch.flp",
        needs_reload: true,
        safe_to_edit_offline: false,
        can_auto_reopen: true,
      },
    },
    onToolCall: () => ({ structuredContent: { ok: true, reloaded: true } }),
  });
  t.after(() => switcher.cleanup());
  await tick();

  // Push a partial flat refresh omitting sync_reload/sync_mark_reloaded.
  switcher.pushToolResult({
    resource_uri: CONSOLE_URI,
    project: { name: "SwitchSync", path: "/studio/Switch.flp" },
    tools: {
      refresh: "fl_session_console",
      diff: "project_version_diff",
      rollback: "project_version_rollback",
    },
    tool_actions: {},
    sync: {
      ok: true,
      state: "disk_ahead",
      project_name: "Switch.flp",
      project_path: "/studio/Switch.flp",
      needs_reload: true,
      safe_to_edit_offline: false,
      can_auto_reopen: true,
    },
  });

  switcher.el("btn-sync-reload").click();
  await tick();
  switcher.el("btn-sync-ack").click();
  await tick();

  assert.deepEqual(switcher.toolCalls(), [
    {
      name: "project_sync_handoff",
      arguments: { mode: "reload_after_edit", project_path: "/studio/Switch.flp" },
    },
    {
      name: "project_sync_handoff",
      arguments: { mode: "mark_reloaded", project_path: "/studio/Switch.flp" },
    },
  ]);
});

// ---------------------------------------------------------------------------
// 9. Standalone Browser Mode (`window.__FLMCP_HTTP_API__`)
// ---------------------------------------------------------------------------

test("9. Standalone browser mode dispatches POST /api/action with X-FLMCP-Token, handles errors, and polls GET /api/state", async (t) => {
  const requests = [];
  let nextActionResponse = null;
  let pollResponse = {
    ok: true,
    resource_uri: CONSOLE_URI,
    mode: "flat",
    project: { name: "BrowserBeat", path: "/studio/BrowserBeat.flp", bpm: 132 },
    bridge: { connected: true, status: "online" },
    sync: {
      ok: true,
      state: "in_sync",
      project_name: "BrowserBeat.flp",
      project_path: "/studio/BrowserBeat.flp",
      needs_reload: false,
      hint: "Live FL Studio matches disk",
    },
    takes: [{ take_id: "t1", label: "Lead A", status: "kept" }],
    jobs: [{ job_id: "j1", kind: "render", label: "Bounce", status: "completed", progress: 1.0 }],
    journal: [{ id: 2, time: "12:05", tool: "fl_take_keep", summary: "Kept Lead A", ok: true }],
  };

  async function mockFetch(url, opts = {}) {
    requests.push({
      url,
      method: opts.method || "GET",
      headers: Object.assign({}, opts.headers || {}),
      body: opts.body ? JSON.parse(opts.body) : null,
    });
    if ((opts.method || "GET") === "GET") {
      return {
        ok: true,
        status: 200,
        async json() {
          return JSON.parse(JSON.stringify(pollResponse));
        },
      };
    }
    const resp = nextActionResponse || { ok: true, status: 200, body: { ok: true, result: { ok: true }, state: pollResponse } };
    return {
      ok: resp.ok,
      status: resp.status,
      async json() {
        return JSON.parse(JSON.stringify(resp.body));
      },
    };
  }

  const env = createConsoleSandbox({
    initialState: {
      project: { name: "BrowserBeat", path: "/studio/BrowserBeat.flp", bpm: 128 },
      bridge: { connected: false, status: "offline" },
      sync: {
        ok: true,
        state: "disk_ahead",
        project_name: "BrowserBeat.flp",
        project_path: "/studio/BrowserBeat.flp",
        live_version_id: "v0001",
        disk_version_id: "v0002",
        needs_reload: true,
        can_auto_reopen: true,
        hint: "Reopen in FL Studio",
      },
      takes: [{ take_id: "t1", label: "Lead A", status: "pending" }],
      jobs: [{ job_id: "j1", kind: "render", label: "Bounce", status: "running", progress: 0.5 }],
      versions: [
        { id: "v0001", parent: null, label: "Init", current: false },
        { id: "v0002", parent: "v0001", label: "Drop", current: true },
      ],
      tools: Object.assign({}, DEFAULT_TOOLS, V2_DEFAULT_TOOLS),
      tool_actions: {},
    },
    standaloneApi: { baseUrl: "", token: "secret-tok-123", pollMs: 2500 },
    fetchImpl: mockFetch,
  });
  t.after(() => env.cleanup());
  await tick();

  // Standalone browser mode must NOT post MCP Apps JSON-RPC messages to window.parent.
  assert.equal(env.posted.length, 0);
  assert.equal(env.el("sync-pill").textContent, "DISK AHEAD");
  assert.equal(env.el("bpm").textContent, "128");

  // 9a. Keep Take -> POST /api/action with X-FLMCP-Token + updates state from response.
  nextActionResponse = {
    ok: true,
    status: 200,
    body: {
      ok: true,
      result: { ok: true, take_id: "t1", fl_applied: true },
      state: {
        ok: true,
        resource_uri: CONSOLE_URI,
        project: { name: "BrowserBeat", path: "/studio/BrowserBeat.flp", bpm: 130 },
        bridge: { connected: true, status: "online" },
        sync: {
          ok: true,
          state: "disk_ahead",
          project_name: "BrowserBeat.flp",
          project_path: "/studio/BrowserBeat.flp",
          needs_reload: true,
          can_auto_reopen: true,
          hint: "Reopen in FL Studio",
        },
        takes: [{ take_id: "t1", label: "Lead A", status: "kept" }],
        jobs: [{ job_id: "j1", kind: "render", label: "Bounce", status: "running", progress: 0.6 }],
        journal: [{ id: 1, time: "12:01", tool: "fl_take_keep", summary: "Kept Lead A", ok: true }],
      },
    },
  };
  buttonsOf(env.el("takes").children[0])[0].click();
  await tick();

  assert.equal(requests.length, 1);
  assert.equal(requests[0].url, "/api/action");
  assert.equal(requests[0].method, "POST");
  assert.equal(requests[0].headers["X-FLMCP-Token"], "secret-tok-123");
  assert.equal(requests[0].headers["Content-Type"], "application/json");
  assert.deepEqual(requests[0].body, {
    name: "fl_take_keep",
    arguments: { take_id: "t1" },
  });
  assert.equal(env.el("toast").textContent, "Kept Lead A");
  assert.ok(!env.el("toast").classList.contains("err"));
  assert.equal(env.el("bpm").textContent, "130");
  assert.deepEqual(collectTexts(env.el("takes").children[0]), ["Lead A", "kept"]);
  assert.equal(env.el("journal").children.length, 1);

  // 9b. Diff button -> POST /api/action renders musical diff panel cleanly alongside refreshed state.
  nextActionResponse = {
    ok: true,
    status: 200,
    body: {
      ok: true,
      result: {
        ok: true,
        version_a: "v0001",
        version_b: "v0002",
        identical: false,
        byte_identical: false,
        musically_identical: false,
        metadata: { tempo: { before: 128, after: 130 } },
      },
      state: {
        ok: true,
        resource_uri: CONSOLE_URI,
        project: { name: "BrowserBeat", path: "/studio/BrowserBeat.flp", bpm: 130 },
        versions: [
          { id: "v0001", parent: null, label: "Init", current: false },
          { id: "v0002", parent: "v0001", label: "Drop", current: true },
        ],
        jobs: [{ job_id: "j1", kind: "render", label: "Bounce", status: "running", progress: 0.6 }],
        takes: [{ take_id: "t1", label: "Lead A", status: "kept" }],
      },
    },
  };
  buttonsOf(env.el("versions").children[1])[0].click(); // Diff v0002 against v0001
  await tick();
  assert.equal(requests.length, 2);
  assert.equal(requests[1].url, "/api/action");
  assert.deepEqual(requests[1].body, {
    name: "project_version_diff",
    arguments: { project_path: "/studio/BrowserBeat.flp", version_a: "v0001", version_b: "v0002" },
  });
  assert.equal(env.el("diff-view").hidden, false);
  assert.ok(collectTexts(env.el("diff-view")).includes("Musical Changes"));

  // 9c. HTTP 403 error from /api/action -> shows error toast and clears busy state.
  nextActionResponse = {
    ok: false,
    status: 403,
    body: { ok: false, error: "action_not_allowed" },
  };
  buttonsOf(env.el("jobs").children[0])[0].click(); // Cancel Bounce
  await tick();

  assert.equal(requests.length, 3);
  assert.equal(requests[2].url, "/api/action");
  assert.equal(requests[2].body.name, "fl_job_cancel");
  assert.ok(env.el("toast").classList.contains("err"));
  assert.ok(env.el("toast").textContent.includes("action_not_allowed"));
  assert.equal(env.el("refresh").disabled, false);

  // 9d. Refresh button uses GET /api/state with X-FLMCP-Token and encoded project_path.
  env.el("refresh").click();
  await tick();
  assert.equal(requests.length, 4);
  assert.equal(requests[3].method, "GET");
  assert.equal(requests[3].url, "/api/state?project_path=%2Fstudio%2FBrowserBeat.flp");
  assert.equal(requests[3].headers["X-FLMCP-Token"], "secret-tok-123");
  assert.equal(env.el("sync-pill").textContent, "IN SYNC");
  assert.equal(env.el("bpm").textContent, "132");

  // 9e. Polling skips while document.visibilityState === "hidden", and polls when visible.
  env.document.visibilityState = "hidden";
  env.advanceTimers(2500);
  await tick();
  assert.equal(requests.length, 4, "must not poll while tab is hidden");

  pollResponse = Object.assign({}, pollResponse, {
    project: { name: "BrowserBeat", path: "/studio/BrowserBeat.flp", bpm: 140 },
    sync: {
      ok: true,
      state: "fl_dirty",
      project_name: "BrowserBeat.flp",
      project_path: "/studio/BrowserBeat.flp",
      safe_to_edit_offline: false,
      hint: "Save in FL Studio first",
    },
  });
  env.document.visibilityState = "visible";
  env.advanceTimers(2500);
  await tick();
  assert.equal(requests.length, 5);
  assert.equal(requests[4].method, "GET");
  assert.equal(requests[4].headers["X-FLMCP-Token"], "secret-tok-123");
  assert.equal(env.el("bpm").textContent, "140");
  assert.equal(env.el("sync-pill").textContent, "FL DIRTY");
  assert.equal(env.posted.length, 0);
});

// ---------------------------------------------------------------------------
// 10-19. Session Console 3.0 Real-Time SSE Lifecycle & Fallback Tests
// ---------------------------------------------------------------------------

test("10. SSE connects to /api/events?token=..., sets LIVE SSE badge, and skips polling while live", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  let fetchCount = 0;
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "SSE Track", path: "/studio/SSE.flp", bpm: 126 },
    },
    standaloneApi: { baseUrl: "", token: "tok-live-1", pollMs: 500, eventsPath: "/api/events" },
    eventSourceClass: MockEventSource,
    fetchImpl: async () => {
      fetchCount += 1;
      return { ok: true, status: 200, async json() { return {}; } };
    },
  });
  t.after(() => env.cleanup());

  assert.equal(instances.length, 1);
  assert.equal(instances[0].url, "/api/events?token=tok-live-1&project_path=%2Fstudio%2FSSE.flp");
  assert.equal(env.el("conn-mode").hidden, false);

  instances[0].emit("open");
  assert.equal(env.el("conn-mode").textContent, "LIVE SSE");
  assert.ok(env.el("conn-mode").classList.contains("ok"));

  // While SSE is healthy, advancing time never fires HTTP polling requests.
  env.advanceTimers(5000);
  await tick();
  assert.equal(fetchCount, 0);
  assert.equal(env.posted.length, 0);
});

test("11. SSE state events push live updates to header, takes, jobs, sync, and meters", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: { project: { name: "Initial", bpm: 120 } },
    standaloneApi: { baseUrl: "", token: "tok-push" },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());

  instances[0].emit("open");
  instances[0].emit("state", {
    data: JSON.stringify({
      resource_uri: CONSOLE_URI,
      project: { name: "Pushed Live", bpm: 174, key: "D", scale: "minor" },
      bridge: { connected: true, status: "online" },
      transport: { playing: true, recording: false, bar: 17 },
      meters: { lufs_integrated: -8.2, true_peak_db: -0.7, correlation: 0.85, peak_l: -1.4, peak_r: -1.8 },
      takes: [{ take_id: "t9", label: "Breakbeat", status: "pending" }],
      jobs: [{ job_id: "j9", label: "Master", status: "running", progress: 0.75 }],
      sync: { state: "in_sync", project_name: "Pushed Live.flp", hint: "Synced" },
    }),
  });

  assert.equal(env.el("project-name").textContent, "Pushed Live");
  assert.equal(env.el("bpm").textContent, "174");
  assert.equal(env.el("key").textContent, "D minor");
  assert.equal(env.el("transport-badge").textContent, "PLAYING");
  assert.equal(env.el("transport-pos").textContent, "Bar 17");
  assert.equal(env.el("meter-peak-l-val").textContent, "-1.4 dB");
  assert.equal(env.el("meter-peak-r-val").textContent, "-1.8 dB");
  assert.equal(env.el("meter-lufs-val").textContent, "-8.2");
  assert.equal(env.el("takes").children.length, 1);
  assert.equal(env.el("jobs").children.length, 1);
  assert.equal(env.el("sync-pill").textContent, "IN SYNC");
});

test("12. SSE message fallback works and malformed JSON frames are safely ignored", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: { project: { name: "Stable", bpm: 128 } },
    standaloneApi: { baseUrl: "", token: "tok-msg" },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());

  instances[0].emit("open");
  assert.doesNotThrow(() => {
    instances[0].emit("state", { data: "{not-valid-json" });
    instances[0].emit("state", { data: "[]" });
    instances[0].emit("state", { data: "" });
    instances[0].emit("state", { data: null });
  });
  assert.equal(env.el("project-name").textContent, "Stable");

  instances[0].emit("message", {
    data: JSON.stringify({ resource_uri: CONSOLE_URI, project: { name: "Via Message", bpm: 130 } }),
  });
  assert.equal(env.el("project-name").textContent, "Via Message");
  assert.equal(env.el("bpm").textContent, "130");
});

test("13. SSE error schedules exponential reconnect backoff (500 -> 1000 -> 2000 ms) with RECONNECTING badge", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: { project: { name: "Backoff" } },
    standaloneApi: { baseUrl: "", token: "tok-backoff", pollMs: 5000 },
    eventSourceClass: MockEventSource,
    randomFn: () => 0,
  });
  t.after(() => env.cleanup());

  assert.equal(instances.length, 1);
  instances[0].emit("error");
  assert.equal(instances[0].closed, true);
  assert.equal(env.el("conn-mode").textContent, "RECONNECTING");
  assert.ok(env.el("conn-mode").classList.contains("busy"));

  env.advanceTimers(499);
  assert.equal(instances.length, 1);
  env.advanceTimers(1);
  assert.equal(instances.length, 2);

  // Second error backs off to 1000 ms
  instances[1].emit("error");
  assert.equal(env.el("conn-mode").textContent, "RECONNECTING");
  env.advanceTimers(999);
  assert.equal(instances.length, 2);
  env.advanceTimers(1);
  assert.equal(instances.length, 3);
});

test("14. SSE falls back automatically to HTTP POLL mode after 3 consecutive errors", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const pollUrls = [];
  const env = createConsoleSandbox({
    initialState: { project: { name: "Fallback", bpm: 120 } },
    standaloneApi: { baseUrl: "", token: "tok-fb", pollMs: 500 },
    eventSourceClass: MockEventSource,
    fetchImpl: async (url) => {
      pollUrls.push(url);
      return {
        ok: true,
        status: 200,
        async json() {
          return { resource_uri: CONSOLE_URI, project: { name: "Polled State", bpm: 136 } };
        },
      };
    },
  });
  t.after(() => env.cleanup());

  instances[0].emit("error");
  env.advanceTimers(650);
  instances[1].emit("error");
  env.advanceTimers(1300);
  instances[2].emit("error");

  assert.equal(env.el("conn-mode").textContent, "POLL");
  assert.equal(env.el("conn-mode").classList.contains("ok"), false);

  env.advanceTimers(500);
  await tick();
  assert.ok(pollUrls.length >= 1);
  assert.equal(pollUrls[0], "/api/state");
  assert.equal(env.el("project-name").textContent, "Polled State");
  assert.equal(env.el("bpm").textContent, "136");
});

test("15. SSE recovery after fallback cancels polling and restores LIVE SSE badge", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  let pollCount = 0;
  const env = createConsoleSandbox({
    initialState: { project: { name: "Recover" } },
    standaloneApi: { baseUrl: "", token: "tok-rec", pollMs: 400 },
    eventSourceClass: MockEventSource,
    fetchImpl: async () => {
      pollCount += 1;
      return { ok: true, status: 200, async json() { return { resource_uri: CONSOLE_URI }; } };
    },
  });
  t.after(() => env.cleanup());

  // Trigger 3 errors -> fallback to POLL
  instances[0].emit("error");
  env.advanceTimers(650);
  instances[1].emit("error");
  env.advanceTimers(1300);
  instances[2].emit("error");
  assert.equal(env.el("conn-mode").textContent, "POLL");

  // Wait for 4th SSE reconnect attempt (2000..2500 ms with jitter), then open it!
  env.advanceTimers(2600);
  await tick();
  const pollsBeforeRecovery = pollCount;
  assert.ok(pollsBeforeRecovery >= 1);
  assert.equal(instances.length, 4);

  instances[3].emit("open");
  assert.equal(env.el("conn-mode").textContent, "LIVE SSE");
  assert.ok(env.el("conn-mode").classList.contains("ok"));

  // Advancing time after SSE recovery triggers zero further polls.
  env.advanceTimers(4000);
  await tick();
  assert.equal(pollCount, pollsBeforeRecovery);
});

test("16. SSE constructor throw falls back immediately to POLL mode without throwing", async (t) => {
  const { MockEventSource } = createMockEventSourceFactory({ throwOnConstruct: true });
  let polled = 0;
  const env = createConsoleSandbox({
    initialState: { project: { name: "ThrowFallback" } },
    standaloneApi: { baseUrl: "", token: "tok-throw", pollMs: 300 },
    eventSourceClass: MockEventSource,
    fetchImpl: async () => {
      polled += 1;
      return { ok: true, status: 200, async json() { return { resource_uri: CONSOLE_URI }; } };
    },
  });
  t.after(() => env.cleanup());

  assert.equal(env.el("conn-mode").textContent, "POLL");
  env.advanceTimers(300);
  await tick();
  assert.equal(polled, 1);
});

test("17. Explicit standaloneApi.sse === false bypasses EventSource and uses HTTP polling", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  let polled = 0;
  const env = createConsoleSandbox({
    initialState: { project: { name: "OptOutSSE" } },
    standaloneApi: { baseUrl: "", token: "tok-nosse", pollMs: 250, sse: false },
    eventSourceClass: MockEventSource,
    fetchImpl: async () => {
      polled += 1;
      return { ok: true, status: 200, async json() { return { resource_uri: CONSOLE_URI }; } };
    },
  });
  t.after(() => env.cleanup());

  assert.equal(instances.length, 0);
  assert.equal(env.el("conn-mode").textContent, "POLL");
  env.advanceTimers(250);
  await tick();
  assert.equal(polled, 1);
});

test("18. beforeunload closes active EventSource and cancels pending reconnect timers", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: { project: { name: "Unload" } },
    standaloneApi: { baseUrl: "", token: "tok-unload", pollMs: 500 },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());

  instances[0].emit("open");
  assert.equal(instances[0].closed, false);

  env.fireBeforeUnload();
  assert.equal(instances[0].closed, true);

  // Even if a late error arrives after unload, no reconnect occurs.
  instances[0].emit("error");
  env.advanceTimers(10000);
  assert.equal(instances.length, 1);
  assert.equal(env.pendingTimerCount(), 0);
});

test("19. window.__FLMCP_STANDALONE__ alias activates standalone SSE mode", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: { project: { name: "StandaloneAlias" } },
    standaloneApi: { baseUrl: "", token: "tok-alias" },
    standaloneGlobalKey: "__FLMCP_STANDALONE__",
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());

  assert.equal(instances.length, 1);
  assert.equal(instances[0].url, "/api/events?token=tok-alias");
  instances[0].emit("open");
  assert.equal(env.el("conn-mode").textContent, "LIVE SSE");
  assert.equal(env.posted.length, 0);
});

// ---------------------------------------------------------------------------
// 20-22. Live Transport & Peak/LUFS Meter Strip Tests
// ---------------------------------------------------------------------------

test("20. Live meter strip renders L/R peak dBFS, LUFS, and True Peak color thresholds", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "Meter Check" },
      meters: {
        peak_l: -12.0,      // green (< -6)
        peak_r: -3.5,       // amber (-6..-1)
        lufs_integrated: -6.2, // warn (> -7)
        true_peak_db: -0.3, // red (> -1)
      },
    },
  });
  t.after(() => env.cleanup());

  assert.equal(env.el("meter-peak-l-val").textContent, "-12.0 dB");
  assert.equal(env.el("meter-peak-l").style.background, "var(--ok)");
  assert.equal(env.el("meter-peak-l").style.width, "80%");

  assert.equal(env.el("meter-peak-r-val").textContent, "-3.5 dB");
  assert.equal(env.el("meter-peak-r").style.background, "var(--warn)");

  assert.equal(env.el("meter-lufs-val").textContent, "-6.2");
  assert.equal(env.el("meter-lufs").style.background, "var(--warn)");

  assert.equal(env.el("meter-tp-val").textContent, "-0.3");
  assert.equal(env.el("meter-tp").style.background, "var(--bad)");
});

test("21. Live transport strip renders STOPPED, PLAYING, RECORDING and position readouts", async (t) => {
  const env = createConsoleSandbox({
    initialState: { project: { name: "Transport" } },
  });
  t.after(() => env.cleanup());

  assert.equal(env.el("transport-badge").textContent, "STOPPED");
  assert.equal(env.el("transport-pos").textContent, "–");

  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    transport: { playing: true, recording: false, time_str: "01:12.4" },
  });
  assert.equal(env.el("transport-badge").textContent, "PLAYING");
  assert.ok(env.el("transport-badge").classList.contains("ok"));
  assert.equal(env.el("transport-pos").textContent, "01:12.4");

  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    transport: { playing: true, recording: true, bar: 33.5 },
  });
  assert.equal(env.el("transport-badge").textContent, "RECORDING");
  assert.ok(env.el("transport-badge").classList.contains("bad"));
  assert.equal(env.el("transport-pos").textContent, "Bar 33.5");
});

test("22. Live meter strip derives L/R peaks from true_peak_db fallback and resets on null values", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "FallbackMeters" },
      meters: { lufs_integrated: -14.0, true_peak_db: -2.0 },
    },
  });
  t.after(() => env.cleanup());

  assert.equal(env.el("meter-peak-l-val").textContent, "-2.0 dB");
  assert.equal(env.el("meter-peak-r-val").textContent, "-2.0 dB");
  assert.equal(env.el("meter-lufs-val").textContent, "-14.0");
  assert.equal(env.el("meter-lufs").style.background, "var(--ok)");

  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    meters: { lufs_integrated: null, true_peak_db: null, peak_l: null, peak_r: null },
  });
  assert.equal(env.el("meter-peak-l-val").textContent, "–");
  assert.equal(env.el("meter-peak-l").style.width, "0");
  assert.equal(env.el("meter-tp-val").textContent, "–");
});

// ---------------------------------------------------------------------------
// 23-24. Interactive A/B Waveform Preview Canvas Tests
// ---------------------------------------------------------------------------

test("23. A/B waveform canvas decodes real 16-bit PCM WAV data URIs and draws A, B, and playhead", async (t) => {
  const samplesA = Array.from({ length: 400 }, (_, i) => 0.8 * Math.sin((2 * Math.PI * i) / 20));
  const samplesB = Array.from({ length: 400 }, (_, i) => 0.4 * Math.sin((2 * Math.PI * i) / 10));
  const uriA = makeTestWavDataUri(samplesA);
  const uriB = makeTestWavDataUri(samplesB);

  const env = createConsoleSandbox({
    initialState: {
      project: { name: "Waveform" },
      ab_audio: { label: "Master A/B", before_uri: uriA, after_uri: uriB },
    },
  });
  t.after(() => env.cleanup());

  const canvas = env.el("ab-waveform");
  const ctx = canvas.getContext("2d");
  const aBars = ctx.ops.filter((o) => o.op === "fillRect" && o.fillStyle === "rgba(242,155,56,0.78)");
  const bBars = ctx.ops.filter((o) => o.op === "fillRect" && o.fillStyle === "rgba(90,176,240,0.78)");
  assert.equal(aBars.length, 96, "expected 96 decoded waveform bars for A");
  assert.equal(bBars.length, 96, "expected 96 decoded waveform bars for B");
  // Waveform A has higher amplitude (~0.8) than Waveform B (~0.4)
  assert.ok(aBars[10].h > bBars[10].h, "decoded WAV A amplitude should exceed WAV B");

  // Play A at 50% duration -> draws bright playhead cursor at x = 300
  env.el("ab-play-a").click();
  env.el("ab-a").currentTime = 6.0; // duration is 12
  ctx.ops.length = 0;
  env.el("ab-a").fire("timeupdate");
  const playhead = ctx.ops.find((o) => o.op === "stroke" && o.strokeStyle === "#e4e7eb");
  assert.ok(playhead, "playhead cursor should be drawn on timeupdate");
  const movePlayhead = ctx.ops.find((o) => o.op === "moveTo" && Math.abs(o.x - 300) < 1);
  assert.ok(movePlayhead, "playhead x should match 50% of 600px canvas");
});

test("24. A/B waveform canvas handles non-WAV URIs safely and click-to-seek updates audio currentTime", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "SeekWave" },
      ab_audio: {
        label: "Blob & Short",
        before_uri: "data:audio/wav;base64,AAAA",
        after_uri: "blob:null/550e8400-e29b-41d4-a716-446655440000",
      },
    },
  });
  t.after(() => env.cleanup());

  const canvas = env.el("ab-waveform");
  const ctx = canvas.getContext("2d");
  assert.ok(ctx.ops.some((o) => o.op === "fillRect" && o.fillStyle === "rgba(242,155,56,0.78)"));
  assert.ok(ctx.ops.some((o) => o.op === "fillRect" && o.fillStyle === "rgba(90,176,240,0.78)"));

  // Start playing B (duration = 12), click at 25% of width (rect.left=10, rect.width=600 -> clientX=160)
  env.el("ab-play-b").click();
  canvas.fire("click", { clientX: 160 });
  assert.equal(env.el("ab-b").currentTime, 3.0);
});

// ---------------------------------------------------------------------------
// 25. SSE XSS Safety & MCP Apps Iframe Backwards Compatibility
// ---------------------------------------------------------------------------

test("25. SSE XSS payloads stay inert and MCP Apps iframe mode hides conn-mode without touching EventSource", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();

  // 25a. Iframe mode: EventSource is present on window, yet iframe mode NEVER opens it & hides conn-mode.
  const iframe = createConsoleSandbox({
    initialState: { project: { name: "IframeMode" } },
    standaloneApi: null,
    eventSourceClass: MockEventSource,
  });
  t.after(() => iframe.cleanup());
  await tick();

  assert.equal(instances.length, 0, "iframe mode must never open EventSource");
  assert.equal(iframe.el("conn-mode").hidden, true);
  assert.equal(iframe.posted[0].msg.method, "ui/initialize");

  // 25b. Standalone SSE receiving hostile XSS strings renders strictly via textContent.
  const xss = '<img src=x onerror=alert(1)><script>evil()</script>';
  const sseEnv = createConsoleSandbox({
    initialState: { project: { name: "Safe" } },
    standaloneApi: { baseUrl: "", token: "tok-xss" },
    eventSourceClass: MockEventSource,
  });
  t.after(() => sseEnv.cleanup());

  instances[0].emit("open");
  instances[0].emit("state", {
    data: JSON.stringify({
      resource_uri: CONSOLE_URI,
      project: { name: xss, bpm: 128 },
      transport: { playing: true, time_str: xss },
      sync: { state: "disk_ahead", project_name: xss, hint: xss },
      takes: [{ take_id: "tx", label: xss, status: "pending" }],
    }),
  });

  for (const id of ["project-name", "transport-pos", "sync-project", "sync-hint"]) {
    const node = sseEnv.el(id);
    assert.equal(node.children.length, 0);
    const out = serializeHtml(node);
    assert.ok(!out.includes("<img"), `${id} leaked raw <img>`);
    assert.ok(!out.includes("<script>"), `${id} leaked raw <script>`);
  }
  const takeHtml = serializeHtml(sseEnv.el("takes"));
  assert.ok(!takeHtml.includes("<img") && !takeHtml.includes("<script>"));
});

// ---------------------------------------------------------------------------
// 26-31. Wave 1 Audit Hardening Tests (H7 Cookie SSE, M4 Reconnect, M5 WAV)
// ---------------------------------------------------------------------------

test("26. [H7] sseCookieAuth omits ?token= from EventSource URL while preserving project_path", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: { project: { name: "CookieProj", path: "/studio/Cookie.flp" } },
    standaloneApi: { baseUrl: "", token: "secret-cookie-tok", sseCookieAuth: true, eventsPath: "/api/events" },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());

  assert.equal(instances.length, 1);
  assert.equal(instances[0].url, "/api/events?project_path=%2Fstudio%2FCookie.flp");
  assert.ok(!instances[0].url.includes("secret-cookie-tok"), "token must not appear in EventSource URL");

  const { MockEventSource: ES2, instances: inst2 } = createMockEventSourceFactory();
  const env2 = createConsoleSandbox({
    initialState: { project: { name: "NoPath" } },
    standaloneApi: { baseUrl: "", token: "secret-cookie-tok-2", sseCookieAuth: true },
    eventSourceClass: ES2,
  });
  t.after(() => env2.cleanup());
  assert.equal(inst2[0].url, "/api/events");
});

test("27. [M4] SSE backoff does not reset on open->error flap; resets only on valid state event or >=5s open", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: { project: { name: "FlapGuard" } },
    standaloneApi: { baseUrl: "", token: "tok-flap", pollMs: 5000 },
    eventSourceClass: MockEventSource,
    randomFn: () => 0,
  });
  t.after(() => env.cleanup());

  // 1. Open then immediately error -> delay must be 500ms, next error must NOT reset to 500ms!
  instances[0].emit("open");
  instances[0].emit("error");
  env.advanceTimers(500);
  assert.equal(instances.length, 2);

  // Flap again after 1000ms (< 5s, no state event) -> delay MUST double to 1000ms!
  instances[1].emit("open");
  env.advanceTimers(1000);
  instances[1].emit("error");
  env.advanceTimers(999);
  assert.equal(instances.length, 2, "open<5s without state event must not reset sseRetryMs to 500ms");
  env.advanceTimers(1);
  assert.equal(instances.length, 3);

  // 2. Receiving a valid state event DOES reset sseRetryMs back to 500ms!
  instances[2].emit("open");
  instances[2].emit("state", {
    data: JSON.stringify({ resource_uri: CONSOLE_URI, project: { name: "Healthy", bpm: 132 } }),
  });
  instances[2].emit("error");
  env.advanceTimers(500);
  assert.equal(instances.length, 4, "valid state event should reset sseRetryMs to 500ms");

  // 3. Staying open >= 5000ms ALSO resets sseRetryMs back to 500ms!
  instances[3].emit("error"); // previous error escalated sseRetryMs to 1000ms (next becomes 2000ms)
  env.advanceTimers(1000);
  assert.equal(instances.length, 5);
  instances[4].emit("open");
  env.advanceTimers(5000); // stable open >= 5s -> resets sseRetryMs back to 500ms
  instances[4].emit("error");
  env.advanceTimers(499);
  assert.equal(instances.length, 5);
  env.advanceTimers(1);
  assert.equal(instances.length, 6, "staying open >= 5s should reset sseRetryMs to 500ms");
});

test("28. [M4] SSE reconnect adds jitter and pauses while tab is hidden until visibilitychange", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: { project: { name: "JitterVis" } },
    standaloneApi: { baseUrl: "", token: "tok-jv", pollMs: 5000 },
    eventSourceClass: MockEventSource,
    randomFn: () => 0.8, // 500 + floor(0.8 * 125) = 600 ms
  });
  t.after(() => env.cleanup());

  // Jitter shifts 500ms base delay to 600ms
  instances[0].emit("error");
  env.advanceTimers(599);
  assert.equal(instances.length, 1, "jitter should delay reconnect beyond base 500ms");
  env.advanceTimers(1);
  assert.equal(instances.length, 2);

  // Hide document before error -> reconnect pauses indefinitely while hidden
  env.setVisibility("hidden");
  instances[1].emit("error");
  env.advanceTimers(30000);
  assert.equal(instances.length, 2, "must not reconnect SSE while document is hidden");

  // Returning to visible resumes SSE connection immediately
  env.setVisibility("visible");
  assert.equal(instances.length, 3, "visibilitychange to visible should resume paused SSE reconnect");
});

test("29. [M4] SSE stops retrying permanently on HTTP 403 (direct 403 error and fallback fetch 403)", async (t) => {
  // 29a. Direct 403 status on EventSource error event
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env1 = createConsoleSandbox({
    initialState: { project: { name: "Auth403Direct" } },
    standaloneApi: { baseUrl: "", token: "tok-bad", pollMs: 500 },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env1.cleanup());

  assert.equal(instances.length, 1);
  instances[0].emit("error", { status: 403 });
  assert.equal(instances[0].closed, true);
  assert.ok(env1.el("toast").classList.contains("err"));
  assert.ok(env1.el("toast").textContent.includes("403"));
  env1.advanceTimers(60000);
  env1.setVisibility("hidden");
  env1.setVisibility("visible");
  assert.equal(instances.length, 1, "must NEVER retry SSE after HTTP 403");

  // 29b. Fallback fetch /api/state returns HTTP 403 -> stops both SSE reconnects and polling
  const { MockEventSource: ES2, instances: inst2 } = createMockEventSourceFactory();
  let fetchCalls = 0;
  const env2 = createConsoleSandbox({
    initialState: { project: { name: "Auth403Fetch" } },
    standaloneApi: { baseUrl: "", token: "tok-expired", pollMs: 400 },
    eventSourceClass: ES2,
    randomFn: () => 0,
    fetchImpl: async () => {
      fetchCalls += 1;
      return {
        ok: false,
        status: 403,
        async json() {
          return { ok: false, error: "invalid_token" };
        },
      };
    },
  });
  t.after(() => env2.cleanup());

  inst2[0].emit("error");
  env2.advanceTimers(500);
  inst2[1].emit("error");
  env2.advanceTimers(1000);
  inst2[2].emit("error"); // falls back to POLL
  env2.advanceTimers(400); // triggers fetchState -> 403
  await tick();
  assert.equal(fetchCalls, 1);
  assert.ok(env2.el("toast").classList.contains("err"));
  assert.ok(env2.el("toast").textContent.includes("403"));

  const esCountAfter403 = inst2.length;
  env2.advanceTimers(60000);
  await tick();
  assert.equal(inst2.length, esCountAfter403, "SSE retries must stop after fallback HTTP 403");
  assert.equal(fetchCalls, 1, "polling must stop after fallback HTTP 403");
});

test("30. [M5] Waveform handles uppercase DATA:AUDIO/WAV, skips non-RIFF decode, and caps WAV at 4 MiB in Uint8Array", async (t) => {
  // 30a. Uppercase DATA:AUDIO/WAV;BASE64,... still decodes real PCM WAV peaks (not fallback)
  const loudSamples = Array.from({ length: 400 }, (_, i) => 0.9 * Math.sin((2 * Math.PI * i) / 16));
  const quietSamples = Array.from({ length: 400 }, (_, i) => 0.15 * Math.sin((2 * Math.PI * i) / 16));
  const upperLoud = makeTestWavDataUri(loudSamples).replace("data:audio/wav;base64,", "DATA:AUDIO/WAV;BASE64,");
  const upperQuiet = makeTestWavDataUri(quietSamples).replace("data:audio/wav;base64,", "DATA:AUDIO/WAV;BASE64,");

  const envUpper = createConsoleSandbox({
    initialState: {
      project: { name: "UpperWav" },
      ab_audio: { label: "Case", before_uri: upperLoud, after_uri: upperQuiet },
    },
  });
  t.after(() => envUpper.cleanup());
  const ctxUpper = envUpper.el("ab-waveform").getContext("2d");
  const aBars = ctxUpper.ops.filter((o) => o.op === "fillRect" && o.fillStyle === "rgba(242,155,56,0.78)");
  const bBars = ctxUpper.ops.filter((o) => o.op === "fillRect" && o.fillStyle === "rgba(90,176,240,0.78)");
  assert.equal(aBars.length, 96);
  assert.equal(bBars.length, 96);
  assert.ok(aBars[20].h > bBars[20].h * 2, "uppercase DATA:AUDIO/WAV must decode real PCM samples");

  // 30b. Non-RIFF audio/mpeg URI skips base64 decoding (never allocates Uint8Array)
  let u8Sizes = [];
  class SpyUint8Array extends Uint8Array {
    constructor(...args) {
      super(...args);
      u8Sizes.push(this.byteLength);
    }
  }
  const nonRiffUri = "data:audio/mpeg;base64," + "//uQx".repeat(2000);
  const envMpeg = createConsoleSandbox({
    initialState: {
      project: { name: "NonRiff" },
      ab_audio: { label: "MP3", before_uri: nonRiffUri },
    },
    uint8ArrayClass: SpyUint8Array,
  });
  t.after(() => envMpeg.cleanup());
  assert.equal(
    envMpeg.el("ab-waveform").getContext("2d").ops.filter((o) => o.op === "fillRect" && o.fillStyle === "rgba(242,155,56,0.78)").length,
    96,
  );
  assert.deepEqual(u8Sizes, [], "non-RIFF audio URI must skip base64 decoding before allocating Uint8Array");

  // 30c. Huge > 4 MiB RIFF WAV URI caps decoded Uint8Array strictly at <= 4 MiB
  u8Sizes = [];
  const hugeRiff = makeTestWavDataUri(loudSamples) + "A".repeat(6_000_000);
  const envHuge = createConsoleSandbox({
    initialState: {
      project: { name: "HugeWav" },
      ab_audio: { label: "Huge", before_uri: hugeRiff },
    },
    uint8ArrayClass: SpyUint8Array,
  });
  t.after(() => envHuge.cleanup());
  assert.ok(u8Sizes.length >= 1, "expected Uint8Array allocation for RIFF WAV");
  assert.ok(
    u8Sizes.every((sz) => sz <= 4 * 1024 * 1024),
    `Uint8Array allocation exceeded 4 MiB cap: ${JSON.stringify(u8Sizes)}`,
  );
});

test("31. [M5] fallbackPeaks bounds hashing to first 1024 chars so huge non-WAV URIs stay O(1)", async (t) => {
  const sharedHead = "data:audio/ogg;base64," + "T2dnUw".repeat(200); // > 1024 chars, non-RIFF
  const uri1 = sharedHead + "AAAA".repeat(5000);
  const uri2 = sharedHead + "ZZZZ".repeat(5000);

  const env1 = createConsoleSandbox({
    initialState: { project: { name: "Seed1" }, ab_audio: { before_uri: uri1 } },
  });
  t.after(() => env1.cleanup());
  const env2 = createConsoleSandbox({
    initialState: { project: { name: "Seed2" }, ab_audio: { before_uri: uri2 } },
  });
  t.after(() => env2.cleanup());

  const bars1 = env1.el("ab-waveform").getContext("2d").ops
    .filter((o) => o.op === "fillRect" && o.fillStyle === "rgba(242,155,56,0.78)")
    .map((o) => o.h);
  const bars2 = env2.el("ab-waveform").getContext("2d").ops
    .filter((o) => o.op === "fillRect" && o.fillStyle === "rgba(242,155,56,0.78)")
    .map((o) => o.h);

  assert.equal(bars1.length, 96);
  assert.deepEqual(bars1, bars2, "bytes beyond 1024 chars must not affect fallbackPeaks hash");
});

// ---------------------------------------------------------------------------
// 32-39. Console 3.0 Live Transport Play/Stop/Save & Armed FL Undo Tests
// ---------------------------------------------------------------------------

test("32. Standalone HTTP Play, Stop, and Save buttons dispatch POST /api/action and update transport UI", async (t) => {
  const requests = [];
  let playing = false;
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "Live Set", bpm: 174 },
      transport: { playing: false, recording: false },
    },
    standaloneApi: { baseUrl: "", token: "tok-transport", pollMs: 0, sse: false },
    fetchImpl: async (url, opts) => {
      const body = opts && opts.body ? JSON.parse(opts.body) : null;
      requests.push({ url, method: opts && opts.method, token: opts && opts.headers && opts.headers["X-FLMCP-Token"], body });
      if (body && body.name === "transport_play") {
        playing = !playing;
        return {
          ok: true,
          status: 200,
          async json() {
            return {
              ok: true,
              result: { is_playing: playing },
              state: {
                resource_uri: CONSOLE_URI,
                transport: { playing, recording: false, bar: 2, time_str: "00:02.7" },
              },
            };
          },
        };
      }
      if (body && body.name === "transport_stop") {
        playing = false;
        return {
          ok: true,
          status: 200,
          async json() {
            return {
              ok: true,
              result: { stopped: true },
              state: {
                resource_uri: CONSOLE_URI,
                transport: { playing: false, recording: false, bar: 1 },
              },
            };
          },
        };
      }
      return {
        ok: true,
        status: 200,
        async json() {
          return {
            ok: true,
            result: { ok: true },
            state: { resource_uri: CONSOLE_URI, transport: { playing, recording: false } },
          };
        },
      };
    },
  });
  t.after(() => env.cleanup());

  const playBtn = env.el("btn-transport-play");
  const stopBtn = env.el("btn-transport-stop");
  const saveBtn = env.el("btn-project-save");

  assert.equal(playBtn.textContent, "Play");
  assert.equal(playBtn.getAttribute("aria-pressed"), "false");

  // 1. Click Play -> POST /api/action transport_play -> button switches to Pause + pressed
  playBtn.click();
  await tick();
  assert.equal(requests[0].url, "/api/action");
  assert.equal(requests[0].token, "tok-transport");
  assert.deepEqual(requests[0].body, { name: "transport_play", arguments: {} });
  assert.equal(playBtn.textContent, "Pause");
  assert.equal(playBtn.getAttribute("aria-pressed"), "true");
  assert.ok(playBtn.classList.contains("on"));
  assert.equal(env.el("transport-badge").textContent, "PLAYING");
  assert.equal(env.el("transport-pos").textContent, "00:02.7");
  assert.equal(env.el("toast").textContent, "Playback started");

  // 2. Click Stop -> POST /api/action transport_stop -> resets to Play + STOPPED
  stopBtn.click();
  await tick();
  assert.deepEqual(requests[1].body, { name: "transport_stop", arguments: {} });
  assert.equal(playBtn.textContent, "Play");
  assert.equal(playBtn.getAttribute("aria-pressed"), "false");
  assert.equal(playBtn.classList.contains("on"), false);
  assert.equal(env.el("transport-badge").textContent, "STOPPED");
  assert.equal(env.el("toast").textContent, "Playback stopped");

  // 3. Click Save -> POST /api/action project_save
  saveBtn.click();
  await tick();
  assert.deepEqual(requests[2].body, { name: "project_save", arguments: {} });
  assert.equal(env.el("toast").textContent, "Project saved");
});

test("33. MCP Apps iframe Play, Stop, and Save dispatch both flat tools and compact routers", async (t) => {
  // 33a. Flat iframe mode
  const flatEnv = createConsoleSandbox({
    initialState: {
      project: { name: "IframeFlat", path: "/studio/Flat.flp" },
      tools: DEFAULT_TOOLS,
      tool_actions: {},
    },
    onToolCall(params) {
      if (params.name === "transport_play") return { structuredContent: { is_playing: true } };
      if (params.name === "transport_stop") return { structuredContent: { stopped: true } };
      if (params.name === "project_save") return { structuredContent: { ok: true } };
      return { structuredContent: { resource_uri: CONSOLE_URI, transport: { playing: true } } };
    },
  });
  t.after(() => flatEnv.cleanup());
  await tick();

  flatEnv.el("btn-transport-play").click();
  await tick();
  flatEnv.el("btn-transport-stop").click();
  await tick();
  flatEnv.el("btn-project-save").click();
  await tick();

  const flatCalls = flatEnv.toolCalls();
  assert.deepEqual(flatCalls[0], { name: "transport_play", arguments: {} });
  assert.equal(flatCalls[1].name, "fl_session_console", "Play should quietly refresh iframe state");
  assert.deepEqual(flatCalls[2], { name: "transport_stop", arguments: {} });
  assert.equal(flatCalls[3].name, "fl_session_console", "Stop should quietly refresh iframe state");
  assert.deepEqual(flatCalls[4], { name: "project_save", arguments: {} });

  // 33b. Compact iframe mode (fl_transport play/stop + fl_project save)
  const compactEnv = createConsoleSandbox({
    initialState: {
      project: { name: "IframeCompact", path: "/studio/Compact.flp" },
      tools: { refresh: "fl_project", diff: "fl_flp", rollback: "fl_flp", morph: "fl_plugins", checkpoint_rollback: "fl_project" },
      tool_actions: { refresh: "session_console", diff: "version_diff", rollback: "version_rollback", morph: "patch_morph", checkpoint_rollback: "rollback" },
    },
    onToolCall(params) {
      if (params.name === "fl_transport" && params.arguments.action === "play") return { structuredContent: { is_playing: true } };
      if (params.name === "fl_transport" && params.arguments.action === "stop") return { structuredContent: { stopped: true } };
      if (params.name === "fl_project" && params.arguments.action === "save") return { structuredContent: { ok: true } };
      return { structuredContent: { resource_uri: CONSOLE_URI, transport: { playing: true } } };
    },
  });
  t.after(() => compactEnv.cleanup());
  await tick();

  compactEnv.el("btn-transport-play").click();
  await tick();
  compactEnv.el("btn-transport-stop").click();
  await tick();
  compactEnv.el("btn-project-save").click();
  await tick();

  const compactCalls = compactEnv.toolCalls();
  assert.deepEqual(compactCalls[0], { name: "fl_transport", arguments: { action: "play", args: {} } });
  assert.deepEqual(compactCalls[1], { name: "fl_project", arguments: { action: "session_console", args: { project_path: "/studio/Compact.flp" } } });
  assert.deepEqual(compactCalls[2], { name: "fl_transport", arguments: { action: "stop", args: {} } });
  assert.deepEqual(compactCalls[4], { name: "fl_project", arguments: { action: "save", args: {} } });
});

test("34. Two-click armed FL Undo labels 'Confirm FL Undo' and sends allow_global_undo: true for fl_undo entries", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "Undo Test" },
      tools: DEFAULT_TOOLS,
      journal: [
        { id: 5, time: "12:05", tool: "piano_roll_add_notes", summary: "Added 16 notes", ok: true, strategy: "fl_undo", rolled_back: false },
        { id: 4, time: "12:04", tool: "mixer_set_volume_db", summary: "Kick -1 dB", ok: true, strategy: "inverse", rolled_back: false },
      ],
    },
    onToolCall() {
      return { structuredContent: { ok: true, count: 1 } };
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const undoBtn = env.el("checkpoint");
  assert.equal(undoBtn.textContent, "Undo: piano_roll_add_notes");

  // First click arms with explicit "Confirm FL Undo" label and sends zero calls.
  undoBtn.click();
  assert.equal(undoBtn.textContent, "Confirm FL Undo");
  assert.equal(undoBtn.getAttribute("aria-label"), "Confirm FL Undo");
  assert.ok(undoBtn.classList.contains("armed"));
  assert.equal(env.toolCalls().length, 0);

  // Second click confirms and passes allow_global_undo: true!
  undoBtn.click();
  await tick();
  assert.deepEqual(env.toolCalls()[0], {
    name: "fl_rollback",
    arguments: { steps: 1, dry_run: false, allow_global_undo: true },
  });
  assert.equal(undoBtn.textContent, "Undo: piano_roll_add_notes");
  assert.equal(undoBtn.classList.contains("armed"), false);
});

test("35. Armed FL Undo detects summary fallback, skips rolled-back/noop entries, and keeps inverse/checkpoint scoped", async (t) => {
  // 35a. Top rolled-back entry & noop skipped; next active entry has summary mentioning project.undo (MCP Apps iframe).
  const envFallback = createConsoleSandbox({
    initialState: {
      project: { name: "FallbackUndo" },
      tools: DEFAULT_TOOLS,
      journal: [
        { id: 9, time: "12:09", tool: "mixer_set_volume_db", summary: "Kick -1 dB (rolled back)", ok: true },
        { id: 8, time: "12:08", tool: "audio_build_kit", summary: "Kit preview", ok: true, strategy: "noop" },
        { id: 7, time: "12:07", tool: "channel_set_step_sequence", summary: "Reverts via FL Studio's native undo stack (`project.undo`).", ok: true },
      ],
    },
  });
  t.after(() => envFallback.cleanup());
  await tick();

  envFallback.el("checkpoint").click();
  assert.equal(envFallback.el("checkpoint").textContent, "Confirm FL Undo");
  envFallback.el("checkpoint").click();
  await tick();
  assert.deepEqual(envFallback.toolCalls()[0], {
    name: "fl_rollback",
    arguments: { steps: 1, dry_run: false, allow_global_undo: true },
  });

  // 35b. Top active entry is scoped `inverse` -> regular "Confirm?" without allow_global_undo!
  const envScoped = createConsoleSandbox({
    initialState: {
      project: { name: "ScopedUndo" },
      tools: DEFAULT_TOOLS,
      journal: [
        { id: 10, time: "12:10", tool: "transport_set_tempo", summary: "128 -> 140", ok: true, strategy: "inverse", rolled_back: false },
        { id: 9, time: "12:09", tool: "piano_roll_add_notes", summary: "Added notes", ok: true, strategy: "fl_undo", rolled_back: false },
      ],
    },
  });
  t.after(() => envScoped.cleanup());
  await tick();

  envScoped.el("checkpoint").click();
  assert.equal(envScoped.el("checkpoint").textContent, "Confirm?");
  envScoped.el("checkpoint").click();
  await tick();
  assert.deepEqual(envScoped.toolCalls()[0], {
    name: "fl_rollback",
    arguments: { steps: 1, dry_run: false },
  });
});

test("36. Armed FL Undo over standalone HTTP posts allow_global_undo: true and Escape disarms cleanly", async (t) => {
  const postedBodies = [];
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "HttpUndo" },
      tools: DEFAULT_TOOLS,
      journal: [
        { id: 3, time: "12:03", tool: "pattern_clear", summary: "Cleared pattern", ok: true, strategy: "fl_undo", rolled_back: false },
      ],
    },
    standaloneApi: { baseUrl: "", token: "tok-undo", pollMs: 0, sse: false },
    fetchImpl: async (_url, opts) => {
      postedBodies.push(JSON.parse(opts.body));
      return {
        ok: true,
        status: 200,
        async json() {
          return {
            ok: true,
            result: { ok: true, count: 1 },
            state: {
              resource_uri: CONSOLE_URI,
              journal: [
                { id: 3, time: "12:03", tool: "pattern_clear", summary: "Cleared pattern (rolled back)", ok: true, strategy: "fl_undo", rolled_back: true },
              ],
            },
          };
        },
      };
    },
  });
  t.after(() => env.cleanup());

  const undoBtn = env.el("checkpoint");
  assert.equal(undoBtn.textContent, "Undo: pattern_clear");
  // Arm then cancel with Escape -> zero HTTP requests
  undoBtn.click();
  assert.equal(undoBtn.textContent, "Confirm FL Undo");
  env.key("Escape");
  assert.equal(undoBtn.textContent, "Undo: pattern_clear");
  assert.equal(postedBodies.length, 0);

  // Re-arm and confirm -> POST /api/action with allow_global_undo: true
  undoBtn.click();
  undoBtn.click();
  await tick();
  assert.deepEqual(postedBodies, [
    { name: "fl_rollback", arguments: { steps: 1, dry_run: false, allow_global_undo: true } },
  ]);
  assert.equal(env.el("toast").textContent, "FL Undo done");
  assert.equal(undoBtn.textContent, "Undo Last Action");
});

test("37. Transport controls lock while busy and report offline bridge errors cleanly", async (t) => {
  let resolveFetch;
  const env = createConsoleSandbox({
    initialState: { project: { name: "BusyLock" } },
    standaloneApi: { baseUrl: "", token: "tok-busy", pollMs: 0, sse: false },
    fetchImpl: () => new Promise((resolve) => { resolveFetch = resolve; }),
  });
  t.after(() => env.cleanup());

  env.el("btn-transport-play").click();
  // While in-flight, all transport & session controls are disabled.
  assert.equal(env.el("btn-transport-play").disabled, true);
  assert.equal(env.el("btn-transport-stop").disabled, true);
  assert.equal(env.el("btn-project-save").disabled, true);
  assert.equal(env.el("refresh").disabled, true);

  resolveFetch({
    ok: false,
    status: 400,
    async json() {
      return { ok: false, error: "bridge unavailable: FL Studio not running" };
    },
  });
  await tick();

  assert.equal(env.el("btn-transport-play").disabled, false);
  assert.equal(env.el("btn-transport-stop").disabled, false);
  assert.equal(env.el("btn-project-save").disabled, false);
  assert.ok(env.el("toast").classList.contains("err"));
  assert.ok(env.el("toast").textContent.includes("bridge unavailable"));
});

test("38. Responsive transport strip meets touch-friendly >= 32px tap target & accessibility invariants", async (t) => {
  // CSS asserts >= 32px desktop and >= 36px mobile touch targets on .transport-btn
  const minHeightMatches = Array.from(CSS_SOURCE.matchAll(/\.transport-btn\b[^}]*min-height\s*:\s*(\d+)px/g)).map((m) => Number(m[1]));
  assert.ok(minHeightMatches.length >= 2, `expected desktop and mobile .transport-btn min-height rules, got ${JSON.stringify(minHeightMatches)}`);
  assert.ok(minHeightMatches.every((px) => px >= 32), `all transport button tap heights must be >= 32px: ${JSON.stringify(minHeightMatches)}`);
  assert.ok(/@media\s*\(max-width:\s*640px\)[^\n]*\.transport-btn\b[^\n]*min-height\s*:\s*36px/.test(CSS_SOURCE));

  // HTML structure has role="group" and accessible labels for Play, Stop, Save
  assert.ok(HTML_SOURCE.includes('class="transport-controls" role="group"'));
  const env = createConsoleSandbox({ initialState: { project: { name: "TouchCheck" } } });
  t.after(() => env.cleanup());
  for (const id of ["btn-transport-play", "btn-transport-stop", "btn-project-save"]) {
    const btn = env.el(id);
    assert.equal(btn.tag, "button");
    assert.equal(btn.getAttribute("type"), "button");
    assert.ok(btn.getAttribute("aria-label"), `${id} must have aria-label`);
  }
});

test("39. Live SSE state frames update Play/Pause toggle, bar/time readout, and L/R Master peaks together", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: { project: { name: "LiveSSE" } },
    standaloneApi: { baseUrl: "", token: "tok-live-sse", sseCookieAuth: true },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());

  instances[0].emit("open");
  instances[0].emit("state", {
    data: JSON.stringify({
      resource_uri: CONSOLE_URI,
      bridge: { connected: true, status: "online" },
      transport: { playing: true, recording: false, bar: 17, time_str: "00:32.0" },
      meters: { peak_l: -4.2, peak_r: -0.6, lufs_integrated: -9.1, true_peak_db: -0.6 },
    }),
  });

  assert.equal(env.el("conn-mode").textContent, "LIVE SSE");
  assert.equal(env.el("btn-transport-play").textContent, "Pause");
  assert.equal(env.el("btn-transport-play").getAttribute("aria-pressed"), "true");
  assert.equal(env.el("transport-badge").textContent, "PLAYING");
  assert.equal(env.el("transport-pos").textContent, "00:32.0");
  assert.equal(env.el("meter-peak-l-val").textContent, "-4.2 dB");
  assert.equal(env.el("meter-peak-l").style.background, "var(--warn)");
  assert.equal(env.el("meter-peak-r-val").textContent, "-0.6 dB");
  assert.equal(env.el("meter-peak-r").style.background, "var(--bad)");
});

// ---------------------------------------------------------------------------
// 40-44. Wave MP2-6 Studio DAW Console 3.0 Polish Tests
// ---------------------------------------------------------------------------

test("40. Offline bridge disables Play/Stop/Save/Sync-Save with clear tooltip and blocks DAW hotkeys", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "OfflineSet", path: "/studio/Offline.flp" },
      bridge: { connected: false, status: "offline" },
      sync: { state: "fl_dirty", project_name: "Offline.flp", project_path: "/studio/Offline.flp", hint: "Unsaved" },
    },
  });
  t.after(() => env.cleanup());
  await tick();

  for (const id of ["btn-transport-play", "btn-transport-stop", "btn-project-save", "btn-sync-save"]) {
    assert.equal(env.el(id).disabled, true, `${id} should be disabled when bridge is offline`);
    assert.equal(env.el(id).title, "FL Studio bridge offline");
  }

  // Space & Ctrl+S do nothing while offline.
  env.key(" ");
  env.key("s", { ctrlKey: true });
  await tick();
  assert.equal(env.toolCalls().length, 0);

  // Bridge reconnects -> controls re-enable and clear offline tooltip.
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    bridge: { connected: true, status: "online" },
    sync: { state: "fl_dirty", project_name: "Offline.flp", project_path: "/studio/Offline.flp", hint: "Unsaved" },
  });
  for (const id of ["btn-transport-play", "btn-transport-stop", "btn-project-save", "btn-sync-save"]) {
    assert.equal(env.el(id).disabled, false, `${id} should enable when bridge is online`);
    assert.notEqual(env.el(id).title, "FL Studio bridge offline");
  }
});

test("41. fl_dirty 'Save in FL Now' dispatches save_and_prepare (iframe) / project_save (HTTP) and Windows disk_ahead steps persist", async (t) => {
  // 41a. Iframe flat mode: Save in FL Now -> project_sync_handoff(mode="save_and_prepare")
  const iframeFlat = createConsoleSandbox({
    initialState: {
      project: { name: "DirtyMix", path: "/studio/DirtyMix.flp" },
      bridge: { connected: true, status: "online" },
      sync: { state: "fl_dirty", project_name: "DirtyMix.flp", project_path: "/studio/DirtyMix.flp", hint: "Unsaved" },
    },
    onToolCall(params) {
      if (params.arguments && params.arguments.mode === "save_and_prepare") {
        return {
          structuredContent: {
            ok: true,
            saved_to_disk: true,
            hint: "Saved DirtyMix.flp and synced baseline",
            sync: { state: "in_sync", project_name: "DirtyMix.flp", project_path: "/studio/DirtyMix.flp" },
          },
        };
      }
      return { structuredContent: { ok: true } };
    },
  });
  t.after(() => iframeFlat.cleanup());
  await tick();

  assert.equal(iframeFlat.el("btn-sync-save").textContent, "Save in FL Now");
  iframeFlat.el("btn-sync-save").click();
  await tick();
  assert.deepEqual(iframeFlat.toolCalls()[0], {
    name: "project_sync_handoff",
    arguments: { mode: "save_and_prepare", project_path: "/studio/DirtyMix.flp" },
  });
  assert.equal(iframeFlat.el("sync-pill").textContent, "IN SYNC");
  assert.equal(iframeFlat.el("sync-actions").hidden, true);

  // 41b. Iframe compact mode: Save in FL Now -> fl_flp sync_handoff save_and_prepare
  const iframeCompact = createConsoleSandbox({
    initialState: {
      project: { name: "CompactDirty", path: "/studio/CompactDirty.flp" },
      bridge: { connected: true },
      tools: { refresh: "fl_project", diff: "fl_flp", rollback: "fl_flp", morph: "fl_plugins" },
      tool_actions: { refresh: "session_console", diff: "version_diff", rollback: "version_rollback" },
      sync: { state: "fl_dirty", project_name: "CompactDirty.flp", project_path: "/studio/CompactDirty.flp" },
    },
    onToolCall: () => ({ structuredContent: { ok: true } }),
  });
  t.after(() => iframeCompact.cleanup());
  await tick();

  iframeCompact.el("btn-sync-save").click();
  await tick();
  assert.deepEqual(iframeCompact.toolCalls()[0], {
    name: "fl_flp",
    arguments: { action: "sync_handoff", args: { mode: "save_and_prepare", project_path: "/studio/CompactDirty.flp" } },
  });

  // 41c. Standalone HTTP mode: Save in FL Now -> POST /api/action project_save
  const httpBodies = [];
  const httpEnv = createConsoleSandbox({
    initialState: {
      project: { name: "HttpDirty", path: "/studio/HttpDirty.flp" },
      bridge: { connected: true },
      sync: { state: "fl_dirty", project_name: "HttpDirty.flp", project_path: "/studio/HttpDirty.flp" },
    },
    standaloneApi: { baseUrl: "", token: "tok-dirty", pollMs: 0, sse: false },
    fetchImpl: async (_url, opts) => {
      httpBodies.push(JSON.parse(opts.body));
      return {
        ok: true,
        status: 200,
        async json() {
          return {
            ok: true,
            result: { ok: true },
            state: {
              resource_uri: CONSOLE_URI,
              bridge: { connected: true },
              sync: { state: "in_sync", project_name: "HttpDirty.flp" },
            },
          };
        },
      };
    },
  });
  t.after(() => httpEnv.cleanup());
  httpEnv.el("btn-sync-save").click();
  await tick();
  assert.deepEqual(httpBodies, [{ name: "project_save", arguments: {} }]);
  assert.equal(httpEnv.el("sync-pill").textContent, "IN SYNC");

  // 41d. Persistent Windows disk_ahead reload steps render inside #sync-steps (never auto-fade after 3.5s) & escape XSS
  const xssStep = "Open <img src=x onerror=alert(1)> via File -> Recent files";
  const winEnv = createConsoleSandbox({
    initialState: {
      project: { name: "WinProj", path: "C:\\Studio\\WinProj.flp" },
      sync: {
        state: "disk_ahead",
        project_name: "WinProj.flp",
        project_path: "C:\\Studio\\WinProj.flp",
        can_auto_reopen: false,
        needs_reload: true,
      },
    },
    onToolCall(params) {
      if (params.arguments && params.arguments.mode === "reload_after_edit") {
        return {
          structuredContent: {
            ok: true,
            reloaded: false,
            manual_reload_required: true,
            steps: [xssStep, "Click Mark Reloaded below once loaded."],
            hint: "Reopen via File -> Recent files",
          },
        };
      }
      return {
        structuredContent: {
          ok: true,
          reloaded: true,
          sync: { state: "in_sync", project_name: "WinProj.flp", project_path: "C:\\Studio\\WinProj.flp" },
        },
      };
    },
  });
  t.after(() => winEnv.cleanup());
  await tick();

  winEnv.el("btn-sync-reload").click();
  await tick();
  // Advance past 3.5s toast fade -> #sync-steps remains visible persistently!
  winEnv.advanceTimers(10000);
  const stepsEl = winEnv.el("sync-steps");
  assert.equal(stepsEl.hidden, false);
  assert.deepEqual(collectTexts(stepsEl), [xssStep, "Click Mark Reloaded below once loaded."]);
  assert.ok(!serializeHtml(stepsEl).includes("<img"), "sync-steps must escape HTML");

  // Mark Reloaded transitions to in_sync and clears #sync-steps.
  winEnv.el("btn-sync-ack").click();
  await tick();
  assert.equal(stepsEl.hidden, true);
  assert.equal(stepsEl.children.length, 0);
});

test("42. Persistent dismissible error toasts stay visible until dismissed via × button or Escape", async (t) => {
  assert.ok(CSS_SOURCE.includes("#toast.show.err{pointer-events:auto}"), "error toast must accept pointer events");
  assert.ok(CSS_SOURCE.includes(".toast-dismiss::before"), "dismiss button must render × via CSS");

  const env = createConsoleSandbox({
    initialState: { project: { name: "ErrToast" }, tools: DEFAULT_TOOLS },
    onToolCall: () => ({ isError: true, content: [{ type: "text", text: "FL bridge timed out" }] }),
  });
  t.after(() => env.cleanup());
  await tick();

  env.el("refresh").click();
  await tick();

  const toastEl = env.el("toast");
  assert.equal(toastEl.textContent, "FL bridge timed out");
  assert.ok(toastEl.classList.contains("show") && toastEl.classList.contains("err"));
  const dismissBtn = toastEl.children.find((c) => c.classList.contains("toast-dismiss"));
  assert.ok(dismissBtn, "error toast must include a dismiss button");
  assert.equal(dismissBtn.getAttribute("aria-label"), "Dismiss error");

  // Must NOT auto-fade after 60 seconds!
  env.advanceTimers(60000);
  assert.ok(toastEl.classList.contains("show") && toastEl.classList.contains("err"));

  // Clicking × dismisses the error immediately.
  dismissBtn.click();
  assert.equal(toastEl.className, "");
  assert.equal(toastEl.children.length, 0);

  // Trigger again and dismiss with Escape.
  env.el("refresh").click();
  await tick();
  assert.ok(toastEl.classList.contains("show"));
  env.key("Escape");
  assert.equal(toastEl.className, "");
});

test("43. A/B player upgrades: Loop toggle, Loudness-Match auto-gain, time readout, Stop/Reset, legend, HiDPI canvas", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      ab_audio: {
        label: "Limiter Pass",
        before_uri: "data:audio/wav;base64,UklGRg==",
        after_uri: "data:audio/wav;base64,UklGRh==",
        before_seconds: 15,
        after_seconds: 15,
        before_lufs: -15.0,
        after_lufs: -9.0, // B is +6.0 dB louder than A -> volB should attenuate ~0.501
      },
    },
    devicePixelRatio: 2,
  });
  t.after(() => env.cleanup());
  await tick();

  const deckA = env.el("ab-a");
  const deckB = env.el("ab-b");
  const loopBtn = env.el("ab-loop");
  const matchBtn = env.el("ab-level-match");
  const stopBtn = env.el("ab-stop");
  const timeEl = env.el("ab-time");

  // Legend exists in HTML
  assert.ok(HTML_SOURCE.includes("A Before") && HTML_SOURCE.includes("B After"));

  // HiDPI canvas scaling applied (dpr=2 -> 1200x168 backing store + setTransform(2,0,0,2,0,0))
  const canvas = env.el("ab-waveform");
  assert.equal(canvas.width, 1200);
  assert.equal(canvas.height, 168);
  const tfOp = canvas.getContext("2d").ops.find((o) => o.op === "setTransform" && o.a === 2 && o.d === 2);
  assert.ok(tfOp, "HiDPI canvas should apply setTransform(2, 0, 0, 2, 0, 0)");

  // Initial time readout (MockAudioElement duration = 12)
  deckA.duration = 15;
  deckB.duration = 15;
  deckA.currentTime = 4.2;
  deckA.fire("timeupdate");
  assert.equal(timeEl.textContent, "0:04 / 0:15");

  // Loop toggle sets .loop on both decks and toggles aria-pressed
  assert.equal(deckA.loop, false);
  assert.equal(deckB.loop, false);
  loopBtn.click();
  assert.equal(deckA.loop, true);
  assert.equal(deckB.loop, true);
  assert.equal(loopBtn.getAttribute("aria-pressed"), "true");
  assert.ok(loopBtn.classList.contains("on"));

  // Loudness-Match scales louder deck B by 10^((-15 - -9)/20) = 10^(-0.3) ≈ 0.5012, keeping A at 1.0
  assert.equal(deckA.volume, 1.0);
  assert.equal(deckB.volume, 1.0);
  matchBtn.click();
  assert.equal(matchBtn.getAttribute("aria-pressed"), "true");
  assert.equal(deckA.volume, 1.0);
  assert.ok(Math.abs(deckB.volume - Math.pow(10, -6 / 20)) < 1e-4, `unexpected volB: ${deckB.volume}`);

  // When A is louder than B, scales A down and keeps B at 1.0
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    ab_audio: {
      before_uri: "data:audio/wav;base64,UklGRg==",
      after_uri: "data:audio/wav;base64,UklGRh==",
      before_lufs: -8.0,
      after_lufs: -14.0,
    },
  });
  assert.equal(deckB.volume, 1.0);
  assert.ok(Math.abs(deckA.volume - Math.pow(10, -6 / 20)) < 1e-4, `unexpected volA: ${deckA.volume}`);

  // Toggling Loudness-Match off restores both volumes to 1.0
  matchBtn.click();
  assert.equal(deckA.volume, 1.0);
  assert.equal(deckB.volume, 1.0);

  // Stop/Reset pauses playing deck and resets both positions to 0:00
  env.el("ab-play-a").click();
  deckA.currentTime = 7.5;
  stopBtn.click();
  assert.equal(deckA.paused, true);
  assert.equal(deckB.paused, true);
  assert.equal(deckA.currentTime, 0);
  assert.equal(deckB.currentTime, 0);
  assert.equal(timeEl.textContent, "0:00 / 0:15");
});

test("44. DAW shortcuts (Space, Ctrl/Cmd+S), exact Undo target label, #diff-view × close button, and 58px .mbar CSS", async (t) => {
  // CSS .mbar widened to 58px so "-14.2 dB" never clips
  assert.ok(CSS_SOURCE.includes("grid-template-columns:30px minmax(0,1fr) 58px"), ".mbar readout column must be 58px");

  const env = createConsoleSandbox({
    initialState: {
      project: { name: "DawShortcuts", path: "/studio/Daw.flp" },
      bridge: { connected: true, status: "online" },
      tools: DEFAULT_TOOLS,
      versions: [{ id: "v0002", parent: "v0001", label: "Drop", current: false }],
      journal: [
        { id: 12, time: "12:12", tool: "transport_set_tempo", summary: "128 -> 174", ok: true, strategy: "inverse", rolled_back: false },
      ],
    },
    onToolCall(params) {
      if (params.name === "project_version_diff") {
        return {
          structuredContent: {
            ok: true,
            identical: false,
            version_a: "v0001",
            version_b: "v0002",
            metadata: { tempo: { before: 128, after: 174 } },
          },
        };
      }
      return { structuredContent: { ok: true } };
    },
  });
  t.after(() => env.cleanup());
  await tick();

  // Undo button shows exact target action
  assert.equal(env.el("checkpoint").textContent, "Undo: transport_set_tempo");

  // Space ignored when typing in INPUT / TEXTAREA / SELECT / BUTTON
  env.key(" ", { target: { tagName: "INPUT" } });
  env.key(" ", { target: { tagName: "TEXTAREA" } });
  env.key(" ", { target: { tagName: "SELECT" } });
  env.key(" ", { target: { tagName: "BUTTON" } });
  await tick();
  assert.equal(env.toolCalls().length, 0);

  // Space on BODY dispatches transport_play
  const spEv = env.key(" ");
  assert.equal(spEv.defaultPrevented, true);
  await tick();
  assert.equal(env.toolCalls()[0].name, "transport_play");

  // Ctrl+S and Cmd+S dispatch project_save
  const ctrlS = env.key("s", { ctrlKey: true });
  assert.equal(ctrlS.defaultPrevented, true);
  await tick();
  assert.equal(env.toolCalls().at(-1).name, "project_save");

  const metaS = env.key("s", { metaKey: true });
  assert.equal(metaS.defaultPrevented, true);
  await tick();
  assert.equal(env.toolCalls().at(-1).name, "project_save");

  // Diff view renders clickable × Close button (.diff-close) that hides #diff-view
  buttonsOf(env.el("versions").children[0])[0].click();
  await tick();
  assert.equal(env.el("diff-view").hidden, false);
  const closeBtn = findElements(env.el("diff-view"), (el) => el.classList.contains("diff-close"))[0];
  assert.ok(closeBtn, "#diff-view must have a .diff-close button");
  assert.equal(closeBtn.getAttribute("aria-label"), "Close diff");
  closeBtn.click();
  assert.equal(env.el("diff-view").hidden, true);
});

test("45. Offline bridge disables #apply-morph with clear tooltip, blocks morph click, and re-enables online", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "MorphOffline" },
      bridge: { connected: false, status: "offline" },
      tools: DEFAULT_TOOLS,
      morph: { from: "warm", to: "bright", amount: 0.4, plugin: "Sytrus", index: 0, slot: -1, location: "channel" },
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const applyBtn = env.el("apply-morph");
  assert.equal(applyBtn.disabled, true, "#apply-morph must be disabled when FL Studio bridge is offline");
  assert.equal(applyBtn.title, "FL Studio bridge offline");

  // Even a forced click event must not dispatch plugin_patch_morph while offline
  applyBtn.fire("click");
  await tick();
  assert.equal(env.toolCalls().length, 0);

  // When bridge comes back online with morph pair ready, #apply-morph re-enables with normal tooltip
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    bridge: { connected: true, status: "online" },
    morph: { from: "warm", to: "bright", amount: 0.4, plugin: "Sytrus", index: 0, slot: -1, location: "channel" },
  });
  assert.equal(applyBtn.disabled, false);
  assert.equal(applyBtn.title, "Morph Sytrus between warm and bright");

  applyBtn.click();
  await tick();
  assert.equal(env.toolCalls().length, 1);
  assert.equal(env.toolCalls()[0].name, "plugin_patch_morph");

  // Without snapshots while online, #apply-morph stays disabled with the snapshot hint (not offline tooltip)
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    bridge: { connected: true, status: "online" },
    morph: {},
  });
  assert.equal(applyBtn.disabled, true);
  assert.match(applyBtn.title, /Save two patch snapshots/);
});

// ---------------------------------------------------------------------------
// 46-52. Wave MP4-4: Delta SSE `event: meters`, Zero Focus Loss, Diverged
//        Conflict Banner, Audio Space Exclusion, Waveform A11y, Teardown & CSS
// ---------------------------------------------------------------------------

test("46. SSE event: meters updates only transport + meter bars with zero list/card DOM rebuilds and zero focus loss", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "LiveDelta", bpm: 128 },
      bridge: { connected: true, status: "online" },
      transport: { playing: false, recording: false, bar: 1 },
      meters: { lufs_integrated: -11.4, true_peak_db: -1.2, correlation: 0.78, peak_l: -12.0, peak_r: -12.0 },
      versions: [
        { id: "v0001", parent: null, label: "Init", current: false },
        { id: "v0002", parent: "v0001", label: "Drop", current: true },
      ],
      takes: [{ take_id: "t1", label: "Vocal A", status: "pending", audio_uri: "data:audio/wav;base64,UklGRg==" }],
      jobs: [{ job_id: "j1", label: "Bounce", status: "running", progress: 0.4 }],
      journal: [{ id: 1, time: "12:00", tool: "mixer_set_volume", summary: "Kick -3dB", ok: true }],
      energy: { sections: [{ name: "Drop", start_bar: 0, end_bar: 8 }], current: [{ bar: 0, lufs: -11 }, { bar: 8, lufs: -9 }] },
    },
    standaloneApi: { baseUrl: "", token: "tok-meters", eventsPath: "/api/events" },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());

  instances[0].emit("open");
  const guardedIds = ["versions", "diff-view", "jobs", "takes", "journal", "energy"];
  const replaceCounts = Object.fromEntries(guardedIds.map((id) => [id, 0]));
  for (const id of guardedIds) {
    const el = env.el(id);
    const orig = el.replaceChildren.bind(el);
    el.replaceChildren = (...nodes) => {
      replaceCounts[id] += 1;
      return orig(...nodes);
    };
  }

  // Focus a button inside #versions before 5 Hz meter frames stream in.
  const focusedBtn = buttonsOf(env.el("versions").children[1])[0];
  focusedBtn.focus();
  assert.equal(env.document.activeElement, focusedBtn);

  // Stream three 5 Hz `event: meters` frames carrying ONLY transport + peak_l/peak_r.
  for (const frame of [
    { transport: { playing: true, recording: false, bar: 4 }, meters: { peak_l: -3.2, peak_r: -4.1 } },
    { transport: { playing: true, recording: false, bar: 5, time_str: "0:09" }, meters: { peak_l: -1.8, peak_r: -2.5 } },
    { transport: { playing: true, recording: true, bar: 6, time_str: "0:11" }, meters: { peak_l: -0.4, peak_r: -0.9 } },
  ]) {
    instances[0].emit("meters", { data: JSON.stringify(frame) });
  }

  // Transport and meter bars updated immediately, preserving integrated LUFS/TP/correlation.
  assert.equal(env.el("transport-badge").textContent, "RECORDING");
  assert.equal(env.el("transport-pos").textContent, "0:11");
  assert.equal(env.el("meter-peak-l-val").textContent, "-0.4 dB");
  assert.equal(env.el("meter-peak-r-val").textContent, "-0.9 dB");
  assert.equal(env.el("g-lufs").textContent, "-11.4");
  assert.equal(env.el("g-tp").textContent, "-1.2");
  assert.equal(env.el("g-corr").textContent, "0.78");

  // ZERO list/card DOM replacements and ZERO focus loss!
  assert.deepEqual(replaceCounts, {
    versions: 0,
    "diff-view": 0,
    jobs: 0,
    takes: 0,
    journal: 0,
    energy: 0,
  });
  assert.equal(env.document.activeElement, focusedBtn);
  assert.equal(buttonsOf(env.el("versions").children[1])[0], focusedBtn, "DOM node identity must be preserved");
});

test("47. Full event: state updates skip replaceChildren on unchanged sections via signature cache (0 focus drops)", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const basePayload = {
    resource_uri: CONSOLE_URI,
    project: { name: "SigCache", bpm: 130 },
    bridge: { connected: true, status: "online" },
    transport: { playing: true, bar: 2 },
    meters: { lufs_integrated: -10.0, true_peak_db: -1.0, correlation: 0.9, peak_l: -4.0, peak_r: -4.5 },
    versions: [
      { id: "v0001", parent: null, label: "Base", current: false },
      { id: "v0002", parent: "v0001", label: "Mix", current: true },
    ],
    takes: [{ take_id: "tk1", label: "Lead A", status: "pending" }],
    jobs: [{ job_id: "jb1", label: "Render", status: "running", progress: 0.5 }],
    journal: [{ id: 1, time: "12:00", tool: "pattern_rename", summary: "Renamed", ok: true }],
    energy: { sections: [{ name: "Verse", start_bar: 0, end_bar: 8 }], current: [{ bar: 0, lufs: -12 }, { bar: 8, lufs: -10 }] },
  };
  const env = createConsoleSandbox({
    initialState: JSON.parse(JSON.stringify(basePayload)),
    standaloneApi: { baseUrl: "", token: "tok-sig", eventsPath: "/api/events" },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());
  instances[0].emit("open");

  const ids = ["versions", "diff-view", "jobs", "takes", "journal", "energy"];
  const counts = Object.fromEntries(ids.map((id) => [id, 0]));
  for (const id of ids) {
    const el = env.el(id);
    const orig = el.replaceChildren.bind(el);
    el.replaceChildren = (...nodes) => {
      counts[id] += 1;
      return orig(...nodes);
    };
  }

  const keepBtn = buttonsOf(env.el("takes").children[0])[0];
  keepBtn.focus();

  // Push full `event: state` where ONLY transport/meters changed -> ALL 6 sections skip replaceChildren!
  const unchangedSections = JSON.parse(JSON.stringify(basePayload));
  unchangedSections.transport.bar = 9;
  unchangedSections.meters.peak_l = -1.5;
  instances[0].emit("state", { data: JSON.stringify(unchangedSections) });

  assert.equal(env.el("transport-pos").textContent, "Bar 9");
  assert.deepEqual(counts, { versions: 0, "diff-view": 0, jobs: 0, takes: 0, journal: 0, energy: 0 });
  assert.equal(env.document.activeElement, keepBtn);
  assert.equal(buttonsOf(env.el("takes").children[0])[0], keepBtn);

  // Push full `event: state` where ONLY `journal` changed -> ONLY `#journal` rebuilds!
  const journalChanged = JSON.parse(JSON.stringify(unchangedSections));
  journalChanged.journal.unshift({ id: 2, time: "12:01", tool: "mixer_set_pan", summary: "Panned", ok: true });
  instances[0].emit("state", { data: JSON.stringify(journalChanged) });

  assert.deepEqual(counts, { versions: 0, "diff-view": 0, jobs: 0, takes: 0, journal: 1, energy: 0 });
  assert.equal(env.el("journal").children.length, 2);
  assert.equal(env.document.activeElement, keepBtn);
});

test("48. Diverged sync banner renders red DIVERGED conflict alert, Save warning, guidance steps, and escapes XSS", async (t) => {
  const xssHint = "Conflict <script>alert(1)</script> on Beat.flp";
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "Beat", path: "/studio/Beat.flp" },
      bridge: { connected: true, status: "online" },
      sync: {
        status: "diverged",
        state: "diverged",
        fl_dirty: true,
        disk_ahead: true,
        project_name: "Beat.flp",
        project_path: "/studio/Beat.flp",
        live_version_id: "v0001",
        disk_version_id: "v0002",
        commit_summary: "added 808 slide",
        hint: xssHint,
        can_auto_reopen: false,
      },
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const banner = env.el("sync-banner");
  const pill = env.el("sync-pill");
  const stepsEl = env.el("sync-steps");
  const btnSave = env.el("btn-sync-save");
  const btnReload = env.el("btn-sync-reload");
  const btnAck = env.el("btn-sync-ack");

  assert.equal(banner.hidden, false);
  assert.ok(banner.classList.contains("sync-diverged"), "banner must carry sync-diverged class");
  assert.equal(pill.textContent, "DIVERGED");
  assert.ok(pill.classList.contains("bad"), "DIVERGED pill must use bad/red status styling");
  assert.equal(env.el("sync-hint").textContent, xssHint);
  assert.ok(!serializeHtml(banner).includes("<script>"), "hint XSS must be escaped");

  // Both Save-in-FL warning button and Reload/Mark Reloaded actions are visible.
  assert.equal(env.el("sync-actions").hidden, false);
  assert.equal(btnSave.hidden, false);
  assert.equal(btnSave.disabled, false);
  assert.match(btnSave.textContent, /Overwrites Disk/i);
  assert.equal(btnReload.hidden, false);
  assert.equal(btnAck.hidden, false);

  // Conflict guidance steps render visibly inside #sync-steps.
  assert.equal(stepsEl.hidden, false);
  const stepTexts = collectTexts(stepsEl).join(" ");
  assert.match(stepTexts, /overwrite the newer disk revision/i);
  assert.match(stepTexts, /discard your unsaved/i);

  // Also detects two-way conflict when state="disk_ahead" with BOTH disk_ahead:true && fl_dirty:true!
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    bridge: { connected: true, status: "online" },
    sync: {
      state: "disk_ahead",
      disk_ahead: true,
      fl_dirty: true,
      project_name: "Beat.flp",
      project_path: "/studio/Beat.flp",
    },
  });
  assert.equal(pill.textContent, "DIVERGED");
  assert.ok(banner.classList.contains("sync-diverged"));
  assert.equal(btnSave.hidden, false);
});

test("49. Global Space transport hotkey excludes AUDIO and VIDEO elements so Take audio toggles natively", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "AudioSpace" },
      bridge: { connected: true, status: "online" },
      takes: [{ take_id: "t1", label: "Take 1", status: "pending", audio_uri: "data:audio/wav;base64,UklGRg==" }],
    },
    onToolCall: () => ({ structuredContent: { ok: true } }),
  });
  t.after(() => env.cleanup());
  await tick();

  const takeAudioEl = audiosOf(env.el("takes").children[0])[0];
  assert.ok(takeAudioEl, "Take audio element must exist");

  const evAudio = env.key(" ", { code: "Space", target: takeAudioEl });
  assert.equal(evAudio.defaultPrevented, false, "Space on <audio> must not be intercepted");

  const evVideo = env.key(" ", { code: "Space", target: { tagName: "VIDEO" } });
  assert.equal(evVideo.defaultPrevented, false, "Space on <video> must not be intercepted");
  await tick();
  assert.equal(env.toolCalls().length, 0, "transport_play must not fire for AUDIO/VIDEO Space press");

  // Space on BODY still fires transport_play.
  const evBody = env.key(" ", { code: "Space", target: { tagName: "BODY" } });
  assert.equal(evBody.defaultPrevented, true);
  await tick();
  assert.equal(env.toolCalls().length, 1);
  assert.equal(env.toolCalls()[0].name, "transport_play");
});

test("50. #ab-waveform is keyboard focusable (tabIndex=0) and ArrowLeft/ArrowRight seek +-2s with bounds clamping", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      ab_audio: {
        label: "Master Compare",
        before_uri: "data:audio/wav;base64,UklGRg==",
        after_uri: "data:audio/wav;base64,UklGRh==",
        before_seconds: 12,
        after_seconds: 12,
      },
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const canvas = env.el("ab-waveform");
  const deckA = env.el("ab-a");
  deckA.duration = 12;
  deckA.currentTime = 5;

  assert.equal(canvas.tabIndex, 0, "#ab-waveform must be keyboard focusable");
  assert.equal(canvas.getAttribute("tabindex"), "0");

  // ArrowRight seeks +2s (5 -> 7)
  const evRight = canvas.fire("keydown", { key: "ArrowRight" });
  assert.equal(evRight.defaultPrevented, true);
  assert.equal(deckA.currentTime, 7);

  // ArrowLeft seeks -2s (7 -> 5)
  const evLeft = canvas.fire("keydown", { key: "ArrowLeft" });
  assert.equal(evLeft.defaultPrevented, true);
  assert.equal(deckA.currentTime, 5);

  // Clamping at 0s on ArrowLeft near start
  deckA.currentTime = 1;
  canvas.fire("keydown", { key: "ArrowLeft" });
  assert.equal(deckA.currentTime, 0);

  // Clamping near duration on ArrowRight near end
  deckA.currentTime = 11;
  canvas.fire("keydown", { key: "ArrowRight" });
  assert.ok(deckA.currentTime > 11 && deckA.currentTime <= 12);
});

test("51. ui/resource-teardown disconnects ResizeObserver, clears timers, unloads A/B & Take audio, and replies", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "TeardownTest" },
      bridge: { connected: true, status: "online" },
      ab_audio: {
        before_uri: "data:audio/wav;base64,UklGRg==",
        after_uri: "data:audio/wav;base64,UklGRh==",
      },
      takes: [{ take_id: "tk9", label: "Take 9", status: "pending", audio_uri: "data:audio/wav;base64,UklGRg==" }],
      versions: [{ id: "v0001", parent: null, label: "Base", current: false }],
    },
    autoReplyInitialize: false, // leaves an in-flight RPC timer pending
  });
  t.after(() => env.cleanup());

  assert.equal(env.resizeObservers.length, 1);
  assert.equal(env.resizeObservers[0].disconnected, false);

  // Arm rollback (creates 4s armedTimer) and start playing A/B + take audio
  buttonsOf(env.el("versions").children[0])[1].click();
  const deckA = env.el("ab-a");
  const deckB = env.el("ab-b");
  const takeAudioEl = audiosOf(env.el("takes").children[0])[0];
  env.el("ab-play-a").click();
  assert.equal(deckA.paused, false);
  assert.ok(env.pendingTimerCount() >= 2, "expected pending RPC + armed timers before teardown");

  // Send JSON-RPC ui/resource-teardown from host
  env.sendFromParent({ jsonrpc: "2.0", id: 99, method: "ui/resource-teardown", params: {} });

  assert.equal(env.resizeObservers[0].disconnected, true, "ResizeObserver must be disconnected on teardown");
  assert.equal(env.pendingTimerCount(), 0, "all timers must be cleared on teardown");
  assert.equal(deckA.paused, true);
  assert.ok(deckA.removedAttrs.includes("src"), "deck A src must be removed on teardown");
  assert.ok(deckB.removedAttrs.includes("src"), "deck B src must be removed on teardown");
  assert.ok(takeAudioEl.removedAttrs.includes("src"), "take audio src must be removed on teardown");

  const reply = env.posted.find((p) => p.msg.id === 99);
  assert.ok(reply, "ui/resource-teardown must send JSON-RPC reply");
  assert.deepEqual(reply.msg.result, {});
});

test("52. Narrow-dock CSS prevents horizontal overflow and button.armed meets WCAG 2.1 AA (>= 4.5:1 contrast)", () => {
  // Parse button.armed background & ink colors and compute exact WCAG 2.1 contrast ratio.
  const armedMatch = /button\.armed\{([^}]+)\}/.exec(CSS_SOURCE);
  assert.ok(armedMatch, "button.armed rule must exist in CSS");
  const bgMatch = /(?:^|;)\s*background:\s*(#[0-9a-fA-F]{3,6})/.exec(armedMatch[1]);
  const fgMatch = /(?:^|;)\s*color:\s*(#[0-9a-fA-F]{3,6})/.exec(armedMatch[1]);
  assert.ok(bgMatch && fgMatch, "button.armed must specify explicit hex background and color");

  function parseHexRgb(hex) {
    let h = hex.slice(1);
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
  }
  function relLum([r, g, b]) {
    const lin = [r, g, b].map((c) => {
      const s = c / 255;
      return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
  }
  const l1 = relLum(parseHexRgb(bgMatch[1]));
  const l2 = relLum(parseHexRgb(fgMatch[1]));
  const contrast = (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
  assert.ok(contrast >= 4.5, `button.armed contrast ${contrast.toFixed(2)}:1 must be >= 4.5:1 (WCAG 2.1 AA)`);

  // Narrow-dock wrapping & overflow protection on flex rows & lists
  for (const selector of [".ends", "ul.journal li", "ol.timeline li", ".sync-steps li"]) {
    const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const m = new RegExp(`${escaped}\\{([^}]+)\\}`).exec(CSS_SOURCE);
    assert.ok(m, `CSS rule for ${selector} must exist`);
    assert.ok(m[1].includes("flex-wrap:wrap"), `${selector} must have flex-wrap:wrap`);
    assert.ok(m[1].includes("min-width:0"), `${selector} must have min-width:0`);
    assert.ok(m[1].includes("overflow-wrap:anywhere"), `${selector} must have overflow-wrap:anywhere`);
  }

  // .gauges stacks cleanly below 460px
  assert.match(CSS_SOURCE, /@media\s*\(max-width:\s*460px\)\{[^}]*\.gauges\{grid-template-columns:1fr\}/);

  // #toast constrains width to viewport so dismiss × stays inside narrow dock
  const toastRule = /#toast\{([^}]+)\}/.exec(CSS_SOURCE);
  assert.ok(toastRule, "#toast rule must exist");
  assert.ok(toastRule[1].includes("max-width:calc(100vw - 24px)"), "#toast must cap width to viewport");
  assert.ok(toastRule[1].includes("overflow-wrap:anywhere"), "#toast must wrap long error strings");

  // Diverged conflict banner & waveform focus-visible rules exist
  assert.ok(CSS_SOURCE.includes(".sync-banner.sync-diverged{"), "diverged sync banner styling must exist");
  assert.ok(CSS_SOURCE.includes("#ab-waveform:focus-visible{"), "#ab-waveform must have visible keyboard focus outline");
});

// ---------------------------------------------------------------------------
// 53-56. Wave MP5-4: Waveform Slider ARIA, Job Focus Preservation,
//        Diverged Two-Click Save Arming & 320px Journal Tool CSS
// ---------------------------------------------------------------------------

test("53. #ab-waveform exposes role=slider with dynamic aria-valuemin/max/now/text on load, timeupdate, click, and key seek", async (t) => {
  // Static HTML ships role="slider" instead of role="img" with slider ARIA defaults.
  assert.match(HTML_SOURCE, /<canvas[^>]*id="ab-waveform"[^>]*role="slider"/i);
  assert.match(HTML_SOURCE, /<canvas[^>]*id="ab-waveform"[^>]*aria-valuemin="0"/i);
  assert.doesNotMatch(HTML_SOURCE, /<canvas[^>]*id="ab-waveform"[^>]*role="img"/i);

  // Without loaded audio, aria-valuemax defaults to 100 and aria-valuenow to 0.
  const emptyEnv = createConsoleSandbox({ initialState: { project: { name: "NoAudio" } } });
  t.after(() => emptyEnv.cleanup());
  await tick();
  const emptyCanvas = emptyEnv.el("ab-waveform");
  assert.equal(emptyCanvas.getAttribute("role"), "slider");
  assert.equal(emptyCanvas.getAttribute("aria-valuemin"), "0");
  assert.equal(emptyCanvas.getAttribute("aria-valuemax"), "100");
  assert.equal(emptyCanvas.getAttribute("aria-valuenow"), "0");

  // With loaded A/B audio, slider attributes track duration & playback position dynamically.
  const env = createConsoleSandbox({
    initialState: {
      ab_audio: {
        label: "Slider Check",
        before_uri: "data:audio/wav;base64,UklGRg==",
        after_uri: "data:audio/wav;base64,UklGRh==",
        before_seconds: 12,
        after_seconds: 12,
      },
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const canvas = env.el("ab-waveform");
  const deckA = env.el("ab-a");
  deckA.duration = 20;
  deckA.currentTime = 0;
  deckA.fire("loadedmetadata");

  assert.equal(canvas.getAttribute("role"), "slider");
  assert.equal(canvas.getAttribute("aria-valuemin"), "0");
  assert.equal(canvas.getAttribute("aria-valuemax"), "20");
  assert.equal(canvas.getAttribute("aria-valuenow"), "0");

  // timeupdate updates aria-valuenow and aria-valuetext
  deckA.currentTime = 4.5;
  deckA.fire("timeupdate");
  assert.equal(canvas.getAttribute("aria-valuenow"), "4.5");
  assert.equal(canvas.getAttribute("aria-valuetext"), "0:04 of 0:20");

  // ArrowRight (+2s) and ArrowLeft (-2s) update aria-valuenow
  canvas.fire("keydown", { key: "ArrowRight" });
  assert.equal(canvas.getAttribute("aria-valuenow"), "6.5");
  canvas.fire("keydown", { key: "ArrowLeft" });
  assert.equal(canvas.getAttribute("aria-valuenow"), "4.5");

  // Home seeks to 0 and End seeks near duration
  canvas.fire("keydown", { key: "Home" });
  assert.equal(canvas.getAttribute("aria-valuenow"), "0");
  canvas.fire("keydown", { key: "End" });
  assert.ok(Number(canvas.getAttribute("aria-valuenow")) > 19);

  // Click seek at 50% of 600px canvas (rect.left = 10 -> clientX = 310) sets aria-valuenow to 10
  canvas.fire("click", { clientX: 310 });
  assert.equal(canvas.getAttribute("aria-valuenow"), "10");
});

test("54. renderJobs() preserves keyboard focus on Cancel button across progress ticks and skips disabled/done jobs", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const baseState = {
    resource_uri: CONSOLE_URI,
    project: { name: "JobFocus" },
    bridge: { connected: true, status: "online" },
    jobs: [
      { job_id: "job-1", label: "Stem Split", kind: "stems", status: "running", progress: 0.2 },
      { job_id: "job-2", label: "Master Bounce", kind: "render", status: "queued", progress: 0.0 },
    ],
  };
  const env = createConsoleSandbox({
    initialState: JSON.parse(JSON.stringify(baseState)),
    standaloneApi: { baseUrl: "", token: "tok-jobs", eventsPath: "/api/events" },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());
  instances[0].emit("open");

  const jobsList = env.el("jobs");
  const cancelBtn1 = buttonsOf(jobsList.children[0])[0];
  assert.ok(cancelBtn1, "active job must render Cancel button");
  assert.equal(cancelBtn1.dataset.jobKey, "cancel:job-1");
  cancelBtn1.focus();
  assert.equal(env.document.activeElement, cancelBtn1);

  // Progress tick rebuilds #jobs via replaceChildren(), but restores focus to job-1's new Cancel button!
  const tick1 = JSON.parse(JSON.stringify(baseState));
  tick1.jobs[0].progress = 0.55;
  tick1.jobs[0].message = "Separating vocals...";
  instances[0].emit("state", { data: JSON.stringify(tick1) });

  const rebuiltCancel1 = buttonsOf(jobsList.children[0])[0];
  assert.notEqual(rebuiltCancel1, cancelBtn1, "DOM node rebuilt on progress update");
  assert.equal(env.document.activeElement, rebuiltCancel1, "keyboard focus must stay on job-1 Cancel button");
  assert.equal(rebuiltCancel1.dataset.jobKey, "cancel:job-1");

  // Second progress tick on job-2 while job-1 is focused keeps focus on job-1 Cancel button!
  const tick2 = JSON.parse(JSON.stringify(tick1));
  tick2.jobs[1].status = "running";
  tick2.jobs[1].progress = 0.1;
  instances[0].emit("state", { data: JSON.stringify(tick2) });
  const rebuiltCancel1Again = buttonsOf(jobsList.children[0])[0];
  assert.equal(env.document.activeElement, rebuiltCancel1Again);

  // Once job-1 becomes cancel_requested=true (disabled), focus is NOT forced onto a disabled button.
  const tickCancelling = JSON.parse(JSON.stringify(tick2));
  tickCancelling.jobs[0].cancel_requested = true;
  instances[0].emit("state", { data: JSON.stringify(tickCancelling) });
  const disabledCancel1 = buttonsOf(jobsList.children[0])[0];
  assert.equal(disabledCancel1.disabled, true);
  assert.notEqual(env.document.activeElement, disabledCancel1);
});

test("55. Diverged #btn-sync-save requires two-click armed confirmation, disarms on Escape/timeout, while fl_dirty saves immediately", async (t) => {
  // 1) Iframe mode: diverged state requires 2 clicks; Escape & timeout disarm cleanly.
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "ConflictBeat", path: "/studio/ConflictBeat.flp" },
      bridge: { connected: true, status: "online" },
      sync: {
        status: "diverged",
        state: "diverged",
        fl_dirty: true,
        disk_ahead: true,
        project_name: "ConflictBeat.flp",
        project_path: "/studio/ConflictBeat.flp",
      },
    },
    onToolCall: () => ({ structuredContent: { ok: true, hint: "Saved in FL Studio" } }),
  });
  t.after(() => env.cleanup());
  await tick();

  const btnSave = env.el("btn-sync-save");
  assert.equal(btnSave.hidden, false);
  assert.equal(btnSave.disabled, false);
  assert.equal(btnSave.textContent, "Save in FL (Overwrites Disk)");
  assert.equal(btnSave.classList.contains("armed"), false);

  // First click arms confirmation WITHOUT calling any tool!
  btnSave.click();
  await tick();
  assert.equal(env.toolCalls().length, 0, "1st click on diverged Save must NOT dispatch tool");
  assert.equal(btnSave.classList.contains("armed"), true, "1st click must arm #btn-sync-save");
  assert.match(btnSave.textContent, /Confirm/i);

  // Escape disarms back to initial warning label without calling any tool.
  env.key("Escape");
  assert.equal(btnSave.classList.contains("armed"), false);
  assert.equal(btnSave.textContent, "Save in FL (Overwrites Disk)");
  assert.equal(env.toolCalls().length, 0);

  // Arm again, then wait >4s timeout -> disarms automatically.
  btnSave.click();
  assert.equal(btnSave.classList.contains("armed"), true);
  env.advanceTimers(4100);
  assert.equal(btnSave.classList.contains("armed"), false);
  assert.equal(btnSave.textContent, "Save in FL (Overwrites Disk)");
  assert.equal(env.toolCalls().length, 0);

  // Two clicks within 4s confirms and dispatches sync_save (project_sync_handoff save_and_prepare).
  btnSave.click();
  assert.equal(btnSave.classList.contains("armed"), true);
  btnSave.click();
  await tick();
  assert.equal(btnSave.classList.contains("armed"), false);
  assert.equal(env.toolCalls().length, 1);
  assert.equal(env.toolCalls()[0].name, "project_sync_handoff");
  assert.equal(env.toolCalls()[0].arguments.mode, "save_and_prepare");

  // 2) Transitioning to non-diverged fl_dirty still saves on single click (no arming).
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    bridge: { connected: true, status: "online" },
    sync: {
      status: "fl_dirty",
      state: "fl_dirty",
      fl_dirty: true,
      disk_ahead: false,
      project_name: "ConflictBeat.flp",
      project_path: "/studio/ConflictBeat.flp",
    },
  });
  assert.equal(btnSave.textContent, "Save in FL Now");
  btnSave.click();
  await tick();
  assert.equal(env.toolCalls().length, 2, "fl_dirty Save must remain single-click");

  // 3) Standalone HTTP mode: diverged state also requires 2 clicks and calls /api/action project_save.
  const fetched = [];
  const httpEnv = createConsoleSandbox({
    initialState: {
      project: { name: "HttpConflict", path: "/studio/HttpConflict.flp" },
      bridge: { connected: true, status: "online" },
      sync: {
        status: "diverged",
        state: "diverged",
        fl_dirty: true,
        disk_ahead: true,
        project_name: "HttpConflict.flp",
        project_path: "/studio/HttpConflict.flp",
      },
    },
    standaloneApi: { baseUrl: "http://127.0.0.1:9876", token: "tok-div", pollMs: false, sse: false },
    fetchImpl: async (url, init) => {
      fetched.push({ url, body: init && init.body ? JSON.parse(init.body) : null });
      return { ok: true, status: 200, async json() { return { ok: true, result: { ok: true } }; } };
    },
  });
  t.after(() => httpEnv.cleanup());
  await tick();

  const httpSave = httpEnv.el("btn-sync-save");
  httpSave.click();
  await tick();
  assert.equal(fetched.length, 0, "HTTP diverged 1st click must arm without POSTing");
  assert.equal(httpSave.classList.contains("armed"), true);
  httpSave.click();
  await tick();
  assert.equal(fetched.length, 1);
  assert.deepEqual(fetched[0].body, { name: "project_save", arguments: {} });
});

test("56. Narrow-dock ul.journal .tool wraps cleanly (flex:0 1 auto;max-width:100%) with zero innerHTML sinks", () => {
  const toolRule = /ul\.journal\s+\.tool\{([^}]+)\}/.exec(CSS_SOURCE);
  assert.ok(toolRule, "ul.journal .tool rule must exist in CSS");
  assert.ok(toolRule[1].includes("flex:0 1 auto"), "ul.journal .tool must use flex:0 1 auto");
  assert.ok(toolRule[1].includes("max-width:100%"), "ul.journal .tool must bound max-width:100%");
  assert.ok(!toolRule[1].includes("flex:none"), "ul.journal .tool must not use rigid flex:none");
  assert.ok(toolRule[1].includes("min-width:0"), "ul.journal .tool must include min-width:0");
  assert.ok(toolRule[1].includes("overflow-wrap:anywhere"), "ul.journal .tool must wrap long tool names");

  // Enforce zero innerHTML/outerHTML/insertAdjacentHTML/document.write sinks in production JS.
  assert.doesNotMatch(JS_SOURCE, /\b(?:innerHTML|outerHTML|insertAdjacentHTML|document\.write)\b/);
});

// ---------------------------------------------------------------------------
// 57-66. Wave MP9-1: Session Console 4.0 Studio Companion UI/UX Tests
// ---------------------------------------------------------------------------

test("57. Studio Meter Bridge separates transport & meters, decays peak-hold ticks, latches/resets CLIP LED, and jumps on health pill", async (t) => {
  // 2-row studio meter bridge gives generous >= 120px meter columns on desktop.
  assert.ok(CSS_SOURCE.includes(".meter-bridge-row{"), "CSS must define dedicated .meter-bridge-row");
  assert.match(CSS_SOURCE, /\.meter-bars\{[^}]*repeat\(4,minmax\(120px,1fr\)\)/);

  const env = createConsoleSandbox({
    initialState: {
      project: { name: "MeterBridge" },
      bridge: { connected: true, status: "online" },
      meters: { peak_l: -2.0, peak_r: -6.0, lufs_integrated: -10.5, true_peak_db: -0.5 },
      health: { ok: true, issue_count: 0, warn_count: 1, checks: [{ id: "pm", label: "Patch Mine", status: "warn", summary: "Not indexed" }] },
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const holdL = env.el("meter-hold-l");
  const holdR = env.el("meter-hold-r");
  const clipLed = env.el("meter-clip-led");
  const healthPill = env.el("health-pill");
  assert.equal(healthPill.textContent, "1 warning");
  assert.ok(healthPill.classList.contains("busy"));
  assert.ok(holdL.classList.contains("active"), "L peak-hold tick should activate");
  assert.ok(holdR.classList.contains("active"), "R peak-hold tick should activate");
  const initHoldLeft = parseFloat(holdL.style.left);
  assert.ok(initHoldLeft >= 95, `expected high peak hold near -2 dB, got ${holdL.style.left}`);
  assert.equal(clipLed.classList.contains("hot"), false, "CLIP LED must stay off below -0.1 dBFS / 0.0 dBTP");

  // Drop signal to -30 dB -> peak-hold decays smoothly over virtual timer ticks!
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    meters: { peak_l: -30.0, peak_r: -30.0, lufs_integrated: -14.0, true_peak_db: -6.0 },
  });
  assert.equal(parseFloat(holdL.style.left), initHoldLeft, "Peak-hold holds momentarily before decay");
  env.advanceTimers(1800);
  assert.ok(parseFloat(holdL.style.left) < initHoldLeft, "Peak-hold should decay smoothly toward lower peak");

  // Spike to -0.05 dBFS -> red CLIP LED lights up and latches even after level drops.
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    meters: { peak_l: -0.05, peak_r: -8.0, lufs_integrated: -8.0, true_peak_db: -0.05 },
  });
  assert.ok(clipLed.classList.contains("hot"), "CLIP LED must light red at >= -0.1 dBFS");
  assert.equal(clipLed.getAttribute("aria-pressed"), "true");

  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    meters: { peak_l: -12.0, peak_r: -12.0, lufs_integrated: -12.0, true_peak_db: -3.0 },
  });
  assert.ok(clipLed.classList.contains("hot"), "CLIP LED should latch until user resets it");
  clipLed.click();
  assert.equal(clipLed.classList.contains("hot"), false, "Clicking CLIP LED resets latch when clean");

  // True Peak >= 0.0 dBTP also triggers CLIP LED.
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    meters: { peak_l: -3.0, peak_r: -3.0, true_peak_db: 0.2 },
  });
  assert.ok(clipLed.classList.contains("hot"), "CLIP LED must light at TP >= 0.0 dBTP");

  // Clicking Studio Health pill jumps directly to Setup & Health tab and focuses #tab-setup.
  healthPill.click();
  assert.equal(env.el("tab-setup").getAttribute("aria-selected"), "true");
  assert.equal(env.el("panel-setup").hidden, false);
  assert.equal(env.el("panel-studio").hidden, true);
  assert.equal(env.document.activeElement, env.el("tab-setup"));

  // Teardown clears peak-hold timer with zero leaks.
  env.sendFromParent({ jsonrpc: "2.0", id: 777, method: "ui/resource-teardown", params: {} });
  assert.equal(env.pendingTimerCount(), 0);
});

test("58. 3-Tab progressive disclosure (Studio | Mix & Master | Setup & Health) enforces WAI-ARIA & keyboard navigation", async (t) => {
  assert.ok(HTML_SOURCE.includes('role="tablist"'));
  assert.ok(HTML_SOURCE.includes('role="tab"'));
  assert.ok(HTML_SOURCE.includes('role="tabpanel"'));

  const env = createConsoleSandbox({
    initialState: {
      project: { name: "TabsTest" },
      meters: { lufs_integrated: -11.2, true_peak_db: -1.1, correlation: 0.82 },
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const tabStudio = env.el("tab-studio");
  const tabMix = env.el("tab-mix");
  const tabSetup = env.el("tab-setup");
  const panelStudio = env.el("panel-studio");
  const panelMix = env.el("panel-mix");
  const panelSetup = env.el("panel-setup");

  // Default state: Studio active, Mix & Master + Setup & Health hidden, gauges still populated.
  assert.equal(tabStudio.getAttribute("aria-selected"), "true");
  assert.equal(tabStudio.getAttribute("aria-controls"), "panel-studio");
  assert.equal(tabStudio.getAttribute("tabindex"), "0");
  assert.equal(tabMix.getAttribute("aria-selected"), "false");
  assert.equal(tabMix.getAttribute("tabindex"), "-1");
  assert.equal(tabSetup.getAttribute("aria-selected"), "false");
  assert.equal(panelStudio.hidden, false);
  assert.equal(panelMix.hidden, true);
  assert.equal(panelSetup.hidden, true);
  assert.equal(env.el("g-lufs").textContent, "-11.2");

  // Keyboard ArrowRight cycles Studio -> Mix & Master -> Setup & Health -> Studio.
  tabStudio.focus();
  const ev1 = tabStudio.fire("keydown", { key: "ArrowRight" });
  assert.equal(ev1.defaultPrevented, true);
  assert.equal(tabMix.getAttribute("aria-selected"), "true");
  assert.equal(tabMix.getAttribute("tabindex"), "0");
  assert.equal(panelMix.hidden, false);
  assert.equal(panelStudio.hidden, true);
  assert.equal(env.document.activeElement, tabMix);

  tabMix.fire("keydown", { key: "ArrowRight" });
  assert.equal(tabSetup.getAttribute("aria-selected"), "true");
  assert.equal(panelSetup.hidden, false);
  assert.equal(env.document.activeElement, tabSetup);

  tabSetup.fire("keydown", { key: "ArrowRight" });
  assert.equal(tabStudio.getAttribute("aria-selected"), "true");
  assert.equal(panelStudio.hidden, false);

  // ArrowLeft wraps backwards Studio -> Setup & Health; Home jumps to Studio; End jumps to Setup.
  tabStudio.fire("keydown", { key: "ArrowLeft" });
  assert.equal(tabSetup.getAttribute("aria-selected"), "true");
  tabSetup.fire("keydown", { key: "Home" });
  assert.equal(tabStudio.getAttribute("aria-selected"), "true");
  tabStudio.fire("keydown", { key: "End" });
  assert.equal(tabSetup.getAttribute("aria-selected"), "true");

  // Click switches cleanly back to Mix & Master.
  tabMix.click();
  assert.equal(tabMix.getAttribute("aria-selected"), "true");
  assert.equal(panelMix.hidden, false);
  assert.equal(panelSetup.hidden, true);
});

test("59a. Live Mixer Strip renders active tracks safely, escapes XSS, disables offline, and survives 5 Hz meters without focus loss", async (t) => {
  const { MockEventSource, instances } = createMockEventSourceFactory();
  const xssName = '<img src=x onerror=alert(1)>808 Bus';

  // Offline & empty shows calm 1-line hint (never 125 empty rows).
  const offlineEnv = createConsoleSandbox({
    initialState: {
      project: { name: "OfflineMixer" },
      bridge: { connected: false, status: "offline" },
      mixer_tracks: [],
    },
  });
  t.after(() => offlineEnv.cleanup());
  assert.equal(offlineEnv.el("mixer-tracks").hidden, true);
  assert.equal(offlineEnv.el("mixer-hint").hidden, false);
  assert.match(offlineEnv.el("mixer-hint").textContent, /Connect FL Studio/i);

  // Populated mixer with XSS name, unsafe CSS color, and >17 tracks (capped at 17!).
  const manyTracks = Array.from({ length: 24 }, (_, i) => ({
    index: i,
    name: i === 0 ? "Master" : i === 1 ? xssName : `Insert ${i}`,
    volume_db: i === 0 ? 0.0 : -4.5,
    is_muted: i === 2,
    is_solo: i === 1,
    color: i === 1 ? "red;background:url(evil)" : "#4CC38A",
  }));
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "LiveMixer" },
      bridge: { connected: true, status: "online" },
      mixer_tracks: manyTracks,
    },
    standaloneApi: { baseUrl: "", token: "tok-mx", eventsPath: "/api/events" },
    eventSourceClass: MockEventSource,
  });
  t.after(() => env.cleanup());
  instances[0].emit("open");

  const grid = env.el("mixer-tracks");
  assert.equal(grid.hidden, false);
  assert.equal(grid.children.length, 17, "Mixer strip must cap at Master + 16 active inserts");
  assert.equal(env.el("mixer-count").textContent, "17 tracks");

  // XSS escaped and malicious CSS color fell back safely to #636C71.
  const card1 = grid.children[1];
  const html1 = serializeHtml(card1);
  assert.ok(!html1.includes("<img"), "Track name XSS must be escaped");
  assert.ok(html1.includes("&lt;img src=x onerror=alert(1)&gt;808 Bus"));
  const accent1 = card1.children[0];
  assert.equal(accent1.style.background, "#636C71", "Non-hex CSS color must be rejected");
  assert.equal(grid.children[0].children[0].style.background, "#4CC38A");

  // 5 Hz `event: meters` does NOT rebuild #mixer-tracks or drop focus on Mute button!
  let replaceCount = 0;
  const origReplace = grid.replaceChildren.bind(grid);
  grid.replaceChildren = (...nodes) => {
    replaceCount += 1;
    return origReplace(...nodes);
  };
  const muteBtn0 = findElements(grid.children[0], (n) => n.classList.contains("mx-mute"))[0];
  muteBtn0.focus();
  instances[0].emit("meters", {
    data: JSON.stringify({ transport: { playing: true, bar: 4 }, meters: { peak_l: -3.0, peak_r: -3.5 } }),
  });
  assert.equal(replaceCount, 0, "event: meters must never rebuild #mixer-tracks");
  assert.equal(env.document.activeElement, muteBtn0);

  // Going offline disables every mixer button & fader cleanly.
  instances[0].emit("state", {
    data: JSON.stringify({
      resource_uri: CONSOLE_URI,
      bridge: { connected: false, status: "offline" },
      mixer_tracks: manyTracks.slice(0, 3),
    }),
  });
  const allBtns = findElements(grid, (n) => n.tag === "button" || n.tag === "input");
  assert.ok(allBtns.length > 0 && allBtns.every((b) => b.disabled === true));
});

test("59b. Live Mixer Strip dispatches Mute/Solo/Volume dB over standalone HTTP and compact fl_mixer iframe", async (t) => {
  // 1) Standalone HTTP mode -> POST /api/action flat mixer tools
  const httpPosts = [];
  const httpEnv = createConsoleSandbox({
    initialState: {
      project: { name: "HttpMixer" },
      bridge: { connected: true, status: "online" },
      mixer_tracks: [
        { index: 0, name: "Master", volume_db: 0.0, is_muted: false, is_solo: false, color: "#F29B38" },
        { index: 3, name: "Kick", volume_db: -3.0, is_muted: false, is_solo: false, color: "#5AB0F0" },
      ],
    },
    standaloneApi: { baseUrl: "", token: "tok-mx-http", pollMs: 0, sse: false },
    fetchImpl: async (_url, opts) => {
      const body = JSON.parse(opts.body);
      httpPosts.push(body);
      return {
        ok: true,
        status: 200,
        async json() {
          return {
            ok: true,
            result: { ok: true, index: body.arguments.track, is_muted: body.arguments.muted ?? false, is_solo: body.arguments.solo ?? false },
            state: {
              resource_uri: CONSOLE_URI,
              bridge: { connected: true, status: "online" },
              mixer_tracks: [
                { index: 0, name: "Master", volume_db: 0.0, is_muted: false, is_solo: false, color: "#F29B38" },
                {
                  index: 3,
                  name: "Kick",
                  volume_db: body.name === "mixer_set_volume_db" ? body.arguments.db : -3.0,
                  is_muted: body.name === "mixer_mute" ? body.arguments.muted : false,
                  is_solo: body.name === "mixer_solo" ? body.arguments.solo : false,
                  color: "#5AB0F0",
                },
              ],
            },
          };
        },
      };
    },
  });
  t.after(() => httpEnv.cleanup());

  const kickCard = () => httpEnv.el("mixer-tracks").children[1];
  findElements(kickCard(), (n) => n.classList.contains("mx-mute"))[0].click();
  await tick();
  findElements(kickCard(), (n) => n.classList.contains("mx-solo"))[0].click();
  await tick();
  const slider = findElements(kickCard(), (n) => n.tag === "input")[0];
  slider.value = "-6.5";
  slider.fire("input"); // preview only: zero POSTs!
  assert.equal(httpPosts.length, 2, "slider input must only preview dB without flooding POSTs");
  slider.fire("change");
  await tick();

  assert.deepEqual(httpPosts, [
    { name: "mixer_mute", arguments: { track: 3, muted: true } },
    { name: "mixer_solo", arguments: { track: 3, solo: true } },
    { name: "mixer_set_volume_db", arguments: { track: 3, db: -6.5 } },
  ]);

  // 2) Compact MCP Apps iframe mode -> fl_mixer compact router
  const compactEnv = createConsoleSandbox({
    initialState: {
      project: { name: "CompactMixer" },
      bridge: { connected: true, status: "online" },
      tools: { refresh: "fl_project", diff: "fl_flp", morph: "fl_plugins" },
      tool_actions: { refresh: "session_console", diff: "version_diff", morph: "patch_morph" },
      mixer_tracks: [
        { index: 2, name: "Lead", volume_db: -2.0, is_muted: true, is_solo: false, color: "#4CC38A" },
      ],
    },
    onToolCall(params) {
      const act = params.arguments && params.arguments.action;
      const a = (params.arguments && params.arguments.args) || {};
      if (act === "mute") return { structuredContent: { ok: true, index: a.track, is_muted: a.muted } };
      if (act === "solo") return { structuredContent: { ok: true, index: a.track, is_solo: a.solo } };
      if (act === "set_volume_db") return { structuredContent: { ok: true, index: a.track, volume_db: a.db } };
      return { structuredContent: { ok: true } };
    },
  });
  t.after(() => compactEnv.cleanup());
  await tick();

  const leadCard = () => compactEnv.el("mixer-tracks").children[0];
  findElements(leadCard(), (n) => n.classList.contains("mx-mute"))[0].click();
  await tick();
  findElements(leadCard(), (n) => n.classList.contains("mx-solo"))[0].click();
  await tick();
  const leadSlider = findElements(leadCard(), (n) => n.tag === "input")[0];
  leadSlider.value = "-1.0";
  leadSlider.fire("change");
  await tick();

  assert.deepEqual(compactEnv.toolCalls(), [
    { name: "fl_mixer", arguments: { action: "mute", args: { track: 2, muted: false } } },
    { name: "fl_mixer", arguments: { action: "solo", args: { track: 2, solo: true } } },
    { name: "fl_mixer", arguments: { action: "set_volume_db", args: { track: 2, db: -1 } } },
  ]);
});

test("60. 7-Band Reference Mix Match renders SVG spectrum, deltas, stereo widths, match score, suggestions, and escapes XSS", async (t) => {
  const xssRef = '<svg onload=alert(1)>Ref.wav';
  const xssAct = 'Cut <script>evil()</script> 2.4 dB at 400 Hz';

  const env = createConsoleSandbox({
    initialState: {
      project: { name: "RefMatch" },
      reference_match: {
        match_score: 86.4,
        platform: "spotify",
        reference_name: xssRef,
        bands: [
          { key: "sub", label: "Sub", mix_relative_db: -8.0, reference_relative_db: -8.5, tonal_delta_db: 0.5, mix_stereo_width: 0.08 },
          { key: "low_bass", label: "Low Bass", mix_relative_db: -6.2, reference_relative_db: -7.0, tonal_delta_db: 0.8, mix_stereo_width: 0.14 },
          { key: "upper_bass", label: "Upper Bass", mix_relative_db: -9.0, reference_relative_db: -10.2, tonal_delta_db: 1.2, mix_stereo_width: 0.25 },
          { key: "low_mid", label: "Low Mid", mix_relative_db: -10.4, reference_relative_db: -12.8, tonal_delta_db: 2.4, mix_stereo_width: 0.42 },
          { key: "mid", label: "Mid", mix_relative_db: -11.5, reference_relative_db: -11.0, tonal_delta_db: -0.5, mix_stereo_width: 0.55 },
          { key: "presence", label: "Presence", mix_relative_db: -14.8, reference_relative_db: -13.0, tonal_delta_db: -1.8, mix_stereo_width: 0.62 },
          { key: "air", label: "Air", mix_relative_db: -20.0, reference_relative_db: -18.5, tonal_delta_db: -1.5, mix_stereo_width: 0.71 },
        ],
        actions: [
          { category: "eq", priority: 2, summary: xssAct, recommended_move: "Cut 1.8 dB at 400 Hz on Master Mid EQ" },
        ],
      },
    },
  });
  t.after(() => env.cleanup());

  assert.equal(env.el("ref-match-score").hidden, false);
  assert.equal(env.el("ref-match-score").textContent, "Match 86/100");
  assert.ok(env.el("ref-match-score").classList.contains("ok"));
  assert.equal(env.el("tab-mix-badge").textContent, "86");
  assert.ok(env.el("ref-match-meta").textContent.includes(xssRef));
  assert.ok(!serializeHtml(env.el("ref-match-meta")).includes("<svg"));

  const svgTexts = collectTexts(env.el("ref-match-svg"));
  for (const band of ["Sub", "Low Bass", "Upper Bass", "Low Mid", "Mid", "Presence", "Air"]) {
    assert.ok(svgTexts.includes(band), `SVG must include band label ${band}`);
  }
  assert.ok(svgTexts.includes("+2.4 dB"));
  assert.ok(svgTexts.includes("-1.8 dB"));
  assert.ok(svgTexts.includes("W 42%"), "SVG must render per-band stereo width indicator");

  const acts = env.el("ref-match-actions");
  assert.equal(acts.hidden, false);
  assert.equal(acts.children.length, 1);
  assert.ok(collectTexts(acts).includes(xssAct));
  assert.ok(!serializeHtml(acts).includes("<script>"));
});

test("61. 6-Platform BS.1770 Delivery Compliance renders all 6 platform cards, PASS/WARN/FAIL pills, metrics, and escapes XSS", async (t) => {
  const xssNote = 'Check <img src=x onerror=alert(1)> ceiling';
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "Delivery" },
      delivery_compliance: {
        source: "<script>bad</script>Master.wav",
        integrated_lufs: -13.6,
        true_peak_dbtp: -0.9,
        mono_loss_db: -0.8,
        dc_offset: 0.0002,
        platforms: {
          spotify: { status: "pass", target_lufs: -14.0, max_true_peak_dbtp: -1.0, notes: ["Ready"] },
          apple_music: { status: "warn", target_lufs: -16.0, max_true_peak_dbtp: -1.0, notes: [xssNote] },
          youtube: { status: "pass", target_lufs: -14.0, max_true_peak_dbtp: -1.0 },
          tidal: { status: "pass", target_lufs: -14.0, max_true_peak_dbtp: -1.0 },
          soundcloud: { status: "pass", target_lufs: -14.0, max_true_peak_dbtp: -1.0 },
          club: { status: "fail", target_lufs: -8.0, max_true_peak_dbtp: -0.5, notes: ["Too quiet for club"] },
        },
      },
    },
  });
  t.after(() => env.cleanup());

  assert.equal(env.el("delivery-empty").hidden, true);
  assert.equal(env.el("delivery-platforms").hidden, false);
  assert.equal(env.el("delivery-platforms").children.length, 6);

  const metricTexts = collectTexts(env.el("delivery-metrics")).join(" | ");
  assert.match(metricTexts, /LUFS -13\.6/);
  assert.match(metricTexts, /True Peak -0\.9 dBTP/);
  assert.match(metricTexts, /Mono Loss -0\.8 dB/);
  assert.match(metricTexts, /DC Offset 0\.0002/);

  const cardTexts = env.el("delivery-platforms").children.map((c) => collectTexts(c));
  assert.equal(cardTexts[0][0], "Spotify");
  assert.equal(cardTexts[0][1], "PASS");
  assert.equal(cardTexts[1][0], "Apple Music");
  assert.equal(cardTexts[1][1], "WARN");
  assert.equal(cardTexts[2][0], "YouTube");
  assert.equal(cardTexts[3][0], "Tidal");
  assert.equal(cardTexts[4][0], "SoundCloud");
  assert.equal(cardTexts[5][0], "Club");
  assert.equal(cardTexts[5][1], "FAIL");

  assert.ok(!serializeHtml(env.el("delivery-meta")).includes("<script>"));
  assert.ok(!serializeHtml(env.el("delivery-platforms")).includes("<img"));
});

test("62. Setup & Health checklist surfaces Welcome Modal warnings and 1-click Run Self-Test dispatches HTTP & compact iframe", async (t) => {
  // 1) Standalone HTTP mode -> POST /api/action fl_setup({action: "self_test"})
  const httpBodies = [];
  const httpEnv = createConsoleSandbox({
    initialState: {
      project: { name: "HealthHttp" },
      bridge: { connected: false, status: "offline" },
      health: {
        ok: false,
        issue_count: 1,
        warn_count: 1,
        welcome_modal_open: true,
        open_dialogs: ["Welcome to FL Studio"],
        checks: [
          { id: "bridge", label: "FL Studio Bridge", status: "fail", summary: "Offline" },
          { id: "welcome_modal", label: "FL Studio Modal Dialogs", status: "warn", summary: "Welcome dialog open <img src=x>" },
        ],
      },
    },
    standaloneApi: { baseUrl: "", token: "tok-health", pollMs: 0, sse: false },
    fetchImpl: async (_url, opts) => {
      httpBodies.push(JSON.parse(opts.body));
      return {
        ok: true,
        status: 200,
        async json() {
          return {
            ok: true,
            result: { ok: true, summary: "Self-test passed (5 pass, 0 warn)" },
            state: {
              resource_uri: CONSOLE_URI,
              bridge: { connected: true, status: "online" },
              health: {
                ok: true,
                issue_count: 0,
                warn_count: 0,
                checks: [
                  { id: "bridge_ping", label: "FL Studio Bridge", status: "pass", summary: "Online 4.2 ms" },
                ],
              },
            },
          };
        },
      };
    },
  });
  t.after(() => httpEnv.cleanup());

  assert.equal(httpEnv.el("health-pill").textContent, "1 issue");
  assert.ok(httpEnv.el("health-pill").classList.contains("bad"));
  assert.equal(httpEnv.el("tab-setup-badge").textContent, "2");
  assert.equal(httpEnv.el("health-checks").children.length, 2);
  assert.ok(!serializeHtml(httpEnv.el("health-checks")).includes("<img"));

  httpEnv.el("btn-run-selftest").click();
  await tick();
  assert.deepEqual(httpBodies, [{ name: "fl_setup", arguments: { action: "self_test" } }]);
  assert.equal(httpEnv.el("health-pill").textContent, "Studio Ready");
  assert.ok(httpEnv.el("health-pill").classList.contains("ok"));
  assert.equal(httpEnv.el("tab-setup-badge").hidden, true);
  assert.equal(httpEnv.el("toast").textContent, "Self-test passed (5 pass, 0 warn)");

  // 2) Compact iframe mode -> fl_project({action: "setup", args: {action: "self_test"}}) and updates checklist from steps!
  const compactEnv = createConsoleSandbox({
    initialState: {
      project: { name: "HealthCompact" },
      tools: { refresh: "fl_project", diff: "fl_flp", morph: "fl_plugins" },
      tool_actions: { refresh: "session_console", diff: "version_diff", morph: "patch_morph" },
    },
    onToolCall: () => ({
      structuredContent: {
        ok: true,
        summary: "Self-test passed (3 pass)",
        steps: [
          { step: "bridge_ping", status: "pass", summary: "Bridge answered in 3.1 ms", details: { online: true } },
          { step: "midi_wake", status: "pass", summary: "Port fLMCP online" },
          { step: "patch_mine", status: "pass", summary: "420 presets indexed" },
        ],
      },
    }),
  });
  t.after(() => compactEnv.cleanup());
  await tick();

  compactEnv.el("btn-run-selftest").click();
  await tick();
  assert.deepEqual(compactEnv.toolCalls()[0], {
    name: "fl_project",
    arguments: { action: "setup", args: { action: "self_test" } },
  });
  assert.equal(compactEnv.el("health-checks").children.length, 3);
  assert.equal(compactEnv.el("health-pill").textContent, "Studio Ready");
});

test("63a. Human-readable producer labels render in #journal and compact #checkpoint while preserving tooltips & FL Undo", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "ProducerLabels" },
      tools: DEFAULT_TOOLS,
      journal: [
        { id: 10, time: "12:10", tool: "fl_flp.flp_add_automation", summary: "Filter cutoff rise", ok: true, strategy: "fl_undo", rolled_back: false },
        { id: 9, time: "12:09", tool: "fl_mixer.match_reference", summary: "Match score 88", ok: true, strategy: "noop" },
        { id: 8, time: "12:08", tool: "fl_compose.compose_variations", summary: "4 takes", ok: true, strategy: "noop" },
        { id: 7, time: "12:07", tool: "fl_flp.export_delivery_pack", summary: "Spotify pack", ok: true, strategy: "noop" },
        { id: 6, time: "12:06", tool: "mixer_set_volume_db", summary: "Kick -1.5 dB", ok: true, strategy: "inverse" },
      ],
    },
    onToolCall: () => ({ structuredContent: { ok: true, count: 1 } }),
  });
  t.after(() => env.cleanup());
  await tick();

  const toolSpans = findElements(env.el("journal"), (n) => n.classList.contains("tool"));
  assert.deepEqual(
    toolSpans.map((s) => s.textContent),
    ["Add Automation", "Reference Mix Match", "Compose Variations", "Export Delivery Pack", "Set Mixer Volume"],
  );
  assert.deepEqual(
    toolSpans.map((s) => s.title),
    [
      "fl_flp.flp_add_automation",
      "fl_mixer.match_reference",
      "fl_compose.compose_variations",
      "fl_flp.export_delivery_pack",
      "mixer_set_volume_db",
    ],
  );

  // Compact top undoable entry renders humanized Undo button label AND keeps 2-click armed FL Undo!
  const undoBtn = env.el("checkpoint");
  assert.equal(undoBtn.textContent, "Undo: Add Automation");
  assert.ok(undoBtn.title.includes("fl_flp.flp_add_automation"));
  undoBtn.click();
  assert.equal(undoBtn.textContent, "Confirm FL Undo");
  undoBtn.click();
  await tick();
  assert.deepEqual(env.toolCalls()[0], {
    name: "fl_rollback",
    arguments: { steps: 1, dry_run: false, allow_global_undo: true },
  });
});

test("63b. Auto-collapsed Patch Morph stays collapsed when empty and opens automatically when active snapshots exist", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "MorphCollapse" },
      bridge: { connected: true, status: "online" },
    },
  });
  t.after(() => env.cleanup());
  await tick();

  const details = env.el("morph-details");
  assert.equal(details.open, false, "Patch Morph must be auto-collapsed when no snapshots exist");
  assert.equal(env.el("morph-status").textContent, "No snapshots");

  // Push active snapshots -> auto-expands!
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    bridge: { connected: true, status: "online" },
    morph: { from: "warm", to: "bright", amount: 0.5, plugin: "Sytrus", index: 0, slot: -1, location: "channel" },
  });
  assert.equal(details.open, true, "Patch Morph must auto-expand when active snapshots arrive");
  assert.equal(env.el("morph-status").textContent, "Sytrus · Ready");

  // Push empty morph -> auto-collapses again cleanly!
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    bridge: { connected: true, status: "online" },
    morph: {},
  });
  assert.equal(details.open, false, "Patch Morph must collapse when snapshots clear");
});

test("64. Console 4.0 contextual badges, shortcuts legend, zero XSS sinks, and narrow-dock CSS integrity", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "Contextual" },
      ab_audio: { before_uri: "data:audio/wav;base64,UklGRg==", after_uri: "data:audio/wav;base64,UklGRh==" },
      takes: [
        { take_id: "tk1", label: "Hook 1", status: "pending" },
        { take_id: "tk2", label: "Hook 2", status: "pending" },
      ],
    },
  });
  t.after(() => env.cleanup());

  assert.equal(env.el("ab-count").hidden, false);
  assert.equal(env.el("ab-count").textContent, "A ↔ B");
  assert.equal(env.el("takes-count").hidden, false);
  assert.equal(env.el("takes-count").textContent, "2 pending");

  // Shortcuts legend mentions Space, Ctrl/Cmd+S, A/B, arrows, Esc.
  assert.ok(HTML_SOURCE.includes('id="shortcuts-panel"'));
  assert.ok(HTML_SOURCE.includes("<kbd>Space</kbd>"));
  assert.ok(HTML_SOURCE.includes("<kbd>Esc</kbd>"));

  // Strict security & offline invariants across HTML, CSS, JS.
  assert.doesNotMatch(JS_SOURCE, /\b(?:innerHTML|outerHTML|insertAdjacentHTML|document\.write)\b/);
  assert.doesNotMatch(HTML_SOURCE, /\s(?:src|href)=/i);
  assert.deepEqual(
    (HTML_SOURCE + CSS_SOURCE + JS_SOURCE).match(/https?:\/\/[^\s"']+/g) || [],
    ["http://www.w3.org/2000/svg"],
  );
  // Responsive narrow-dock stacking rules exist for all Console 4.0 grids.
  assert.match(CSS_SOURCE, /@media\s*\(max-width:\s*640px\)\{[^\n]*\.tab-panel\{grid-template-columns:1fr\}/);
  assert.match(CSS_SOURCE, /@media\s*\(max-width:\s*640px\)\{[^\n]*\.delivery-grid\{grid-template-columns:repeat\(2,minmax\(0,1fr\)\)\}/);
  assert.match(CSS_SOURCE, /@media\s*\(max-width:\s*460px\)\{[^\n]*\.delivery-grid\{grid-template-columns:1fr\}/);
});

test("65. Wave MP9.1: healthFromSelfTest reads setup_service._step() `name` key, hides empty energy chart, and uses producer copy", async (t) => {
  const env = createConsoleSandbox({
    initialState: {
      project: { name: "MP91Polish" },
      bridge: { connected: false, status: "offline" },
    },
    onToolCall: (params) => {
      if (
        params &&
        (params.name === "fl_setup" ||
          (params.name === "fl_project" && params.arguments && params.arguments.action === "setup"))
      ) {
        return {
          structuredContent: {
            ok: false,
            steps: [
              { name: "bridge_files", status: "pass", summary: "Up to date" },
              { name: "midi_wake", status: "pass", summary: "Active port fLMCP" },
              { name: "bridge_ping", status: "fail", summary: "Offline", details: { online: false, welcome_modal_open: true } },
            ],
          },
        };
      }
      return { structuredContent: { ok: true } };
    },
  });
  t.after(() => env.cleanup());
  await tick();

  // Empty energy chart wrapper hides cleanly while gauges remain intact; versions copy has no `.flmcp/versions` jargon.
  assert.equal(env.el("energy-chart-wrap").hidden, true, "Empty energy chart wrapper should be hidden");
  assert.ok(
    !serializeHtml(env.el("versions")).includes(".flmcp/versions"),
    "Empty versions copy must not expose internal .flmcp/versions path",
  );

  // Pushing real energy data reveals #energy-chart-wrap immediately.
  env.pushToolResult({
    resource_uri: CONSOLE_URI,
    energy: {
      sections: [{ name: "Drop", start_bar: 0, end_bar: 8 }],
      current: [{ bar: 0, lufs: -10 }, { bar: 8, lufs: -8 }],
    },
  });
  assert.equal(env.el("energy-chart-wrap").hidden, false, "Energy chart wrapper should show once data arrives");

  // Clicking Run Self-Test in iframe mode receives raw setup_service._step() `name`-keyed payload.
  env.el("btn-run-selftest").click();
  await tick();
  const checkHtml = serializeHtml(env.el("health-checks"));
  assert.ok(checkHtml.includes("Bridge &amp; Piano Roll Scripts"), "Must render human label for name='bridge_files'");
  assert.ok(checkHtml.includes("MIDI Wake Port"), "Must render human label for name='midi_wake'");
  assert.ok(checkHtml.includes("FL Studio Bridge"), "Must render human label for name='bridge_ping'");
  assert.ok(checkHtml.includes("FL Studio Modal Dialogs"), "Must surface welcome_modal_open from bridge_ping details");
  assert.ok(!checkHtml.includes(">check<"), "Must not fall back to generic 'check' label");
});
