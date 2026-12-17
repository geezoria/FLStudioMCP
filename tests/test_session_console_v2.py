"""Session Console 2.0: A/B audition, takes, background jobs, musical diff and the media CSP."""

from __future__ import annotations

import array
import base64
import io
import json
import math
import re
import shutil
import subprocess
import wave
from html.parser import HTMLParser

import pytest

from fl_studio_mcp import session_console as sc

_VOID = {"meta", "input", "br", "img", "hr", "link"}


class _TagChecker(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.attrs: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        self.attrs.append((tag, dict(attrs)))
        if tag not in _VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> with stack {self.stack[-3:]}")
        else:
            self.stack.pop()


def _check_html(html: str) -> _TagChecker:
    checker = _TagChecker()
    checker.feed(html)
    checker.close()
    assert not checker.errors, checker.errors
    assert not checker.stack, checker.stack
    return checker


def _state_json(html: str):
    match = re.search(r'<script type="application/json" id="flmcp-initial-state">(.*?)</script>', html, re.S)
    assert match
    return json.loads(match.group(1))


def _script(html: str) -> str:
    return html.rsplit("<script>", 1)[1].split("</script>", 1)[0]


def _write_wav(path, seconds: float, *, rate: int = 44100, channels: int = 2, freq: float = 220.0) -> None:
    frames = int(seconds * rate)
    samples = array.array("h")
    for i in range(frames):
        v = int(8000 * math.sin(2 * math.pi * freq * i / rate))
        samples.extend([v] * channels)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())


def _decode_uri(uri: str) -> bytes:
    prefix = "data:audio/wav;base64,"
    assert uri.startswith(prefix)
    return base64.b64decode(uri[len(prefix):])


@pytest.fixture(autouse=True)
def _clean_telemetry():
    sc.clear_telemetry()
    yield
    sc.clear_telemetry()


# --------------------------------------------------------------------------- CSP and constants


def test_csp_allows_inline_media_only():
    assert sc.CONSOLE_CSP.startswith("default-src 'none';")
    assert "media-src data: blob:" in sc.CONSOLE_CSP
    assert "img-src data:" in sc.CONSOLE_CSP
    assert "connect-src" not in sc.CONSOLE_CSP and "http" not in sc.CONSOLE_CSP
    assert sc.CONSOLE_CSP_META == f'<meta http-equiv="Content-Security-Policy" content="{sc.CONSOLE_CSP}">'
    html = sc.build_console_html()
    assert sc.CONSOLE_CSP_META in html
    assert html.count("Content-Security-Policy") == 1
    assert sc.CONSOLE_RESOURCE_META == {
        "ui": {"prefersBorder": True, "csp": {"connectDomains": [], "resourceDomains": []}},
    }
    resource = sc.console_resource()
    assert resource["_meta"] == sc.CONSOLE_RESOURCE_META
    resource["_meta"]["ui"]["csp"]["connectDomains"].append("https://evil.example")
    assert sc.CONSOLE_RESOURCE_META["ui"]["csp"]["connectDomains"] == []


def test_v2_tool_defaults_keep_v1_defaults_intact():
    assert sc.V2_DEFAULT_TOOLS == {
        "take_keep": "fl_take_keep", "take_discard": "fl_take_discard", "job_cancel": "fl_job_cancel",
    }
    assert sc.SYNC_DEFAULT_TOOLS == {
        "sync_reload": "project_sync_handoff", "sync_mark_reloaded": "project_sync_handoff",
    }
    assert sc.ALL_DEFAULT_TOOLS == {**sc.DEFAULT_TOOLS, **sc.V2_DEFAULT_TOOLS}
    assert set(sc.DEFAULT_TOOLS) == {"refresh", "diff", "rollback", "morph", "checkpoint_rollback"}
    html = sc.build_console_html()
    script = _script(html)
    assert sc.script_safe_json(sc.V2_DEFAULT_TOOLS) in script
    assert "__V2_TOOLS__" not in script
    assert sc.script_safe_json(sc.SYNC_DEFAULT_TOOLS) in script
    assert "__SYNC_TOOLS__" not in script
    for kind in ("take_keep", "take_discard", "job_cancel", "sync_reload", "sync_mark_reloaded"):
        assert f'callTool("{kind}"' in script
    # Overrides from the state still reach the page.
    tools = _state_json(sc.build_console_html({"tools": {"take_keep": "my_keep", "sync_reload": "my_sync"}}))["tools"]
    assert tools["take_keep"] == "my_keep" and tools["sync_reload"] == "my_sync"
    # Placeholder tokens in project state stay inert and never collide with JS token injection.
    tricky_name = "__SYNC_TOOLS__ __V2_TOOLS__ __PROTOCOL__ __CONSOLE_URI__"
    tricky_html = sc.build_console_html({"project": {"name": tricky_name}})
    assert _state_json(tricky_html)["project"]["name"] == tricky_name
    assert "__SYNC_TOOLS__" not in _script(tricky_html)


def test_v2_page_structure_and_accessibility():
    html = sc.build_console_html()
    checker = _check_html(html)
    by_id = {a["id"]: (tag, a) for tag, a in checker.attrs if "id" in a}
    ids = [a.get("id") for _, a in checker.attrs if a.get("id")]
    assert len(ids) == len(set(ids))
    for needed in ("ab-panel", "ab-play-a", "ab-play-b", "ab-toggle", "ab-badges", "ab-a", "ab-b",
                   "takes-panel", "takes", "jobs-panel", "jobs"):
        assert needed in by_id, needed
    for panel in ("ab-panel", "takes-panel", "jobs-panel"):
        assert "hidden" in by_id[panel][1]  # nothing to show until state arrives
        assert by_id[panel][1]["aria-label"]
    for button in ("ab-play-a", "ab-play-b", "ab-toggle"):
        assert by_id[button][0] == "button" and by_id[button][1]["aria-label"]
    assert by_id["ab-a"][0] == by_id["ab-b"][0] == "audio"
    assert "Play A (Before)" in html and "Play B (After)" in html and "Toggle A↔B" in html
    # Still self-contained: no static src/href, the only URL is the SVG namespace.
    for _, attrs in checker.attrs:
        assert "src" not in attrs and "href" not in attrs
    assert re.findall(r"https?://[^\s\"']+", html) == ["http://www.w3.org/2000/svg"]
    assert "innerHTML" not in html and "insertAdjacentHTML" not in html and "document.write" not in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_v2_script_is_valid_javascript(tmp_path):
    file = tmp_path / "console.js"
    file.write_text(_script(sc.build_console_html(_rich_state())), encoding="utf-8")
    proc = subprocess.run(["node", "--check", str(file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr


# --------------------------------------------------------------------------- record_ab_audio


def test_record_ab_audio_builds_capped_inline_wavs(tmp_path):
    before, after = tmp_path / "before.wav", tmp_path / "after.wav"
    _write_wav(before, 1.0)
    _write_wav(after, 1.0, freq=440.0)
    ab = sc.record_ab_audio(before, str(after), label="Mix v1 vs v2", before_lufs=-14.0, after_lufs=-12.5,
                            before_tp_db=-1.5, after_tp_db=-0.3)
    assert ab is not None
    for side in ("before", "after"):
        wav_bytes = _decode_uri(ab[f"{side}_uri"])
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getnframes() > 0
        assert len(wav_bytes) == ab[f"{side}_bytes"] <= 450_000
        assert ab[f"{side}_seconds"] == pytest.approx(1.0, abs=0.01)
        assert ab[f"{side}_truncated"] is False
    assert ab["before_name"] == "before.wav" and ab["after_name"] == "after.wav"
    assert ab["label"] == "Mix v1 vs v2"
    assert ab["lufs_delta"] == 1.5 and ab["tp_delta"] == 1.2
    assert sc.latest_telemetry() == {"ab_audio": ab}
    # The cached copy is independent of the returned one.
    ab["label"] = "changed"
    assert sc.latest_telemetry()["ab_audio"]["label"] == "Mix v1 vs v2"


def test_record_ab_audio_truncates_and_downmixes_to_the_cap(tmp_path):
    long_file = tmp_path / "long.wav"
    _write_wav(long_file, 6.0)
    ab = sc.record_ab_audio(None, long_file, max_sec=2.0, max_bytes=100_000)
    assert ab is not None and ab["before_uri"] is None
    wav_bytes = _decode_uri(ab["after_uri"])
    assert len(wav_bytes) <= 100_000
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getframerate() == 22050
    assert ab["after_seconds"] == pytest.approx(2.0, abs=0.01)
    assert ab["after_truncated"] is True
    assert ab["lufs_delta"] is None and ab["tp_delta"] is None
    # Whole page stays light: one ~100 kB clip, base64-encoded once.
    html = sc.build_console_html(sc.latest_telemetry())
    assert len(html) < 100_000 * 4 / 3 + 120_000
    _check_html(html)
    assert _state_json(html)["ab_audio"]["after_uri"] == ab["after_uri"]


def test_record_ab_audio_rejects_unusable_files_without_touching_the_cache(tmp_path):
    good = tmp_path / "good.wav"
    _write_wav(good, 0.5)
    bogus = tmp_path / "bogus.wav"
    bogus.write_bytes(b"not a wav file at all")
    assert sc.record_ab_audio() is None
    assert sc.record_ab_audio(tmp_path / "missing.wav", bogus) is None
    assert sc.latest_telemetry() == {}
    ab = sc.record_ab_audio(bogus, good, before_lufs=math.nan, after_lufs=-9.0, after_tp_db=True)  # type: ignore[arg-type]
    assert ab is not None
    assert ab["before_uri"] is None and ab["before_error"]
    assert ab["after_uri"].startswith("data:audio/wav;base64,")
    assert ab["before_lufs"] is None and ab["after_lufs"] == -9.0 and ab["after_tp_db"] is None
    # A failed pair later leaves the good one in place.
    assert sc.record_ab_audio(bogus, None) is None
    assert sc.latest_telemetry()["ab_audio"]["after_uri"] == ab["after_uri"]
    # Silly caps are clamped instead of raising.
    assert sc.record_ab_audio(good, None, max_sec=-1, max_bytes=math.inf) is not None  # type: ignore[arg-type]


# --------------------------------------------------------------------------- record_takes


def test_record_takes_normalizes_filters_and_clears(tmp_path):
    wav = tmp_path / "take.wav"
    _write_wav(wav, 0.5, channels=1)
    stored = sc.record_takes([
        {"take_id": "t1", "label": "Chorus lift", "kind": "pattern", "pattern_index": 3,
         "summary": "brighter hats", "audio_uri": "data:audio/wav;base64,AAAA"},
        {"take_id": "t1", "label": "duplicate"},
        {"id": 7, "status": "KEPT", "snapshot_name": "lead_b", "audio_uri": "https://evil.example/x.wav"},
        {"take_id": "t3", "audio_path": str(wav), "pattern_index": True},
        {"label": "no id"},
        "not a dict",
        {"take_id": "  "},
    ])
    assert [t["take_id"] for t in stored] == ["t1", "7", "t3"]
    t1, t7, t3 = stored
    assert t1 == {"take_id": "t1", "label": "Chorus lift", "kind": "pattern", "status": "pending",
                  "pattern_index": 3, "summary": "brighter hats", "audio_uri": "data:audio/wav;base64,AAAA"}
    assert t7 == {"take_id": "7", "label": "7", "kind": "take", "status": "kept", "snapshot_name": "lead_b"}
    assert "pattern_index" not in t3 and t3["audio_uri"].startswith("data:audio/wav;base64,")
    assert sc.latest_telemetry()["takes"] == stored
    stored[0]["status"] = "mutated"
    assert sc.latest_telemetry()["takes"][0]["status"] == "pending"

    many = sc.record_takes([{"take_id": f"x{i}"} for i in range(sc.MAX_TAKES + 10)])
    assert len(many) == sc.MAX_TAKES
    assert sc.record_takes([]) == []
    assert sc.latest_telemetry() == {"takes": []}
    with pytest.raises(ValueError):
        sc.record_takes("t1")  # type: ignore[arg-type]
    sc.clear_telemetry()
    assert sc.latest_telemetry() == {}


def test_clear_telemetry_drops_every_v2_key(tmp_path):
    wav = tmp_path / "a.wav"
    _write_wav(wav, 0.25)
    sc.record_meters({"integrated_lufs": -10.0})
    sc.record_ab_audio(wav, wav)
    sc.record_takes([{"take_id": "t"}])
    assert set(sc.latest_telemetry()) == {"meters", "ab_audio", "takes"}
    sc.clear_telemetry()
    assert sc.latest_telemetry() == {}


def test_hostile_v2_state_stays_inert():
    evil = "</script><img src=x onerror=alert(1)><!--"
    html = sc.build_console_html({
        "ab_audio": {"label": evil, "before_uri": "data:audio/wav;base64,AAAA", "after_name": evil},
        "takes": [{"take_id": evil, "label": evil, "summary": " x", "audio_uri": "data:audio/wav;base64,AA"}],
        "jobs": [{"job_id": "j", "label": evil, "status": "running", "progress": 0.5, "message": evil}],
    })
    assert "<img" not in html and "<!--" not in html
    assert html.count("</script>") == 2
    assert " " not in html
    decoded = _state_json(html)
    assert decoded["takes"][0]["label"] == evil and decoded["jobs"][0]["message"] == evil
    assert "innerHTML" not in html


# --------------------------------------------------------------------------- JS behaviour


_HARNESS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const replies = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const stateMatch = html.match(/<script type="application\/json" id="flmcp-initial-state">([\s\S]*?)<\/script>/);
const script = html.slice(html.lastIndexOf("<script>") + 8, html.lastIndexOf("</script>"));
const posted = [];
const elements = {};
const msgListeners = [];
const keyListeners = [];
function makeEl(tag) {
  const el = {
    tag, className: "", textContent: "", title: "", value: "0", disabled: false, hidden: false,
    dataset: {}, style: {}, children: [], listeners: {}, attrs: {},
    classList: { set: new Set(), add(c) { this.set.add(c); }, remove(c) { this.set.delete(c); } },
    setAttribute(n, v) { this.attrs[n] = String(v); },
    removeAttribute(n) { delete this.attrs[n]; if (n === "src") this.src = ""; },
    focus() { document.activeElement = this; },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren() { this.children = []; },
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    fire(ev) { (this.listeners[ev] || []).forEach(fn => fn({ type: ev })); },
  };
  if (tag === "audio") Object.assign(el, {
    paused: true, ended: false, currentTime: 0, duration: 12, src: "", loads: 0,
    play() { this.paused = false; this.fire("play"); return Promise.resolve(); },
    pause() { if (!this.paused) { this.paused = true; this.fire("pause"); } },
    load() { this.loads++; },
  });
  return el;
}
global.document = {
  body: makeEl("body"),
  documentElement: { scrollHeight: 400 },
  activeElement: null,
  getElementById(id) {
    if (id === "flmcp-initial-state") return { textContent: stateMatch[1] };
    return elements[id] || (elements[id] = makeEl(id === "ab-a" || id === "ab-b" ? "audio" : "div"));
  },
  createElement(tag) { return makeEl(tag); },
  createElementNS(_ns, tag) { return makeEl(tag); },
};
function replyFor(params) {
  let key = params.name, args = params.arguments || {};
  if (args.action && args.args) { key = args.action; args = args.args; }
  let r = replies[key];
  if (Array.isArray(r)) r = r.length ? r.shift() : {};
  r = JSON.parse(JSON.stringify(r || {}));
  if (key === "project_version_diff" || key === "version_diff") {
    r.version_a = args.version_a; r.version_b = args.version_b;
  }
  return r;
}
const parentObj = {
  postMessage(msg) {
    posted.push(msg);
    if (msg.id != null) {
      const sc = msg.method === "tools/call" ? replyFor(msg.params) : {};
      const reply = { jsonrpc: "2.0", id: msg.id, result: { structuredContent: sc } };
      Promise.resolve().then(() => msgListeners.forEach(fn => fn({ source: parentObj, data: reply })));
    }
  },
};
global.window = {
  parent: parentObj,
  addEventListener(ev, fn) {
    if (ev === "message") msgListeners.push(fn);
    if (ev === "keydown") keyListeners.push(fn);
  },
};
eval(script);
function texts(el, out) {
  out = out || [];
  if (!el.children.length && el.textContent !== "") out.push(el.textContent);
  el.children.forEach(c => texts(c, out));
  return out;
}
function push(structuredContent) {
  const data = { jsonrpc: "2.0", method: "ui/notifications/tool-result", params: { structuredContent } };
  msgListeners.forEach(fn => fn({ source: parentObj, data }));
}
const key = (k, extra) => keyListeners.forEach(fn => fn(Object.assign({ key: k, target: { tagName: "BODY" } }, extra || {})));
const tick = () => new Promise(r => setImmediate(() => setImmediate(r)));
const calls = () => posted.filter(m => m.method === "tools/call").map(m => m.params);
const takeRows = () => elements["takes"].children;
const buttons = el => el.children.filter(c => c.tag === "button");
const audioIn = el => el.children.filter(c => c.tag === "audio");
const A = () => elements["ab-a"], B = () => elements["ab-b"];
(async () => {
  await new Promise(r => setImmediate(r));
  posted.length = 0;
  const out = {};

  // ---- A/B ----
  out.ab = {
    hidden: elements["ab-panel"].hidden, srcA: A().src, srcB: B().src,
    label: elements["ab-label"].textContent, badges: texts(elements["ab-badges"]),
    toggleDisabled: elements["ab-toggle"].disabled,
  };
  elements["ab-play-a"].listeners.click[0]();
  out.ab.afterPlayA = { a: !A().paused, b: !B().paused, label: elements["ab-play-a"].textContent,
                        pressed: elements["ab-play-a"].attrs["aria-pressed"] };
  A().currentTime = 7.5;
  elements["ab-toggle"].listeners.click[0]();
  out.ab.afterToggle = { a: !A().paused, b: !B().paused, bTime: B().currentTime,
                         pressedB: elements["ab-play-b"].attrs["aria-pressed"],
                         pressedA: elements["ab-play-a"].attrs["aria-pressed"] };
  B().currentTime = 9.25;
  key("a");
  out.ab.afterKeyA = { a: !A().paused, b: !B().paused, aTime: A().currentTime };
  A().currentTime = 20;  // past B's 12 s: B starts just before its end
  key("b", { target: { tagName: "INPUT" } });
  key("b", { ctrlKey: true });
  out.ab.ignoredKeys = { a: !A().paused, b: !B().paused };
  key("B");
  out.ab.afterKeyB = { a: !A().paused, b: !B().paused, bTime: B().currentTime };
  key("b");
  out.ab.pausedB = { a: !A().paused, b: !B().paused, label: elements["ab-play-b"].textContent };
  out.ab.callsSoFar = calls().length;

  // ---- takes ----
  out.takes = {
    hidden: elements["takes-panel"].hidden,
    rows: takeRows().map(r => texts(r)),
    audio: takeRows().map(r => audioIn(r).map(a => a.src)),
  };
  const firstAudio = audioIn(takeRows()[0])[0];
  buttons(takeRows()[0])[0].listeners.click[0]();  // Keep t1
  await tick();
  out.takes.keepCall = calls().slice(-1)[0];
  out.takes.keepToast = elements["toast"].textContent;
  out.takes.afterKeep = texts(takeRows()[0]);
  out.takes.previewReused = audioIn(takeRows()[0])[0] === firstAudio;
  const discard = () => buttons(takeRows()[1])[1];
  discard().focus();
  discard().listeners.click[0]();  // arm
  out.takes.armed = { text: discard().textContent, label: discard().attrs["aria-label"],
                      focused: document.activeElement === discard() };
  key("Escape");
  out.takes.disarmed = { text: discard().textContent, label: discard().attrs["aria-label"] };
  const beforeDiscard = calls().length;
  discard().listeners.click[0]();
  discard().listeners.click[0]();  // confirm
  await tick();
  out.takes.discardCalls = calls().slice(beforeDiscard);
  out.takes.discardToast = elements["toast"].textContent;
  out.takes.afterDiscard = texts(takeRows()[1]);

  // ---- jobs ----
  out.jobs = {
    hidden: elements["jobs-panel"].hidden,
    rows: elements["jobs"].children.map(r => texts(r)),
    widths: elements["jobs"].children.map(r => r.children.filter(c => c.className === "bar")[0].children[0].style.width),
    valuenow: elements["jobs"].children.map(r => r.children.filter(c => c.className === "bar")[0].attrs["aria-valuenow"] || null),
    cancelButtons: elements["jobs"].children.map(r => buttons(r).length),
  };
  buttons(elements["jobs"].children[0])[0].listeners.click[0]();
  await tick();
  out.jobs.cancelCall = calls().slice(-1)[0];
  out.jobs.cancelToast = elements["toast"].textContent;
  out.jobs.afterCancel = texts(elements["jobs"].children[0]);

  // ---- rich diff ----
  const diffBtn = () => buttons(elements["versions"].children[0])[0];
  const diffs = [];
  for (let i = 0; i < 4; i++) {
    diffBtn().listeners.click[0]();
    await tick();
    diffs.push(texts(elements["diff-view"]));
  }
  out.diffs = diffs;

  // ---- console push updates; foreign push ignored ----
  push({ takes: [{ take_id: "zz", label: "Foreign", status: "pending" }], jobs: [] });
  out.foreignIgnored = takeRows().length === 3 && elements["jobs"].children.length === 3;
  const loadsBefore = B().loads;
  push({ resource_uri: "ui://flmcp/session-console", ab_audio: { before_uri: "data:audio/wav;base64,QQ==", after_uri: "https://evil.example/b.wav" },
         jobs: [], takes: [] });
  out.afterPush = {
    srcA: A().src, srcB: B().src, bReloaded: B().loads > loadsBefore, toggleDisabled: elements["ab-toggle"].disabled,
    playBDisabled: elements["ab-play-b"].disabled, takesHidden: elements["takes-panel"].hidden,
    jobsHidden: elements["jobs-panel"].hidden, aPaused: A().paused,
  };
  key("b");
  out.afterPush.bKeyIgnored = B().paused;
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


def _rich_state(**overrides):
    state = {
        "project": {"name": "Track", "path": "/tmp/Track.flp"},
        "versions": [{"id": "v0002", "parent": "v0001", "label": "Drop", "current": False}],
        "ab_audio": {"label": "Glue comp", "before_uri": "data:audio/wav;base64,UklGRg==",
                     "after_uri": "data:audio/wav;base64,UklGRh==", "before_name": "v1.wav",
                     "after_name": "v2.wav", "before_lufs": -14.0, "after_lufs": -12.5,
                     "before_tp_db": -1.5, "after_tp_db": -0.3},
        "takes": [
            {"take_id": "t1", "label": "Take 1", "kind": "pattern", "pattern_index": 3,
             "summary": "busier hats", "audio_uri": "data:audio/wav;base64,AAAA", "status": "pending"},
            {"take_id": "t2", "label": "<b>Take 2</b>", "kind": "variation", "snapshot_name": "lead_b",
             "audio_uri": "https://evil.example/x.wav"},
            {"take_id": "t3", "label": "Take 3", "status": "kept"},
        ],
        "jobs": [
            {"job_id": "j1", "kind": "stems", "label": "Separate stems", "status": "running",
             "progress": 0.42, "message": "Separating drums"},
            {"job_id": "j2", "kind": "render", "label": "Render", "status": "completed", "progress": 1.0,
             "message": "Done"},
            {"job_id": "j3", "label": "Queued thing", "status": "queued", "progress": 57},
        ],
    }
    state.update(overrides)
    return state


_RICH_DIFF = {
    "ok": True, "identical": False, "byte_identical": False, "musically_identical": False,
    "unclassified_binary_changes": False, "changed_event_ids": [212],
    "metadata": {}, "channels": {"added": [], "removed": [], "changed": []},
    "patterns": {"added": [], "removed": [], "changed": []},
    "mixer_tracks": {"added": [], "removed": [], "changed": []}, "arrangements": [],
    "time_signature": {"changed": True, "before": [4, 4], "after": [7, 8], "markers_before": [],
                       "markers_after": [{"arrangement": 0, "position_ticks": 1920, "name": None,
                                          "numerator": 7, "denominator": 8}]},
    "pattern_notes": [{"index": 1, "notes_before": 16, "notes_after": 17, "added_count": 2,
                       "removed_count": 1, "changed_count": 1, "reordered": False}],
    "mixer_fx_slots": [{"index": 1, "name": "Drums",
                        "before": [{"slot": 0, "plugin": "Fruity Limiter"}],
                        "after": [{"slot": 0, "plugin": "Maximus"}, {"slot": 2, "plugin": "<img src=x>"}],
                        "slots_added": [2], "slots_removed": [], "plugins_changed": [0], "states_changed": []}],
    "mixer_params_changed": True,
    "automation_envelopes": {"added": [{"channel": 5, "name": "Cutoff"}], "removed": [],
                             "changed": [{"channel": 7, "name_before": "Vol", "name_after": "Vol",
                                          "point_count": {"before": 4, "after": 6}, "values_changed": True,
                                          "curve_changed": False, "header_or_tail_changed": False}]},
}
_BINARY_DIFF = {
    "ok": True, "identical": False, "byte_identical": False, "musically_identical": True,
    "unclassified_binary_changes": True, "changed_event_ids": [212, 213], "metadata": {},
    "channels": {"added": [], "removed": [], "changed": []}, "patterns": {"added": [], "removed": [], "changed": []},
    "mixer_tracks": {"added": [], "removed": [], "changed": []}, "arrangements": [],
    "time_signature": {"changed": False}, "pattern_notes": [], "mixer_fx_slots": [], "mixer_params_changed": False,
    "automation_envelopes": {"added": [], "removed": [], "changed": []},
}
_IDENTICAL_DIFF = {"ok": True, "identical": True, "byte_identical": True, "musically_identical": True}
# Legacy reply (no rich keys): rendered exactly as before.
_LEGACY_DIFF = {"ok": True, "identical": False, "metadata": {"tempo": {"before": 120, "after": 121}},
                "channels": {"added": [], "removed": [], "changed": []}}


def _run_harness(tmp_path, state, replies):
    harness = tmp_path / "harness.js"
    harness.write_text(_HARNESS, encoding="utf-8")
    page = tmp_path / "page.html"
    page.write_text(sc.build_console_html(state), encoding="utf-8")
    reply_file = tmp_path / "replies.json"
    reply_file.write_text(json.dumps(replies), encoding="utf-8")
    proc = subprocess.run(["node", str(harness), str(page), str(reply_file)], capture_output=True, text=True,
                          timeout=30, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _replies(diff="project_version_diff", keep="fl_take_keep", discard="fl_take_discard", cancel="fl_job_cancel"):
    """Host replies keyed by the tool name (flat) or the router action (compact)."""
    return {
        diff: [_RICH_DIFF, _BINARY_DIFF, _IDENTICAL_DIFF, _LEGACY_DIFF],
        keep: {"ok": True, "take_id": "t1"},
        discard: {"ok": True, "take_id": "t2"},
        cancel: {"ok": True, "job_id": "j1", "status": "running", "message": "Cancelling…"},
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_v2_console_behaviour_flat_tools(tmp_path):
    out = _run_harness(tmp_path, _rich_state(), _replies())

    ab = out["ab"]
    assert ab["hidden"] is False and ab["toggleDisabled"] is False
    assert ab["srcA"] == "data:audio/wav;base64,UklGRg==" and ab["srcB"] == "data:audio/wav;base64,UklGRh=="
    assert ab["label"] == "Glue comp · v1.wav → v2.wav"
    assert ab["badges"] == ["A -14.0 LUFS", "B -12.5 LUFS", "ΔLUFS +1.5", "A TP -1.5 dBTP", "B TP -0.3 dBTP",
                            "ΔTP +1.2 dB"]
    assert ab["afterPlayA"] == {"a": True, "b": False, "label": "Pause A (Before)", "pressed": "true"}
    # Toggle switches to B at A's position.
    assert ab["afterToggle"] == {"a": False, "b": True, "bTime": 7.5, "pressedB": "true", "pressedA": "false"}
    assert ab["afterKeyA"] == {"a": True, "b": False, "aTime": 9.25}
    assert ab["ignoredKeys"] == {"a": True, "b": False}
    assert ab["afterKeyB"]["b"] is True and ab["afterKeyB"]["a"] is False
    assert ab["afterKeyB"]["bTime"] == pytest.approx(11.95)  # clamped to B's duration
    assert ab["pausedB"] == {"a": False, "b": False, "label": "Play B (After)"}
    assert ab["callsSoFar"] == 0  # auditioning never calls a tool

    takes = out["takes"]
    assert takes["hidden"] is False
    assert takes["rows"][0] == ["Take 1", "pattern · pattern 3 — busier hats", "Keep", "Discard"]
    assert takes["rows"][1] == ["<b>Take 2</b>", "variation · snapshot lead_b", "Keep", "Discard"]
    assert takes["rows"][2] == ["Take 3", "kept"]
    # Only inline data URIs are loaded: the https preview is dropped.
    assert takes["audio"] == [["data:audio/wav;base64,AAAA"], [], []]
    assert takes["keepCall"] == {"name": "fl_take_keep", "arguments": {"take_id": "t1"}}
    assert takes["keepToast"] == "Kept Take 1"
    assert takes["afterKeep"] == ["Take 1", "pattern · pattern 3 — busier hats", "kept"]
    assert takes["previewReused"] is True
    assert takes["armed"] == {"text": "Confirm?", "label": "Confirm Discard <b>Take 2</b>", "focused": True}
    assert takes["disarmed"] == {"text": "Discard", "label": "Discard <b>Take 2</b>"}
    assert takes["discardCalls"] == [{"name": "fl_take_discard", "arguments": {"take_id": "t2"}}]
    assert takes["discardToast"] == "Discarded <b>Take 2</b>"
    assert takes["afterDiscard"] == ["<b>Take 2</b>", "variation · snapshot lead_b", "discarded"]

    jobs = out["jobs"]
    assert jobs["hidden"] is False
    assert jobs["rows"] == [
        ["Separate stems · stems", "running 42%", "Cancel", "Separating drums"],
        ["Render · render", "completed", "Done"],
        ["Queued thing", "queued 57%", "Cancel"],
    ]
    assert jobs["widths"] == ["42%", "100%", "57%"]
    assert jobs["valuenow"] == ["42", "100", "57"]
    assert jobs["cancelButtons"] == [1, 0, 1]
    assert jobs["cancelCall"] == {"name": "fl_job_cancel", "arguments": {"job_id": "j1"}}
    assert jobs["cancelToast"] == "Cancel requested for Separate stems"
    assert jobs["afterCancel"] == ["Separate stems · stems", "running 42% · cancelling", "Cancel", "Cancelling…"]

    rich, binary, identical, legacy = out["diffs"]
    assert rich == [
        "v0001 → v0002", "Musical Changes",
        "Time signature", "Project", "4/4 → 7/8", "Markers", "0 → 1 meter markers (7/8 @ tick 1920)",
        "Pattern notes", "Pattern 1", "+2 added, −1 removed, ~1 changed (16 → 17 notes)",
        "Mixer FX slots", "Insert 1", "Drums: slot 2 added (<img src=x>), slot 0: Fruity Limiter → Maximus",
        "Mixer params", "levels, routing or track settings changed",
        "Automation", "Added", "Cutoff", "Changed", "Vol (4 → 6 points, values)",
    ]
    assert binary == ["v0001 → v0002", "Binary-Only Changes", "Binary-only", "Events",
                      "FLP event ids 212, 213 differ; no musical field explains them"]
    assert identical == ["v0001 → v0002", "Identical"]
    assert legacy == ["v0001 → v0002", "Tempo", "120 → 121 (+1 BPM)"]

    assert out["foreignIgnored"] is True
    assert out["afterPush"] == {
        "srcA": "data:audio/wav;base64,QQ==", "srcB": "", "bReloaded": True, "toggleDisabled": True,
        "playBDisabled": True, "takesHidden": True, "jobsHidden": True, "aPaused": True,
        "bKeyIgnored": True,
    }


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_v2_console_routes_through_compact_routers_and_overrides(tmp_path):
    state = _rich_state(
        tools={"diff": "fl_project", "take_keep": "fl_project", "take_discard": "fl_project",
               "job_cancel": "fl_jobs"},
        tool_actions={"diff": "version_diff", "take_keep": "take_keep", "take_discard": "take_discard",
                      "job_cancel": "cancel"},
    )
    replies = _replies(diff="version_diff", keep="take_keep", discard="take_discard", cancel="cancel")
    out = _run_harness(tmp_path, state, replies)
    assert out["takes"]["keepCall"] == {"name": "fl_project",
                                        "arguments": {"action": "take_keep", "args": {"take_id": "t1"}}}
    assert out["takes"]["discardCalls"] == [{"name": "fl_project",
                                             "arguments": {"action": "take_discard", "args": {"take_id": "t2"}}}]
    assert out["jobs"]["cancelCall"] == {"name": "fl_jobs", "arguments": {"action": "cancel", "args": {"job_id": "j1"}}}
    assert out["diffs"][0][:2] == ["v0001 → v0002", "Musical Changes"]


# --------------------------------------------------------------------------- R4 regressions


@pytest.mark.parametrize("uri", [
    "data:audio/wav;base64,AAAA",
    "data:audio/x-wav;base64, UklGRg==\n",
    "data:audio/L16;base64,AA==",
    "data:audio/mpeg;base64,/+MYxAA=",
    "blob:null/550e8400-e29b-41d4-a716-446655440000",
    "blob:https://app.local/1234",
])
def test_audio_uri_accepts_valid_inline_and_blob_uris(uri):
    assert sc._ab_audio_uri(uri) == uri
    assert sc._take_audio_uri({"audio_uri": uri}) == uri


@pytest.mark.parametrize("bad_uri", [
    "",
    None,
    123,
    "blob:",
    "blob:   ",
    "blob:has space",
    "data:audio/",
    "data:audio/;base64,AAAA",
    "data:audio/wav;base64,",
    "data:audio/wav;base64,   ",
    "data:audio/wav,AAAA",
    "data:audio/wav;base64,<script>alert(1)</script>",
    "data:text/html;base64,AAAA",
    "https://evil.example/a.wav",
    "javascript:alert(1)",
])
def test_audio_uri_rejects_malformed_or_external_uris(bad_uri):
    assert sc._ab_audio_uri(bad_uri) is None
    assert sc._take_audio_uri({"audio_uri": bad_uri}) is None


def test_r4_python_uri_sanitization_and_take_status_normalization():
    stored = sc.record_takes([
        {"take_id": "t1", "status": "unknown_state", "audio_uri": "blob:"},
        {"take_id": "t2", "status": "DISCARDED", "audio_uri": "data:audio/wav;base64,"},
        {"take_id": "t3", "status": "kept", "audio_uri": "blob:null/abc-123"},
    ])
    assert [t["status"] for t in stored] == ["pending", "discarded", "kept"]
    assert "audio_uri" not in stored[0]
    assert "audio_uri" not in stored[1]
    assert stored[2]["audio_uri"] == "blob:null/abc-123"

    html = sc.build_console_html({
        "ab_audio": {"before_uri": "blob:", "after_uri": "data:audio/wav;base64,AAAA"},
        "takes": [{"take_id": "t1", "audio_uri": "data:audio/;base64,AAAA"}],
    })
    decoded = _state_json(html)
    assert decoded["ab_audio"]["before_uri"] is None
    assert decoded["ab_audio"]["after_uri"] == "data:audio/wav;base64,AAAA"
    assert "audio_uri" not in decoded["takes"][0]

    script = _script(html)
    assert script.index("var RICH_DIFF_KEYS") < script.index("function renderDiff(")


_R4_HARNESS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const replies = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const stateMatch = html.match(/<script type="application\/json" id="flmcp-initial-state">([\s\S]*?)<\/script>/);
const script = html.slice(html.lastIndexOf("<script>") + 8, html.lastIndexOf("</script>"));
const posted = [];
const elements = {};
const msgListeners = [];
const keyListeners = [];
function makeEl(tag) {
  const el = {
    tag, className: "", textContent: "", title: "", value: "0", disabled: false, hidden: false,
    dataset: {}, style: {}, children: [], listeners: {}, attrs: {},
    classList: { set: new Set(), add(c) { this.set.add(c); }, remove(c) { this.set.delete(c); } },
    setAttribute(n, v) { this.attrs[n] = String(v); },
    removeAttribute(n) { delete this.attrs[n]; if (n === "src") this.src = ""; },
    focus() { document.activeElement = this; },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren() { this.children = []; },
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
    removeEventListener(ev, fn) {
      if (!this.listeners[ev]) return;
      this.listeners[ev] = this.listeners[ev].filter(f => f !== fn);
    },
    fire(ev) { (this.listeners[ev] || []).slice().forEach(fn => fn({ type: ev })); },
  };
  if (tag === "audio") Object.assign(el, {
    paused: true, ended: false, currentTime: 0, duration: 12, readyState: 4, src: "", loads: 0,
    play() { this.paused = false; this.ended = false; this.fire("play"); return Promise.resolve(); },
    pause() { if (!this.paused) { this.paused = true; this.fire("pause"); } },
    load() { this.loads++; },
  });
  return el;
}
global.document = {
  body: makeEl("body"),
  documentElement: { scrollHeight: 400 },
  activeElement: null,
  getElementById(id) {
    if (id === "flmcp-initial-state") return { textContent: stateMatch[1] };
    return elements[id] || (elements[id] = makeEl(id === "ab-a" || id === "ab-b" ? "audio" : "div"));
  },
  createElement(tag) { return makeEl(tag); },
  createElementNS(_ns, tag) { return makeEl(tag); },
};
function replyFor(params) {
  let key = params.name, args = params.arguments || {};
  if (args.action && args.args) { key = args.action; args = args.args; }
  let r = replies[key];
  if (Array.isArray(r)) r = r.length ? r.shift() : {};
  r = JSON.parse(JSON.stringify(r || {}));
  if (key === "project_version_diff" || key === "version_diff") {
    r.version_a = args.version_a; r.version_b = args.version_b;
  }
  return r;
}
const parentObj = {
  postMessage(msg) {
    posted.push(msg);
    if (msg.id != null) {
      const sc = msg.method === "tools/call" ? replyFor(msg.params) : {};
      const reply = { jsonrpc: "2.0", id: msg.id, result: { structuredContent: sc } };
      Promise.resolve().then(() => msgListeners.forEach(fn => fn({ source: parentObj, data: reply })));
    }
  },
};
global.window = {
  parent: parentObj,
  addEventListener(ev, fn) {
    if (ev === "message") msgListeners.push(fn);
    if (ev === "keydown") keyListeners.push(fn);
  },
};
eval(script);
function texts(el, out) {
  out = out || [];
  if (!el.children.length && el.textContent !== "") out.push(el.textContent);
  el.children.forEach(c => texts(c, out));
  return out;
}
function push(structuredContent) {
  const data = { jsonrpc: "2.0", method: "ui/notifications/tool-result", params: { structuredContent } };
  msgListeners.forEach(fn => fn({ source: parentObj, data }));
}
const key = (k, extra) => keyListeners.forEach(fn => fn(Object.assign({ key: k, target: { tagName: "BODY" } }, extra || {})));
const tick = () => new Promise(r => setImmediate(() => setImmediate(r)));
const takeRows = () => elements["takes"].children;
const buttons = el => el.children.filter(c => c.tag === "button");
const audioIn = el => el.children.filter(c => c.tag === "audio");
const A = () => elements["ab-a"], B = () => elements["ab-b"];
(async () => {
  await new Promise(r => setImmediate(r));
  posted.length = 0;
  const out = {};

  // ---- R4-H14: fl_job_cancel ok=false still refreshes jobs & shows reason toast ----
  buttons(elements["jobs"].children[0])[0].listeners.click[0](); // j1 -> ok=false with data.jobs
  await tick();
  out.h14JobsArray = {
    toast: elements["toast"].textContent,
    isErr: elements["toast"].className.includes("err"),
    row0: texts(elements["jobs"].children[0]),
    cancelButtons0: buttons(elements["jobs"].children[0]).length,
  };
  buttons(elements["jobs"].children[1])[0].listeners.click[0](); // j2 -> ok=false with data.job
  await tick();
  out.h14SingleJob = {
    toast: elements["toast"].textContent,
    isErr: elements["toast"].className.includes("err"),
    row1: texts(elements["jobs"].children[1]),
    cancelButtons1: buttons(elements["jobs"].children[1]).length,
  };

  // ---- R4-H15: take_keep / take_discard fl_applied === false warning toast ----
  buttons(takeRows()[0])[0].listeners.click[0](); // keep t1 (hint provided)
  await tick();
  out.h15KeepHint = { toast: elements["toast"].textContent, isErr: elements["toast"].className.includes("err") };
  buttons(takeRows()[1])[0].listeners.click[0](); // keep t2 (fallback text)
  await tick();
  out.h15KeepFallback = { toast: elements["toast"].textContent, isErr: elements["toast"].className.includes("err") };
  buttons(takeRows()[2])[1].listeners.click[0](); // arm discard t3
  buttons(takeRows()[2])[1].listeners.click[0](); // confirm discard t3 (fl_applied=false, fallback)
  await tick();
  out.h15DiscardFallback = { toast: elements["toast"].textContent, isErr: elements["toast"].className.includes("err") };

  // ---- R4-M10: ended -> 0, readyState < 1 one-shot seek, mutual pause, key repeat ----
  // Start A, then mark A ended at 12s, toggle to B -> B seeks to 0 (not 11.95).
  elements["ab-play-a"].listeners.click[0]();
  A().currentTime = 12;
  A().ended = true;
  A().paused = true;
  B().currentTime = 5;
  elements["ab-toggle"].listeners.click[0]();
  out.m10EndedToZero = { bPlaying: !B().paused, bTime: B().currentTime };

  // Defer seek when readyState < 1 (one-shot loadedmetadata).
  B().currentTime = 6.25;
  A().readyState = 0;
  A().duration = NaN;
  A().currentTime = 0;
  elements["ab-toggle"].listeners.click[0]();
  const timeBeforeMeta = A().currentTime;
  A().readyState = 1;
  A().duration = 12;
  A().fire("loadedmetadata");
  const timeAfterMeta = A().currentTime;
  A().currentTime = 8.5;
  A().fire("loadedmetadata"); // must be one-shot: must not re-seek to 6.25
  out.m10ReadyStateSeek = { before: timeBeforeMeta, after: timeAfterMeta, afterSecondMeta: A().currentTime };

  // Key repeat ignored for 'a'/'b'.
  const playingBeforeRepeat = !A().paused;
  key("a", { repeat: true });
  out.m10RepeatIgnored = (!A().paused) === playingBeforeRepeat;

  // Mutually pause A/B <-> takes and take <-> take.
  const t1Audio = audioIn(takeRows()[0])[0];
  const t2Audio = audioIn(takeRows()[1])[0];
  t1Audio.play();
  out.m10TakePausesAB = { aPaused: A().paused, bPaused: B().paused, t1Playing: !t1Audio.paused,
                          playALabel: elements["ab-play-a"].textContent };
  t2Audio.play();
  out.m10TakePausesOtherTake = { t1Paused: t1Audio.paused, t2Playing: !t2Audio.paused };
  elements["ab-play-a"].listeners.click[0]();
  out.m10ABPausesTakes = { aPlaying: !A().paused, t1Paused: t1Audio.paused, t2Paused: t2Audio.paused };

  // ---- R4-H16: detached <audio> take previews paused and unloaded ----
  t1Audio.play();
  const t1LoadsBefore = t1Audio.loads;
  // Replace t1 audio_uri -> old t1Audio must be paused, src cleared, load() called.
  push({
    resource_uri: "ui://flmcp/session-console",
    ab_audio: { before_uri: "data:audio/wav;base64,UklGRg==", after_uri: "data:audio/wav;base64,UklGRh==" },
    takes: [
      { take_id: "t1", label: "Take 1", audio_uri: "data:audio/wav;base64,BBBB", status: "pending" },
      { take_id: "t2", label: "Take 2", audio_uri: "data:audio/wav;base64,CCCC", status: "unknown_bogus" },
    ],
    energy: { sections: [{ name: "Drop", start_bar: 0, end_bar: 4 }], current: [{ bar: 0, lufs: -10 }, { bar: 4, lufs: -10 }] },
    meters: { lufs_integrated: -10.0, true_peak_db: -1.2, correlation: 0.7 },
    morph: { from: "a", to: "b", amount: 0.5, plugin: "Sytrus" },
    jobs: [],
  });
  out.h16Replaced = {
    oldPaused: t1Audio.paused, oldSrc: t1Audio.src, oldReloaded: t1Audio.loads > t1LoadsBefore,
    newSrc: audioIn(takeRows()[0])[0].src,
  };
  // R4-L3: unknown take status normalized to "pending" (Keep + Discard buttons shown).
  out.l3UnknownStatus = { row1Buttons: buttons(takeRows()[1]).map(b => b.textContent) };

  // Play replaced t1 audio, then delete it by removing t1 from takes.
  const t1New = audioIn(takeRows()[0])[0];
  t1New.play();
  const t1NewLoadsBefore = t1New.loads;
  push({
    resource_uri: "ui://flmcp/session-console",
    ab_audio: { before_uri: "data:audio/wav;base64,UklGRg==", after_uri: "data:audio/wav;base64,UklGRh==" },
    takes: [{ take_id: "t2", label: "Take 2", audio_uri: "data:audio/wav;base64,CCCC", status: "pending" }],
    energy: { sections: [{ name: "Drop", start_bar: 0, end_bar: 4 }], current: [{ bar: 0, lufs: -10 }, { bar: 4, lufs: -10 }] },
    meters: { lufs_integrated: -10.0, true_peak_db: -1.2, correlation: 0.7 },
    morph: { from: "a", to: "b", amount: 0.5, plugin: "Sytrus" },
    jobs: [],
  });
  out.h16Deleted = { paused: t1New.paused, src: t1New.src, reloaded: t1New.loads > t1NewLoadsBefore };

  // ---- R4-M11: rich diff mixer_routing, automation_links & same-count markers_changed ----
  const diffBtn = () => buttons(elements["versions"].children[0])[0];
  diffBtn().listeners.click[0]();
  await tick();
  out.m11FullDiff = texts(elements["diff-view"]);
  diffBtn().listeners.click[0]();
  await tick();
  out.m11RoutingOnly = texts(elements["diff-view"]);
  diffBtn().listeners.click[0]();
  await tick();
  out.m11LinksOnly = texts(elements["diff-view"]);

  // ---- R4-L3: document.activeElement without dataset in renderVersions ----
  document.activeElement = { tag: "svg" };
  let activeElThrew = false;
  try {
    push({ resource_uri: "ui://flmcp/session-console", versions: [{ id: "v0002", parent: "v0001", label: "Drop" }] });
  } catch (e) {
    activeElThrew = true;
  }
  out.l3NoDatasetSafe = !activeElThrew;

  // ---- R4-M12: Escape disarms FIRST without closing diff; 2nd Escape closes diff ----
  const rbBtn = () => buttons(elements["versions"].children[0])[1];
  rbBtn().listeners.click[0](); // arm Rollback while diff-view is open
  const armedBeforeEsc = rbBtn().textContent;
  key("Escape");
  const afterFirstEsc = { rbText: rbBtn().textContent, diffHidden: elements["diff-view"].hidden };
  key("Escape");
  const afterSecondEsc = { diffHidden: elements["diff-view"].hidden };
  out.m12Escape = { armedBeforeEsc, afterFirstEsc, afterSecondEsc };

  // ---- R4-M12: full console refresh clears absent optional telemetry keys ----
  // Repopulate all optional panels first, start playback, then push minimal console refresh.
  push({
    resource_uri: "ui://flmcp/session-console",
    ab_audio: { before_uri: "data:audio/wav;base64,UklGRg==" },
    takes: [{ take_id: "tx", label: "Tx", audio_uri: "data:audio/wav;base64,AAAA", status: "pending" }],
    energy: { sections: [{ name: "Verse", start_bar: 0, end_bar: 4 }], current: [{ bar: 0, lufs: -12 }, { bar: 4, lufs: -12 }] },
    meters: { lufs_integrated: -12.0, true_peak_db: -1.0, correlation: 0.8 },
    morph: { from: "s1", to: "s2", amount: 0.4, plugin: "Sytrus" },
    jobs: [{ job_id: "jx", label: "Job", status: "running", progress: 0.5 }],
  });
  const txAudio = audioIn(takeRows()[0])[0];
  txAudio.play();
  push({ resource_uri: "ui://flmcp/session-console", project: { name: "Cleared" }, bridge: { connected: true } });
  out.m12Cleared = {
    abHidden: elements["ab-panel"].hidden,
    takesHidden: elements["takes-panel"].hidden,
    jobsHidden: elements["jobs-panel"].hidden,
    lufs: elements["g-lufs"].textContent,
    tp: elements["g-tp"].textContent,
    corr: elements["g-corr"].textContent,
    morphDisabled: elements["apply-morph"].disabled,
    morphFrom: elements["morph-from"].textContent,
    energyTexts: texts(elements["energy"]),
    txPaused: txAudio.paused,
    txSrc: txAudio.src,
  };

  // ---- R4-L2: JS strict audioUri validation ----
  push({
    resource_uri: "ui://flmcp/session-console",
    ab_audio: { before_uri: "blob:", after_uri: "data:audio/wav;base64," },
  });
  const badHidden1 = elements["ab-panel"].hidden;
  push({
    resource_uri: "ui://flmcp/session-console",
    ab_audio: { before_uri: "data:audio/;base64,AAAA", after_uri: "data:audio/wav;base64,   " },
  });
  const badHidden2 = elements["ab-panel"].hidden;
  push({
    resource_uri: "ui://flmcp/session-console",
    ab_audio: { before_uri: "blob:null/valid-id" },
  });
  out.l2JsAudioUri = { badHidden1, badHidden2, blobAccepted: !elements["ab-panel"].hidden && A().src === "blob:null/valid-id" };

  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_r4_console_regressions(tmp_path):
    state = {
        "project": {"name": "Track", "path": "/tmp/Track.flp"},
        "versions": [{"id": "v0002", "parent": "v0001", "label": "Drop", "current": False}],
        "ab_audio": {"before_uri": "data:audio/wav;base64,UklGRg==", "after_uri": "data:audio/wav;base64,UklGRh=="},
        "takes": [
            {"take_id": "t1", "label": "Take 1", "audio_uri": "data:audio/wav;base64,AAAA", "status": "pending"},
            {"take_id": "t2", "label": "Take 2", "audio_uri": "data:audio/wav;base64,DDDD", "status": "pending"},
            {"take_id": "t3", "label": "Take 3", "status": "pending"},
        ],
        "jobs": [
            {"job_id": "j1", "label": "Stems", "status": "running", "progress": 0.5},
            {"job_id": "j2", "label": "Render", "status": "running", "progress": 0.8},
        ],
    }
    full_r4_diff = {
        "ok": True, "identical": False, "byte_identical": False, "musically_identical": False,
        "arrangements": [{"index": 0, "clips_added_count": 0, "clips_removed_count": 0,
                          "markers_before": 2, "markers_after": 2, "markers_changed": True,
                          "tracks_changed": False}],
        "mixer_routing": {
            "added": [{"src": 1, "dst": 5, "level": 0.5, "sidechain": False},
                      {"src": 2, "dst": 5, "level": 0.0, "sidechain": True}],
            "removed": [{"src": 1, "dst": 0, "level": None, "sidechain": False}],
            "changed": [{"src": 3, "dst": 0, "changes": {"level": {"before": 0.8, "after": 0.4}}}],
            "added_count": 2, "removed_count": 1, "changed_count": 1,
        },
        "automation_links": {
            "added": [{"source_kind": "automation_clip", "channel_index": 4, "kind": "mixer_volume", "track": 1}],
            "removed": [{"source_kind": "internal_controller", "channel_index": None, "kind": "tempo"}],
            "changed": [{"source_kind": "automation_clip", "channel_index": 4, "kind": "plugin_param",
                         "track": 1, "slot": 0, "param": 12,
                         "changes": {"formula": {"before": None, "after": "1-Input"}}}],
            "added_count": 1, "removed_count": 1, "changed_count": 1,
        },
    }
    routing_only_diff = {
        "ok": True, "identical": False,
        "mixer_routing": {"added": [{"src": 1, "dst": 2, "level": 1.0, "sidechain": False}],
                          "removed": [], "changed": [], "added_count": 1, "removed_count": 0, "changed_count": 0},
    }
    links_only_diff = {
        "ok": True, "identical": False,
        "automation_links": {"added": [{"source_kind": "automation_clip", "channel_index": 2, "kind": "channel_volume", "channel": 0}],
                             "removed": [], "changed": [], "added_count": 1, "removed_count": 0, "changed_count": 0},
    }
    replies = {
        "fl_job_cancel": [
            {"ok": False, "reason": "job already completed",
             "jobs": [
                 {"job_id": "j1", "label": "Stems", "status": "completed", "progress": 1.0, "message": "Done"},
                 {"job_id": "j2", "label": "Render", "status": "running", "progress": 0.8},
             ]},
            {"ok": False, "reason": "already cancelled",
             "job": {"job_id": "j2", "status": "cancelled", "message": "Stopped"}},
        ],
        "fl_take_keep": [
            {"ok": True, "take_id": "t1", "fl_applied": False, "hint": "Keep stored, bridge offline"},
            {"ok": True, "take_id": "t2", "fl_applied": False},
        ],
        "fl_take_discard": [
            {"ok": True, "take_id": "t3", "fl_applied": False},
        ],
        "project_version_diff": [full_r4_diff, routing_only_diff, links_only_diff],
    }

    harness = tmp_path / "r4_harness.js"
    harness.write_text(_R4_HARNESS, encoding="utf-8")
    page = tmp_path / "page.html"
    page.write_text(sc.build_console_html(state), encoding="utf-8")
    reply_file = tmp_path / "replies.json"
    reply_file.write_text(json.dumps(replies), encoding="utf-8")
    proc = subprocess.run(["node", str(harness), str(page), str(reply_file)], capture_output=True, text=True,
                          timeout=30, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)

    # R4-H14
    assert out["h14JobsArray"] == {
        "toast": "job already completed", "isErr": True,
        "row0": ["Stems", "completed", "Done"], "cancelButtons0": 0,
    }
    assert out["h14SingleJob"] == {
        "toast": "already cancelled", "isErr": True,
        "row1": ["Render", "cancelled", "Stopped"], "cancelButtons1": 0,
    }

    # R4-H15
    assert out["h15KeepHint"] == {"toast": "Keep stored, bridge offline", "isErr": True}
    assert out["h15KeepFallback"] == {"toast": "Kept Take 2 (not applied in FL Studio)", "isErr": True}
    assert out["h15DiscardFallback"] == {"toast": "Discarded Take 3 (not applied in FL Studio)", "isErr": True}

    # R4-M10
    assert out["m10EndedToZero"] == {"bPlaying": True, "bTime": 0}
    assert out["m10ReadyStateSeek"] == {"before": 0, "after": 6.25, "afterSecondMeta": 8.5}
    assert out["m10RepeatIgnored"] is True
    assert out["m10TakePausesAB"] == {"aPaused": True, "bPaused": True, "t1Playing": True,
                                      "playALabel": "Play A (Before)"}
    assert out["m10TakePausesOtherTake"] == {"t1Paused": True, "t2Playing": True}
    assert out["m10ABPausesTakes"] == {"aPlaying": True, "t1Paused": True, "t2Paused": True}

    # R4-H16 & R4-L3
    assert out["h16Replaced"] == {
        "oldPaused": True, "oldSrc": "", "oldReloaded": True,
        "newSrc": "data:audio/wav;base64,BBBB",
    }
    assert out["l3UnknownStatus"] == {"row1Buttons": ["Keep", "Discard"]}
    assert out["h16Deleted"] == {"paused": True, "src": "", "reloaded": True}

    # R4-M11
    assert out["m11FullDiff"] == [
        "v0001 → v0002", "Musical Changes",
        "Markers", "edited",
        "Mixer routing",
        "Added", "Insert 1 → Insert 5 (50%), Insert 2 → Insert 5 (sidechain)",
        "Removed", "Insert 1 → Master",
        "Changed", "Insert 3 → Master (level 80% → 40%)",
        "Automation links",
        "Added", "Clip ch 4 → mixer volume (Insert 1)",
        "Removed", "internal controller → tempo",
        "Changed", "Clip ch 4 → plugin param (Insert 1 slot 0 param 12) (formula)",
    ]
    assert out["m11RoutingOnly"] == [
        "v0001 → v0002", "Mixer routing", "Added", "Insert 1 → Insert 2 (100%)",
    ]
    assert out["m11LinksOnly"] == [
        "v0001 → v0002", "Automation links", "Added", "Clip ch 2 → channel volume (ch 0)",
    ]

    # R4-L3 activeElement guard
    assert out["l3NoDatasetSafe"] is True

    # R4-M12 Escape order & telemetry clearing
    assert out["m12Escape"] == {
        "armedBeforeEsc": "Confirm?",
        "afterFirstEsc": {"rbText": "Rollback", "diffHidden": False},
        "afterSecondEsc": {"diffHidden": True},
    }
    assert out["m12Cleared"] == {
        "abHidden": True, "takesHidden": True, "jobsHidden": True,
        "lufs": "–", "tp": "–", "corr": "–",
        "morphDisabled": True, "morphFrom": "Snapshot A",
        "energyTexts": ["-36", "-30", "-24", "-18", "-12", "-6", "0", "bar 1", "No loudness analysis yet"],
        "txPaused": True, "txSrc": "",
    }

    # R4-L2 JS strict URI check
    assert out["l2JsAudioUri"] == {"badHidden1": True, "badHidden2": True, "blobAccepted": True}
