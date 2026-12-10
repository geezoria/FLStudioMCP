"""Tests for `.fsc` Scores, Automation Clip envelopes (ev 234) and the Session Console app."""

from __future__ import annotations

import json
import math
import re
import shutil
import struct
import subprocess
import sys
import textwrap
from html.parser import HTMLParser
from pathlib import Path

import pytest

from fl_studio_mcp import flp_automation, flp_parser, flp_writer, fsc_scores, paths, session_console


def _fl_install() -> Path | None:
    try:
        return paths.fl_install_dir()
    except OSError:
        return None


_INSTALL = _fl_install()
_SCORES_DIR = _INSTALL / "Data" / "Patches" / "Scores" if _INSTALL else None
_NEWSTUFF = _INSTALL / "Data" / "Demo projects" / "NewStuff.flp" if _INSTALL else None


# =========================================================================== .fsc


def _rich_notes():
    return [
        {"midi": 60, "position_ticks": 0, "length_ticks": 96, "velocity": 0.5, "pan": -0.5, "slide": True,
         "color": 3, "fine_pitch": 100, "release": 32, "mod_x": 10, "mod_y": 250},
        {"midi": 64, "time_bars": 0.25, "duration_bars": 0.5, "velocity": 1.0, "pan": 1.0, "porta": True},
        {"midi": 67, "time": 2.0, "duration": 0.5, "muted": True, "velocity": 0.0, "pan": -1.0, "color": 15},
        {"midi": 72, "start_bar": 1.0, "length_bars": 1.0},
    ]


def test_fsc_round_trip_preserves_every_field(tmp_path):
    out = tmp_path / "riff.fsc"
    result = fsc_scores.write_fsc(out, _rich_notes())
    assert result["ok"] and result["note_count"] == 4
    assert result["length_ticks"] == 384 + 384

    data = out.read_bytes()
    assert data[:4] == b"FLhd" and data[14:18] == b"FLdt"
    assert struct.unpack_from("<IHHH", data, 4) == (6, 16, 1, 96)
    assert struct.unpack_from("<I", data, 18)[0] == len(data) - 22

    parsed = fsc_scores.read_fsc(out)
    assert parsed["ok"], parsed
    assert parsed["events"] == [199, 65, 224]
    assert parsed["fl_version"] == "24.2.99.4720"
    assert parsed["record_bytes"] == 24
    n = {note["midi"]: note for note in parsed["notes"]}

    assert n[60]["position_ticks"] == 0 and n[60]["length_ticks"] == 96
    assert n[60]["slide"] and not n[60]["porta"] and not n[60]["muted"]
    assert n[60]["velocity"] == pytest.approx(0.5) and n[60]["pan"] == pytest.approx(-0.5)
    assert (n[60]["color"], n[60]["fine_pitch"], n[60]["release"]) == (3, 100, 32)
    assert (n[60]["mod_x"], n[60]["mod_y"]) == (10, 250)

    assert n[64]["position_ticks"] == 96 and n[64]["length_ticks"] == 192
    assert n[64]["porta"] and n[64]["velocity"] == 1.0 and n[64]["pan"] == 1.0
    assert n[64]["time_bars"] == 0.25 and n[64]["duration_bars"] == 0.5

    assert n[67]["position_ticks"] == 192 and n[67]["length_ticks"] == 48  # quarter notes
    assert n[67]["muted"] and n[67]["velocity"] == 0.0 and n[67]["pan"] == -1.0 and n[67]["color"] == 15

    assert n[72]["position_ticks"] == 384 and n[72]["length_ticks"] == 384
    assert (n[72]["fine_pitch"], n[72]["release"], n[72]["mod_x"], n[72]["mod_y"]) == (120, 64, 128, 128)

    # Re-encoding the decoded notes is byte-identical.
    assert fsc_scores.build_fsc_bytes(parsed["notes"]) == data


def test_fsc_notes_are_sorted_and_payload_matches_parser():
    data = fsc_scores.build_fsc_bytes([
        {"midi": 50, "position_ticks": 300, "length_ticks": 10},
        {"midi": 40, "position_ticks": 0, "length_ticks": 10},
        {"midi": 45, "position_ticks": 0, "length_ticks": 10},
    ])
    parsed = fsc_scores._parse_fsc_bytes(data)
    assert [(x["position_ticks"], x["midi"]) for x in parsed["notes"]] == [(0, 40), (0, 45), (300, 50)]
    raw = [bytes(p) for k, p in flp_parser._events(memoryview(data)[22:]) if k == 224][0]
    assert [x["midi"] for x in flp_parser._decode_pattern_notes(raw, 10)] == [40, 45, 50]


def test_fsc_custom_ppq_and_meter(tmp_path):
    out = tmp_path / "waltz.fsc"
    fsc_scores.write_fsc(out, [{"midi": 62, "time_bars": 1, "duration_bars": 1}], ppq=192, beats_per_bar=3.0)
    parsed = fsc_scores.read_fsc(out, beats_per_bar=3.0)
    assert parsed["ppq"] == 192
    note = parsed["notes"][0]
    assert note["position_ticks"] == 576 and note["length_ticks"] == 576
    assert note["time_bars"] == 1.0 and note["time"] == 3.0


@pytest.mark.parametrize("bad", [
    {"midi": 128},
    {"midi": 60, "velocity": 1.5},
    {"midi": 60, "pan": -2},
    {"midi": 60, "time": -1},
    {"midi": 60, "duration": 0},
    {"midi": 60, "time_bars": float("nan")},
    {"velocity": 0.5},
])
def test_fsc_rejects_invalid_notes(tmp_path, bad):
    with pytest.raises(ValueError):
        fsc_scores.write_fsc(tmp_path / "bad.fsc", [bad])
    assert not (tmp_path / "bad.fsc").exists()


def test_fsc_write_guards(tmp_path):
    with pytest.raises(ValueError, match=r"\.fsc"):
        fsc_scores.write_fsc(tmp_path / "x.mid", [{"midi": 60}])
    out = tmp_path / "keep.fsc"
    fsc_scores.write_fsc(out, [{"midi": 60}])
    with pytest.raises(ValueError, match="exists"):
        fsc_scores.write_fsc(out, [{"midi": 61}], overwrite=False)
    assert fsc_scores.read_fsc(out)["notes"][0]["midi"] == 60
    assert not list(tmp_path.glob(".flmcp-fsc-*"))


def test_read_fsc_errors(tmp_path):
    assert not fsc_scores.read_fsc(tmp_path / "missing.fsc")["ok"]
    project = tmp_path / "project.fsc"
    project.write_bytes(b"FLhd" + struct.pack("<IHHH", 6, 0, 1, 96) + b"FLdt" + struct.pack("<I", 0))
    result = fsc_scores.read_fsc(project)
    assert not result["ok"] and "format 0" in result["error"]


def _legacy_fsc(version: str, records: list[bytes]) -> bytes:
    enc = flp_writer._encode_event
    body = enc(199, (version + "\0").encode()) + enc(65, 0) + enc(224, b"".join(records))
    return b"FLhd" + struct.pack("<IHHH", 6, 16, 1, 96) + b"FLdt" + struct.pack("<I", len(body)) + body


def _legacy_record(tick, key, *, flags=0x4000, length=96, color=0, pan=64, vel=100):
    return struct.pack("<IHHIBBBBBBBB", tick, flags, 0, length, key, 120, 0, color, pan, vel, 128, 128)


def test_legacy_20_byte_records_decode():
    data = _legacy_fsc("3.5.0", [_legacy_record(0, 60), _legacy_record(96, 62, flags=0x4008, color=2, pan=0, vel=128)])
    parsed = fsc_scores._parse_fsc_bytes(data)
    assert parsed["record_bytes"] == 20
    first, second = parsed["notes"]
    assert (first["midi"], first["position_ticks"], first["length_ticks"]) == (60, 0, 96)
    assert first["velocity"] == pytest.approx(100 / 128, abs=1e-4) and first["release"] is None
    assert second["slide"] and second["color"] == 2 and second["pan"] == -1.0 and second["velocity"] == 1.0


def test_ambiguous_payload_length_uses_fl_version():
    # 6 legacy records = 120 bytes, divisible by both 20 and 24.
    records = [_legacy_record(i * 96, 60 + i) for i in range(6)]
    old = fsc_scores._parse_fsc_bytes(_legacy_fsc("4.5.2", records))
    assert old["record_bytes"] == 20 and [x["midi"] for x in old["notes"]] == list(range(60, 66))
    modern = b"".join(
        struct.pack("<IHHIHHBBBBBBBB", i * 96, 0x4000, 0, 96, 60 + i, 0, 120, 0, 64, 0, 64, 100, 128, 128)
        for i in range(5)
    )
    new = fsc_scores._parse_fsc_bytes(_legacy_fsc("11.0.3", [modern]))
    assert new["record_bytes"] == 24 and new["note_count"] == 5


def test_staging_score_path(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    root = tmp_path / "FL Studio" / "Presets" / "Scores" / "fLMCP"
    assert fsc_scores.staging_score_path() == root / "fLMCP_Score.fsc"
    assert fsc_scores.staging_score_path("Chords: verse/1?.fsc") == root / "Chords_ verse_1.fsc"
    assert fsc_scores.staging_score_path("../../evil") == root / "evil.fsc"
    assert fsc_scores.staging_score_path("CON").name == "_CON.fsc"
    assert fsc_scores.staging_score_path("").name == "fLMCP_Score.fsc"


@pytest.mark.skipif(not (_SCORES_DIR and _SCORES_DIR.is_dir()), reason="FL Studio factory Scores not installed")
def test_live_factory_scores_parse_and_reencode():
    files = sorted(_SCORES_DIR.rglob("*.fsc"))
    assert files
    layouts = set()
    for file in files:
        parsed = fsc_scores.read_fsc(file)
        assert parsed["ok"], (file, parsed.get("error"))
        assert parsed["format"] == 16
        layouts.add(parsed["record_bytes"])
        for note in parsed["notes"]:
            assert 0 <= note["midi"] <= 131 and 0 <= note["velocity"] <= 1 and -1 <= note["pan"] <= 1
        again = fsc_scores._parse_fsc_bytes(fsc_scores.build_fsc_bytes(parsed["notes"], ppq=parsed["ppq"]))

        def key(n):
            return (n["position_ticks"], n["midi"], n["length_ticks"], n["velocity"], n["pan"], n["slide"],
                    n["porta"], n["muted"], n["color"], n["fine_pitch"], n["mod_x"], n["mod_y"])

        assert sorted(map(key, again["notes"])) == sorted(map(key, parsed["notes"])), file
    assert 24 in layouts


# =========================================================================== ev 234


def test_curve_mode_table_matches_fl_menu_order():
    assert flp_automation.CURVE_MODES["single_curve"] == 0
    assert flp_automation.CURVE_MODES["hold"] == 2
    assert flp_automation.CURVE_MODES["half_sine"] == 9
    assert flp_automation.CURVE_MODES["smooth"] == 10
    assert sorted(flp_automation.CURVE_MODES.values()) == list(range(13))


@pytest.mark.parametrize("mode", sorted(flp_automation.CURVE_MODES))
@pytest.mark.parametrize("tension", [-1.0, -0.25, 0.0, 0.5, 1.0])
def test_envelope_round_trip_every_mode_and_tension(mode, tension):
    points = [
        {"position_beats": 0, "value": 0.0},
        {"bar": 1.0, "value": 0.75, "tension": tension, "mode": mode},
        {"position_beats": 6.5, "value": 1.0, "tension": tension, "mode": mode},
        {"bar": 2.0, "value": 0.2, "mode": flp_automation.CURVE_MODES[mode]},
    ]
    raw = flp_automation.encode_automation_envelope(points)
    assert len(raw) == 21 + 24 * 4 + len(flp_automation.DEFAULT_TAIL)
    dec = flp_automation.decode_automation_envelope(raw)
    assert dec["version"] == 1 and dec["point_count"] == 4 and dec["length_beats"] == 8.0
    got = dec["points"]
    assert [p["position_beats"] for p in got] == [0.0, 4.0, 6.5, 8.0]
    assert [p["bar"] for p in got] == [0.0, 1.0, 1.625, 2.0]
    assert [p["delta_beats"] for p in got] == [0.0, 4.0, 2.5, 1.5]
    assert got[1]["value"] == 0.75 and got[2]["value"] == 1.0
    assert got[1]["tension"] == pytest.approx(tension) and got[1]["mode"] == mode
    assert got[3]["mode"] == mode and got[3]["mode_code"] == flp_automation.CURVE_MODES[mode]
    expected_sign = 1 if tension > 0 else 0xFF if tension < 0 else 2
    assert [p["tension_sign"] for p in got] == [0, expected_sign, expected_sign, 2]
    assert dec["raw_tail"] == flp_automation.DEFAULT_TAIL.hex()
    # Decoded points re-encode byte for byte.
    assert flp_automation.encode_automation_envelope(got, raw_header=dec["raw_header"], raw_tail=dec["raw_tail"]) == raw


def test_envelope_header_layout():
    raw = flp_automation.encode_automation_envelope([{"bar": 0, "value": 0.5}, {"bar": 4, "value": 0.5}])
    assert struct.unpack_from("<IIBIII", raw, 0) == (1, 64, 0, 4, 3, 2)
    delta, value, tension, mode, r1, r2, sign = struct.unpack_from("<ddfBBBB", raw, 21 + 24)
    assert (delta, value, tension, mode, r1, r2, sign) == (16.0, 0.5, 0.0, 0, 0, 0, 2)


@pytest.mark.parametrize("points, match", [
    ([], "at least one"),
    ([{"bar": 0, "value": 1.5}], "0..1"),
    ([{"bar": 0, "value": float("nan")}], "finite"),
    ([{"bar": 0, "value": 0.5}, {"bar": 1, "value": 0.5, "tension": 2}], "tension"),
    ([{"bar": 0, "value": 0.5}, {"bar": 2, "value": 0.5}, {"bar": 1, "value": 0.5}], "before"),
    ([{"bar": 0, "value": 0.5}, {"bar": 1, "value": 0.5, "mode": "zigzag"}], "Unknown curve mode"),
    ([{"bar": 0, "value": 0.5}, {"bar": 1, "value": 0.5, "mode": 13}], "0..12"),
    ([{"bar": 1, "value": 0.5}], "position 0"),
    ([{"value": 0.5}], "position_beats"),
])
def test_envelope_validation(points, match):
    with pytest.raises(ValueError, match=match):
        flp_automation.encode_automation_envelope(points)


def test_decode_rejects_truncated_envelope():
    raw = flp_automation.encode_automation_envelope([{"bar": 0, "value": 0.5}, {"bar": 1, "value": 0.1}])
    with pytest.raises(ValueError, match="truncated"):
        flp_automation.decode_automation_envelope(raw[:40])
    with pytest.raises(ValueError, match="header"):
        flp_automation.decode_automation_envelope(raw[:10])


def _wrap_project(channel_block: bytes) -> bytes:
    enc = flp_writer._encode_event
    body = enc(199, b"24.2.99.4720\0") + channel_block
    return b"FLhd" + struct.pack("<IHHH", 6, 0, 1, 96) + b"FLdt" + struct.pack("<I", len(body)) + body


def test_automation_channel_block_parses():
    points = [{"bar": 0, "value": 0.0}, {"bar": 2, "value": 1.0, "tension": 0.3, "mode": "double_curve"}]
    block = flp_automation.build_automation_channel_events(7, "Cutoff Sweep", points, color="#48B858")
    events = list(flp_parser._events(memoryview(block)))
    keys = [k for k, _ in events]
    assert keys[0] == 64 and keys[-1] == 51 and keys.count(234) == 1
    payload = dict((k, bytes(v)) for k, v in events)
    assert payload[21] == b"\x05"
    assert int.from_bytes(payload[64], "little") == 7
    assert int.from_bytes(payload[128], "little") == 0x0058B848  # BGR
    dec = flp_automation.decode_automation_envelope(payload[234])
    assert dec["length_beats"] == 8.0 and dec["points"][1]["mode"] == "double_curve"

    project = flp_parser._inspect(_wrap_project(block))
    assert project["ok"] and project["channels"][0]["index"] == 7
    assert project["channels"][0]["name"] == "Cutoff Sweep"
    found = flp_automation.iter_automation_envelopes(_wrap_project(block))
    assert found == [{"channel": 7, "name": "Cutoff Sweep", "raw": payload[234]}]
    assert flp_automation.automation_length_ticks(points) == 768


def test_automation_channel_rejects_bad_index():
    with pytest.raises(ValueError):
        flp_automation.build_automation_channel_events(70000, "x", [{"bar": 0, "value": 0}])


def _channel_block(data: bytes, index: int) -> bytes:
    out = bytearray()
    active = False
    for key, payload, raw in flp_parser._iter_raw_events(memoryview(data)[22:]):
        if key == 64:
            active = int.from_bytes(payload, "little") == index
        if active:
            out += raw
            if key == 51:
                break
    return bytes(out)


@pytest.mark.skipif(not (_NEWSTUFF and _NEWSTUFF.is_file()), reason="FL Studio 2026 NewStuff.flp not installed")
def test_live_newstuff_envelopes_round_trip_byte_exact():
    data = _NEWSTUFF.read_bytes()
    envelopes = flp_automation.iter_automation_envelopes(data)
    assert len(envelopes) >= 8
    for env in envelopes:
        dec = flp_automation.decode_automation_envelope(env["raw"])
        assert dec["point_count"] >= 1 and dec["points"][0]["delta_beats"] == 0
        assert all(p["mode"] in flp_automation.CURVE_MODES for p in dec["points"])
        again = flp_automation.encode_automation_envelope(
            dec["points"], raw_header=dec["raw_header"], raw_tail=dec["raw_tail"]
        )
        assert again == env["raw"], env["channel"]

    # The envelope length is the Playlist clip length (channel 24: 44257 ticks at PPQ 96).
    project = flp_parser._inspect(data)
    by_channel = {e["channel"]: flp_automation.decode_automation_envelope(e["raw"]) for e in envelopes}
    clip_lengths = {c["length_ticks"] for a in project["arrangements"] for c in a["clips"]
                    if c["kind"] == "channel" and c["channel"] == 24}
    assert round(by_channel[24]["length_beats"] * project["ppq"]) in clip_lengths

    # Channel 23 ("Volume Duck") rebuilds byte for byte from plain points.
    dec = by_channel[23]
    plain = [{"position_beats": p["position_beats"], "value": p["value"], "tension": p["tension"],
              "mode": p["mode"]} for p in dec["points"]]
    built = flp_automation.build_automation_channel_events(23, "Volume Duck", plain, color=0x5C3399)
    assert built == _channel_block(data, 23)


# =========================================================================== console


_VOID = {"meta", "input", "br", "img", "hr", "link"}


class _TagChecker(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack: list[str] = []
        self.tags: list[str] = []
        self.errors: list[str] = []
        self.attrs: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.append((tag, dict(attrs)))
        if tag not in _VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> with stack {self.stack[-3:]}")
        else:
            self.stack.pop()


def _state_json(html: str):
    match = re.search(r'<script type="application/json" id="flmcp-initial-state">(.*?)</script>', html, re.S)
    assert match
    return json.loads(match.group(1))


def test_console_constants_and_meta():
    assert session_console.CONSOLE_RESOURCE_URI == "ui://flmcp/session-console"
    assert session_console.CONSOLE_MIME_TYPE == "text/html;profile=mcp-app"
    assert "text/html" in session_console.CONSOLE_MIME_TYPES
    assert session_console.console_tool_meta() == {"ui": {"resourceUri": "ui://flmcp/session-console"}}
    resource = session_console.console_resource({"project": {"name": "x"}})
    assert resource["uri"] == session_console.CONSOLE_RESOURCE_URI
    assert resource["mimeType"] == session_console.CONSOLE_MIME_TYPE
    assert resource["text"].startswith("<!doctype html>")


def test_console_html_is_well_formed_and_self_contained():
    html = session_console.build_console_html()
    checker = _TagChecker()
    checker.feed(html)
    checker.close()
    assert not checker.errors, checker.errors
    assert not checker.stack, checker.stack
    for tag in ("html", "head", "body", "header", "main", "svg", "style", "script"):
        assert tag in checker.tags
    ids = [a.get("id") for _, a in checker.attrs if a.get("id")]
    assert len(ids) == len(set(ids))
    for needed in ("refresh", "versions", "energy", "morph", "apply-morph", "checkpoint", "journal", "bridge"):
        assert needed in ids
    # No external resources: the only URL is the SVG namespace string.
    assert re.findall(r"https?://[^\s\"']+", html) == ["http://www.w3.org/2000/svg"]
    for _, attrs in checker.attrs:
        assert "src" not in attrs and "href" not in attrs
    assert "Content-Security-Policy" in html and "default-src 'none'" in html
    # Explicit Apply button and stepped (non-streaming) slider.
    assert 'step="5"' in html and "Apply Morph" in html
    assert '"input"' in html and "callTool(\"morph\"" in html


def test_console_escapes_hostile_state():
    evil = "</script><img src=x onerror=alert(1)><!--"
    state = {
        "project": {"name": evil, "bpm": 140, "key": "F#", "scale": "minor"},
        "versions": [{"id": "v1", "label": evil, "current": True}],
        "journal": [{"tool": evil, "summary": "\u2028line\u2029sep & more"}],
    }
    html = session_console.build_console_html(state)
    assert "<img" not in html
    assert "<!--" not in html
    assert html.count("</script>") == 2
    assert "\u2028" not in html and "\u2029" not in html
    assert "onerror=alert(1)" in html  # present only as inert JSON text
    decoded = _state_json(html)
    assert decoded["project"]["name"] == evil
    assert decoded["journal"][0]["summary"] == "\u2028line\u2029sep & more"
    assert decoded["tools"] == session_console.DEFAULT_TOOLS
    # The script renders strings with textContent, never innerHTML.
    assert "innerHTML" not in html and "insertAdjacentHTML" not in html and "document.write" not in html
    assert session_console.script_safe_json("</script>") == '"\\u003c/script\\u003e"'


def test_console_custom_tool_names_and_bad_state():
    html = session_console.build_console_html({"tools": {"refresh": "my_refresh", "bogus": 3}})
    tools = _state_json(html)["tools"]
    assert tools["refresh"] == "my_refresh" and tools["rollback"] == "fl_version_rollback"
    assert "bogus" not in tools
    with pytest.raises(ValueError):
        session_console.build_console_html({"meters": {"lufs_integrated": math.nan}})
    with pytest.raises(ValueError):
        session_console.build_console_html(["not", "a", "dict"])  # type: ignore[arg-type]


def test_console_json_rpc_bridge():
    html = session_console.build_console_html()
    script = html.rsplit("<script>", 1)[1].split("</script>", 1)[0]
    assert "window.parent.postMessage" in script
    assert 'jsonrpc: "2.0"' in script
    assert "event.source !== window.parent" in script
    for method in ("ui/initialize", "ui/notifications/initialized", "ui/notifications/tool-result",
                   "ui/notifications/size-changed", "tools/call", "ui/resource-teardown"):
        assert f'"{method}"' in script, method
    for kind in ("refresh", "diff", "rollback", "morph", "checkpoint_rollback"):
        assert f'callTool("{kind}"' in script, kind
    assert json.dumps(session_console.MCP_APPS_PROTOCOL_VERSION) in script
    assert "structuredContent" in script


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_script_is_valid_javascript(tmp_path):
    html = session_console.build_console_html({"project": {"name": "Demo"}})
    script = html.rsplit("<script>", 1)[1].split("</script>", 1)[0]
    file = tmp_path / "console.js"
    file.write_text(script, encoding="utf-8")
    proc = subprocess.run(["node", "--check", str(file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_js_resolves_compact_and_flat_tool_payloads(tmp_path):
    from fl_studio_mcp.tools.meta import console_tool_actions, console_tool_names

    harness = r"""
    const fs = require("fs");
    const html = fs.readFileSync(process.argv[2], "utf8");
    const stateMatch = html.match(/<script type="application\/json" id="flmcp-initial-state">([\s\S]*?)<\/script>/);
    const script = html.slice(html.lastIndexOf("<script>") + 8, html.lastIndexOf("</script>"));
    const posted = [];
    const elements = {};
    const msgListeners = [];
    function makeEl(tag) {
      return {
        tag, id: "", className: "", textContent: "", title: "", value: "35", disabled: false,
        dataset: {}, style: {}, children: [], listeners: {},
        classList: { add() {}, remove() {} },
        setAttribute() {},
        appendChild(c) { this.children.push(c); return c; },
        replaceChildren() { this.children = []; },
        addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
      };
    }
    global.document = {
      body: makeEl("body"),
      documentElement: { scrollHeight: 400 },
      getElementById(id) {
        if (id === "flmcp-initial-state") return { textContent: stateMatch[1] };
        return elements[id] || (elements[id] = makeEl("div"));
      },
      createElement(tag) { return makeEl(tag); },
      createElementNS(_ns, tag) { return makeEl(tag); },
    };
    const parentObj = {
      postMessage(msg) {
        posted.push(msg);
        if (msg.id != null) {
          const reply = { jsonrpc: "2.0", id: msg.id, result: { structuredContent: {} } };
          Promise.resolve().then(() => msgListeners.forEach(fn => fn({ source: parentObj, data: reply })));
        }
      },
    };
    global.window = {
      parent: parentObj,
      addEventListener(ev, fn) { if (ev === "message") msgListeners.push(fn); },
    };
    eval(script);
    (async () => {
      await new Promise(r => setImmediate(r));
      posted.length = 0;
      const tick = () => new Promise(r => setImmediate(() => setImmediate(r)));
      elements["refresh"].listeners.click[0]();
      await tick();
      // Version 2 row has Diff + Rollback (two-step armed) buttons
      const vRow = elements["versions"].children[0];
      const buttons = vRow.children.filter(c => c.tag === "button");
      buttons[0].listeners.click[0](); // Diff
      await tick();
      buttons[1].listeners.click[0](); // arm Rollback
      buttons[1].listeners.click[0](); // confirm Rollback
      await tick();
      elements["apply-morph"].listeners.click[0]();
      await tick();
      elements["checkpoint"].listeners.click[0](); // arm Checkpoint Rollback
      elements["checkpoint"].listeners.click[0](); // confirm
      await tick();
      console.log(JSON.stringify(posted.filter(m => m.method === "tools/call").map(m => m.params)));
      process.exit(0);
    })();
    """
    harness_file = tmp_path / "harness.js"
    harness_file.write_text(harness, encoding="utf-8")

    for compact in (True, False):
        html = session_console.build_console_html({
            "project": {"name": "Track", "path": "/tmp/Track.flp"},
            "versions": [{"id": "v0002", "parent": "v0001", "label": "Drop", "current": False}],
            "morph": {"from": "snap_a", "to": "snap_b", "amount": 0.35},
            "tools": console_tool_names(compact),
            "tool_actions": console_tool_actions(compact),
        })
        page = tmp_path / f"page_{compact}.html"
        page.write_text(html, encoding="utf-8")
        proc = subprocess.run(["node", str(harness_file), str(page)], capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, proc.stderr
        calls = json.loads(proc.stdout)
        assert len(calls) == 5, calls
        if compact:
            assert calls == [
                {"name": "fl_project", "arguments": {"action": "session_console", "args": {"project_path": "/tmp/Track.flp"}}},
                {"name": "fl_project", "arguments": {"action": "version_diff", "args": {"project_path": "/tmp/Track.flp", "version_a": "v0001", "version_b": "v0002"}}},
                {"name": "fl_project", "arguments": {"action": "version_rollback", "args": {"project_path": "/tmp/Track.flp", "version_id": "v0002"}}},
                {"name": "fl_plugins", "arguments": {"action": "patch_morph", "args": {"action": "morph", "snapshot_a": "snap_a", "snapshot_b": "snap_b", "t": 0.35, "dry_run": False}}},
                {"name": "fl_project", "arguments": {"action": "rollback", "args": {"steps": 1, "dry_run": False}}},
            ]
        else:
            assert calls == [
                {"name": "fl_session_console", "arguments": {"project_path": "/tmp/Track.flp"}},
                {"name": "project_version_diff", "arguments": {"project_path": "/tmp/Track.flp", "version_a": "v0001", "version_b": "v0002"}},
                {"name": "project_version_rollback", "arguments": {"project_path": "/tmp/Track.flp", "version_id": "v0002"}},
                {"name": "plugin_patch_morph", "arguments": {"action": "morph", "snapshot_a": "snap_a", "snapshot_b": "snap_b", "t": 0.35, "dry_run": False}},
                {"name": "fl_rollback", "arguments": {"steps": 1, "dry_run": False}},
            ]


def test_new_modules_import_no_heavy_deps():
    code = textwrap.dedent(
        """
        import sys
        import fl_studio_mcp.fsc_scores
        import fl_studio_mcp.flp_automation
        import fl_studio_mcp.session_console
        heavy = [m for m in ('numpy', 'librosa', 'sounddevice', 'soundfile', 'scipy', 'mcp', 'pydantic')
                 if m in sys.modules]
        assert not heavy, heavy
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)
