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


def test_fsc_preserves_note_groups(tmp_path):
    out = tmp_path / "grouped.fsc"
    notes = [{"midi": 60, "time": 0, "group": 3}, {"midi": 64, "time": 0, "group": 65535}, {"midi": 67, "time": 1}]
    fsc_scores.write_fsc(out, notes)
    parsed = fsc_scores.read_fsc(out)
    assert [n["group"] for n in parsed["notes"]] == [3, 65535, 0]
    assert fsc_scores.build_fsc_bytes(parsed["notes"]) == out.read_bytes()
    # 20-byte records have no group (None): it encodes as 0.
    assert fsc_scores._parse_fsc_bytes(fsc_scores.build_fsc_bytes([{"midi": 60, "group": None}]))["notes"][0]["group"] == 0
    for bad in (-1, 65536, 1.5, "2", True, float("inf")):
        with pytest.raises(ValueError, match=r"note 0 group must be an integer 0\.\.65535"):
            fsc_scores.encode_score_notes([{"midi": 60, "group": bad}])


def test_build_fsc_requires_a_modern_fl_version():
    notes = [{"midi": 60 + i, "time": i} for i in range(5)]  # 120 bytes: fits 5x24 and 6x20
    for version in ("7.9.9", "3.6.5", "", "beta", "24.2\u00e9"):
        with pytest.raises(ValueError, match="fl_version"):
            fsc_scores.build_fsc_bytes(notes, fl_version=version)
    parsed = fsc_scores._parse_fsc_bytes(fsc_scores.build_fsc_bytes(notes, fl_version="8.0.0"))
    assert parsed["record_bytes"] == 24 and [n["midi"] for n in parsed["notes"]] == [60, 61, 62, 63, 64]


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


def test_iter_automation_envelopes_skips_non_project_files(caplog):
    points = [{"bar": 0, "value": 0.0}, {"bar": 1, "value": 1.0}]
    block = flp_automation.build_automation_channel_events(0, "Sweep", points)
    preset = bytearray(_wrap_project(block))
    struct.pack_into("<H", preset, 8, 48)  # FLhd format of a channel preset (.fst)
    with caplog.at_level("WARNING", logger="fl_studio_mcp.flp_automation"):
        assert flp_automation.iter_automation_envelopes(bytes(preset)) == []
    assert "only .flp is verified" in caplog.text
    assert len(flp_automation.iter_automation_envelopes(_wrap_project(block))) == 1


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
    controls = {a["id"]: a for _, a in checker.attrs if "id" in a}
    for control in ("refresh", "apply-morph", "checkpoint", "toast"):
        assert controls[control]["aria-label"]
    assert controls["toast"]["aria-live"] == "polite"
    for needed in ("refresh", "versions", "diff-view", "energy", "morph", "apply-morph", "checkpoint",
                   "journal", "bridge"):
        assert needed in ids
    # The undo button says what it does (it undoes the last journaled action, not a mix checkpoint).
    assert "Undo Last Action" in html and "Rollback Checkpoint" not in html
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
    assert tools["refresh"] == "my_refresh" and tools["rollback"] == "project_version_rollback"
    assert "bogus" not in tools
    # The defaults are real tool names, so a state without `tools` still calls tools that exist.
    assert session_console.DEFAULT_TOOLS == {
        "refresh": "fl_session_console", "diff": "project_version_diff",
        "rollback": "project_version_rollback", "morph": "plugin_patch_morph",
        "checkpoint_rollback": "fl_rollback",
    }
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


_CONSOLE_HARNESS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const stateMatch = html.match(/<script type="application\/json" id="flmcp-initial-state">([\s\S]*?)<\/script>/);
const script = html.slice(html.lastIndexOf("<script>") + 8, html.lastIndexOf("</script>"));
const posted = [];
const elements = {};
const msgListeners = [];
const keyListeners = [];
function makeEl(tag) {
  return {
    tag, id: "", className: "", textContent: "", title: "", value: "35", disabled: false, hidden: false,
    dataset: {}, style: {}, children: [], listeners: {},
    classList: { add() {}, remove() {} },
    attrs: {},
    setAttribute(name, value) { this.attrs[name] = value; },
    focus() { document.activeElement = this; },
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
// The host answers each tool the way the real server does.
function replyFor(params) {
  let key = params.name, args = params.arguments || {};
  if (args.action && args.args) { key = args.action; args = args.args; }
  if (/version_diff$/.test(key)) {
    return {
      version_a: args.version_a, version_b: args.version_b, identical: false,
      metadata: { tempo: { before: 120, after: 128 }, title: { before: "", after: "<b>Drop</b>" } },
      channels: { added: [{ index: 3, name: "Lead" }], removed: [], changed: [{ index: 0, fields: {} }] },
      patterns: { added: [], removed: [{ index: 2, name: "Old" }], changed: [] },
      mixer_tracks: { added: [], removed: [], changed: [] },
      arrangements: [{ index: 0, clips_added_count: 2, clips_removed_count: 1, markers_before: 1, markers_after: 3 }],
      versions: [], project: { name: "CLOBBERED" },
    };
  }
  if (/version_rollback$/.test(key)) return { ok: true, version_id: args.version_id, reload_note: "Reopen Track.flp in FL Studio" };
  return {};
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
const toolCalls = () => posted.filter(m => m.method === "tools/call").map(m => m.params);
const versionButtons = () => elements["versions"].children[0].children.filter(c => c.tag === "button");
const versionBadges = () => elements["versions"].children[0].children
  .filter(c => c.tag === "span").map(c => [c.textContent, c.title]);
(async () => {
  await new Promise(r => setImmediate(r));
  posted.length = 0;
  const out = {};
  const tick = () => new Promise(r => setImmediate(() => setImmediate(r)));
  out.badges = versionBadges();
  out.diffHiddenBefore = elements["diff-view"].hidden;
  out.morphEnabled = !elements["apply-morph"].disabled;
  elements["refresh"].listeners.click[0]();
  await tick();
  versionButtons()[0].listeners.click[0](); // Diff
  await tick();
  out.diffHidden = elements["diff-view"].hidden;
  out.diff = texts(elements["diff-view"]);
  out.diffToast = elements["toast"].textContent;
  out.versionsAfterDiff = elements["versions"].children.length;
  out.nameAfterDiff = elements["project-name"].textContent;
  out.diffLabel = versionButtons()[0].attrs["aria-label"];
  versionButtons()[1].focus();
  versionButtons()[1].listeners.click[0](); // arm Rollback
  out.confirmLabel = document.activeElement.attrs["aria-label"];
  document.activeElement.listeners.click[0](); // confirm Rollback
  await tick();
  out.rollbackToast = elements["toast"].textContent;
  elements["apply-morph"].listeners.click[0]();
  await tick();
  elements["checkpoint"].listeners.click[0](); // arm Undo Last Action
  out.undoArmed = elements["checkpoint"].textContent;
  elements["checkpoint"].listeners.click[0](); // confirm
  out.undoLabel = elements["checkpoint"].textContent;
  await tick();
  out.calls = toolCalls();

  // A result pushed by another tool must not replace console state.
  push({ ok: true, project: { name: "HACK" }, versions: [], morph: {}, journal: [],
         journal_entry: { tool: "evil" }, tools: { refresh: "evil_tool" } });
  out.afterForeign = {
    name: elements["project-name"].textContent,
    versions: elements["versions"].children.length,
    morphEnabled: !elements["apply-morph"].disabled,
    journal: texts(elements["journal"]),
  };
  elements["refresh"].listeners.click[0]();
  await tick();
  out.refreshAfterForeign = toolCalls().slice(-1)[0].name;

  // The console's own state (marked with its resource URI) is merged.
  push({ resource_uri: "ui://flmcp/session-console", project: { name: "Renamed", path: "/tmp/Track.flp" }, morph: {} });
  out.afterConsole = {
    name: elements["project-name"].textContent,
    morphEnabled: !elements["apply-morph"].disabled,
    morphTitle: elements["apply-morph"].title,
    diffStillShown: !elements["diff-view"].hidden,
  };
  const before = toolCalls().length;
  elements["apply-morph"].listeners.click[0](); // no snapshot pair: nothing is sent
  await tick();
  out.morphCallsWithoutPair = toolCalls().length - before;
  const escape = () => keyListeners.forEach(fn => fn({ key: "Escape" }));
  const beforeCancel = toolCalls().length;
  versionButtons()[1].listeners.click[0]();
  escape(); // first Escape disarms armed rollback without closing diff
  out.cancelledLabel = versionButtons()[1].attrs["aria-label"];
  escape(); // second Escape closes diff when nothing is armed
  out.closedDiff = elements["diff-view"].hidden && !elements["diff-view"].children.length;
  versionButtons()[1].listeners.click[0]();
  out.rollbackRearmed = versionButtons()[1].textContent;
  escape();
  elements["checkpoint"].listeners.click[0]();
  escape();
  out.cancelledUndo = elements["checkpoint"].attrs["aria-label"];
  elements["checkpoint"].listeners.click[0]();
  out.undoRearmed = elements["checkpoint"].textContent;
  escape();
  await tick();
  out.cancelCalls = toolCalls().length - beforeCancel;
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_js_resolves_compact_and_flat_tool_payloads(tmp_path):
    from fl_studio_mcp.tools.meta import console_tool_actions, console_tool_names

    harness_file = tmp_path / "harness.js"
    harness_file.write_text(_CONSOLE_HARNESS, encoding="utf-8")

    for compact in (True, False):
        html = session_console.build_console_html({
            "project": {"name": "Track", "path": "/tmp/Track.flp"},
            "versions": [{"id": "v0002", "parent": "v0001", "label": "Drop", "current": False,
                          "ops": 3, "ops_summary": "set tempo, add channels ×2"}],
            "morph": {"from": "snap_a", "to": "snap_b", "amount": 0.35,
                      "plugin": "Sytrus", "index": 4, "slot": -1, "location": "channel"},
            "tools": console_tool_names(compact),
            "tool_actions": console_tool_actions(compact),
        })
        page = tmp_path / f"page_{compact}.html"
        page.write_text(html, encoding="utf-8")
        proc = subprocess.run(["node", str(harness_file), str(page)], capture_output=True, text=True,
                              timeout=15, encoding="utf-8")
        assert proc.returncode == 0, proc.stderr
        out = json.loads(proc.stdout)

        # Buttons: the morph goes to the plugin the snapshots came from, and a rollback or
        # undo is followed by one quiet refresh so HEAD and the journal are current.
        morph_args = {"action": "morph", "snapshot_a": "snap_a", "snapshot_b": "snap_b", "t": 0.35,
                      "dry_run": False, "index": 4, "slot": -1, "location": "channel"}
        path = {"project_path": "/tmp/Track.flp"}
        if compact:
            refresh = {"name": "fl_project", "arguments": {"action": "session_console", "args": path}}
            assert out["calls"] == [
                refresh,
                {"name": "fl_project", "arguments": {"action": "version_diff", "args": {**path, "version_a": "v0001", "version_b": "v0002"}}},
                {"name": "fl_project", "arguments": {"action": "version_rollback", "args": {**path, "version_id": "v0002"}}},
                refresh,
                {"name": "fl_plugins", "arguments": {"action": "patch_morph", "args": morph_args}},
                {"name": "fl_project", "arguments": {"action": "rollback", "args": {"steps": 1, "dry_run": False}}},
                refresh,
            ]
        else:
            refresh = {"name": "fl_session_console", "arguments": path}
            assert out["calls"] == [
                refresh,
                {"name": "project_version_diff", "arguments": {**path, "version_a": "v0001", "version_b": "v0002"}},
                {"name": "project_version_rollback", "arguments": {**path, "version_id": "v0002"}},
                refresh,
                {"name": "plugin_patch_morph", "arguments": morph_args},
                {"name": "fl_rollback", "arguments": {"steps": 1, "dry_run": False}},
                refresh,
            ]

        assert out["badges"] == [["3 ops", "set tempo, add channels ×2"]]
        assert out["undoArmed"] == "Confirm?" and out["undoLabel"] == "Undo Last Action"
        assert out["morphEnabled"] is True

        # Diff: rendered as text into #diff-view, without touching the version list or project.
        assert out["diffHiddenBefore"] is True and out["diffHidden"] is False
        assert out["diff"] == [
            "v0001 → v0002",
            "Tempo", "120 → 128 (+8 BPM)",
            "title", "(none) → <b>Drop</b>",
            "Channels", "+1 added (Lead); ~1 changed (#0)",
            "Patterns", "−1 removed (Old)",
            "Clips", "+2 added; −1 removed",
            "Markers", "1 → 3",
        ]
        assert out["diffToast"] == "Diff v0001 → v0002 shown below the timeline"
        assert out["versionsAfterDiff"] == 1 and out["nameAfterDiff"] == "Track"
        assert out["rollbackToast"] == "Reopen Track.flp in FL Studio"

        # Non-console payloads are rejected; console payloads are merged.
        assert out["afterForeign"] == {"name": "Track", "versions": 1, "morphEnabled": True,
                                       "journal": ["No actions recorded."]}
        assert out["refreshAfterForeign"] == refresh["name"]
        assert out["afterConsole"]["name"] == "Renamed" and out["afterConsole"]["diffStillShown"] is True
        assert out["afterConsole"]["morphEnabled"] is False
        assert "two patch snapshots" in out["afterConsole"]["morphTitle"]
        assert out["morphCallsWithoutPair"] == 0
        assert out["diffLabel"] == "Diff v0002 against v0001"
        assert out["confirmLabel"] == "Confirm Rollback to v0002"
        assert out["closedDiff"] is True and out["cancelCalls"] == 0
        assert out["cancelledLabel"] == "Rollback to v0002"
        assert out["cancelledUndo"] == "Undo Last Action"
        assert out["rollbackRearmed"] == out["undoRearmed"] == "Confirm?"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("reload_fields,expected", [
    ({}, "Restored — reopen the project in FL Studio (File > Recent files)"),
    ({"reloaded": True, "reload_requested": True}, "Reloaded in FL Studio"),
    ({"reloaded": None, "reload_requested": True, "reload_note": "Check <Track.flp>"}, "Check <Track.flp>"),
    ({"reload_requested": True}, "Reload requested — FL Studio has not confirmed the load yet"),
])
def test_console_js_diff_identical_and_rollback_toast(tmp_path, reload_fields, expected):
    harness = _CONSOLE_HARNESS.replace(
        'if (/version_diff$/.test(key)) {',
        'if (/version_diff$/.test(key)) return { version_a: args.version_a, version_b: args.version_b, identical: true };\n'
        '  if (false) {',
    ).replace('reload_note: "Reopen Track.flp in FL Studio"', "..." + json.dumps(reload_fields))
    assert harness != _CONSOLE_HARNESS
    harness_file = tmp_path / "harness.js"
    harness_file.write_text(harness, encoding="utf-8")
    page = tmp_path / "page.html"
    page.write_text(session_console.build_console_html({
        "project": {"name": "Track", "path": "/tmp/Track.flp"},
        "versions": [{"id": "v0002", "parent": "v0001", "label": "Drop", "current": False}],
    }), encoding="utf-8")
    proc = subprocess.run(["node", str(harness_file), str(page)], capture_output=True, text=True,
                          timeout=15, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["diff"] == ["v0001 → v0002", "Identical"]
    assert out["diffToast"] == "Versions v0001 and v0002 are identical"
    assert out["rollbackToast"] == expected
    assert out["badges"] == []
    # No snapshot pair in the state: Apply Morph is disabled and sends nothing.
    assert out["morphEnabled"] is False
    assert [c["name"] for c in out["calls"]] == [
        "fl_session_console", "project_version_diff", "project_version_rollback", "fl_session_console",
        "fl_rollback", "fl_session_console",
    ]


def test_console_telemetry_cache_feeds_energy_and_meters():
    session_console.clear_telemetry()
    try:
        assert session_console.latest_telemetry() == {}
        assert session_console.record_meters({"flags": ["silent"]}) is None
        assert session_console.record_meters({"integrated_lufs": math.inf, "true_peak_dbtp": None}) is None
        assert session_console.record_sections({"sections": []}) is None
        assert session_console.latest_telemetry() == {}

        meters = session_console.record_meters({
            "integrated_lufs": -9.4, "true_peak_dbtp": -0.8, "correlation": 0.62, "target_lufs": -9.0,
            "sample_peak_dbfs": math.nan})
        assert meters == {"lufs_integrated": -9.4, "true_peak_db": -0.8, "correlation": 0.62}
        assert session_console.latest_telemetry() == {"meters": meters}

        result = {
            "sections": [
                {"label": "intro", "start_sec": 0.0, "end_sec": 8.0, "integrated_lufs": -14.0,
                 "true_peak_dbtp": -3.0, "stereo_width": 0.0},
                {"label": "drop", "start_sec": 8.0, "end_sec": 16.0, "integrated_lufs": -8.0,
                 "true_peak_dbtp": -0.5, "stereo_width": 1.0},
                {"label": "silence", "start_sec": 16.0, "end_sec": 24.0, "integrated_lufs": None},
                {"label": "bad", "start_sec": 5.0, "end_sec": 5.0, "integrated_lufs": -10.0},
            ],
            "reference": {"sections": [{"start_sec": 0.0, "end_sec": 8.0, "integrated_lufs": -12.0}]},
        }
        energy = session_console.record_sections(result, bpm=120.0)
        # 120 BPM in 4/4: one bar lasts 2 s.
        assert energy["axis_unit"] == "bar"
        assert energy["sections"] == [
            {"name": "intro", "start_bar": 0.0, "end_bar": 4.0},
            {"name": "drop", "start_bar": 4.0, "end_bar": 8.0},
            {"name": "silence", "start_bar": 8.0, "end_bar": 12.0},
        ]
        assert energy["current"] == [{"bar": 0.0, "lufs": -14.0}, {"bar": 4.0, "lufs": -14.0},
                                     {"bar": 4.0, "lufs": -8.0}, {"bar": 8.0, "lufs": -8.0}]
        assert energy["reference"] == [{"bar": 0.0, "lufs": -12.0}, {"bar": 4.0, "lufs": -12.0}]

        latest = session_console.latest_telemetry()
        assert latest["energy"]["target_lufs"] == -9.0 and latest["energy"]["sections"] == energy["sections"]
        # Gauges derived from the sections: power-mean loudness, loudest true peak, width as correlation.
        expected_lufs = 10 * math.log10((10 ** -1.4 + 10 ** -0.8) / 2)
        assert latest["meters"]["lufs_integrated"] == pytest.approx(expected_lufs, abs=0.01)
        assert latest["meters"]["true_peak_db"] == -0.5
        assert latest["meters"]["correlation"] == pytest.approx(0.5)
        # The copy is detached, and the whole thing is strict JSON the console accepts.
        latest["energy"]["sections"].clear()
        assert session_console.latest_telemetry()["energy"]["sections"]
        html = session_console.build_console_html(session_console.latest_telemetry())
        assert _state_json(html)["energy"]["axis_unit"] == "bar"

        # Without a tempo the axis stays in seconds.
        assert session_console.record_sections(result)["axis_unit"] == "sec"
        session_console.clear_telemetry()
        assert session_console.latest_telemetry() == {}
    finally:
        session_console.clear_telemetry()


def test_console_versions_carry_ops_and_morph_finds_same_plugin_pair(monkeypatch):
    from fl_studio_mcp import sound_design
    from fl_studio_mcp.tools import meta as meta_tools

    rows = meta_tools._console_versions({
        "ok": True, "current_version_id": "v0002",
        "versions": [
            {"id": "v0001", "label": "base", "created": "t1", "parent": None, "ops": []},
            {"id": "v0002", "label": "drop", "created": "t2", "parent": "v0001",
             "ops": ["set_tempo", "add_channels", "add_channels"]},
        ],
    })
    by_id = {r["id"]: r for r in rows}
    assert by_id["v0002"]["ops"] == 3 and by_id["v0002"]["current"] is True
    assert "×2" in by_id["v0002"]["ops_summary"] and "tempo" in by_id["v0002"]["ops_summary"]
    assert by_id["v0001"]["ops"] == 0 and by_id["v0001"]["ops_summary"] == ""
    assert all("diff" not in r for r in rows)  # no invented added/removed counts
    assert meta_tools._console_versions(None) == [] and meta_tools._console_versions({"ok": False}) == []

    snapshots = [
        {"name": "serum_new", "plugin": "Serum", "param_count": 9, "saved_at": 400.0},
        {"name": "sytrus_b", "plugin": "Sytrus", "param_count": 9, "saved_at": 300.0},
        {"name": "nameless", "plugin": "", "param_count": 1, "saved_at": 250.0},
        {"name": "sytrus_a", "plugin": "Sytrus", "param_count": 9, "saved_at": 200.0},
        {"name": "serum_old", "plugin": "Serum", "param_count": 9, "saved_at": 100.0},
    ]
    loaded = []

    def load(name):
        loaded.append(name)
        return {"name": name, "plugin": "Sytrus", "location": "mixer", "index": 7, "slot": 2}

    monkeypatch.setattr(sound_design, "list_patch_snapshots", lambda *a, **k: {"ok": True, "snapshots": snapshots})
    monkeypatch.setattr(sound_design, "load_patch_snapshot", load)
    # Serum's newest snapshot is the most recent of all, so its pair wins: older -> newer.
    assert meta_tools._console_morph() == {
        "from": "serum_old", "to": "serum_new", "amount": 0.0, "plugin": "Serum",
        "index": 7, "slot": 2, "location": "mixer"}
    assert loaded == ["serum_new"]

    # A snapshot file that vanished still gives a pair, just without coordinates.
    def gone(name):
        raise ValueError("no such snapshot")

    monkeypatch.setattr(sound_design, "load_patch_snapshot", gone)
    assert meta_tools._console_morph() == {"from": "serum_old", "to": "serum_new", "amount": 0.0, "plugin": "Serum"}

    # No two snapshots of one plugin: no morph pair.
    monkeypatch.setattr(sound_design, "list_patch_snapshots", lambda *a, **k: {"ok": True, "snapshots": snapshots[:2]})
    assert meta_tools._console_morph() is None


def test_version_tools_resolve_the_live_project_path(monkeypatch, tmp_path):
    from fl_studio_mcp import fl_windows, flp_builder, flp_transaction
    from fl_studio_mcp.tools import project as project_tools
    from test_fl_windows import Registrar

    flp = tmp_path / "Live.flp"
    flp_builder.build_flp(flp, tempo=120.0, title="Live",
                          channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}], dry_run=False)
    assert project_tools._resolve_project_path(str(flp)) == (str(flp), None)

    reg = Registrar()
    project_tools.register(reg)
    seen = []

    def resolve(*, window_title):
        seen.append(window_title)
        return {"ok": True, "path": str(flp)}

    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "Live.flp - FL Studio 2026", raising=False)
    monkeypatch.setattr(flp_transaction, "resolve_live_project_path", resolve)
    assert project_tools._resolve_project_path(None) == (str(flp), None)
    explicit = reg.tools["project_versions"](project_path=str(flp))
    live = reg.tools["project_versions"]()
    assert live["ok"] is True and live == explicit
    assert seen == ["Live.flp - FL Studio 2026"] * 2

    # An unsaved project answers the same structured error from every version tool.
    unsaved = {"ok": False, "error": "unsaved_project", "hint": "Save the project (Ctrl+S) first."}
    monkeypatch.setattr(flp_transaction, "resolve_live_project_path", lambda *, window_title: dict(unsaved))
    assert reg.tools["project_versions"]() == unsaved
    assert reg.tools["project_version_diff"](version_a="v0001", version_b="head") == unsaved
    assert reg.tools["project_version_rollback"](version_id="v0001") == unsaved
    assert reg.tools["project_tx_begin"]() == unsaved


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
