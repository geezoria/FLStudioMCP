"""Wave 2 integration tests: linked automation, offline mixer routing, diffing,
split server lock, live profile/telemetry resources, and compact/dynamic rich media.
"""

from __future__ import annotations

import base64
import json
import math
import struct
import threading
import wave
from pathlib import Path
from typing import Any

import anyio
import pytest
from anyio import create_task_group, fail_after, to_thread
from mcp.client import Client
from mcp.server.mcpserver import Context, MCPServer
from mcp.types import (
    CallToolResult,
    ElicitResult,
    ImageContent,
    TextContent,
)

from fl_studio_mcp import (
    flp_automation,
    flp_builder,
    flp_parser,
    flp_routing,
    flp_writer,
    job_manager,
    mcp_ux,
    project_memory,
    session_console,
)
from fl_studio_mcp.action_journal import ActionJournal
from fl_studio_mcp.flp_transaction import FlpTransactionManager
from fl_studio_mcp.server import (
    LIVE_FL_RESOURCES,
    OFFLINE_NON_BLOCKING_TOOLS,
    _is_live_fl_resource,
    _is_non_blocking_tool_call,
    _record_call_outcome,
    build_app,
)
from fl_studio_mcp.tools._compact import RouterDef, _make_router
from fl_studio_mcp.tools._meta import ToolRegistrar, ToolSpec

PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfe\xa7\x35\x81\x84"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _write_wav(path: Path, *, seconds: float = 0.2, rate: int = 16000) -> Path:
    n = int(seconds * rate)
    raw = bytearray()
    for i in range(n):
        sample = int(0.4 * 32767 * math.sin(2 * math.pi * 440 * i / rate))
        raw += sample.to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(raw))
    return path


def _synthetic_chain() -> dict[str, Any]:
    ev212 = bytes(52)
    state = bytes(range(48))
    pid = ((0x7000 + (0 << 6) + 0) << 16) | 3
    return {
        "slots": [{"slot": 0, "plugin": "Fruity Parametric EQ 2", "ev212": ev212, "ev213": state}],
        "ev225_raw": struct.pack("<III", 0, pid, 777),
    }


def _base_song(path: Path) -> Path:
    flp_builder.build_flp(
        path,
        tempo=128.0,
        title="Base Song",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Bass", "kind": "sampler", "mixer_track": 2},
        ],
        patterns=[
            {"index": 1, "name": "Beat", "notes": [{"channel": 0, "midi": 36, "start_bar": 0, "length_bars": 0.25}]}
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1}],
        mixer_tracks={"1": "Kick", "2": "Bass", "5": "Drum Bus", "6": "Reverb"},
        dry_run=False,
    )
    return path


# ---------------------------------------------------------------------------
# 1. flp_builder: linked automation + mixer routing (fresh & enriched)
# ---------------------------------------------------------------------------


def test_build_flp_fresh_linked_automation_and_mixer_routing(tmp_path: Path):
    assert flp_builder.automation_target_supported() is True
    out = tmp_path / "fresh_wired.flp"
    res = flp_builder.build_flp(
        out,
        tempo=140.0,
        title="Wired Fresh",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Bass", "kind": "generator", "plugin": "Sytrus", "mixer_track": 2},
            {
                "name": "Bus Vol",
                "kind": "automation_clip",
                "points": [{"bar": 0, "value": 0.0}, {"bar": 4, "value": 1.0}],
                "target": {"kind": "mixer_volume", "track": 10},
                "formula": "1-Input",
            },
            {
                "name": "Tempo Ramp",
                "kind": "automation_clip",
                "points": [{"bar": 0, "value": 0.3}, {"bar": 2, "value": 0.8}],
                "target": {"kind": "tempo", "formula": "Input*0.5+0.25"},
            },
            {
                "name": "Unlinked Clip",
                "kind": "automation_clip",
                "points": [{"bar": 0, "value": 0.5}],
            },
        ],
        mixer_chains={"1": _synthetic_chain()},
        mixer_routes=[
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 20},                      # auto-allocates insert 20 (> default 16)
            {"src": 1, "dst": 2, "sidechain": True},    # sidechain 0.0
            {"src": 2, "dst": 10, "level": 0.4},        # explicit send level
        ],
        placements=[
            {"channel": 2, "track": 1, "start_bar": 1, "length_bars": 4},
            {"channel": 3, "track": 2, "start_bar": 1, "length_bars": 2},
        ],
        dry_run=False,
    )
    assert res["ok"] is True
    assert res["verified"]["warnings"] == []
    assert res["verified"]["automation_link_count"] == 2

    raw = out.read_bytes()
    parsed = flp_parser._inspect(raw)
    assert parsed["ok"] and not parsed["warnings"]
    assert [c["name"] for c in parsed["channels"]] == [
        "Kick", "Bass", "Bus Vol", "Tempo Ramp", "Unlinked Clip",
    ]

    links = flp_automation.decode_automation_links(raw)
    assert len(links) == 2
    assert (links[0]["channel_index"], links[0]["kind"], links[0]["track"], links[0]["formula"]) == (
        2, "mixer_volume", 10, "1-Input",
    )
    assert (links[1]["channel_index"], links[1]["kind"], links[1]["formula"]) == (
        3, "tempo", "Input*0.5+0.25",
    )

    routing = flp_routing.decode_mixer_routing(raw)
    assert routing["track_count"] == 22  # Master + 20 inserts + Current
    assert routing["by_track"][1] == [
        {"src": 1, "dst": 2, "enabled": True, "level": 0.0, "sidechain": True},
        {"src": 1, "dst": 20, "enabled": True, "level": None, "sidechain": False},
    ]
    assert routing["by_track"][2] == [
        {"src": 2, "dst": 0, "enabled": True, "level": None, "sidechain": False},
        {"src": 2, "dst": 10, "enabled": True, "level": 0.4, "sidechain": False},
    ]

    # Chain FX params in ev 225 survived mixer_routes merge!
    from fl_studio_mcp import patch_mine

    ev225_list = [bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(raw)[22:]) if k == 225]
    assert len(ev225_list) == 1
    fx_rows = [r for r in patch_mine.decode_ev225(ev225_list[0]) if r["scope"] == "slot"]
    assert [(r["track"], r["slot"], r["value"]) for r in fx_rows] == [(1, 0, 777)]


def test_build_flp_enrich_existing_linked_automation_and_mixer_routes(tmp_path: Path):
    base = _base_song(tmp_path / "base.flp")
    enriched = tmp_path / "enriched.flp"
    res = flp_builder.build_flp(
        enriched,
        source_path=base,
        channels=[
            {"name": "Lead", "kind": "generator", "plugin": "FLEX", "mixer_track": 3},
            {
                "name": "Lead Pitch",
                "kind": "automation_clip",
                "points": [{"bar": 0, "value": 0.5}, {"bar": 2, "value": 1.0}],
                "target": {"kind": "channel_pitch", "channel": 2},
                "formula": "Input*0.8",
            },
        ],
        mixer_routes=[
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 5},
            {"src": 1, "dst": 2, "sidechain": True},
            {"src": 3, "dst": 6, "level": 0.35},
        ],
        placements=[{"channel": 3, "track": 3, "start_bar": 1, "length_bars": 2}],
        dry_run=False,
    )
    assert res["ok"] is True
    assert res["verified"]["automation_link_count"] == 1

    raw = enriched.read_bytes()
    links = flp_automation.decode_automation_links(raw)
    assert len(links) == 1
    assert links[0]["channel_index"] == 3  # 2 existing channels + 1 added Lead -> index 3!
    assert links[0]["kind"] == "channel_pitch"
    assert links[0]["channel"] == 2
    assert links[0]["formula"] == "Input*0.8"

    routing = flp_routing.decode_mixer_routing(raw)
    assert routing["by_track"][1] == [
        {"src": 1, "dst": 2, "enabled": True, "level": 0.0, "sidechain": True},
        {"src": 1, "dst": 5, "enabled": True, "level": None, "sidechain": False},
    ]
    assert routing["by_track"][3] == [
        {"src": 3, "dst": 0, "enabled": True, "level": None, "sidechain": False},
        {"src": 3, "dst": 6, "enabled": True, "level": 0.35, "sidechain": False},
    ]

    # Validation errors on bad automation link / mixer route specs
    with pytest.raises(ValueError, match="requires a 'target'"):
        flp_builder.build_flp(
            tmp_path / "bad_formula.flp",
            channels=[{"kind": "automation_clip", "points": [{"bar": 0, "value": 0.5}], "formula": "1-Input"}],
        )
    with pytest.raises(ValueError, match="feedback cycle"):
        flp_builder.build_flp(
            tmp_path / "cycle.flp",
            mixer_routes=[{"src": 1, "dst": 2}, {"src": 2, "dst": 1}],
        )


# ---------------------------------------------------------------------------
# 2. flp_transaction + flp_writer.diff_flp: linked automation & mixer routing
# ---------------------------------------------------------------------------


def test_transaction_linked_automation_and_both_routing_shapes_and_diff(tmp_path: Path):
    proj = _base_song(tmp_path / "song.flp")
    mgr = FlpTransactionManager()

    # Tx 1: add_channels + linked add_automation_clip (with formula) + flat set_mixer_routing
    tx1 = mgr.begin(proj, label="Wire sidechain and linked cutoff")["tx_id"]
    with pytest.raises(ValueError, match="Unsupported or unverified"):
        mgr.queue(
            tx1, "add_automation_clip",
            points=[{"bar": 0, "value": 0.0}],
            target={"kind": "bogus_target"},
        )
    with pytest.raises(ValueError, match="requires 'target'"):
        mgr.queue(tx1, "add_automation_clip", points=[{"bar": 0, "value": 0.0}], formula="1-Input")
    with pytest.raises(ValueError, match="replace=True"):
        mgr.queue(tx1, "set_mixer_routing", routes=[{"src": 1, "dst": 2}], replace=True)

    mgr.queue(tx1, "add_channels", channels=[{"name": "Pad", "kind": "sampler", "mixer_track": 3}])
    mgr.queue(
        tx1,
        "add_automation_clip",
        name="Pad Vol Auto",
        points=[{"bar": 0, "value": 0.0}, {"bar": 4, "value": 1.0}],
        track=2,
        start_bar=1.0,
        target={"kind": "mixer_volume", "track": 3},
        formula="1-Input",
    )
    mgr.queue(
        tx1,
        "set_mixer_routing",
        routes=[
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 5},
            {"src": 1, "dst": 2, "sidechain": True},
        ],
    )

    pv1 = mgr.preview(tx1)
    assert pv1["ok"] is True
    diff1 = pv1["diff"]
    assert diff1["musically_identical"] is False
    assert diff1["unclassified_binary_changes"] is False
    assert diff1["automation_links"]["added_count"] == 1
    added_link = diff1["automation_links"]["added"][0]
    assert added_link["channel_index"] == 3  # 2 base + 1 Pad -> index 3!
    assert added_link["kind"] == "mixer_volume" and added_link["track"] == 3
    assert added_link["formula"] == "1-Input"
    assert diff1["mixer_routing"]["added_count"] == 2
    assert diff1["mixer_routing"]["removed_count"] == 1
    assert any(r["src"] == 1 and r["dst"] == 2 and r["sidechain"] is True for r in diff1["mixer_routing"]["added"])
    assert diff1["mixer_routing"]["removed"] == [
        {"src": 1, "dst": 0, "enabled": True, "level": None, "sidechain": False}
    ]

    res1 = mgr.commit(tx1, check_changed_fn=lambda: False)
    assert res1["ok"] is True and res1["version_id"] == "v0002"
    links_disk = flp_automation.decode_automation_links(proj.read_bytes())
    assert len(links_disk) == 1 and links_disk[0]["channel_index"] == 3 and links_disk[0]["formula"] == "1-Input"

    # Tx 2 (routing-only, skips build_flp!): W1-B per-track shape with replace=True & level update
    tx2 = mgr.begin(proj, label="Replace track 2 routing")["tx_id"]
    mgr.queue(
        tx2,
        "set_mixer_routing",
        mixer_track=2,
        routes=[{"to": 5, "level": 0.65}, {"to": 6, "sidechain": True}],
        replace=True,
    )
    pv2 = mgr.preview(tx2)
    assert pv2["ok"] is True
    assert pv2["edits"][0]["op"] == "set_mixer_routing"
    assert pv2["edits"][0]["mixer_track"] == 2 and pv2["edits"][0]["replace"] is True
    assert pv2["diff"]["musically_identical"] is False
    assert pv2["diff"]["unclassified_binary_changes"] is False
    assert pv2["diff"]["mixer_routing"]["removed"] == [
        {"src": 2, "dst": 0, "enabled": True, "level": None, "sidechain": False}
    ]
    assert pv2["diff"]["mixer_routing"]["added"] == [
        {"src": 2, "dst": 5, "enabled": True, "level": 0.65, "sidechain": False},
        {"src": 2, "dst": 6, "enabled": True, "level": 0.0, "sidechain": True},
    ]

    res2 = mgr.commit(tx2, check_changed_fn=lambda: False)
    assert res2["ok"] is True
    routing_disk = flp_routing.decode_mixer_routing(proj.read_bytes())
    assert routing_disk["by_track"][2] == [
        {"src": 2, "dst": 5, "enabled": True, "level": 0.65, "sidechain": False},
        {"src": 2, "dst": 6, "enabled": True, "level": 0.0, "sidechain": True},
    ]

    # Tx 3: change send level 2 -> 5 from 0.65 to 0.25 -> detected in diff["mixer_routing"]["changed"]!
    tx3 = mgr.begin(proj, label="Adjust send level")["tx_id"]
    mgr.queue(tx3, "set_mixer_routing", mixer_track=2, routes=[{"to": 5, "level": 0.25}], replace=False)
    pv3 = mgr.preview(tx3)
    assert pv3["diff"]["musically_identical"] is False
    assert pv3["diff"]["unclassified_binary_changes"] is False
    assert pv3["diff"]["mixer_routing"]["changed_count"] == 1
    chg = pv3["diff"]["mixer_routing"]["changed"][0]
    assert (chg["src"], chg["dst"]) == (2, 5)
    assert chg["changes"]["level"] == {"before": 0.65, "after": 0.25}
    mgr.abort(tx3)

    # Tx 4: feedback cycle fails cleanly at preview time
    tx4 = mgr.begin(proj, label="Bad cycle")["tx_id"]
    mgr.queue(tx4, "set_mixer_routing", routes=[{"src": 5, "dst": 1}])
    with pytest.raises(ValueError, match="feedback cycle"):
        mgr.preview(tx4)
    mgr.abort(tx4)


def test_diff_flp_detects_isolated_link_and_formula_and_route_changes(tmp_path: Path):
    base = tmp_path / "a.flp"
    flp_builder.build_flp(
        base,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Auto", "kind": "automation_clip", "points": [{"bar": 0, "value": 0.0}, {"bar": 2, "value": 1.0}]},
        ],
        dry_run=False,
    )
    # Only inject a link (no channel/envelope/pattern changes)
    linked = tmp_path / "b.flp"
    linked.write_bytes(
        flp_automation.inject_automation_links(
            base.read_bytes(),
            [{"channel_index": 1, "target": {"kind": "mixer_volume", "track": 1}}],
        )
    )
    d_add = flp_writer.diff_flp(base, linked)
    assert d_add["musically_identical"] is False
    assert d_add["unclassified_binary_changes"] is False
    assert d_add["automation_links"]["added_count"] == 1
    assert d_add["automation_links"]["added"][0]["kind"] == "mixer_volume"

    # Change ONLY the formula on that link
    linked_formula = tmp_path / "c.flp"
    linked_formula.write_bytes(
        flp_automation.inject_automation_links(
            base.read_bytes(),
            [{"channel_index": 1, "target": {"kind": "mixer_volume", "track": 1, "formula": "1-Input"}}],
        )
    )
    d_chg = flp_writer.diff_flp(linked, linked_formula)
    assert d_chg["musically_identical"] is False
    assert d_chg["unclassified_binary_changes"] is False
    assert d_chg["automation_links"]["changed_count"] == 1
    assert d_chg["automation_links"]["changed"][0]["changes"]["formula"] == {"before": None, "after": "1-Input"}

    # Change ONLY a mixer route (add sidechain)
    routed = tmp_path / "d.flp"
    routed.write_bytes(
        flp_routing.apply_mixer_routing(base.read_bytes(), [{"src": 1, "dst": 2, "sidechain": True}])
    )
    d_route = flp_writer.diff_flp(base, routed)
    assert d_route["musically_identical"] is False
    assert d_route["unclassified_binary_changes"] is False
    assert d_route["mixer_routing"]["added"] == [
        {"src": 1, "dst": 2, "enabled": True, "level": 0.0, "sidechain": True}
    ]


# ---------------------------------------------------------------------------
# 3. server.py: split non-blocking lock, outcome journaling & live resources
# ---------------------------------------------------------------------------


def test_split_lock_classification_flat_compact_and_resources():
    # Flat offline tools
    for name in (
        "audio_separate_stems", "audio_remix_to_flp", "audio_index_samples", "audio_search_samples",
        "audio_loudness_report", "audio_compare_reference", "audio_analyze", "audio_slice",
        "audio_synthesize_oneshot", "audio_transcribe_drums", "audio_extract_structure",
        "plugin_patch_mine_index", "plugin_patch_mine_search",
        "project_inspect_flp", "project_audit_flp", "project_diff_flp", "project_flp_arrange",
        "project_flp_build", "project_flp_add_automation", "project_midi_to_flp",
        "project_versions", "project_version_diff", "project_memory_update",
        "project_style_dna", "piano_roll_export_fsc", "piano_roll_import_fsc",
        "fl_list_toolsets", "fl_search_tools", "fl_run_benchmark", "fl_history",
        "fl_job_status", "fl_job_list", "fl_job_cancel", "fl_job_result",
    ):
        assert name in OFFLINE_NON_BLOCKING_TOOLS
        assert _is_non_blocking_tool_call(name, {}) is True

    # project_memory_get only bypasses the FL lock when auto_populate=False (R1-H1/R3-C2)
    assert "project_memory_get" not in OFFLINE_NON_BLOCKING_TOOLS
    assert _is_non_blocking_tool_call("project_memory_get", {}) is False
    assert _is_non_blocking_tool_call("project_memory_get", {"auto_populate": True}) is False
    assert _is_non_blocking_tool_call("project_memory_get", {"auto_populate": False}) is True
    assert _is_non_blocking_tool_call("fl_project", {"action": "memory_get", "args": {"auto_populate": False}}) is True
    assert _is_non_blocking_tool_call("fl_project", {"action": "memory_get", "args": {}}) is False

    # fl_setup check vs mutating actions (flat & compact)
    assert _is_non_blocking_tool_call("fl_setup", {"action": "check"}) is True
    assert _is_non_blocking_tool_call("fl_setup", {}) is True
    assert _is_non_blocking_tool_call("fl_setup", {"action": "install"}) is False
    assert _is_non_blocking_tool_call("fl_project", {"action": "setup", "args": {"action": "check"}}) is True
    assert _is_non_blocking_tool_call("fl_project", {"action": "fl_setup", "args": {"action": "check"}}) is True
    assert _is_non_blocking_tool_call("fl_project", {"action": "setup", "args": {"action": "repair"}}) is False

    # Compact router actions (short aliases, full names, and help)
    assert _is_non_blocking_tool_call("fl_audio", {"action": "separate_stems"}) is True
    assert _is_non_blocking_tool_call("fl_audio", {"action": "audio_separate_stems"}) is True
    assert _is_non_blocking_tool_call("fl_project", {"action": "inspect_flp"}) is True
    assert _is_non_blocking_tool_call("fl_project", {"action": "job_status"}) is True
    assert _is_non_blocking_tool_call("fl_project", {"action": "history"}) is True
    assert _is_non_blocking_tool_call("fl_plugins", {"action": "patch_mine_search"}) is True
    assert _is_non_blocking_tool_call("fl_piano_roll", {"action": "export_fsc"}) is True
    assert _is_non_blocking_tool_call("fl_mixer", {"action": "help"}) is True

    # Live FL tools MUST still acquire the lock!
    for name, args in (
        ("mixer_count", {}),
        ("piano_roll_add_notes", {"notes": []}),
        ("project_save", {}),
        ("project_tx_commit", {"tx_id": "abc"}),
        ("fl_mixer", {"action": "count"}),
        ("fl_piano_roll", {"action": "add_notes"}),
        ("fl_audio", {"action": "capture_live"}),
        ("fl_project", {"action": "save"}),
    ):
        assert _is_non_blocking_tool_call(name, args) is False

    # Live vs local resources
    for uri in LIVE_FL_RESOURCES:
        assert _is_live_fl_resource({"uri": uri}) is True
    for uri in ("fl://profile", "fl://telemetry", "ui://flmcp/session-console"):
        assert _is_live_fl_resource({"uri": uri}) is False


def test_offline_tools_and_local_resources_bypass_fl_state_lock_concurrently(monkeypatch, tmp_path: Path):
    from fl_studio_mcp.tools import mixer as mixer_tools

    proj = _base_song(tmp_path / "concurrent.flp")
    monkeypatch.setenv("FLMCP_TOOLSETS", "all,compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setenv("FLMCP_PROFILE_PATH", str(tmp_path / "profile.json"))

    live_entered = threading.Event()
    release_live = threading.Event()

    class BlockingBridge:
        def call(self, action: str, **_params: Any) -> dict[str, Any]:
            assert action == "mixer.count"
            live_entered.set()
            release_live.wait(5)
            return {"count": 16}

    monkeypatch.setattr(mixer_tools, "get_client", BlockingBridge)

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client, create_task_group() as tasks:
            tasks.start_soon(client.call_tool, "mixer_count", {})
            try:
                assert await to_thread.run_sync(live_entered.wait, 2)
                # While `mixer_count` holds `fl_state_lock`, offline flat tools, offline compact
                # router calls, and non-live resources MUST all complete immediately!
                with fail_after(2):
                    flat_res = await client.call_tool("project_inspect_flp", {"path": str(proj)})
                    assert not flat_res.is_error and flat_res.structured_content["tempo"] == 128.0

                    compact_res = await client.call_tool(
                        "fl_project", {"action": "inspect_flp", "args": {"path": str(proj)}},
                    )
                    assert not compact_res.is_error and compact_res.structured_content["tempo"] == 128.0

                    prof_res = await client.read_resource("fl://profile")
                    assert json.loads(prof_res.contents[0].text)["schema_version"] == 1

                    tel_res = await client.read_resource("fl://telemetry")
                    tel_data = json.loads(tel_res.contents[0].text)
                    assert isinstance(tel_data["jobs"], list)

                    console_res = await client.read_resource("ui://flmcp/session-console")
                    assert "<!doctype html" in console_res.contents[0].text.lower()
            finally:
                release_live.set()

    anyio.run(exercise)


def test_live_profile_and_telemetry_resources(monkeypatch, tmp_path: Path):
    profile_path = tmp_path / "profile.json"
    monkeypatch.setenv("FLMCP_PROFILE_PATH", str(profile_path))
    project_memory.update_producer_profile(
        {"genre": "Drum & Bass", "target_lufs": -8.5, "preferred_fx_chains": ["glue_bus"]},
        path=profile_path,
    )
    session_console.clear_telemetry()
    session_console.record_meters({"integrated_lufs": -9.2, "true_peak_dbtp": -0.8, "correlation": 0.72})

    job_manager.reset_job_manager(wait=True)  # an earlier test may have shut the shared one down
    mgr = job_manager.get_job_manager()
    job_info = mgr.submit("test_telemetry", lambda _ctx: {"ok": True}, label="W2 telemetry check")
    mgr.result(job_info["job_id"], wait_sec=5.0)

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            resources = {str(r.uri): r for r in (await client.list_resources()).resources}
            assert "fl://profile" in resources
            assert "fl://telemetry" in resources
            assert resources["fl://profile"].mime_type == "application/json" and resources["fl://profile"].title
            assert resources["fl://telemetry"].mime_type == "application/json" and resources["fl://telemetry"].title

            prof_raw = (await client.read_resource("fl://profile")).contents[0]
            assert prof_raw.mime_type == "application/json"
            prof = json.loads(prof_raw.text)
            assert prof["defaults"]["genre"] == "Drum & Bass"
            assert prof["defaults"]["target_lufs"] == -8.5
            assert prof["preferred_fx_chains"] == ["glue_bus"]

            tel_raw = (await client.read_resource("fl://telemetry")).contents[0]
            assert tel_raw.mime_type == "application/json"
            tel = json.loads(tel_raw.text)
            assert tel["meters"]["lufs_integrated"] == -9.2
            assert isinstance(tel["jobs"], list)
            assert any(j["job_id"] == job_info["job_id"] for j in tel["jobs"])
            assert isinstance(tel["active_job_count"], int)

    try:
        anyio.run(exercise)
    finally:
        session_console.clear_telemetry()


def test_record_call_outcome_handles_rich_call_tool_results(tmp_path: Path):
    png = tmp_path / "plot.png"
    png.write_bytes(PNG_BYTES)
    wav = _write_wav(tmp_path / "clip.wav")

    journal = ActionJournal(persist=False)
    rich = mcp_ux.build_rich_call_result({
        "ok": True,
        "summary": "rendered",
        "_media": [
            mcp_ux.make_media_entry("image", png, label="Spectrum"),
            mcp_ux.make_media_entry("audio", wav, label="Preview"),
        ],
    })
    _record_call_outcome(journal, "audio_synthesize_oneshot", {"kind": "kick"}, rich)
    entries = journal.history(limit=5)["entries"]
    assert len(entries) == 1 and entries[0]["ok"] is True

    # Error CallToolResult where text block is after an ImageContent block
    err_res = CallToolResult(
        is_error=True,
        content=[
            ImageContent(type="image", data=base64.b64encode(PNG_BYTES).decode("ascii"), mime_type="image/png"),
            TextContent(type="text", text="ValueError: bad gain"),
        ],
    )
    _record_call_outcome(journal, "mixer_set_volume", {"track": 1}, err_res)
    entries = journal.history(limit=5)["entries"]
    assert entries[0]["ok"] is False and entries[0]["error"] == "ValueError: bad gain"


# ---------------------------------------------------------------------------
# 4. tools/_toolsets.py & tools/_compact.py: dynamic server_fn & compact rich media / async / ctx
# ---------------------------------------------------------------------------


def test_dynamic_enable_toolsets_registers_server_fn_for_rich_media(monkeypatch, tmp_path: Path):
    from fl_studio_mcp import flp_parser as flp_parser_mod

    png = tmp_path / "shot.png"
    png.write_bytes(PNG_BYTES)
    wav = _write_wav(tmp_path / "preview.wav")

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setattr(
        flp_parser_mod,
        "inspect_flp",
        lambda path: {
            "ok": True,
            "path": str(path),
            "_media": [
                mcp_ux.make_media_entry("image", png, label="Waveform"),
                mcp_ux.make_media_entry("audio", wav, label="Audio"),
            ],
        },
    )

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            # 1) Calling through compact router emits rich media blocks!
            compact_res = await client.call_tool(
                "fl_project", {"action": "inspect_flp", "args": {"path": "demo.flp"}},
            )
            assert not compact_res.is_error
            assert [b.type for b in compact_res.content] == ["text", "image", "audio", "resource_link"]
            assert compact_res.structured_content["ok"] is True
            assert "_media" not in compact_res.structured_content
            assert [a["delivered"] for a in compact_res.structured_content["media_attachments"]] == [
                "inline", "inline+link",
            ]

            # 2) Dynamically enabling the flat tool registers spec.server_fn -> also emits rich media!
            enabled = await client.call_tool("fl_enable_toolsets", {"enable": ["project_inspect_flp"]})
            assert not enabled.is_error and "project_inspect_flp" in enabled.structured_content["added"]

            flat_res = await client.call_tool("project_inspect_flp", {"path": "demo.flp"})
            assert not flat_res.is_error
            assert [b.type for b in flat_res.content] == ["text", "image", "audio", "resource_link"]
            assert flat_res.structured_content["ok"] is True
            assert "_media" not in flat_res.structured_content
            assert [a["delivered"] for a in flat_res.structured_content["media_attachments"]] == [
                "inline", "inline+link",
            ]

    anyio.run(exercise)


def test_compact_router_rich_media_async_progress_and_elicitation(tmp_path: Path):
    png = tmp_path / "img.png"
    png.write_bytes(PNG_BYTES)
    wav = _write_wav(tmp_path / "tone.wav")

    server = MCPServer("compact-ux-test")
    specs: list[ToolSpec] = []
    registrar = ToolRegistrar(server, lambda _name: False, group="ux", on_spec=lambda s, _e: specs.append(s))

    @registrar.read("Async Media")
    async def ux_async_media(label: str = "chart") -> dict[str, Any]:
        """Return image and audio asynchronously."""
        return {
            "ok": True,
            "label": label,
            "_media": [
                mcp_ux.make_media_entry("image", png, label=label),
                mcp_ux.make_media_entry("audio", wav, label="tone"),
            ],
        }

    @registrar.read("Async Progress")
    async def ux_async_progress(ctx: Context) -> dict[str, Any]:
        """Report async progress through compact router."""
        await mcp_ux.report_progress_async(ctx, 0.5, message="async-half")
        return {"ok": True, "kind": "async"}

    @registrar.read("Sync Progress")
    def ux_sync_progress(ctx: Context) -> dict[str, Any]:
        """Report sync worker-thread progress through compact router."""
        mcp_ux.report_progress_sync(ctx, 0.75, message="sync-three-quarters")
        return {"ok": True, "kind": "sync"}

    @registrar.write("Confirm Action")
    async def ux_confirm(ctx: Context) -> dict[str, Any]:
        """Elicit user confirmation through compact router."""
        return await mcp_ux.confirm_or_elicit(ctx, message="Apply change?", summary={"count": 2})

    @registrar.read("Unannotated Ctx Async")
    async def ux_unannotated_ctx(ctx: Any = None, tag: str = "x") -> dict[str, Any]:
        """Accept unannotated ctx kwarg in an async tool."""
        await mcp_ux.report_progress_async(ctx, 1.0, message=f"unannotated-{tag}")
        return {"ok": True, "has_ctx": ctx is not None}

    @registrar.read("Awaitable Returning Sync")
    def ux_awaitable_sync() -> Any:
        """Sync wrapper returning an awaitable coroutine."""
        async def _inner() -> dict[str, Any]:
            return {"ok": True, "awaited": True}

        return _inner()

    rdef = RouterDef(
        name="fl_ux_test",
        title="UX Test Router",
        purpose="Test rich media, progress, async and elicitation through compact routers.",
        when_to_use="Unit testing only.",
        behavior="In-memory test router.",
        args_hint="JSON args.",
        groups=("ux",),
        prefixes=("ux_",),
        selector=lambda s: s.group == "ux",
    )
    journal = ActionJournal(persist=False)
    for spec in specs:
        if spec.annotations.read_only_hint:
            journal.mark_read_only(spec.name)
    fn, desc, ann = _make_router(rdef, specs, journal)
    server.add_tool(fn, name=rdef.name, title=rdef.title, description=desc, annotations=ann)

    progress_events: list[tuple[float, float | None, str | None]] = []
    elicit_messages: list[str] = []

    async def on_progress(p: float, total: float | None, message: str | None) -> None:
        progress_events.append((p, total, message))

    async def on_elicit(_context: Any, params: Any) -> ElicitResult:
        elicit_messages.append(params.message)
        return ElicitResult(action="accept", content={"confirmed": True})

    async def exercise() -> None:
        async with Client(server, mode="legacy", elicitation_callback=on_elicit) as client:
            media = await client.call_tool("fl_ux_test", {"action": "async_media", "args": {"label": "eq"}})
            assert not media.is_error
            assert [b.type for b in media.content] == ["text", "image", "audio", "resource_link"]
            assert media.structured_content["label"] == "eq"
            assert base64.b64decode(media.content[1].data) == PNG_BYTES

            p_async = await client.call_tool(
                "fl_ux_test", {"action": "async_progress"}, progress_callback=on_progress,
            )
            assert not p_async.is_error and p_async.structured_content == {"ok": True, "kind": "async"}

            p_sync = await client.call_tool(
                "fl_ux_test", {"action": "sync_progress"}, progress_callback=on_progress,
            )
            assert not p_sync.is_error and p_sync.structured_content == {"ok": True, "kind": "sync"}

            elicit_res = await client.call_tool("fl_ux_test", {"action": "confirm"})
            assert not elicit_res.is_error
            assert elicit_res.structured_content == {"approved": True, "mode": "elicited", "data": {"confirmed": True}}

            unann = await client.call_tool(
                "fl_ux_test", {"action": "unannotated_ctx", "args": {"tag": "ok"}}, progress_callback=on_progress,
            )
            assert not unann.is_error and unann.structured_content == {"ok": True, "has_ctx": True}

            aw = await client.call_tool("fl_ux_test", {"action": "awaitable_sync"})
            assert not aw.is_error and aw.structured_content == {"ok": True, "awaited": True}

    anyio.run(exercise)
    assert [m for _, _, m in progress_events] == ["async-half", "sync-three-quarters", "unannotated-ok"]
    assert elicit_messages == ["Apply change?"]
    assert journal.history(limit=5)["entries"][0]["tool"] == "ux_confirm"
