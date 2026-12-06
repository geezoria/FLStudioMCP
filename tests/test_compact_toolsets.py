"""Tests for compact router preset (`FLMCP_TOOLSETS=compact`) and dynamic toolset loading."""

from __future__ import annotations

import json

from anyio import run
from mcp.client import Client

from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import _toolsets
from fl_studio_mcp.tools._compact import COMPACT_ROUTER_NAMES


def test_compact_preset_dramatically_shrinks_schema_and_covers_all_tools(monkeypatch):
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")
        all_tools = (await build_app().list_tools())
        all_names = {t.name for t in all_tools}
        all_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in all_tools]))

        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            compact_tools = (await client.list_tools()).tools
            assert len(compact_tools) == 16
            compact_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in compact_tools]))
            # At least 85% smaller schema footprint than `all` (~5.3k vs ~70k tokens).
            assert compact_chars < 24_000
            assert compact_chars < all_chars * 0.15

            for tool in compact_tools:
                assert tool.title and tool.description and len(tool.description) >= 120
                props = (tool.input_schema or {}).get("properties") or {}
                assert "ctx" not in props
                for pname, pspec in props.items():
                    assert pspec.get("description", "").strip(), f"{tool.name}.{pname} missing description"

            # Every single default tool is either always-on discovery or reachable via one router.
            covered = set(_toolsets.DISCOVERY_TOOLS)
            for router_name in sorted(COMPACT_ROUTER_NAMES):
                res = await client.call_tool(router_name, {"action": "help"})
                assert not res.is_error
                for row in res.structured_content["actions"]:
                    covered.add(row["tool"])
            assert covered == all_names, f"missing: {all_names - covered}, extra: {covered - all_names}"

            # Dispatch by short alias and full tool name with Pydantic validation.
            short = await client.call_tool("fl_compose", {"action": "chord_notes", "args": {"root": "C4", "quality": "maj"}})
            assert not short.is_error and short.structured_content == {"notes": [60, 64, 67]}
            full = await client.call_tool("fl_compose", {"action": "gen_chord_notes", "args": {"root": "A3", "quality": "min"}})
            assert not full.is_error and full.structured_content == {"notes": [57, 60, 64]}

            bad = await client.call_tool("fl_compose", {"action": "no_such_action"})
            assert bad.is_error and "Unknown fl_compose action" in bad.content[0].text

    run(exercise)


def test_search_and_dynamic_enable_disable_toolsets(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", "pattern_clear")

    async def exercise():
        async with Client(build_app()) as client:
            # Search finds unloaded tools across the full catalog and flags env-disabled entries.
            found = (await client.call_tool("fl_search_tools", {"query": "sidechain"})).structured_content
            assert any(row["name"] == "mixer_setup_sidechain" and not row["enabled"] for row in found["tools"])

            blocked = (await client.call_tool("fl_search_tools", {"query": "pattern_clear", "group": "patterns"})).structured_content
            assert blocked["tools"][0].get("blocked_by_env") is True

            # Dynamically load `patterns` group (excluding env-disabled `pattern_clear`).
            enabled = (await client.call_tool("fl_enable_toolsets", {"enable": ["patterns"]})).structured_content
            assert enabled["ok"] and enabled["changed"] is True
            assert "pattern_list" in enabled["added"]
            assert "pattern_clear" not in enabled["added"]

            live_names = {t.name for t in (await client.list_tools()).tools}
            assert "pattern_list" in live_names and "pattern_clear" not in live_names

            # Remove compact routers and patterns; core discovery tools stay protected.
            removed = (await client.call_tool("fl_enable_toolsets", {"disable": ["patterns", "compact", "fl_ping"]})).structured_content
            assert removed["ok"] and "pattern_list" in removed["removed"] and "fl_mixer" in removed["removed"]
            assert "fl_ping" not in removed["removed"]

            final_names = {t.name for t in (await client.list_tools()).tools}
            assert final_names == _toolsets.DISCOVERY_TOOLS

    run(exercise)


def test_compact_router_validates_unknown_and_nested_args_and_journals_once(monkeypatch):
    from fl_studio_mcp.tools import mixer as mixer_tools, piano_roll

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    staged = []
    monkeypatch.setattr(
        piano_roll,
        "stage_and_run",
        lambda actions, *, channel=None, pattern=None, require_target=False: (
            staged.append((actions, channel, pattern)) or {"ok": True}
        ),
    )

    class StubClient:
        def call(self, action, **p):
            if action == "mixer.count":
                return {"count": 16}
            return {"ok": True, "track": p.get("track"), "is_muted": p.get("muted")}

    monkeypatch.setattr(mixer_tools, "get_client", StubClient)

    async def exercise():
        async with Client(build_app()) as client:
            # Valid nested Pydantic models pass through cleanly.
            ok = await client.call_tool("fl_piano_roll", {
                "action": "edit_notes",
                "args": {
                    "filters": {"midi": 42, "start_bars": 0.0, "end_bars": 2.0},
                    "updates": {"velocity_delta": 0.1, "slide": True},
                    "channel": 0,
                },
            })
            assert not ok.is_error
            assert staged[0][0][0]["filters"]["midi"] == 42

            # Typo in top-level arg (e.g. `dryrun` instead of `dry_run`, or `where` instead of `filters`) MUST fail!
            bad_top = await client.call_tool("fl_piano_roll", {
                "action": "edit_notes",
                "args": {"where": {"midi": 42}, "updates": {"slide": True}},
            })
            assert bad_top.is_error and "Unknown argument(s)" in bad_top.content[0].text
            assert "filters" in bad_top.content[0].text

            # Extra field inside strict nested Pydantic model MUST fail!
            bad_nested = await client.call_tool("fl_piano_roll", {
                "action": "edit_notes",
                "args": {"filters": {"midi": 42, "bogus": 1}, "updates": {"slide": True}},
            })
            assert bad_nested.is_error

            # ReDoS regex rejected through compact router.
            bad_rx = await client.call_tool("fl_mix_workflow", {
                "action": "bulk",
                "args": {"action": "mute", "name_pattern": "(a+)+$"},
            })
            assert bad_rx.is_error and "unsafe" in bad_rx.content[0].text.lower()

            # Read-only skipped; write recorded ONCE under its real tool name.
            assert not (await client.call_tool("fl_mixer", {"action": "count"})).is_error
            assert not (await client.call_tool("fl_mixer", {"action": "mute", "args": {"track": 1, "muted": True}})).is_error
            hist = (await client.call_tool("fl_session", {"action": "history", "args": {"include_failed": False}})).structured_content
            assert [e["tool"] for e in hist["entries"]] == ["mixer_mute", "piano_roll_edit_notes"]

            # Re-enabling an already loaded group is idempotent and preserves fl_list_toolsets invariant.
            await client.call_tool("fl_enable_toolsets", {"enable": ["transport"]})
            again = (await client.call_tool("fl_enable_toolsets", {"enable": ["transport"]})).structured_content
            assert again["changed"] is False and again["added"] == []
            live = {t.name for t in (await client.list_tools()).tools}
            desc = (await client.call_tool("fl_list_toolsets")).structured_content
            assert {n for g in desc["groups"].values() for n in g["enabled_tools"]} == live

    run(exercise)
