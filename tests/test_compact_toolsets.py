"""Tests for compact router preset (`FLMCP_TOOLSETS=compact`) and dynamic toolset loading."""

from __future__ import annotations

import json

from anyio import run
from mcp.client import Client

from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import _toolsets
from fl_studio_mcp.tools._compact import COMPACT_ROUTER_NAMES, ROUTER_DEFS


def test_compact_preset_is_default_and_covers_all_tools(monkeypatch):
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")
        all_tools = (await build_app().list_tools())
        all_names = {t.name for t in all_tools}
        all_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in all_tools]))

        # Unset FLMCP_TOOLSETS must default to the 14-tool compact surface.
        monkeypatch.delenv("FLMCP_TOOLSETS", raising=False)
        async with Client(build_app()) as client:
            compact_tools = (await client.list_tools()).tools
            assert len(compact_tools) == 14
            by_name = {t.name: t for t in compact_tools}
            compact_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in compact_tools]))
            # At least 88% smaller schema footprint than `all` (~6–7k vs ~70k+ tokens).
            assert compact_chars < 30_000
            assert compact_chars < all_chars * 0.12

            # Non-destructive routers must truthfully advertise destructive_hint=False.
            assert by_name["fl_transport"].annotations.destructive_hint is False
            assert by_name["fl_playlist"].annotations.destructive_hint is False
            assert by_name["fl_mixer"].annotations.destructive_hint is True
            assert by_name["fl_project"].annotations.destructive_hint is True

            for tool in compact_tools:
                # A router must not inherit the Session Console's UI resource: a host would
                # open the console for fl_project(action="save") or any other action.
                assert "ui" not in (tool.meta or {}), tool.name
                assert tool.title and tool.description and len(tool.description) >= 120
                props = (tool.input_schema or {}).get("properties") or {}
                assert "ctx" not in props
                for pname, pspec in props.items():
                    assert pspec.get("description", "").strip(), f"{tool.name}.{pname} missing description"
                if tool.name in COMPACT_ROUTER_NAMES:
                    enum = props["action"].get("enum")
                    assert isinstance(enum, list) and enum[0] == "help" and len(enum) > 1

            # Every single default tool is either always-on discovery or reachable via one router.
            covered = set(_toolsets.DISCOVERY_TOOLS)
            for router_name in sorted(COMPACT_ROUTER_NAMES):
                res = await client.call_tool(router_name, {"action": "help"})
                assert not res.is_error
                enum = by_name[router_name].input_schema["properties"]["action"]["enum"]
                assert enum == ["help", *[row["action"] for row in res.structured_content["actions"]]]
                for row in res.structured_content["actions"]:
                    assert "destructive" in row and "read_only" in row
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
            # Search finds unloaded tools across the full catalog, includes compact router target, and flags env-disabled entries.
            found = (await client.call_tool("fl_search_tools", {"query": "sidechain"})).structured_content
            assert any(
                row["name"] == "mixer_setup_sidechain"
                and not row["enabled"]
                and row["router"] == "fl_mixer"
                and row["router_action"] == "setup_sidechain"
                for row in found["tools"]
            )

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
            bad_rx = await client.call_tool("fl_mixer", {
                "action": "bulk",
                "args": {"action": "mute", "name_pattern": "(a+)+$"},
            })
            assert bad_rx.is_error and "unsafe" in bad_rx.content[0].text.lower()

            # Read-only skipped; write recorded ONCE under its real tool name.
            assert not (await client.call_tool("fl_mixer", {"action": "count"})).is_error
            assert not (await client.call_tool("fl_mixer", {"action": "mute", "args": {"track": 1, "muted": True}})).is_error
            hist = (await client.call_tool("fl_project", {"action": "history", "args": {"include_failed": False}})).structured_content
            assert [e["tool"] for e in hist["entries"]] == ["mixer_mute", "piano_roll_edit_notes"]

            # Re-enabling an already loaded group is idempotent and preserves fl_list_toolsets invariant.
            await client.call_tool("fl_enable_toolsets", {"enable": ["transport"]})
            again = (await client.call_tool("fl_enable_toolsets", {"enable": ["transport"]})).structured_content
            assert again["changed"] is False and again["added"] == []
            live = {t.name for t in (await client.list_tools()).tools}
            desc = (await client.call_tool("fl_list_toolsets")).structured_content
            assert {n for g in desc["groups"].values() for n in g["enabled_tools"]} == live

    run(exercise)


def test_compact_diagnose_keeps_findings_available_via_fl_mixer(monkeypatch):
    from fl_studio_mcp.tools import mixer as mixer_tools

    monkeypatch.delenv("FLMCP_TOOLSETS", raising=False)
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    snapshot = {
        "playing": True,
        "routing_known": True,
        "tracks": [
            {"index": 0, "name": "Master", "volume": 0.8, "volume_db": 0.0, "pan": 0.0,
             "is_muted": False, "is_solo": False, "sends": [], "slots": [], "eq": [], "peak": 1.2},
            {"index": 1, "name": "Kick", "volume": 0.8, "volume_db": 0.0, "pan": 0.0,
             "is_muted": False, "is_solo": False, "sends": [0], "slots": [],
             "eq": [{"band": 0, "freq_hz": 90, "gain_db": 3}], "peak": 1.1},
            {"index": 2, "name": "Snare", "volume": 0.8, "volume_db": 0.0, "pan": 0.0,
             "is_muted": False, "is_solo": False, "sends": [0], "slots": [],
             "eq": [{"band": 0, "freq_hz": 90, "gain_db": 3}], "peak": 0.5},
        ],
    }

    class StubClient:
        def call(self, action, **params):
            assert action == "mixer.snapshot"
            return snapshot

    monkeypatch.setattr(mixer_tools, "get_client", StubClient)

    async def exercise():
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_mixer", {"action": "diagnose", "args": {"listen_seconds": 0}})
            assert not res.is_error
            findings = res.structured_content["findings"]
            assert findings
            for f in findings:
                if f.get("tool"):
                    assert f.get("available", True) is True
                    assert f["router"] == "fl_mixer"
                    assert f["router_action"]

    run(exercise)


def test_compact_routers_dispatch_wave1_engines(monkeypatch, tmp_path):
    """Wave 1 engines stay behind the 14 compact tools and dispatch by short alias."""
    import importlib.util

    from fl_studio_mcp import flp_builder
    from fl_studio_mcp.tools import meta as meta_tools

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(tmp_path / "patch_mine.sqlite3"))

    class Offline:
        def is_connected(self):
            return False

        def call(self, *a, **k):
            raise ConnectionError("offline")

    monkeypatch.setattr(meta_tools, "get_client", lambda: Offline())

    flp = tmp_path / "Base.flp"
    flp_builder.build_flp(
        flp, tempo=120.0, title="Base",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Drums",
                   "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        dry_run=False,
    )
    has_dsp = all(importlib.util.find_spec(m) is not None for m in ("numpy", "scipy", "soundfile"))

    async def exercise():
        async with Client(build_app()) as client:
            tools = (await client.list_tools()).tools
            assert len(tools) == 14
            enums = {t.name: t.input_schema["properties"]["action"]["enum"]
                     for t in tools if t.name in COMPACT_ROUTER_NAMES}
            for router, action in [
                ("fl_plugins", "patch_mine_index"), ("fl_plugins", "patch_mine_search"),
                ("fl_audio", "synthesize_oneshot"), ("fl_audio", "transcribe_drums"),
                ("fl_mixer", "fit_eq2_master"), ("fl_mixer", "analyze_sections"),
                ("fl_project", "tx_begin"), ("fl_project", "tx_queue"), ("fl_project", "tx_preview"),
                ("fl_project", "tx_commit"), ("fl_project", "tx_abort"),
                ("fl_project", "load_status"), ("fl_project", "changed_flag"),
                ("fl_project", "browser_navigate"), ("fl_project", "browser_select"), ("fl_project", "snap_mode"),
                ("fl_transport", "step_edit"),
                ("fl_project", "versions"), ("fl_project", "version_diff"),
                ("fl_project", "version_rollback"), ("fl_project", "memory_get"),
                ("fl_project", "memory_update"), ("fl_project", "flp_add_automation"),
                ("fl_project", "session_console"), ("fl_project", "run_benchmark"),
                ("fl_piano_roll", "export_fsc"), ("fl_piano_roll", "import_fsc"),
            ]:
                assert action in enums[router], f"{router} missing {action}"

            async def call(router, action, args):
                res = await client.call_tool(router, {"action": action, "args": args})
                assert not res.is_error, res.content[0].text
                return res.structured_content

            found = await call("fl_plugins", "patch_mine_search", {"query": "kick", "limit": 5})
            assert isinstance(found.get("results"), list)

            mem = await call("fl_project", "memory_get", {"flp_path": str(flp)})
            assert mem["ok"] is True and mem["exists"] is False and isinstance(mem["memory"], dict)

            tx = await call("fl_project", "tx_begin", {"project_path": str(flp), "label": "test"})
            assert tx["ok"] is True and tx["tx_id"]
            aborted = await call("fl_project", "tx_abort", {"tx_id": tx["tx_id"]})
            assert aborted["ok"] is True and aborted["tx_id"] == tx["tx_id"]

            console = await call("fl_project", "session_console", {"project_path": str(flp)})
            assert console["ok"] is True and console["bridge"]["connected"] is False
            assert console["tools"]["rollback"] == "fl_project"
            assert console["tool_actions"]["rollback"] == "version_rollback"
            assert console["resource_uri"] == "ui://flmcp/session-console"

            # The version tools take the same optional project_path as tx_begin.
            versions = await call("fl_project", "versions", {"project_path": str(flp)})
            assert versions["ok"] is True and isinstance(versions["versions"], list)

            fsc = tmp_path / "riff.fsc"
            exported = await call("fl_piano_roll", "export_fsc", {
                "output_path": str(fsc),
                "notes": [{"midi": 60, "time": 0.0, "duration": 1.0, "velocity": 0.8},
                          {"midi": 64, "time": 1.0, "duration": 0.5, "velocity": 0.6}],
            })
            assert exported["ok"] is True and fsc.is_file()
            imported = await call("fl_piano_roll", "import_fsc", {"path": str(fsc)})
            assert imported["ok"] is True
            assert [n["midi"] for n in imported["notes"]] == [60, 64]

            if has_dsp:
                kick = tmp_path / "kick.wav"
                synth = await call("fl_audio", "synthesize_oneshot", {"kind": "kick", "output_path": str(kick)})
                assert synth["ok"] is True and kick.is_file()
                fit = await call("fl_mixer", "fit_eq2_master", {"audio_path": str(kick), "target": "modern_trap"})
                assert len(fit["eq"]["bands"]) == 7 and "ceiling_dbtp" in fit["limiter"]
                # Without apply=True it stays an offline plan: nothing applied, no checkpoint.
                assert "applied" not in fit and "checkpoint" not in fit
                sections = await call("fl_mixer", "analyze_sections", {"audio_path": str(kick), "bpm": 140.0})
                assert sections["sections"]
                # The analysis feeds the console's energy chart and gauges through the router too.
                console = await call("fl_project", "session_console", {"project_path": str(flp)})
                assert console["energy"]["sections"] and "lufs_integrated" in console["meters"]
            else:
                # Without the [audio] extra both tools answer a structured hint, not an error.
                for action in ("fit_eq2_master", "analyze_sections"):
                    missing = await call("fl_mixer", action, {
                        "audio_path": str(tmp_path / "nope.wav"), "target": "modern_trap", "bpm": 140.0,
                    } if action == "fit_eq2_master" else {"audio_path": str(tmp_path / "nope.wav"), "bpm": 140.0})
                    assert missing["ok"] is False and "flmcp-studio[audio]" in missing["hint"]

    run(exercise)


def test_router_names_toggle_and_unknown_action_names_the_owner(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        async with Client(build_app()) as client:
            # A DnB helper lives on fl_audio: fl_compose names the right router and action.
            for action in ("list_dnb_styles", "gen_list_dnb_styles"):
                bad = await client.call_tool("fl_compose", {"action": action})
                text = bad.content[0].text
                assert bad.is_error and "Unknown fl_compose action" in text
                assert "fl_audio(action='list_dnb_styles')" in text
            ok = await client.call_tool("fl_audio", {"action": "list_dnb_styles"})
            assert not ok.is_error

            # Router names work in fl_enable_toolsets like in FLMCP_DISABLE_TOOLS.
            off = (await client.call_tool("fl_enable_toolsets", {"disable": ["fl_mixer"]})).structured_content
            assert off["removed"] == ["fl_mixer"]
            names = [t.name for t in (await client.list_tools()).tools]
            assert "fl_mixer" not in names and "fl_audio" in names
            again = (await client.call_tool("fl_enable_toolsets", {"disable": ["fl_mixer"]})).structured_content
            assert again["changed"] is False
            on = (await client.call_tool("fl_enable_toolsets", {"enable": ["fl_mixer"]})).structured_content
            assert on["added"] == ["fl_mixer"]
            assert not (await client.call_tool("fl_mixer", {"action": "help"})).is_error
            # The re-enabled router goes back to its usual place in the listing.
            desc = (await client.call_tool("fl_list_toolsets")).structured_content
            assert desc["groups"]["compact"]["enabled_tools"] == [d.name for d in ROUTER_DEFS]

    run(exercise)


def test_enabled_unsupported_tools_are_searchable(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        async with Client(build_app()) as client:
            hidden = (await client.call_tool("fl_search_tools", {"query": "project_new"})).structured_content
            assert all(row["name"] != "project_new" for row in hidden["tools"])

            # Enabling one placeholder by name makes that tool searchable.
            await client.call_tool("fl_enable_toolsets", {"enable": ["project_new"]})
            one = (await client.call_tool("fl_search_tools", {"query": "project_new"})).structured_content
            assert any(row["name"] == "project_new" and row["enabled"] for row in one["tools"])

            # Enabling the whole `unsupported` preset makes all of them searchable.
            await client.call_tool("fl_enable_toolsets", {"enable": ["unsupported"]})
            found = (await client.call_tool("fl_search_tools", {"query": "playlist_place_pattern"})).structured_content
            assert any(row["name"] == "playlist_place_pattern" for row in found["tools"])

    run(exercise)


def test_compact_schema_budget(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        async with Client(build_app()) as client:
            tools = (await client.list_tools()).tools
            return len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools]))

    chars = run(exercise)
    print(f"compact schema: {chars} chars")
    assert chars < 30_000
