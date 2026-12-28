"""Wave MP6-1 tests: Blind Copilot 9.2+ Ergonomics, VFX Script Studio Alias on `fl_plugins`,
Search 4.0 (default limit=6, `availability`/`call_now`, MP6+MP7 intents), `server.py` lock
normalization & `.mcpb` override safety, compact `tx_queue` param descriptions, and explicit
`tempo_changed: bool` in `diff_flp` / `version_diff` / `summarize_diff`.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from anyio import create_task_group, fail_after, run, to_thread
from mcp.client import Client
from mcp.types import ToolAnnotations

from fl_studio_mcp import flp_builder, flp_writer, session_console, variations
from fl_studio_mcp.flp_writer import _diff as flp_diff_mod
from fl_studio_mcp.server import _is_non_blocking_tool_call, build_app
from fl_studio_mcp.tools import _compact, _toolsets, mixer as mixer_tools
from fl_studio_mcp.tools._meta import ToolSpec


@pytest.fixture(autouse=True)
def _isolate_env_and_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.delenv("FLMCP_TOOLSETS", raising=False)
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()
    yield
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()


def _make_flp(path: Path, *, tempo: float = 124.0, title: str = "MP6Demo") -> Path:
    flp_builder.build_flp(
        path,
        tempo=tempo,
        title=title,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[
            {
                "index": 1,
                "name": "Beat",
                "notes": [{"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.25}],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        dry_run=False,
    )
    return path


_VALID_VFX_CODE = """\
import flvfx as vfx

def onTriggerVoice(incomingVoice):
    v = vfx.Voice(incomingVoice)
    v.trigger()
"""

_UNSAFE_VFX_CODE = """\
import os
import flvfx as vfx

def onTriggerVoice(incomingVoice):
    os.system("echo nope")
"""


# ---------------------------------------------------------------------------
# 1. FL 2026 VFX Script Studio Alias Pass-Through on `fl_plugins`
# ---------------------------------------------------------------------------


def test_fl_plugins_vfx_script_studio_aliases_and_piano_roll_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # Compact schema stays well below budget (< 27,000 and < 26,500)
            tools = (await client.list_tools()).tools
            assert len(tools) == 15
            dumped = [t.model_dump(mode="json", exclude_none=True) for t in tools]
            schema_chars = len(json.dumps(dumped))
            wire_chars = len(json.dumps(dumped, separators=(",", ":")))
            assert schema_chars < 26_500, f"compact_schema_chars={schema_chars}"
            assert wire_chars < 26_000, f"compact_wire_chars={wire_chars}"

            by_name = {t.name: t for t in tools}
            assert "VFX scripts" in (by_name["fl_plugins"].description or "")
            # Disjoint router enum/help coverage is preserved (`fl_piano_roll` remains primary owner)
            pr_enum = by_name["fl_piano_roll"].input_schema["properties"]["action"]["enum"]
            pl_enum = by_name["fl_plugins"].input_schema["properties"]["action"]["enum"]
            assert {"script_list", "script_generate", "script_install"} <= set(pr_enum)
            assert {"script_list", "script_generate", "script_install"}.isdisjoint(set(pl_enum))

            # 1) script_list / vfx_script_list on fl_plugins match fl_piano_roll
            pr_list = (
                await client.call_tool("fl_piano_roll", {"action": "script_list", "args": {"include_installed": False}})
            ).structured_content
            pl_list = (
                await client.call_tool("fl_plugins", {"action": "script_list", "args": {"include_installed": False}})
            ).structured_content
            pl_vfx_list = (
                await client.call_tool("fl_plugins", {"action": "vfx_script_list", "args": {"include_installed": False}})
            ).structured_content
            assert pr_list["ok"] is True and pl_list["ok"] is True and pl_vfx_list["ok"] is True
            assert pl_list["template_count"] == pr_list["template_count"]
            assert pl_vfx_list["resolved_action"] == "script_list"
            assert "vfx_script_list" in pl_vfx_list["alias_note"]

            # 2) script_generate / vfx_script_generate on fl_plugins AND fl_piano_roll
            for router, act in (
                ("fl_plugins", "script_generate"),
                ("fl_plugins", "vfx_script_generate"),
                ("fl_piano_roll", "script_generate"),
                ("fl_piano_roll", "vfx_script_generate"),
            ):
                res = await client.call_tool(
                    router,
                    {"action": act, "args": {"template_id": "vfx_euclidean_arp"}},
                )
                assert not res.is_error, f"{router}({act}) failed: {res.content[0].text}"
                data = res.structured_content
                assert data["ok"] is True
                assert data["kind"] == "vfx"
                assert data["validation"]["ok"] is True
                assert data["simulation"]["ok"] is True
                if act.startswith("vfx_"):
                    assert data["resolved_action"] == "script_generate"

            # 3) script_validate / vfx_script_validate (defaults simulate=False; vfx_ defaults kind='vfx')
            val_ok = await client.call_tool(
                "fl_plugins",
                {"action": "vfx_script_validate", "args": {"code": _VALID_VFX_CODE}},
            )
            assert not val_ok.is_error, val_ok.content[0].text
            val_data = val_ok.structured_content
            assert val_data["ok"] is True
            assert val_data["kind"] == "vfx"
            assert val_data["validation"]["ok"] is True
            assert val_data["simulation"] is None
            assert val_data["resolved_action"] == "script_generate"

            val_bad = await client.call_tool(
                "fl_plugins",
                {"action": "script_validate", "args": {"code": _UNSAFE_VFX_CODE, "kind": "vfx"}},
            )
            assert not val_bad.is_error
            assert val_bad.structured_content["ok"] is False
            assert val_bad.structured_content["validation"]["ok"] is False

            # 4) script_simulate / vfx_script_simulate execute offline VFX simulation
            sim_res = await client.call_tool(
                "fl_plugins",
                {"action": "vfx_script_simulate", "args": {"code": _VALID_VFX_CODE}},
            )
            assert not sim_res.is_error, sim_res.content[0].text
            sim_data = sim_res.structured_content
            assert sim_data["ok"] is True
            assert sim_data["kind"] == "vfx"
            assert sim_data["simulation"]["ok"] is True
            assert sim_data["simulation"]["emitted_count"] >= 1

            sim_tpl = await client.call_tool(
                "fl_plugins",
                {"action": "script_simulate", "args": {"template_id": "vfx_euclidean_arp"}},
            )
            assert not sim_tpl.is_error and sim_tpl.structured_content["simulation"]["ok"] is True

            # 5) script_install / vfx_script_install (dry_run=True preview)
            for act in ("script_install", "vfx_script_install"):
                inst = await client.call_tool(
                    "fl_plugins",
                    {
                        "action": act,
                        "args": {"name": "My_Arp", "template_id": "vfx_euclidean_arp", "dry_run": True},
                    },
                )
                assert not inst.is_error, inst.content[0].text
                idata = inst.structured_content
                assert idata["ok"] is True and idata["dry_run"] is True and idata["kind"] == "vfx"

            # 6) Single-action help on fl_plugins resolves all 5 actions + aliases cleanly
            for alias_act, expected_canon, expected_tool in (
                ("script_list", "script_list", "fl_script_list"),
                ("vfx_script_list", "script_list", "fl_script_list"),
                ("script_generate", "script_generate", "fl_script_generate"),
                ("vfx_script_generate", "script_generate", "fl_script_generate"),
                ("script_validate", "script_generate", "fl_script_generate"),
                ("vfx_script_validate", "script_generate", "fl_script_generate"),
                ("script_simulate", "script_generate", "fl_script_generate"),
                ("vfx_script_simulate", "script_generate", "fl_script_generate"),
                ("script_install", "script_install", "fl_script_install"),
                ("vfx_script_install", "script_install", "fl_script_install"),
            ):
                h = (
                    await client.call_tool("fl_plugins", {"action": "help", "args": {"action": alias_act}})
                ).structured_content
                assert h["router"] == "fl_plugins"
                assert h["action"] == expected_canon
                assert h["tool"] == expected_tool
                assert isinstance(h["args"], dict) and isinstance(h["param_descriptions"], dict)

            # 7) Flat top-level keys outside args={...} produce self-healing guidance for script_generate
            flat_err = await client.call_tool(
                "fl_plugins",
                {"action": "script_generate", "template_id": "vfx_euclidean_arp"},
            )
            assert flat_err.is_error
            assert "Parameters for fl_plugins(action='script_generate') must be nested inside args={...}" in flat_err.content[0].text

    run(exercise)


def test_fl_plugins_vfx_passthrough_respects_disabled_fl_piano_roll_and_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Runtime disabling fl_piano_roll disables fl_plugins VFX passthrough immediately
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise_runtime() -> None:
        async with Client(build_app()) as client:
            ok = await client.call_tool("fl_plugins", {"action": "script_list", "args": {"include_installed": False}})
            assert not ok.is_error

            off = (await client.call_tool("fl_enable_toolsets", {"disable": ["fl_piano_roll"]})).structured_content
            assert off["removed"] == ["fl_piano_roll"]

            for act in ("script_list", "vfx_script_generate", "script_validate", "script_simulate", "script_install"):
                blocked = await client.call_tool("fl_plugins", {"action": act, "args": {}})
                assert blocked.is_error
                assert "Unknown fl_plugins action" in blocked.content[0].text

            on = (await client.call_tool("fl_enable_toolsets", {"enable": ["fl_piano_roll"]})).structured_content
            assert on["added"] == ["fl_piano_roll"]
            restored = await client.call_tool("fl_plugins", {"action": "script_list", "args": {"include_installed": False}})
            assert not restored.is_error

    run(exercise_runtime)

    # 2) FLMCP_DISABLE_TOOLS=fl_script_install blocks install on both routers while keeping script_list
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", "fl_script_install")

    async def exercise_env_tool() -> None:
        async with Client(build_app()) as client:
            for router in ("fl_plugins", "fl_piano_roll"):
                bad = await client.call_tool(router, {"action": "script_install", "args": {}})
                assert bad.is_error and f"Unknown {router} action" in bad.content[0].text
            ok = await client.call_tool("fl_plugins", {"action": "script_list", "args": {"include_installed": False}})
            assert not ok.is_error

    run(exercise_env_tool)


# ---------------------------------------------------------------------------
# 2. Lean, Crystal-Clear `fl_search_tools` (Search 4.0)
# ---------------------------------------------------------------------------


SEARCH_40_CASES: tuple[tuple[str, set[str]], ...] = (
    ("amapiano", {"project_flp_sketch_beat", "gen_emit_drum_pattern_notes"}),
    ("log drum", {"project_flp_sketch_beat", "gen_emit_drum_pattern_notes", "audio_synthesize_oneshot"}),
    ("afrobeats", {"project_flp_sketch_beat", "gen_emit_drum_pattern_notes"}),
    ("uk_garage", {"project_flp_sketch_beat", "gen_emit_drum_pattern_notes"}),
    ("ukg", {"project_flp_sketch_beat", "gen_emit_drum_pattern_notes"}),
    ("2-step", {"project_flp_sketch_beat", "gen_emit_drum_pattern_notes"}),
    ("melodic_techno", {"project_flp_sketch_beat", "gen_emit_drum_pattern_notes"}),
    ("melodic techno", {"project_flp_sketch_beat", "gen_emit_drum_pattern_notes"}),
    ("neosoul", {"gen_emit_chord_progression", "project_flp_sketch_beat"}),
    ("rnb", {"gen_emit_chord_progression", "project_flp_sketch_beat"}),
    ("phonk", {"project_flp_sketch_beat", "gen_emit_drum_pattern_notes"}),
    ("slash chords", {"gen_emit_chord_progression"}),
    ("extended voicings", {"gen_emit_chord_progression"}),
    ("vfx", {"fl_script_generate", "fl_script_list", "fl_script_install"}),
    ("patcher script", {"fl_script_generate", "fl_script_list", "fl_script_install"}),
    ("match reference", {"mixer_match_reference", "mixer_auto_match_reference", "audio_analyze_reference", "audio_compare_reference"}),
    ("reference mix", {"mixer_match_reference", "mixer_auto_match_reference", "audio_analyze_reference", "audio_compare_reference"}),
    ("delivery pack", {"project_export_delivery_pack", "project_render", "mixer_bounce_stems"}),
    ("beat lease", {"project_export_delivery_pack", "project_render", "mixer_bounce_stems"}),
    ("export stems midi", {"project_export_delivery_pack", "project_render", "mixer_bounce_stems"}),
)


def test_search_40_default_limit_6_availability_clarity_and_new_intents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", "pattern_clear")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # 1) Default limit is 6 (roughly halving default payload vs limit=12), while explicit limit works
            default_res = (await client.call_tool("fl_search_tools", {"query": ""})).structured_content
            assert default_res["returned"] == 6
            assert default_res["total_matches"] > 200
            lim12_res = (await client.call_tool("fl_search_tools", {"query": "", "limit": 12})).structured_content
            assert lim12_res["returned"] == 12
            lim50_res = (await client.call_tool("fl_search_tools", {"query": "", "limit": 50})).structured_content
            assert lim50_res["returned"] == 50
            assert len(json.dumps(default_res)) < len(json.dumps(lim12_res)) * 0.65

            # 2) Availability + call_now clarity without breaking legacy `enabled` / `flat_enabled`
            sc_hit = (await client.call_tool("fl_search_tools", {"query": "sidechain", "limit": 1})).structured_content["tools"][0]
            assert sc_hit["name"] == "mixer_setup_sidechain"
            assert sc_hit["enabled"] is False
            assert sc_hit["flat_enabled"] is False
            assert sc_hit["callable_via_router"] is True
            assert sc_hit["availability"] == "via_router"
            assert sc_hit["call_now"] == "fl_mixer(action='setup_sidechain', args={...})"

            ping_hit = (await client.call_tool("fl_search_tools", {"query": "fl_ping", "limit": 1})).structured_content["tools"][0]
            assert ping_hit["enabled"] is True
            assert ping_hit["flat_enabled"] is True
            assert ping_hit["callable_via_router"] is False
            assert ping_hit["availability"] == "direct"
            assert ping_hit["call_now"] == "fl_ping(...)"

            disabled_hit = (
                await client.call_tool("fl_search_tools", {"query": "pattern_clear", "group": "patterns", "limit": 1})
            ).structured_content["tools"][0]
            assert disabled_hit["blocked_by_env"] is True
            assert disabled_hit["callable_via_router"] is False
            assert disabled_hit["availability"] == "disabled"
            assert "call_now" not in disabled_hit

            # Enable transport flat group alongside compact -> direct_and_router
            await client.call_tool("fl_enable_toolsets", {"enable": ["transport"]})
            tr_hit = (await client.call_tool("fl_search_tools", {"query": "transport_set_tempo", "limit": 1})).structured_content["tools"][0]
            assert tr_hit["availability"] == "direct_and_router"
            assert tr_hit["call_now"] == "transport_set_tempo(...)"

            # Disable fl_flp -> unloaded availability
            await client.call_tool("fl_enable_toolsets", {"disable": ["fl_flp"]})
            unloaded_hit = (await client.call_tool("fl_search_tools", {"query": "project_inspect_flp", "limit": 1})).structured_content["tools"][0]
            assert unloaded_hit["availability"] == "unloaded"
            assert "call_now" not in unloaded_hit
            await client.call_tool("fl_enable_toolsets", {"enable": ["fl_flp"]})

            # 3) All Search 4.0 new queries rank expected tools #1 (and VFX surfaces both fl_piano_roll & fl_plugins)
            for query, expected_top1 in SEARCH_40_CASES:
                res = (await client.call_tool("fl_search_tools", {"query": query})).structured_content
                assert res["returned"] <= 6 and res["tools"], f"Zero hits for {query!r}"
                top_names = [r["name"] for r in res["tools"]]
                assert top_names[0] in expected_top1, f"{query!r} -> {top_names[:3]}, expected Top-1 in {expected_top1}"

            for vfx_q in ("vfx", "patcher script"):
                vfx_hits = (await client.call_tool("fl_search_tools", {"query": vfx_q})).structured_content["tools"]
                assert vfx_hits[0]["router"] == "fl_piano_roll"
                assert "fl_plugins" in (vfx_hits[0].get("alias_routers") or [])

    run(exercise)


def test_group_listing_avoids_text_index_until_keyword_search(monkeypatch):
    seen = []
    original = _toolsets._SearchIndex

    def build(catalog):
        seen.append(len(catalog))
        return original(catalog)

    monkeypatch.setattr(_toolsets, "_SearchIndex", build)

    async def exercise():
        async with Client(build_app(toolsets="compact")) as client:
            for query in ("", "  "):
                reply = await client.call_tool("fl_search_tools", {"query": query, "group": "mixer"})
                names = [entry["name"] for entry in reply.structured_content["tools"]]
                assert names and names == sorted(names) and not seen
            for _ in range(2):
                reply = await client.call_tool("fl_search_tools", {"query": "mute mixer insert 2"})
                assert reply.structured_content["tools"][0]["name"] == "mixer_mute"
            assert len(seen) == 1

    run(exercise)


def test_search_40_boosts_future_mp6_mp7_tools_to_rank_1() -> None:
    """When sibling MP6+MP7 tools are registered, Search 4.0 boosts rank them #1 immediately."""
    ro = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

    def _stub() -> dict[str, Any]:
        return {"ok": True}

    specs = {
        "mixer_match_reference": ToolSpec(
            name="mixer_match_reference", group="mixer", fn=_stub, wrapped=_stub,
            title="Match Mix to Reference", description="Match live mix EQ and loudness to a reference track.", annotations=ro,
        ),
        "audio_analyze_reference": ToolSpec(
            name="audio_analyze_reference", group="audio", fn=_stub, wrapped=_stub,
            title="Analyze Reference Audio", description="Analyze reference mix spectral and loudness profile.", annotations=ro,
        ),
        "project_export_delivery_pack": ToolSpec(
            name="project_export_delivery_pack", group="project", fn=_stub, wrapped=_stub,
            title="Export Beat Lease Delivery Pack", description="Export stems, MIDI, and master WAV delivery pack.", annotations=ro,
        ),
        "project_render": ToolSpec(
            name="project_render", group="project", fn=_stub, wrapped=_stub,
            title="Render Project Audio", description="Render project to WAV or MP3.", annotations=ro,
        ),
        "audio_delivery_check": ToolSpec(
            name="audio_delivery_check", group="audio", fn=_stub, wrapped=_stub,
            title="Check Streaming Delivery Compliance", description="Check LUFS and true peak compliance.", annotations=ro,
        ),
    }
    idx = _toolsets._SearchIndex(specs)
    cand = list(specs.values())

    assert idx.search("match reference", cand)[0][1].name == "mixer_match_reference"
    assert idx.search("reference mix", cand)[0][1].name == "mixer_match_reference"
    assert idx.search("delivery pack", cand)[0][1].name == "project_export_delivery_pack"
    assert idx.search("beat lease", cand)[0][1].name == "project_export_delivery_pack"
    assert idx.search("export stems midi", cand)[0][1].name == "project_export_delivery_pack"


def test_search_40_preserves_all_81_search_35_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    """ALL 81 existing Search 3.5 queries (50 persona + 6 multi-word typo + 25 round-2) keep 100% hit rate."""
    from test_producer_ux_discovery import PRODUCER_BENCHMARK_50
    from test_search_and_ux_v21 import MULTI_WORD_TYPO_CASES, ROUND2_SEARCH_CASES

    assert len(PRODUCER_BENCHMARK_50) + len(MULTI_WORD_TYPO_CASES) + len(ROUND2_SEARCH_CASES) == 81
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            for _persona, query, expected in PRODUCER_BENCHMARK_50:
                hits = (await client.call_tool("fl_search_tools", {"query": query})).structured_content["tools"]
                names = [h["name"] for h in hits]
                assert any(n in expected for n in names[:3]), f"50-bench miss {query!r}: {names[:3]}"

            for query, expected in (*MULTI_WORD_TYPO_CASES, *ROUND2_SEARCH_CASES):
                hits = (await client.call_tool("fl_search_tools", {"query": query})).structured_content["tools"]
                names = [h["name"] for h in hits]
                assert names and names[0] in expected, f"31-case Top-1 miss {query!r}: {names[:3]} vs {expected}"

    run(exercise)


# ---------------------------------------------------------------------------
# 3. `server.py` Lock Classification (R7-2 P2 #3) & `.mcpb` Override (R7-4 P2 #1)
# ---------------------------------------------------------------------------


def test_server_non_blocking_symmetric_flp_and_vfx_aliases_and_live_concurrency(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1) All symmetric fl_flp & fl_project aliases bypass fl_state_lock
    for router in ("fl_flp", "fl_project"):
        for act in (
            "build_flp",
            "preview_flp",
            "arrange_flp",
            "sketch_beat",
            "sketch_beat_flp",
            "add_automation",
            "add_automation_flp",
            "build",
            "preview",
            "arrange",
        ):
            assert _is_non_blocking_tool_call(router, {"action": act}) is True, (router, act)
            assert _compact.resolve_router_action_candidates(router, act), (router, act)

    # 2) All VFX Script Studio aliases on fl_plugins & fl_piano_roll bypass fl_state_lock
    for router in ("fl_plugins", "fl_piano_roll"):
        for act in (
            "script_list",
            "vfx_script_list",
            "script_generate",
            "vfx_script_generate",
            "script_validate",
            "vfx_script_validate",
            "script_simulate",
            "vfx_script_simulate",
            "script_install",
            "vfx_script_install",
        ):
            assert _is_non_blocking_tool_call(router, {"action": act}) is True, (router, act)

    # 3) Live / commit actions remain strictly serialized behind fl_state_lock
    assert _is_non_blocking_tool_call("fl_flp", {"action": "tx_commit", "args": {"tx_id": "x"}}) is False
    assert _is_non_blocking_tool_call("fl_flp", {"action": "version_rollback", "args": {"version_id": "v1"}}) is False
    assert _is_non_blocking_tool_call("fl_flp", {"action": "sync_handoff", "args": {}}) is False
    assert _is_non_blocking_tool_call("fl_flp", {"action": "memory_get", "args": {}}) is False
    assert _is_non_blocking_tool_call("fl_project", {"action": "save", "args": {}}) is False
    assert _is_non_blocking_tool_call("fl_plugins", {"action": "set_param", "args": {}}) is False

    # 4) Real concurrency proof: symmetric `build_flp` & `vfx_script_list` finish while live FL holds fl_state_lock
    live_entered = threading.Event()
    release_live = threading.Event()

    class _BlockingBridge:
        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            assert action == "mixer.count"
            live_entered.set()
            release_live.wait(5)
            return {"count": 16}

    monkeypatch.setattr(mixer_tools, "get_client", _BlockingBridge)
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client, create_task_group() as tg:
            tg.start_soon(client.call_tool, "fl_mixer", {"action": "count"})
            try:
                assert await to_thread.run_sync(live_entered.wait, 2.0)
                with fail_after(2.0):
                    r_flp = await client.call_tool(
                        "fl_flp",
                        {
                            "action": "build_flp",
                            "args": {"output_path": str(tmp_path / "concurrent.flp"), "dry_run": True},
                        },
                    )
                    r_vfx = await client.call_tool(
                        "fl_plugins",
                        {"action": "vfx_script_list", "args": {"include_installed": False}},
                    )
                assert not r_flp.is_error and r_flp.structured_content["dry_run"] is True
                assert not r_vfx.is_error and r_vfx.structured_content["ok"] is True
            finally:
                release_live.set()

    run(exercise)


def test_build_app_programmatic_toolsets_filters_mcpb_placeholders_and_whitespace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Even if FLMCP_TOOLSETS=all is present in env, explicit placeholder override falls back cleanly to 15 compact tools
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    for raw in ("${user_config.toolsets}", "  ${user_config.toolsets}  ", "   ", ", ,"):
        async def _count(override_val: str = raw) -> tuple[int, set[str]]:
            async with Client(build_app(toolsets=override_val)) as client:
                tools = (await client.list_tools()).tools
                return len(tools), {t.name for t in tools}

        count, names = run(_count)
        assert count == 15, f"build_app(toolsets={raw!r}) returned {count} tools"
        assert _compact.COMPACT_ROUTER_NAMES <= names
        assert _toolsets.DISCOVERY_TOOLS <= names

    # Valid token alongside placeholder keeps the valid group
    async def _mixed() -> set[str]:
        async with Client(build_app(toolsets="${user_config.toolsets}, transport")) as client:
            return {t.name for t in (await client.list_tools()).tools}

    mixed_names = run(_mixed)
    assert "transport_play" in mixed_names
    assert "fl_mixer" not in mixed_names


# ---------------------------------------------------------------------------
# 4. Compact `tx_queue` Param Descriptions (R7-3A P2 #2) & Explicit `tempo_changed: bool` (R7-3A P2 #4)
# ---------------------------------------------------------------------------


def test_tx_queue_param_descriptions_reference_compact_actions_without_double_rewrite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            tx_help = (
                await client.call_tool("fl_flp", {"action": "help", "args": {"action": "tx_queue"}})
            ).structured_content
            pdescs = tx_help["param_descriptions"]

            assert "tx_begin" in pdescs["tx_id"]
            assert "fl_flp(action='tx_begin')" in pdescs["tx_id"]
            assert pdescs["tx_id"].count("fl_flp(action='tx_begin')") == 1

            for param_key in ("op", "payload"):
                for act_name in ("tx_preview", "tx_commit", "tx_abort"):
                    assert act_name in pdescs[param_key], f"{act_name} missing from tx_queue.{param_key}"

            desc = tx_help["description"]
            assert "fl_flp(action='tx_commit')" in desc
            assert desc.count("fl_flp(action='tx_commit')") == 1
            assert "tx_preview" in desc and "tx_abort" in desc

            # Check sibling tx_* actions have no double-rewritten action hints either
            for tx_act in ("tx_begin", "tx_preview", "tx_commit", "tx_abort"):
                h = (
                    await client.call_tool("fl_flp", {"action": "help", "args": {"action": tx_act}})
                ).structured_content
                for val in h["param_descriptions"].values():
                    assert val.count("fl_flp(action='tx_begin')") <= 1
                assert h["description"].count("fl_flp(action='tx_commit')") <= 1

    run(exercise)


def test_diff_flp_version_diff_and_summarize_diff_always_include_explicit_bool_tempo_changed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # _diff.py must stay strictly < 650 LOC
    diff_path = Path(flp_diff_mod.__file__).resolve()
    loc = len(diff_path.read_text(encoding="utf-8").splitlines())
    assert loc < 650, f"_diff.py grew to {loc} lines (limit < 650)"

    flp_124 = _make_flp(tmp_path / "base.flp", tempo=124.0)
    flp_124_mark = tmp_path / "same_tempo.flp"
    flp_builder.build_flp(
        flp_124_mark,
        source_path=flp_124,
        markers=[{"name": "Drop", "bar": 5}],
        dry_run=False,
    )
    flp_140 = _make_flp(tmp_path / "fast.flp", tempo=140.0)

    # 1) Direct diff_flp + summarize_diff + _compact_tx_diff
    d_same = flp_writer.diff_flp(flp_124, flp_124)
    assert "tempo_changed" in d_same and d_same["tempo_changed"] is False
    assert flp_writer.summarize_diff(d_same)["tempo_changed"] is False
    assert flp_diff_mod._compact_tx_diff(d_same)["tempo_changed"] is False

    d_mark = flp_writer.diff_flp(flp_124, flp_124_mark)
    assert "tempo_changed" in d_mark and d_mark["tempo_changed"] is False
    assert flp_writer.summarize_diff(d_mark)["tempo_changed"] is False

    d_tempo = flp_writer.diff_flp(flp_124, flp_140)
    assert "tempo_changed" in d_tempo and d_tempo["tempo_changed"] is True
    assert flp_writer.summarize_diff(d_tempo)["tempo_changed"] is True
    assert flp_diff_mod._compact_tx_diff(d_tempo)["tempo_changed"] is True

    # Explicit coercion when tempo_changed is None or missing on a synthetic diff dict
    assert flp_writer.summarize_diff({"ok": True, "tempo_changed": None, "metadata": {}})["tempo_changed"] is False
    assert flp_writer.summarize_diff({"ok": True, "metadata": {"tempo": {"before": 120, "after": 130}}})["tempo_changed"] is True

    # 2) End-to-end through fl_flp(action='version_diff') for BOTH unchanged and changed tempo
    from fl_studio_mcp.tools import project as project_tools

    monkeypatch.setattr(project_tools, "_changed_flag_check", lambda: (lambda: False))
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # v1 -> v2: add marker only (tempo unchanged -> tempo_changed is False)
            tx1 = (
                await client.call_tool("fl_flp", {"action": "tx_begin", "args": {"project_path": str(flp_124), "label": "marker"}})
            ).structured_content["tx_id"]
            await client.call_tool(
                "fl_flp",
                {"action": "tx_queue", "args": {"tx_id": tx1, "op": "add_markers", "payload": {"markers": [{"name": "Hook", "bar": 5}]}}},
            )
            c1 = (await client.call_tool("fl_flp", {"action": "tx_commit", "args": {"tx_id": tx1}})).structured_content
            assert c1["ok"] is True and c1["diff"]["tempo_changed"] is False

            vdiff_same = (
                await client.call_tool(
                    "fl_flp",
                    {"action": "version_diff", "args": {"project_path": str(flp_124), "version_a": "v0001", "version_b": c1["version_id"]}},
                )
            ).structured_content
            assert vdiff_same["ok"] is True
            assert "tempo_changed" in vdiff_same and vdiff_same["tempo_changed"] is False

            # v2 -> v3: change tempo to 138 BPM (tempo_changed is True)
            tx2 = (
                await client.call_tool("fl_flp", {"action": "tx_begin", "args": {"project_path": str(flp_124), "label": "bpm"}})
            ).structured_content["tx_id"]
            await client.call_tool(
                "fl_flp",
                {"action": "tx_queue", "args": {"tx_id": tx2, "op": "set_tempo", "payload": {"tempo": 138.0}}},
            )
            c2 = (await client.call_tool("fl_flp", {"action": "tx_commit", "args": {"tx_id": tx2}})).structured_content
            assert c2["ok"] is True and c2["diff"]["tempo_changed"] is True

            vdiff_bpm = (
                await client.call_tool(
                    "fl_flp",
                    {"action": "version_diff", "args": {"project_path": str(flp_124), "version_a": c1["version_id"], "version_b": c2["version_id"]}},
                )
            ).structured_content
            assert vdiff_bpm["ok"] is True
            assert "tempo_changed" in vdiff_bpm and vdiff_bpm["tempo_changed"] is True

    run(exercise)
