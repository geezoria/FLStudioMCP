"""v1.2.0 Wave 2-1 tests: `fl_flp` 11th router, pass-through aliases, canonical arg aliasing,
self-healing validation errors, zero-round-trip `fl_search_tools` schemas, `fl_setup(action='self_test')`,
non-blocking `fl_flp` lock classification, and durable server state wiring.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from anyio import create_task_group, fail_after, run, to_thread
from mcp.client import Client

from fl_studio_mcp import (
    flp_builder,
    job_manager,
    server as server_mod,
    setup_service,
    state_store,
    variations,
)
from fl_studio_mcp.server import _is_non_blocking_tool_call, build_app
from fl_studio_mcp.tools import _toolsets, project as project_tools
from fl_studio_mcp.tools._compact import (
    COMPACT_ROUTER_NAMES,
    ROUTER_DEFS,
    _FLP_TOOL_NAMES,
    apply_canonical_aliases,
)


def _tiny_flp(path: Path, *, tempo: float = 124.0, title: str = "Tiny") -> Path:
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
        dry_run=False,
    )
    return path


# --------------------------------------------------------------------------- #
# 1. 11th domain router `fl_flp` + 15-tool budget + pass-through aliases
# --------------------------------------------------------------------------- #


def test_compact_15_tools_fl_flp_split_and_schema_budget(monkeypatch):
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")
        all_tools = await build_app().list_tools()
        all_names = {t.name for t in all_tools}
        all_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in all_tools]))

        monkeypatch.delenv("FLMCP_TOOLSETS", raising=False)
        async with Client(build_app()) as client:
            compact_tools = (await client.list_tools()).tools
            assert len(compact_tools) == 15
            assert len(compact_tools) <= 15
            assert len(COMPACT_ROUTER_NAMES) == 11
            assert "fl_flp" in COMPACT_ROUTER_NAMES

            compact_chars = len(
                json.dumps([t.model_dump(mode="json", exclude_none=True) for t in compact_tools])
            )
            reduction = 1.0 - (compact_chars / all_chars)
            assert reduction >= 0.85, f"reduction={reduction:.2%}"
            assert compact_chars < 30_000, f"compact_chars={compact_chars}"

            by_name = {t.name: t for t in compact_tools}
            flp_tool = by_name["fl_flp"]
            proj_tool = by_name["fl_project"]

            assert flp_tool.title == "Compile, Edit, Version & Inspect .flp Files"
            assert flp_tool.annotations.destructive_hint is True
            assert flp_tool.annotations.read_only_hint is False
            assert len(flp_tool.description or "") >= 120
            assert "ui" not in (flp_tool.meta or {})

            flp_enum = flp_tool.input_schema["properties"]["action"]["enum"]
            proj_enum = proj_tool.input_schema["properties"]["action"]["enum"]
            assert flp_enum[0] == "help" and len(flp_enum) - 1 == 24
            assert proj_enum[0] == "help" and len(proj_enum) - 1 == 45

            # Offline FLP actions are exclusively advertised in fl_flp's schema enum, never fl_project's.
            flp_help = (await client.call_tool("fl_flp", {"action": "help"})).structured_content
            proj_help = (await client.call_tool("fl_project", {"action": "help"})).structured_content
            flp_tools_set = {row["tool"] for row in flp_help["actions"]}
            proj_tools_set = {row["tool"] for row in proj_help["actions"]}
            assert flp_tools_set == set(_FLP_TOOL_NAMES)
            assert flp_tools_set.isdisjoint(proj_tools_set)
            assert flp_enum == ["help", *[row["action"] for row in flp_help["actions"]]]
            assert proj_enum == ["help", *[row["action"] for row in proj_help["actions"]]]

            # Every flat tool is covered cleanly and disjointly across all 11 routers + 4 discovery tools.
            covered = set(_toolsets.DISCOVERY_TOOLS)
            for router_name in sorted(COMPACT_ROUTER_NAMES):
                res = await client.call_tool(router_name, {"action": "help"})
                assert not res.is_error
                for row in res.structured_content["actions"]:
                    assert row["tool"] not in covered, f"duplicate coverage for {row['tool']}"
                    covered.add(row["tool"])
            assert covered == all_names

            # Wrong router hints point at fl_flp or fl_project accurately.
            bad_compose = await client.call_tool("fl_compose", {"action": "inspect_flp"})
            assert bad_compose.is_error
            assert "fl_flp(action='inspect_flp')" in bad_compose.content[0].text

            bad_flp = await client.call_tool("fl_flp", {"action": "save"})
            assert bad_flp.is_error
            assert "fl_project(action='save')" in bad_flp.content[0].text

    run(exercise)


def test_fl_project_backwards_compatible_passthrough_aliases(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setenv("FLMCP_PROFILE_PATH", str(tmp_path / "profile.json"))
    flp = _tiny_flp(tmp_path / "Legacy.flp", tempo=132.0, title="Legacy")

    async def exercise():
        async with Client(build_app()) as client:
            # Direct fl_flp and legacy fl_project pass-through produce identical results.
            for router in ("fl_flp", "fl_project"):
                insp = await client.call_tool(router, {"action": "inspect_flp", "args": {"path": str(flp)}})
                assert not insp.is_error, insp.content[0].text
                assert insp.structured_content["tempo"] == 132.0

                mem = await client.call_tool(
                    router,
                    {"action": "memory_get", "args": {"flp_path": str(flp), "auto_populate": False}},
                )
                assert not mem.is_error and mem.structured_content["ok"] is True

                dna = await client.call_tool(router, {"action": "style_dna", "args": {"action": "profile_get"}})
                assert not dna.is_error and dna.structured_content["ok"] is True

                tx = await client.call_tool(
                    router, {"action": "tx_begin", "args": {"project_path": str(flp), "label": router}}
                )
                assert not tx.is_error and tx.structured_content["tx_id"]
                aborted = await client.call_tool(
                    router, {"action": "tx_abort", "args": {"tx_id": tx.structured_content["tx_id"]}}
                )
                assert not aborted.is_error and aborted.structured_content["ok"] is True

                versions = await client.call_tool(
                    router, {"action": "versions", "args": {"project_path": str(flp)}}
                )
                assert not versions.is_error and versions.structured_content["ok"] is True

            # Full underlying tool name also passes through fl_project seamlessly.
            full_dna = await client.call_tool(
                "fl_project", {"action": "project_style_dna", "args": {"action": "profile_get"}}
            )
            assert not full_dna.is_error and full_dna.structured_content["ok"] is True

    run(exercise)


def test_passthrough_respects_env_disabled_tools(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", "project_style_dna")

    async def exercise():
        async with Client(build_app()) as client:
            for router in ("fl_flp", "fl_project"):
                res = await client.call_tool(router, {"action": "style_dna", "args": {"action": "profile_get"}})
                assert res.is_error and f"Unknown {router} action" in res.content[0].text

    run(exercise)


def test_disabling_fl_flp_via_env_or_runtime_blocks_fl_project_passthrough_and_search(monkeypatch, tmp_path: Path):
    """[R2-C1] Disabling fl_flp via env or fl_enable_toolsets must immediately block fl_project passthrough and search."""
    monkeypatch.setenv("FLMCP_PROFILE_PATH", str(tmp_path / "profile.json"))

    # 1) Startup exclusion via FLMCP_DISABLE_TOOLS=fl_flp
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", "fl_flp")

    async def exercise_env():
        async with Client(build_app()) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            assert "fl_flp" not in names and "fl_project" in names
            for act in ("style_dna", "flp_build", "inspect_flp"):
                res = await client.call_tool("fl_project", {"action": act, "args": {}})
                assert res.is_error
                text = res.content[0].text
                assert "Unknown fl_project action" in text
                assert "fl_flp" not in text
            found = (await client.call_tool("fl_search_tools", {"query": "inspect_flp"})).structured_content
            row = next(r for r in found["tools"] if r["name"] == "project_inspect_flp")
            assert "router" not in row and "router_action" not in row

    run(exercise_env)

    # 2) Runtime toggle via fl_enable_toolsets(disable=["fl_flp"]) and re-enable
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise_runtime():
        async with Client(build_app()) as client:
            # Active before disable
            ok = await client.call_tool("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}})
            assert not ok.is_error and ok.structured_content["ok"] is True
            found_before = (await client.call_tool("fl_search_tools", {"query": "inspect_flp"})).structured_content
            row_before = next(r for r in found_before["tools"] if r["name"] == "project_inspect_flp")
            assert row_before["router"] == "fl_flp"

            # Disable fl_flp at runtime -> immediately blocks fl_project passthrough & clears search router
            off = (await client.call_tool("fl_enable_toolsets", {"disable": ["fl_flp"]})).structured_content
            assert off["ok"] is True and off["removed"] == ["fl_flp"]

            for act in ("style_dna", "flp_build", "inspect_flp"):
                blocked = await client.call_tool("fl_project", {"action": act, "args": {}})
                assert blocked.is_error
                text = blocked.content[0].text
                assert "Unknown fl_project action" in text
                assert "fl_flp" not in text

            found_after = (await client.call_tool("fl_search_tools", {"query": "inspect_flp"})).structured_content
            row_after = next(r for r in found_after["tools"] if r["name"] == "project_inspect_flp")
            assert "router" not in row_after and "router_action" not in row_after

            # Re-enable fl_flp -> restores passthrough and search router
            on = (await client.call_tool("fl_enable_toolsets", {"enable": ["fl_flp"]})).structured_content
            assert on["ok"] is True and on["added"] == ["fl_flp"]
            restored = await client.call_tool("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}})
            assert not restored.is_error and restored.structured_content["ok"] is True
            found_on = (await client.call_tool("fl_search_tools", {"query": "inspect_flp"})).structured_content
            row_on = next(r for r in found_on["tools"] if r["name"] == "project_inspect_flp")
            assert row_on["router"] == "fl_flp"

    run(exercise_runtime)


def test_router_annotations_include_active_passthrough_specs():
    """[R2-C1] _make_router must include active passthrough_specs when computing ToolAnnotations."""
    from mcp.types import ToolAnnotations
    from fl_studio_mcp.tools._compact import RouterDef, _make_router
    from fl_studio_mcp.tools._meta import ToolSpec

    def ro_fn() -> dict[str, Any]:
        return {"ok": True}

    def rw_fn() -> dict[str, Any]:
        return {"ok": True}

    ro_spec = ToolSpec(
        name="project_snapshot",
        group="project",
        fn=ro_fn,
        wrapped=ro_fn,
        title="Snapshot",
        description="Read snapshot",
        annotations=ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False),
    )
    mut_spec = ToolSpec(
        name="project_flp_build",
        group="project",
        fn=rw_fn,
        wrapped=rw_fn,
        title="Build FLP",
        description="Build FLP",
        annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False),
    )
    rdef = RouterDef(
        name="fl_project",
        title="Project",
        purpose="Purpose",
        when_to_use="When",
        behavior="Behavior",
        args_hint="Args",
        groups=("project",),
        prefixes=("project_",),
        selector=lambda s: s.name == "project_snapshot",
        passthrough_selector=lambda s: s.name == "project_flp_build",
        passthrough_router="fl_flp",
    )

    _, _, ann_without = _make_router(rdef, [ro_spec], None, passthrough_specs=None)
    assert ann_without.read_only_hint is True
    assert ann_without.destructive_hint is False

    _, _, ann_with = _make_router(rdef, [ro_spec], None, passthrough_specs=[mut_spec])
    assert ann_with.read_only_hint is False
    assert ann_with.destructive_hint is True
    assert ann_with.idempotent_hint is False


# --------------------------------------------------------------------------- #
# 2. Canonical parameter aliasing + ambiguity/overwrite guards
# --------------------------------------------------------------------------- #


def test_apply_canonical_aliases_unit_and_guards():
    # Path aliases scoped strictly to FLP/project tools for `path` target
    assert apply_canonical_aliases({"flp_path": "a.flp"}, {"path"}, tool_name="project_inspect_flp") == {"path": "a.flp"}
    assert apply_canonical_aliases({"project_path": "a.flp"}, {"path"}, tool_name="project_audit_flp") == {"path": "a.flp"}
    assert apply_canonical_aliases({"source_path": "a.flp"}, {"path"}, tool_name="project_inspect_flp") == {"path": "a.flp"}
    assert apply_canonical_aliases({"path": "a.flp"}, {"project_path", "label"}, tool_name="project_tx_begin") == {
        "project_path": "a.flp"
    }
    assert apply_canonical_aliases({"project_path": "a.flp"}, {"flp_path", "auto_populate"}, tool_name="project_memory_get") == {
        "flp_path": "a.flp"
    }
    assert apply_canonical_aliases({"project_path": "a.flp"}, {"source_path", "output_path"}, tool_name="project_flp_arrange") == {
        "source_path": "a.flp"
    }

    # [R2-M7] NEVER map flp_path / project_path -> path on non-project/audio/MIDI tools or unknown tool_name
    for non_flp in ("audio_analyze", "audio_loudness_report", "piano_roll_import_midi", "piano_roll_import_fsc", None):
        assert apply_canonical_aliases({"flp_path": "a.flp"}, {"path"}, tool_name=non_flp) == {"flp_path": "a.flp"}
        assert apply_canonical_aliases({"project_path": "a.flp"}, {"path"}, tool_name=non_flp) == {"project_path": "a.flp"}

    # [R2-M7] NEVER map path -> source_path when output_path or midi_path is also valid
    assert apply_canonical_aliases({"path": "a.flp"}, {"source_path", "output_path"}, tool_name="project_flp_arrange") == {
        "path": "a.flp"
    }
    assert apply_canonical_aliases({"path": "a.mid"}, {"source_path", "midi_path", "output_path"}, tool_name="project_midi_to_flp") == {
        "path": "a.mid"
    }
    assert apply_canonical_aliases({"path": "a.flp"}, {"source_path"}, tool_name="project_inspect_flp") == {
        "source_path": "a.flp"
    }

    # [R2-M7] NEVER map source_path -> path on destination-only write tools like project_save_as
    assert apply_canonical_aliases({"source_path": "a.flp"}, {"path"}, tool_name="project_save_as") == {
        "source_path": "a.flp"
    }
    assert apply_canonical_aliases({"flp_path": "a.flp"}, {"path"}, tool_name="project_save_as") == {"path": "a.flp"}

    # Ambiguity guard: target accepts multiple path params (like project_render) -> do NOT alias
    assert apply_canonical_aliases({"project_path": "a.flp"}, {"flp_path", "path"}, tool_name="project_render") == {
        "project_path": "a.flp"
    }

    # Multi-alias input guard: caller passed two conflicting aliases -> do NOT pick arbitrarily
    assert apply_canonical_aliases({"flp_path": "a.flp", "project_path": "b.flp"}, {"path"}, tool_name="project_inspect_flp") == {
        "flp_path": "a.flp",
        "project_path": "b.flp",
    }

    # Non-overwrite guard: canonical key already supplied -> NEVER overwrite it
    assert apply_canonical_aliases({"path": "real.flp", "flp_path": "other.flp"}, {"path"}, tool_name="project_inspect_flp") == {
        "path": "real.flp",
        "flp_path": "other.flp",
    }

    # Track & channel index aliases: mixer_track -> track ONLY on mixer / mixer-automation tools
    assert apply_canonical_aliases({"mixer_track": 3}, {"track", "muted"}, tool_name="mixer_mute") == {"track": 3}
    assert apply_canonical_aliases({"track_index": 4}, {"track", "muted"}, tool_name="mixer_mute") == {"track": 4}
    assert apply_canonical_aliases({"mixer_track": 2}, {"track", "points"}, tool_name="automation_record_mixer_volume") == {
        "track": 2
    }
    assert apply_canonical_aliases({"mixer_track": 1}, {"track"}, tool_name="plugin_list_mixer_track") == {"track": 1}
    assert apply_canonical_aliases({"track": 5}, {"index", "mixer_track"}, tool_name="channel_route_to_mixer") == {
        "mixer_track": 5
    }
    assert apply_canonical_aliases({"track_index": 6}, {"index", "mixer_track"}, tool_name="channel_route_to_mixer") == {
        "mixer_track": 6
    }
    # [R2-M7] NEVER map mixer_track -> track on playlist, FLP automation, MIDI import, or unknown tool
    for bad_track_tool in ("playlist_mute_track", "project_flp_add_automation", "piano_roll_import_midi", None):
        assert apply_canonical_aliases({"mixer_track": 3}, {"track"}, tool_name=bad_track_tool) == {"mixer_track": 3}
        assert apply_canonical_aliases({"track_index": 3}, {"track"}, tool_name=bad_track_tool) == {"track_index": 3}

    assert apply_canonical_aliases({"channel_index": 2}, {"channel", "pattern"}) == {"channel": 2}
    # Ambiguous target with both track and mixer_track -> untouched
    assert apply_canonical_aliases({"track_index": 1}, {"track", "mixer_track"}, tool_name="mixer_mute") == {
        "track_index": 1
    }

    # Tempo alias
    assert apply_canonical_aliases({"tempo": 140.0}, {"bpm"}) == {"bpm": 140.0}
    assert apply_canonical_aliases({"bpm": 128.0}, {"tempo", "output_path"}) == {"tempo": 128.0}
    assert apply_canonical_aliases({"bpm": 128.0, "tempo": 140.0}, {"bpm"}) == {"bpm": 128.0, "tempo": 140.0}

    # Apply / execute / dry_run inverted bool aliases; dry_run NEVER maps to commit
    assert apply_canonical_aliases({"apply": True}, {"dry_run"}) == {"dry_run": False}
    assert apply_canonical_aliases({"apply": False}, {"dry_run"}) == {"dry_run": True}
    assert apply_canonical_aliases({"execute": True}, {"dry_run"}) == {"dry_run": False}
    assert apply_canonical_aliases({"execute": False}, {"dry_run"}) == {"dry_run": True}
    assert apply_canonical_aliases({"dry_run": True}, {"apply"}) == {"apply": False}
    assert apply_canonical_aliases({"dry_run": False}, {"apply"}) == {"apply": True}
    assert apply_canonical_aliases({"dry_run": False}, {"commit"}) == {"dry_run": False}
    assert apply_canonical_aliases({"dry_run": True}, {"commit"}) == {"dry_run": True}

    # Bool guards: non-bool values, already-supplied canonical key, conflicting aliases, multi-target
    assert apply_canonical_aliases({"apply": "yes"}, {"dry_run"}) == {"apply": "yes"}
    assert apply_canonical_aliases({"apply": True, "execute": False}, {"dry_run"}) == {"apply": True, "execute": False}
    assert apply_canonical_aliases({"apply": True, "dry_run": True}, {"dry_run"}) == {"apply": True, "dry_run": True}
    assert apply_canonical_aliases({"apply": True}, {"dry_run", "commit"}) == {"apply": True}


def test_canonical_aliasing_end_to_end_through_routers(monkeypatch, tmp_path: Path):
    from fl_studio_mcp import song_arranger
    from fl_studio_mcp.tools import channels as ch_tools, mixer as mixer_tools, piano_roll, transport as tr_tools

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    flp = _tiny_flp(tmp_path / "Alias.flp", tempo=126.0, title="Alias")

    bridge_calls: list[tuple[str, dict[str, Any]]] = []

    class StubBridge:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            bridge_calls.append((action, params))
            return {"ok": True, "action": action, **params}

    for mod in (mixer_tools, ch_tools, tr_tools):
        monkeypatch.setattr(mod, "get_client", StubBridge)

    pr_calls: list[tuple[Any, Any, Any]] = []
    monkeypatch.setattr(
        piano_roll,
        "stage_and_run",
        lambda actions, *, channel=None, pattern=None, **_kw: (
            pr_calls.append((actions, channel, pattern)) or {"ok": True, "notes": []}
        ),
    )

    arrange_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        song_arranger,
        "arrange_song_from_blueprint",
        lambda path, **kw: (arrange_calls.append({"path": path, **kw}) or {"ok": True, "tx_id": "tx-alias", "committed": False}),
    )

    async def exercise():
        async with Client(build_app()) as client:
            # flp_path -> path on inspect_flp
            r1 = await client.call_tool("fl_flp", {"action": "inspect_flp", "args": {"flp_path": str(flp)}})
            assert not r1.is_error and r1.structured_content["tempo"] == 126.0

            # project_path -> flp_path on memory_get
            r2 = await client.call_tool(
                "fl_flp", {"action": "memory_get", "args": {"project_path": str(flp), "auto_populate": False}}
            )
            assert not r2.is_error and r2.structured_content["ok"] is True

            # bpm -> tempo AND apply=False -> dry_run=True on flp_build
            out_dry = tmp_path / "built_dry.flp"
            r3 = await client.call_tool(
                "fl_flp",
                {"action": "flp_build", "args": {"output_path": str(out_dry), "bpm": 144.0, "apply": False}},
            )
            assert not r3.is_error and r3.structured_content["dry_run"] is True
            assert r3.structured_content["verified"]["tempo"] == 144.0
            assert not out_dry.exists()

            # apply=True -> dry_run=False actually writes the file
            out_real = tmp_path / "built_real.flp"
            r4 = await client.call_tool(
                "fl_flp",
                {"action": "flp_build", "args": {"output_path": str(out_real), "bpm": 145.0, "apply": True}},
            )
            assert not r4.is_error and r4.structured_content["dry_run"] is False and out_real.is_file()

            # [R2-M7] dry_run must NOT silently alias to commit on arrange_song, while flp_path -> project_path works
            r5_rejected = await client.call_tool(
                "fl_flp",
                {"action": "arrange_song", "args": {"flp_path": str(flp), "dry_run": True}},
            )
            assert r5_rejected.is_error and "Unknown argument(s)" in r5_rejected.content[0].text
            assert "commit" in r5_rejected.content[0].text

            r5 = await client.call_tool(
                "fl_flp",
                {"action": "arrange_song", "args": {"flp_path": str(flp), "commit": False}},
            )
            assert not r5.is_error and r5.structured_content["ok"] is True

            # [R2-M7] Semantic boundary guards end-to-end across routers
            for router, action, bad_args in (
                ("fl_playlist", "mute_track", {"mixer_track": 1, "muted": True}),
                ("fl_flp", "flp_add_automation", {"source_path": str(flp), "output_path": str(tmp_path / "o.flp"), "name": "A", "points": [], "mixer_track": 1}),
                ("fl_piano_roll", "import_midi", {"path": "x.mid", "mixer_track": 1}),
                ("fl_audio", "analyze", {"flp_path": str(flp)}),
                ("fl_project", "save_as", {"source_path": str(flp)}),
                ("fl_flp", "flp_arrange", {"path": str(flp)}),
            ):
                rej = await client.call_tool(router, {"action": action, "args": bad_args})
                assert rej.is_error and "Unknown argument(s)" in rej.content[0].text, (router, action)

            # mixer_track -> track on fl_mixer(action='mute')
            r6 = await client.call_tool(
                "fl_mixer", {"action": "mute", "args": {"mixer_track": 3, "muted": True}}
            )
            assert not r6.is_error

            # track -> mixer_track on fl_channels(action='route_to_mixer')
            r7 = await client.call_tool(
                "fl_channels", {"action": "route_to_mixer", "args": {"index": 0, "track": 7}}
            )
            assert not r7.is_error

            # tempo -> bpm on fl_transport(action='set_tempo')
            r8 = await client.call_tool("fl_transport", {"action": "set_tempo", "args": {"tempo": 138.0}})
            assert not r8.is_error

            # channel_index -> channel on fl_piano_roll(action='read')
            r9 = await client.call_tool("fl_piano_roll", {"action": "read", "args": {"channel_index": 2}})
            assert not r9.is_error

            # Ambiguous target (project_render has both flp_path and path) must NOT alias project_path
            r_amb = await client.call_tool(
                "fl_project", {"action": "render", "args": {"project_path": str(flp)}}
            )
            assert r_amb.is_error and "Unknown argument(s)" in r_amb.content[0].text

            # Non-overwrite guard: explicit path + alias flp_path rejects unknown flp_path
            r_dup = await client.call_tool(
                "fl_flp",
                {"action": "inspect_flp", "args": {"path": str(flp), "flp_path": str(flp)}},
            )
            assert r_dup.is_error and "Unknown argument(s)" in r_dup.content[0].text

    run(exercise)
    assert ("mixer.mute", {"track": 3, "muted": True}) in bridge_calls
    assert ("channels.routeToMixer", {"index": 0, "mixer_track": 7}) in bridge_calls
    assert ("transport.setTempo", {"bpm": 138.0}) in bridge_calls
    assert pr_calls and pr_calls[0][1] == 2
    assert arrange_calls and arrange_calls[0]["path"] == str(flp)


# --------------------------------------------------------------------------- #
# 3. Self-healing ValidationError messages
# --------------------------------------------------------------------------- #


def test_self_healing_validation_errors_sync_async_nested_and_unknown(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        async with Client(build_app()) as client:
            # 1) Sync tool missing required argument
            missing = await client.call_tool("fl_flp", {"action": "inspect_flp", "args": {}})
            assert missing.is_error
            msg1 = missing.content[0].text
            assert (
                "Expected args for fl_flp(action='inspect_flp'): required=[path: str], "
                "optional=[include_notes: bool=False, pattern_index: int=None, include_clips: bool=False]"
            ) in msg1

            # 2) Sync tool wrong argument type
            wrong_type = await client.call_tool(
                "fl_mixer", {"action": "mute", "args": {"track": "not-an-int"}}
            )
            assert wrong_type.is_error
            msg2 = wrong_type.content[0].text
            assert "Expected args for fl_mixer(action='mute'): required=[track: int]" in msg2
            assert "muted: bool=None" in msg2

            # 3) Async tool invalid Literal (fl_setup via fl_project): single clean prefix, no doubled wrapper
            bad_async = await client.call_tool(
                "fl_project", {"action": "setup", "args": {"action": "bogus_mode"}}
            )
            assert bad_async.is_error
            msg3 = bad_async.content[0].text
            assert "ValidationError:" in msg3
            assert "Error executing tool fl_setup:" not in msg3
            assert msg3.count("Error executing tool ") == 1
            assert "Expected args for fl_project(action='setup'):" in msg3
            assert "'self_test'" in msg3

            # 4) Strict nested Pydantic model error
            bad_nested = await client.call_tool(
                "fl_piano_roll",
                {"action": "edit_notes", "args": {"filters": {"bogus": 1}, "updates": {"slide": True}}},
            )
            assert bad_nested.is_error
            msg4 = bad_nested.content[0].text
            assert "Expected args for fl_piano_roll(action='edit_notes'): required=[updates: NoteUpdates]" in msg4

            # 5) Unknown top-level argument also includes Expected args hint
            bad_unknown = await client.call_tool(
                "fl_compose", {"action": "chord_notes", "args": {"bogus_key": 1}}
            )
            assert bad_unknown.is_error
            msg5 = bad_unknown.content[0].text
            assert "Unknown argument(s)" in msg5
            assert "Expected args for fl_compose(action='chord_notes'):" in msg5

    run(exercise)


def test_sync_compact_tool_pre_parses_json_string_args(monkeypatch, tmp_path: Path):
    """[R2-L12] Sync compact tools must run MCP pre_parse_json just like flat/async tools."""
    from fl_studio_mcp.tools import piano_roll

    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    staged: list[Any] = []
    monkeypatch.setattr(
        piano_roll,
        "stage_and_run",
        lambda actions, **_kw: staged.append(actions) or {"ok": True},
    )

    async def exercise():
        async with Client(build_app()) as client:
            res = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "edit_notes",
                    "args": {
                        "filters": json.dumps({"midi": 60}),
                        "updates": json.dumps({"slide": True, "velocity_delta": 0.1}),
                    },
                },
            )
            assert not res.is_error, res.content[0].text

            out_flp = tmp_path / "preparsed.flp"
            res_build = await client.call_tool(
                "fl_flp",
                {
                    "action": "flp_build",
                    "args": {
                        "output_path": str(out_flp),
                        "channels": json.dumps([{"name": "Kick", "kind": "sampler"}]),
                        "dry_run": True,
                    },
                },
            )
            assert not res_build.is_error, res_build.content[0].text
            assert res_build.structured_content["dry_run"] is True

    run(exercise)
    assert staged and staged[0][0]["filters"]["midi"] == 60 and staged[0][0]["updates"]["slide"] is True


# --------------------------------------------------------------------------- #
# 4. Zero-round-trip `args` schema in `fl_search_tools`
# --------------------------------------------------------------------------- #


def test_fl_search_tools_returns_compact_args_schema(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        async with Client(build_app()) as client:
            vocal = (await client.call_tool("fl_search_tools", {"query": "vocal"})).structured_content
            vchain = next(r for r in vocal["tools"] if r["name"] == "mixer_vocal_chain")
            assert vchain["router"] == "fl_mixer"
            assert vchain["router_action"] == "vocal_chain"
            assert "args" in vchain
            assert vchain["args"]["required"] == ["track: int"]
            assert vchain["args"]["optional"]["dry_run"] == "bool=True"
            assert "'modern_pop'" in vchain["args"]["optional"]["style"]

            arrange = (await client.call_tool("fl_search_tools", {"query": "arrange"})).structured_content
            song = next(r for r in arrange["tools"] if r["name"] == "project_arrange_song")
            assert song["router"] == "fl_flp"
            assert song["router_action"] == "arrange_song"
            assert song["args"]["required"] == ["project_path: str"]
            assert song["args"]["optional"]["template"] == "str='pop_standard'"
            assert song["args"]["optional"]["commit"] == "bool=False"

            # Large parameter lists are neatly capped to keep output crisp.
            build_hits = (await client.call_tool("fl_search_tools", {"query": "flp_build"})).structured_content
            flp_build = next(r for r in build_hits["tools"] if r["name"] == "project_flp_build")
            assert flp_build["router"] == "fl_flp"
            assert flp_build["args"]["required"] == ["output_path: str"]
            assert len(flp_build["args"]["optional"]) == 12
            assert flp_build["args"]["optional_omitted"] > 0

            # include_params=False omits both params and args.
            slim = (
                await client.call_tool("fl_search_tools", {"query": "vocal", "include_params": False})
            ).structured_content
            assert all("params" not in r and "args" not in r for r in slim["tools"])

    run(exercise)


# --------------------------------------------------------------------------- #
# 5. `fl_setup(action="self_test")` and `index_factory_patches` (flat & compact)
# --------------------------------------------------------------------------- #


def test_fl_setup_self_test_and_factory_patches_flat_and_compact(monkeypatch):
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_self_test(*, test_piano_roll: bool = False, timeout_sec: float = 5.0) -> dict[str, Any]:
        calls.append(("self_test", {"test_piano_roll": test_piano_roll}))
        return {"ok": True, "steps": [{"name": "bridge_ping", "status": "pass"}], "test_piano_roll": test_piano_roll}

    def fake_fix(*, dry_run: bool = False, index_factory_patches: bool = False) -> dict[str, Any]:
        calls.append(("fix", {"dry_run": dry_run, "index_factory_patches": index_factory_patches}))
        return {"ok": True, "dry_run": dry_run, "index_factory_patches": index_factory_patches}

    monkeypatch.setattr(setup_service, "setup_self_test", fake_self_test)
    monkeypatch.setattr(setup_service, "setup_fix", fake_fix)
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        # Flat mode
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")
        async with Client(build_app()) as client:
            r1 = await client.call_tool("fl_setup", {"action": "self_test", "test_piano_roll": True})
            assert not r1.is_error and r1.structured_content["test_piano_roll"] is True

            r2 = await client.call_tool(
                "fl_setup", {"action": "fix", "dry_run": True, "index_factory_patches": True}
            )
            assert not r2.is_error and r2.structured_content["index_factory_patches"] is True

        # Compact mode
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            r3 = await client.call_tool(
                "fl_project",
                {"action": "setup", "args": {"action": "self_test", "test_piano_roll": False}},
            )
            assert not r3.is_error and r3.structured_content["ok"] is True

            r4 = await client.call_tool(
                "fl_project",
                {"action": "setup", "args": {"action": "fix", "dry_run": False, "index_factory_patches": True}},
            )
            assert not r4.is_error and r4.structured_content["index_factory_patches"] is True

    run(exercise)
    assert calls == [
        ("self_test", {"test_piano_roll": True}),
        ("fix", {"dry_run": True, "index_factory_patches": True}),
        ("self_test", {"test_piano_roll": False}),
        ("fix", {"dry_run": False, "index_factory_patches": True}),
    ]
    assert _is_non_blocking_tool_call("fl_setup", {"action": "self_test"}) is False
    assert _is_non_blocking_tool_call("fl_project", {"action": "setup", "args": {"action": "self_test"}}) is False


# --------------------------------------------------------------------------- #
# 6. `fl_flp` offline calls bypass `fl_state_lock` in `server.py`
# --------------------------------------------------------------------------- #


def test_fl_flp_lock_classification_and_concurrency(monkeypatch, tmp_path: Path):
    from fl_studio_mcp.tools import mixer as mixer_tools

    for action in (
        "help",
        "inspect_flp",
        "project_inspect_flp",
        "audit_flp",
        "diff_flp",
        "flp_arrange",
        "flp_build",
        "flp_add_automation",
        "midi_to_flp",
        "versions",
        "version_diff",
        "memory_update",
        "style_dna",
    ):
        assert _is_non_blocking_tool_call("fl_flp", {"action": action}) is True, action

    assert _is_non_blocking_tool_call("fl_flp", {"action": "memory_get", "args": {"auto_populate": False}}) is True
    assert _is_non_blocking_tool_call("fl_flp", {"action": "memory_get", "args": {}}) is False
    assert _is_non_blocking_tool_call("fl_flp", {"action": "memory_get", "args": {"auto_populate": True}}) is False
    assert _is_non_blocking_tool_call("fl_flp", {"action": "tx_commit", "args": {"tx_id": "tx-1"}}) is False
    assert _is_non_blocking_tool_call("fl_flp", {"action": "version_rollback", "args": {"version_id": "v1"}}) is False

    # End-to-end concurrency: offline fl_flp calls finish while a live FL bridge call holds fl_state_lock.
    flp = _tiny_flp(tmp_path / "LockTest.flp", tempo=130.0)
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

    async def exercise():
        async with Client(build_app()) as client, create_task_group() as tg:
            tg.start_soon(client.call_tool, "mixer_count", {})
            try:
                assert await to_thread.run_sync(live_entered.wait, 2)
                with fail_after(2):
                    r_insp = await client.call_tool("fl_flp", {"action": "inspect_flp", "args": {"path": str(flp)}})
                    assert not r_insp.is_error and r_insp.structured_content["tempo"] == 130.0

                    r_dna = await client.call_tool("fl_flp", {"action": "style_dna", "args": {"action": "profile_get"}})
                    assert not r_dna.is_error and r_dna.structured_content["ok"] is True

                    r_mem = await client.call_tool(
                        "fl_flp",
                        {"action": "memory_get", "args": {"flp_path": str(flp), "auto_populate": False}},
                    )
                    assert not r_mem.is_error and r_mem.structured_content["ok"] is True
            finally:
                release_live.set()

    run(exercise)


# --------------------------------------------------------------------------- #
# 7. Durable server state wiring in `server.py`
# --------------------------------------------------------------------------- #


def test_build_app_durable_state_wiring_isolated_in_tmp_path(monkeypatch, tmp_path: Path):
    orig_tx_mgr = project_tools._TX_MANAGER
    flp = _tiny_flp(tmp_path / "Persist.flp", tempo=128.0)

    try:
        # 1) Without FLMCP_STATE_DIR / FLMCP_PERSIST_STATE, build_app stays in memory.
        monkeypatch.delenv(state_store.STATE_DIR_ENV, raising=False)
        monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)
        monkeypatch.delenv("FLMCP_JOURNAL_PERSIST", raising=False)
        monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
        assert server_mod._configure_durable_state() is False
        mem_journal = server_mod._make_journal()
        assert mem_journal.persist_path is None

        # 2) With FLMCP_STATE_DIR pointed at tmp_path, build_app wires takes, jobs, tx, and journal.
        state_root = tmp_path / "durable_state"
        monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_root))
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

        app1 = build_app()
        assert app1 is not None

        journal1 = server_mod._make_journal()
        assert journal1.persist_path == state_root / "action_journal.json"
        journal1.record("mixer_mute", {"track": 1, "muted": True}, result={"ok": True})
        assert (state_root / "action_journal.json").is_file()

        # Takes store persists
        batch = variations.get_takes_store().register_batch(
            kind="compose",
            label="persist-test",
            takes=[{"label": "v1", "pattern_index": 2}],
        )
        assert (state_root / "takes.json").is_file()

        # Job manager persists
        mgr = job_manager.get_job_manager()
        job_id = mgr.submit("analysis", lambda _ctx: {"ok": True}, label="persist-job")["job_id"]
        assert mgr.result(job_id, wait_sec=5.0)["status"] == "completed"
        assert (state_root / "jobs.json").is_file()

        # Pending FLP transaction persists
        tx_id = project_tools.get_tx_manager().begin(flp, label="persist-tx")["tx_id"]
        assert (state_root / "transactions.json").is_file()

        # 3) Repeated build_app() with same FLMCP_STATE_DIR is a NO-OP: live jobs & singletons stay intact!
        prev_tx_mgr = project_tools._TX_MANAGER
        prev_store = variations._STORE
        prev_job_mgr = job_manager._default
        assert prev_tx_mgr._state_dir == state_root
        assert prev_store._state_dir == state_root
        assert prev_job_mgr._state_dir == state_root

        started = threading.Event()
        release = threading.Event()

        def live_work(_ctx: Any) -> dict[str, Any]:
            started.set()
            release.wait(5.0)
            return {"ok": True, "alive": True}

        live_job_id = prev_job_mgr.submit("analysis", live_work, label="survives-rebuild")["job_id"]
        assert started.wait(2.0)
        try:
            build_app()
            assert project_tools._TX_MANAGER is prev_tx_mgr
            assert variations._STORE is prev_store
            assert job_manager._default is prev_job_mgr
            assert prev_job_mgr._closed is False
        finally:
            release.set()
        assert prev_job_mgr.result(live_job_id, wait_sec=5.0)["status"] == "completed"

        # 4) Simulated server restart: resetting singletons + calling build_app rehydrates all four durable stores!
        variations.reset_takes_store()
        job_manager.reset_job_manager(wait=True)
        project_tools._TX_MANAGER = orig_tx_mgr
        build_app()
        assert any(t["batch_id"] == batch["batch_id"] for t in variations.get_takes_store().list_takes())
        assert job_manager.get_job_manager().status(job_id)["status"] == "completed"
        assert any(row["tx_id"] == tx_id for row in project_tools.get_tx_manager().pending())
        journal2 = server_mod._make_journal()
        assert any(e["tool"] == "mixer_mute" and e.get("from_prior_session") for e in journal2.history()["entries"])

        # 5) FLMCP_JOURNAL_PERSIST=0 keeps journal in memory even with FLMCP_STATE_DIR set.
        monkeypatch.setenv("FLMCP_JOURNAL_PERSIST", "0")
        assert server_mod._make_journal().persist_path is None

        # 6) FLMCP_PERSIST_STATE=0 tears down persistence on ALL three singletons back to persist=False!
        monkeypatch.delenv("FLMCP_JOURNAL_PERSIST", raising=False)
        monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")
        assert server_mod._configure_durable_state() is False
        assert server_mod._make_journal().persist_path is None
        assert variations.get_takes_store()._persist is False
        assert job_manager.get_job_manager()._persist is False
        assert project_tools.get_tx_manager()._persist_pending is False
    finally:
        variations.reset_takes_store()
        job_manager.reset_job_manager(wait=True)
        project_tools._TX_MANAGER = orig_tx_mgr
        server_mod._DURABLE_STATE_CONFIG = None


def test_main_defaults_persist_state_to_1_without_clobbering_explicit_0(monkeypatch, tmp_path: Path):
    seen: list[str | None] = []
    had_prev = state_store.PERSIST_STATE_ENV in os.environ
    prev_val = os.environ.get(state_store.PERSIST_STATE_ENV)

    class DummyApp:
        def run(self) -> None:
            seen.append(os.environ.get(state_store.PERSIST_STATE_ENV))

    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(tmp_path / "main_state"))
    monkeypatch.setattr(server_mod, "build_app", lambda: DummyApp())
    monkeypatch.setattr(server_mod.sys, "platform", "linux")

    try:
        # Unset -> main() defaults FLMCP_PERSIST_STATE="1" while running and cleans up on exit
        os.environ.pop(state_store.PERSIST_STATE_ENV, None)
        server_mod.main()
        assert seen[-1] == "1"
        assert state_store.PERSIST_STATE_ENV not in os.environ

        # Explicit "0" -> main() preserves "0"
        os.environ[state_store.PERSIST_STATE_ENV] = "0"
        server_mod.main()
        assert seen[-1] == "0"
        assert os.environ.get(state_store.PERSIST_STATE_ENV) == "0"
    finally:
        if had_prev and prev_val is not None:
            os.environ[state_store.PERSIST_STATE_ENV] = prev_val
        else:
            os.environ.pop(state_store.PERSIST_STATE_ENV, None)


def test_router_defs_order_contains_fl_flp_before_fl_project():
    names = [r.name for r in ROUTER_DEFS]
    assert len(names) == 11
    assert "fl_flp" in names and "fl_project" in names
    assert names.index("fl_flp") < names.index("fl_project")
