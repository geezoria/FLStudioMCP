"""Wave MP4-5 tests: Fast-Copilot Ergonomics, Offline design_to_target Plan, Search 3.5, Odd-Meter & Unicode Scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import (
    bridge_client,
    cli,
    fl_script_studio,
    patch_mine,
    path_guard,
    paths,
    plugin_semantics,
    project_memory,
    session_console,
    setup_service,
    variations,
)
from fl_studio_mcp.bridge_client import RPCError
from fl_studio_mcp.server import (
    OFFLINE_NON_BLOCKING_TOOLS,
    _is_non_blocking_tool_call,
    build_app,
)
from fl_studio_mcp.tools import (
    _toolsets,
    generators as gen_tools_mod,
    meta as meta_tools,
    plugins as plugin_tools,
)


@pytest.fixture(autouse=True)
def _isolate_env_and_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()
    yield
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()


# ---------------------------------------------------------------------------
# 1. P0: Offline plugin_design_to_target(dry_run=True) Plan & tools/plugins.py
# ---------------------------------------------------------------------------


def test_plugin_design_to_target_offline_plan_no_target_and_offline_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    class _OfflineBridge:
        def is_connected(self) -> bool:
            return False

        def call(self, action: str, **_kw: Any) -> Any:
            raise RPCError(action, bridge_client.UNAVAILABLE)

    class BridgeUnavailableError(RuntimeError):
        pass

    class _RaisingOfflineBridge:
        def call(self, action: str, **_kw: Any) -> Any:
            raise BridgeUnavailableError("FL Studio bridge offline")

    class _OnlineIndexErrorBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **_kw: Any) -> Any:
            raise RPCError(action, "Index out of range")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # (a) dry_run=True + named intent + NO channel/track -> rich offline 7-D plan
            res_no_target = await client.call_tool(
                "fl_plugins",
                {"action": "design_to_target", "args": {"intent": "acid_303", "dry_run": True}},
            )
            assert not res_no_target.is_error, res_no_target.content[0].text
            plan = res_no_target.structured_content
            assert plan["ok"] is True
            assert plan["mode"] == "offline_plan"
            assert plan["intent"] == "acid_303"
            assert plan["live_required_for_execution"] is True
            assert plan["hint"] == (
                "Connect FL Studio (with loopback audio) and pass channel=... or track=... + slot=... "
                "to run live closed-loop convergence."
            )
            tp = plan["target_profile"]
            for metric in (
                "centroid_hz",
                "attack_ms",
                "sub_ratio",
                "high_ratio",
                "crest_db",
                "stereo_width",
                "spectral_peakiness",
            ):
                assert metric in tp, f"Missing 7-D metric {metric} in target_profile"
            assert isinstance(plan["planned_controls"], list) and len(plan["planned_controls"]) >= 4
            assert any(c["control"] == "resonance" for c in plan["planned_controls"])

            # lock_groups filters planned_controls cleanly in offline plan
            locked_res = (
                await client.call_tool(
                    "fl_plugins",
                    {
                        "action": "design_to_target",
                        "args": {"intent": "acid_303", "lock_groups": ["resonance", "amp_env"], "dry_run": True},
                    },
                )
            ).structured_content
            assert all(c["control"] != "resonance" for c in locked_res["planned_controls"])
            assert all(c.get("group") != "amp_env" for c in locked_res["planned_controls"])

            # (b1) dry_run=True + channel=0 + named intent + bridge is_connected()==False -> offline_plan
            monkeypatch.setattr(plugin_tools, "get_client", _OfflineBridge)
            res_off1 = await client.call_tool(
                "fl_plugins",
                {"action": "design_to_target", "args": {"channel": 0, "intent": "reese_bass", "dry_run": True}},
            )
            assert not res_off1.is_error, res_off1.content[0].text
            p_off1 = res_off1.structured_content
            assert p_off1["ok"] is True and p_off1["mode"] == "offline_plan"
            assert p_off1["intent"] == "reese_bass" and p_off1["live_required_for_execution"] is True

            # (b2) dry_run=True + track=1 + slot=0 + BridgeUnavailableError -> offline_plan
            monkeypatch.setattr(plugin_tools, "get_client", _RaisingOfflineBridge)
            res_off2 = await client.call_tool(
                "fl_plugins",
                {"action": "design_to_target", "args": {"track": 1, "slot": 0, "intent": "warm_pad", "dry_run": True}},
            )
            assert not res_off2.is_error, res_off2.content[0].text
            p_off2 = res_off2.structured_content
            assert p_off2["ok"] is True and p_off2["mode"] == "offline_plan"
            assert p_off2["intent"] == "warm_pad"

            # Online FL runtime error (e.g. bad channel index) must NOT masquerade as offline_plan
            monkeypatch.setattr(plugin_tools, "get_client", _OnlineIndexErrorBridge)
            err_online = await client.call_tool(
                "fl_plugins",
                {"action": "design_to_target", "args": {"channel": 999, "intent": "acid_303", "dry_run": True}},
            )
            assert err_online.is_error
            assert "Index out of range" in err_online.content[0].text

            # dry_run=False without channel/track still raises ValueError
            err_live = await client.call_tool(
                "fl_plugins",
                {"action": "design_to_target", "args": {"intent": "acid_303", "dry_run": False}},
            )
            assert err_live.is_error

            # Unknown intent still raises ValueError even in offline dry_run mode
            err_bad = await client.call_tool(
                "fl_plugins",
                {"action": "design_to_target", "args": {"intent": "nonexistent_sound_xyz", "dry_run": True}},
            )
            assert err_bad.is_error

            # Sensitive reference_path is still blocked by path_guard even with dry_run=True + intent
            monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
            err_sec = await client.call_tool(
                "fl_plugins",
                {
                    "action": "design_to_target",
                    "args": {
                        "intent": "acid_303",
                        "reference_path": str(Path.home() / ".ssh" / "id_rsa"),
                        "dry_run": True,
                    },
                },
            )
            assert err_sec.is_error

    run(exercise)


def test_read_playhead_state_uses_arrangement_play_time_not_get_song_pos() -> None:
    calls: list[str] = []

    class _FakePlayheadClient:
        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            calls.append(action)
            if action == "transport.status":
                return {"ok": True, "is_playing": True}
            if action == "arrangement.playTime":
                return {"position_ticks": 384, "position_bars": 2.0, "position_seconds": 2.0}
            raise AssertionError(f"Unexpected bridge action {action!r}")

    state = plugin_tools._read_playhead_state(_FakePlayheadClient())
    assert calls == ["transport.status", "arrangement.playTime"]
    assert "transport.getSongPos" not in calls
    assert state == {"was_playing": True, "position_ticks": 384, "position_bars": 2.0}


def test_patch_mine_search_compact_slots_under_15kb_and_detail_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    fake_rows: list[dict[str, Any]] = []
    for i in range(50):
        slot_dicts = [
            {
                "slot": s_idx,
                "plugin": pname,
                "display_name": pname,
                "color_bgr": 13421772,
                "state_bytes": 4096,
            }
            for s_idx, pname in enumerate(
                [
                    "Fruity Parametric EQ 2",
                    "Fruity Limiter",
                    "Fruity Reeverb 2",
                    "Fruity Delay 3",
                    "Fruity Balance",
                ]
            )
        ]
        fake_rows.append({
            "id": i + 1,
            "kind": "mixer",
            "source_kind": "flp_mixer",
            "origin": "factory",
            "name": f"Mix Bus {i + 1}",
            "plugin": slot_dicts[0]["plugin"],
            "plugins": [s["plugin"] for s in slot_dicts],
            "role_tags": ["fx"],
            "source_version": "24.2.2",
            "source_path": f"C:\\Projects\\Demo_{i}.flp",
            "channel_index": None,
            "mixer_track": i + 1,
            "ch_type": None,
            "color_bgr": 13421772,
            "sample_path": None,
            "slot_count": len(slot_dicts),
            "slots": slot_dicts,
            "warnings": [],
            "sha256": f"{i:064x}",
        })

    def _fake_search(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"ok": True, "db_path": "mem.sqlite3", "count": len(fake_rows), "indexed_total": 50, "results": fake_rows}

    monkeypatch.setattr(patch_mine, "search_patches", _fake_search)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            compact_res = (
                await client.call_tool("fl_plugins", {"action": "patch_mine_search", "args": {"kind": "mixer", "limit": 50}})
            ).structured_content
            compact_bytes = len(json.dumps(compact_res).encode("utf-8"))
            assert compact_bytes < 15_000, f"Compact 50 mixer matches too large: {compact_bytes} bytes"
            row0 = compact_res["results"][0]
            assert row0["slot_count"] == 5
            assert row0["slots"] == [
                "Fruity Parametric EQ 2",
                "Fruity Limiter",
                "Fruity Reeverb 2",
                "Fruity Delay 3",
                "Fruity Balance",
            ]
            assert "sha256" not in row0

            detail_res = (
                await client.call_tool(
                    "fl_plugins",
                    {"action": "patch_mine_search", "args": {"kind": "mixer", "limit": 50, "include_slots_detail": True}},
                )
            ).structured_content
            detail_bytes = len(json.dumps(detail_res).encode("utf-8"))
            assert detail_bytes > 40_000
            assert isinstance(detail_res["results"][0]["slots"][0], dict)
            assert detail_res["results"][0]["slots"][0]["state_bytes"] == 4096

    run(exercise)


# ---------------------------------------------------------------------------
# 2. P0: Fix Broken uvx --with -> uvx --from in prompts.py
# ---------------------------------------------------------------------------


def test_prompts_first_run_setup_uses_uvx_from_not_with() -> None:
    async def exercise() -> None:
        async with Client(build_app()) as client:
            text = (await client.get_prompt("first_run_setup", {})).messages[0].content.text
            assert 'uvx --from "flmcp-studio[audio]" flmcp' in text
            assert "uvx --with" not in text

    run(exercise)


# ---------------------------------------------------------------------------
# 3. P1: Fast-Copilot Router Ergonomics (_compact.py) & Schema Budget
# ---------------------------------------------------------------------------


def test_compact_router_flat_args_self_healing_error_and_schema_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            tools = (await client.list_tools()).tools
            assert len(tools) == 15
            dumped = [t.model_dump(mode="json", exclude_none=True) for t in tools]
            schema_chars = len(json.dumps(dumped))
            wire_chars = len(json.dumps(dumped, separators=(",", ":")))
            assert schema_chars < 26_500, f"compact_schema_chars={schema_chars}"
            assert wire_chars < 26_000, f"compact_wire_chars={wire_chars}"

            # Flat top-level keys outside args={...} give immediate self-healing guidance
            bad = await client.call_tool(
                "fl_flp",
                {"action": "flp_sketch_beat", "output_path": "beat.flp", "style": "trap"},
            )
            assert bad.is_error
            msg = bad.content[0].text
            assert "Parameters for fl_flp(action='flp_sketch_beat') must be nested inside args={...}" in msg
            assert "you passed top-level: output_path, style" in msg
            assert "Field required" not in msg

            # Also catches mixed args={...} plus stray top-level key
            mixed = await client.call_tool(
                "fl_mixer",
                {"action": "set_volume_db", "args": {"track": 1}, "db": -3.0},
            )
            assert mixed.is_error
            m_msg = mixed.content[0].text
            assert "Parameters for fl_mixer(action='set_volume_db') must be nested inside args={...}" in m_msg
            assert "you passed top-level: db" in m_msg

    run(exercise)


def test_compact_plugins_patch_morph_auto_sets_mixer_when_index_omitted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))

    bridge_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakePatchBridge:
        def call_batch(self, actions):
            return [{"ok": True, "result": self.call(a, **p)} for a, p in actions]

        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            bridge_calls.append((action, dict(params)))
            if action == "plugins.name":
                return {"ok": True, "name": f"Plug_{params.get('location')}_{params.get('index')}_{params.get('slot')}"}
            if action == "plugins.params":
                return {"ok": True, "count": 1, "total": 1, "params": [{"idx": 0, "name": "Mix", "value": 0.5, "display": "50%"}]}
            return {"ok": True, **params}

    fake = _FakePatchBridge()
    monkeypatch.setattr(bridge_client, "get_client", lambda: fake)
    monkeypatch.setattr(plugin_tools, "get_client", lambda: fake)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # slot=0 WITHOUT index -> auto-sets location='mixer' and defaults index=0 (Master)
            bridge_calls.clear()
            res = await client.call_tool(
                "fl_plugins",
                {"action": "patch_morph", "args": {"action": "snapshot", "name": "master_s0", "slot": 0}},
            )
            assert not res.is_error, res.content[0].text
            assert any(
                a == "plugins.name" and p.get("location") == "mixer" and p.get("index") == 0 and p.get("slot") == 0
                for a, p in bridge_calls
            ), bridge_calls

            # Explicit location='channel' is still respected
            bridge_calls.clear()
            res_ch = await client.call_tool(
                "fl_plugins",
                {
                    "action": "patch_morph",
                    "args": {"action": "snapshot", "name": "ch0_snap", "slot": 0, "location": "channel"},
                },
            )
            assert not res_ch.is_error, res_ch.content[0].text
            assert any(
                a == "plugins.name" and p.get("location") == "channel" and p.get("index") == 0
                for a, p in bridge_calls
            ), bridge_calls

    run(exercise)


# ---------------------------------------------------------------------------
# 4. P1: Search 3.5 Precision & callable_via_router Clarity
# ---------------------------------------------------------------------------


def test_search_3_5_round5_precision_and_callable_via_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    # Dead 'channel_cut_group' key is gone and replaced with 'project_flp_build'
    boost_keys = {k for _, mapping in _toolsets._INTENT_BOOSTS for k in mapping}
    assert "channel_cut_group" not in boost_keys
    assert "project_flp_build" in boost_keys

    async def exercise() -> None:
        async with Client(build_app()) as client:
            async def top(query: str, limit: int = 5) -> list[dict[str, Any]]:
                res = (await client.call_tool("fl_search_tools", {"query": query, "limit": limit})).structured_content
                return res["tools"]

            # Exact router-action / alias & version listing -> project_versions #1
            for q in ("flp_versions", "version_list", "list saved versions"):
                rows = await top(q)
                names = [r["name"] for r in rows]
                assert names[0] == "project_versions", f"{q!r} -> {names}"

            # acid_303 / plan an acid sound -> plugin_design_to_target #1, plugin_shape_sound #2
            for q in ("acid_303", "plan an acid sound"):
                names = [r["name"] for r in await top(q)]
                assert names[:2] == ["plugin_design_to_target", "plugin_shape_sound"], f"{q!r} -> {names}"

            # extract drum midi from breakbeat -> audio_transcribe_drums #1
            assert [r["name"] for r in await top("extract drum midi from breakbeat")][0] == "audio_transcribe_drums"

            # steal 808 patch from another flp project -> patch_mine_search #1, patch_mine_index Top 3
            patch_names = [r["name"] for r in await top("steal 808 patch from another flp project")]
            assert patch_names[0] == "plugin_patch_mine_search", patch_names
            assert "plugin_patch_mine_index" in patch_names[:3], patch_names

            # turn my hummed melody into midi -> voice_transcribe_file & voice_to_piano_roll Top 3
            hum_names = [r["name"] for r in await top("turn my hummed melody into midi")]
            assert "voice_transcribe_file" in hum_names[:3], hum_names
            assert "voice_to_piano_roll" in hum_names[:3], hum_names

            # chop vocal sample -> audio_slice Top 3
            chop_names = [r["name"] for r in await top("chop vocal sample")]
            assert "audio_slice" in chop_names[:3], chop_names

            # import midi file into flp -> project_midi_to_flp #1
            assert [r["name"] for r in await top("import midi file into flp")][0] == "project_midi_to_flp"

            # pan hihat left -> mixer_set_pan Top 3
            pan_names = [r["name"] for r in await top("pan hihat left")]
            assert "mixer_set_pan" in pan_names[:3], pan_names

            # callable_via_router + flat_enabled clarity in compact mode
            row = (await top("flp_versions", limit=1))[0]
            assert row["enabled"] is False
            assert row["flat_enabled"] is False
            assert row["callable_via_router"] is True
            assert row["router"] == "fl_flp" and row["router_action"] == "versions"

            # Discovery tool (flat enabled, no router) has callable_via_router=False
            ping_row = (await top("fl_ping", limit=1))[0]
            assert ping_row["enabled"] is True
            assert ping_row["flat_enabled"] is True
            assert ping_row["callable_via_router"] is False

    run(exercise)


# ---------------------------------------------------------------------------
# 5. P1: generators.py (Explicit Key, Offline Audition, Odd-Meter, Aliases) & server.py
# ---------------------------------------------------------------------------


def test_compose_variations_honors_explicit_key_and_audition_description(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    # Notes that Krumhansl-Schmuckler tends to infer as G# major (Ab, C, Eb, G heavy)
    ambiguous_notes = [
        {"midi": 56, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.9},  # G#3/Ab3
        {"midi": 60, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.9},  # C4
        {"midi": 63, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.9},  # Eb4
        {"midi": 68, "time_bars": 1.0, "duration_bars": 1.0, "velocity": 0.9},  # G#4/Ab4
        {"midi": 63, "time_bars": 2.0, "duration_bars": 1.0, "velocity": 0.85},
        {"midi": 60, "time_bars": 3.0, "duration_bars": 1.0, "velocity": 0.85},
    ]

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # Audition Field description explicitly states 100% offline synthesis
            help_res = (
                await client.call_tool("fl_compose", {"action": "help", "args": {"action": "compose_variations"}})
            ).structured_content
            aud_desc = help_res["param_descriptions"]["audition"]
            assert "Works 100% offline without FL Studio — synthesizes WAV previews for each take!" in aud_desc

            # Explicit key='C', scale='minor' is strictly honored over inferred G# major
            exp_res = (
                await client.call_tool(
                    "fl_compose",
                    {
                        "action": "compose_variations",
                        "args": {
                            "role": "countermelody",
                            "count": 2,
                            "source_notes": ambiguous_notes,
                            "bars": 4,
                            "key": "C",
                            "scale": "minor",
                            "dry_run": True,
                        },
                    },
                )
            ).structured_content
            assert exp_res["ok"] is True
            assert exp_res["key"] == "C minor"
            assert exp_res["key_source"] == "explicit"
            assert "inferred_key_note" in exp_res and "G# major" in exp_res["inferred_key_note"]
            c_minor_pcs = {0, 2, 3, 5, 7, 8, 10}
            for take in exp_res["takes"]:
                assert take["notes"]
                assert all((n["midi"] % 12) in c_minor_pcs for n in take["notes"])

            # Without explicit key/scale, reports key_source='inferred_from_source_notes'
            inf_res = (
                await client.call_tool(
                    "fl_compose",
                    {
                        "action": "compose_variations",
                        "args": {
                            "role": "countermelody",
                            "count": 2,
                            "source_notes": ambiguous_notes,
                            "bars": 4,
                            "dry_run": True,
                        },
                    },
                )
            ).structured_content
            assert inf_res["ok"] is True
            assert inf_res["key_source"] == "inferred_from_source_notes"

    run(exercise)


@pytest.mark.parametrize(
    ("bpb", "expected_drum_steps", "expected_eighths"),
    [
        (5.0, 20, 10),  # 5/4
        (3.5, 14, 7),   # 7/8
        (3.0, 12, 6),   # 6/8 or 3/4
    ],
)
def test_generators_odd_meter_beats_per_bar_alignment(
    monkeypatch: pytest.MonkeyPatch,
    bpb: float,
    expected_drum_steps: int,
    expected_eighths: int,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # 1) emit_drum_pattern_notes
            drums = (
                await client.call_tool(
                    "fl_compose",
                    {
                        "action": "emit_drum_pattern_notes",
                        "args": {"style": "boom_bap", "repeats": 2, "beats_per_bar": bpb, "dry_run": True},
                    },
                )
            ).structured_content
            assert drums["ok"] is True
            assert drums["beats_per_bar"] == bpb
            assert drums["steps_per_bar"] == expected_drum_steps
            assert drums["bars"] == 2.0
            assert all(0.0 <= n["time_bars"] < 2.0 for n in drums["notes"])
            # Bar 2 downbeat kick starts cleanly at bar 1.0
            assert any(n["midi"] == 36 and abs(n["time_bars"] - 1.0) < 1e-4 for n in drums["notes"])

            # 2) emit_chord_progression
            chords = (
                await client.call_tool(
                    "fl_compose",
                    {
                        "action": "emit_chord_progression",
                        "args": {
                            "progression": "i-VI-III-VII",
                            "root": "A3",
                            "scale": "minor",
                            "comping": "arp_broken",
                            "beats_per_bar": bpb,
                            "dry_run": True,
                        },
                    },
                )
            ).structured_content
            assert chords["ok"] is True and chords["beats_per_bar"] == bpb
            assert chords["bars"] == 4.0
            assert all(0.0 <= n["time_bars"] < 4.0 for n in chords["notes"])

            # 3) emit_bassline (eighths emits exact meter eighth count per bar)
            bass = (
                await client.call_tool(
                    "fl_compose",
                    {
                        "action": "emit_bassline",
                        "args": {
                            "progression": "i-VI",
                            "root": "A2",
                            "scale": "minor",
                            "pattern_style": "eighths",
                            "beats_per_bar": bpb,
                            "dry_run": True,
                        },
                    },
                )
            ).structured_content
            assert bass["ok"] is True and bass["beats_per_bar"] == bpb
            assert bass["note_count"] == 2 * expected_eighths
            assert all(0.0 <= n["time_bars"] < 2.0 for n in bass["notes"])

            # 4) emit_melody
            mel = (
                await client.call_tool(
                    "fl_compose",
                    {
                        "action": "emit_melody",
                        "args": {
                            "root": "A4",
                            "scale": "minor",
                            "length_bars": 4.0,
                            "beats_per_bar": bpb,
                            "seed": 7,
                            "dry_run": True,
                        },
                    },
                )
            ).structured_content
            assert mel["ok"] is True and mel["beats_per_bar"] == bpb
            assert mel["note_count"] > 0
            assert all(0.0 <= n["time_bars"] < 4.0 for n in mel["notes"])

            # 5) analyze_musical_context forwards beats_per_bar to compose_context
            ctx = (
                await client.call_tool(
                    "fl_compose",
                    {
                        "action": "analyze_musical_context",
                        "args": {
                            "notes": [
                                {"midi": 57, "start_beats": 0.0, "duration_beats": bpb},
                                {"midi": 60, "start_beats": bpb, "duration_beats": bpb},
                            ],
                            "beats_per_bar": bpb,
                        },
                    },
                )
            ).structured_content
            assert ctx["ok"] is True
            assert ctx["beats_per_bar"] == bpb
            assert ctx["bars"] == 2

    run(exercise)


def test_generators_lofi_aliases_chord_aliases_octave_error_and_companion_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # lofi pattern + all requested drum style aliases
            for alias, canonical in (
                ("lofi", "lofi"),
                ("lo_fi", "lofi"),
                ("dnb", "drum_and_bass"),
                ("drill", "uk_drill"),
                ("uk_drill", "uk_drill"),
                ("boombap", "boom_bap"),
                ("hip_hop", "boom_bap"),
            ):
                res = (
                    await client.call_tool(
                        "fl_compose",
                        {"action": "emit_drum_pattern_notes", "args": {"style": alias, "dry_run": True}},
                    )
                ).structured_content
                assert res["ok"] is True and res["style"] == canonical and res["note_count"] > 0

            # gen_chord_notes aliases ('m7', 'min7', 'maj7') & bounded inversion (-4..8)
            m7 = (
                await client.call_tool("fl_compose", {"action": "chord_notes", "args": {"root": "C4", "quality": "m7"}})
            ).structured_content["notes"]
            min7 = (
                await client.call_tool("fl_compose", {"action": "chord_notes", "args": {"root": "C4", "quality": "min7"}})
            ).structured_content["notes"]
            maj7 = (
                await client.call_tool("fl_compose", {"action": "chord_notes", "args": {"root": "C4", "quality": "maj7"}})
            ).structured_content["notes"]
            assert m7 == min7 == [60, 63, 67, 70]
            assert maj7 == [60, 64, 67, 71]

            neg_inv = (
                await client.call_tool(
                    "fl_compose", {"action": "chord_notes", "args": {"root": "C4", "quality": "maj", "inversion": -1}},
                )
            ).structured_content["notes"]
            assert neg_inv == [55, 60, 64]

            for bad_inv in (-5, 9):
                inv_err = await client.call_tool(
                    "fl_compose",
                    {"action": "chord_notes", "args": {"root": "C4", "quality": "maj", "inversion": bad_inv}},
                )
                assert inv_err.is_error

            # Missing octave gives clear guided ValueError
            oct_err = await client.call_tool(
                "fl_compose", {"action": "chord_notes", "args": {"root": "C", "quality": "m7"}},
            )
            assert oct_err.is_error
            assert "Include an octave like 'C4'" in oct_err.content[0].text

            # compose_companion offline clarity when edits are staged pending FL
            monkeypatch.setattr(
                gen_tools_mod,
                "stage_and_run",
                lambda actions, **_kw: {
                    "ok": False,
                    "staged_actions": len(actions),
                    "trigger": None,
                    "state": None,
                    "note": "Queued",
                },
            )
            comp = (
                await client.call_tool(
                    "fl_compose",
                    {
                        "action": "compose_companion",
                        "args": {
                            "role": "harmony_pad",
                            "source_notes": [{"midi": 60, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8}],
                            "dry_run": False,
                        },
                    },
                )
            ).structured_content
            assert comp["ok"] is False
            assert comp["queued_pending_fl"] is True
            assert "ComposeWithLLM" in comp["hint"] and "fLMCP_request.json" in comp["hint"]

    run(exercise)

    # server.py: voice_transcribe_file is non-blocking (flat & compact)
    assert "voice_transcribe_file" in OFFLINE_NON_BLOCKING_TOOLS
    assert _is_non_blocking_tool_call("voice_transcribe_file", {"path": "hum.wav"}) is True
    assert _is_non_blocking_tool_call("fl_audio", {"action": "transcribe_file", "args": {"path": "hum.wav"}}) is True


# ---------------------------------------------------------------------------
# 6. P1/P2: meta.py, fl_script_studio.py Unicode, plugin_semantics/_profiles.py
# ---------------------------------------------------------------------------


def test_meta_benchmark_doc_ping_sha_match_and_memory_roles_enum(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "Image-Line"))
    monkeypatch.delenv("FLMCP_BRIDGE_DIR", raising=False)
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    # Install bridge so SHA matches first, then mutate to cause SHA mismatch with same version
    paths.settings_dir().mkdir(parents=True)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [])
    monkeypatch.setattr(cli, "installed_fl_version", lambda: (26, 2, 0))
    monkeypatch.setattr(cli, "enable_fl_controller", lambda *a, **k: [])
    monkeypatch.setattr(cli, "ensure_loopmidi_port", lambda *a, **k: "MIDI port 'fLMCP' exists")
    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: True)
    monkeypatch.setattr(cli, "audio_extra_status", lambda modules=None: {m: True for m in modules})
    setup_service.setup_install_bridge()

    class _OfflineClient:
        def ping(self) -> dict[str, Any]:
            raise RuntimeError("bridge offline")

    monkeypatch.setattr(meta_tools, "get_client", _OfflineClient)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # 1) fl_run_benchmark help/docstring lists 100 tasks across 20 categories + all 5 v20_*
            bench_help = (
                await client.call_tool("fl_project", {"action": "help", "args": {"action": "run_benchmark"}})
            ).structured_content
            assert "100 tasks across 20 categories" in bench_help["description"]
            for cat in ("v20_preview", "v20_convergence", "v20_audio_ai", "v20_platform", "v20_ux_bench"):
                assert cat in bench_help["description"]
                assert cat in bench_help["param_descriptions"]["categories"]

            # 2) fl_ping exposes bridge_content_match=True when matching and compact setup hint
            ping_ok = (await client.call_tool("fl_ping")).structured_content
            assert ping_ok["capabilities"]["bridge_content_match"] is True
            assert "fl_project(action='setup', args={'action': 'check'})" in ping_ok["midi_bridge"]["hint"]

            # Mutate installed bridge content (same version, different SHA) -> bridge_content_match=False
            bridge_file = paths.bridge_dir() / cli.BRIDGE_SCRIPT
            bridge_file.write_text(bridge_file.read_text(encoding="utf-8") + "\n# sha drift\n", encoding="utf-8")
            ping_drift = (await client.call_tool("fl_ping")).structured_content
            assert ping_drift["capabilities"]["bridge_content_match"] is False
            assert "fl_project(action='setup', args={'action': 'update_bridge'})" in ping_drift["capabilities"]["bridge_hint"]

            # 3) project_memory_update lists valid channel_roles enum explicitly (compact help + full_schema)
            mem_help = (
                await client.call_tool("fl_flp", {"action": "help", "args": {"action": "memory_update"}})
            ).structured_content
            roles_desc = mem_help["param_descriptions"]["channel_roles"]
            for role in project_memory.ROLES:
                assert repr(role) in roles_desc

        # Also check flat mode schema for project_memory_update
        async with Client(build_app(toolsets="project")) as flat_client:
            tools_map = {t.name: t for t in (await flat_client.list_tools()).tools}
            flat_desc = tools_map["project_memory_update"].input_schema["properties"]["channel_roles"]["description"]
            for role in project_memory.ROLES:
                assert repr(role) in flat_desc

    run(exercise)


def test_script_studio_allows_safe_unicode_and_blocks_dangerous_names() -> None:
    # Safe Unicode names (Czech, Japanese, em-dash, en-dash)
    assert fl_script_studio._sanitize_script_filename("Příliš žluťoučký kůň — Arp", "piano_roll") == "Příliš žluťoučký kůň — Arp.pyscript"
    assert fl_script_studio._sanitize_script_filename("ěščřžýáíéůú 01", "vfx") == "ěščřžýáíéůú 01.fst"
    assert fl_script_studio._sanitize_script_filename("音楽_アルペジオ—v2", "piano_roll") == "音楽_アルペジオ—v2.pyscript"
    assert fl_script_studio._sanitize_script_filename("Groove – Swing", "vfx") == "Groove – Swing.fst"

    # Strictly blocked unsafe names
    unsafe_names = (
        "../escape",
        "sub/name",
        r"sub\name",
        "foo..bar",
        "C:evil",
        "wild*card",
        "what?mark",
        'quote"name',
        "lt<gt",
        "gt>lt",
        "pipe|name",
        "ctrl\x01char",
        "nul\x00byte",
        "trail\nnewline",
        "bidi\u202espoof",
        ".leadingdot",
        "..double",
        "CON",
        "NUL",
        "PRN.pyscript",
        "COM1.foo",
        "LPT9.fst",
        "ＣＯＮ",  # fullwidth Windows reserved bypass
        "ComposeWithLLM",
        "",
    )
    for bad in unsafe_names:
        with pytest.raises(ValueError):
            fl_script_studio._sanitize_script_filename(bad, "piano_roll")


def test_plugin_semantics_profiles_3x_osc_bipolar_phase_and_pro_q4_no_stereo_placement() -> None:
    # 1) 3x Osc bipolar Osc 1 - Stereo phase has safe_range=(0.5, 0.95) and is never driven below 0.5
    osc3_map = plugin_semantics.map_plugin_parameters(
        "3x Osc",
        [
            {"idx": 0, "name": "Osc 1 - Mix level", "value": 0.8},
            {"idx": 1, "name": "Osc 1 - Stereo detune", "value": 0.7},
            {"idx": 2, "name": "Osc 1 - Stereo phase", "value": 0.72},
        ],
        use_learned_cache=False,
    )
    assert osc3_map["controls"]["stereo_width"]["safe_range"] == [0.5, 0.95] or tuple(
        osc3_map["controls"]["stereo_width"]["safe_range"]
    ) == (0.5, 0.95)
    for macro_name in ("sub_pure", "sub_drop", "narrower"):
        plan = plugin_semantics.plan_sound_shape(osc3_map, macro=macro_name, intensity=1.0)
        for ch in plan["changes"]:
            if ch["control"] == "stereo_width":
                assert float(ch["target"]) >= 0.5, f"{macro_name} drove 3x Osc stereo phase below 0.5: {ch}"

    # 2) FabFilter Pro-Q 4 does NOT map discrete Band 1 Stereo Placement -> stereo_width
    proq4_map = plugin_semantics.map_plugin_parameters(
        "FabFilter Pro-Q 4",
        [
            {"idx": 0, "name": "Band 1 Frequency", "value": 0.25},
            {"idx": 1, "name": "Band 1 Q", "value": 0.5},
            {"idx": 2, "name": "Band 1 Stereo Placement", "value": 0.5},
            {"idx": 3, "name": "Gain Scale", "value": 0.5},
            {"idx": 4, "name": "Output Level", "value": 0.5},
        ],
        use_learned_cache=False,
    )
    assert "stereo_width" not in proq4_map["controls"], proq4_map["controls"]
    assert "stereo_width" not in plugin_semantics.PLUGIN_PROFILES["FabFilter Pro-Q 4"]["controls"]
