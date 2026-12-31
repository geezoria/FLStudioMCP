"""Wave MP2-1 tests: Search 3.0, Compact Schema Ergonomics, Prompts, Offline Takes & Win32 Reliability."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any

import pytest
from anyio import run
from mcp.client import Client
from pydantic import Field

from fl_studio_mcp import (
    action_journal,
    bridge_client,
    cli,
    fl_windows,
    flp_builder,
    flp_parser,
    flp_transaction,
    path_guard,
    paths,
    project_memory,
    project_sync,
    session_console,
    setup_service,
    variations,
)
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import (
    meta as meta_tools,
    plugins as plugin_tools,
    project as project_tools,
)
from fl_studio_mcp.tools._compact import (
    apply_canonical_aliases,
    compact_args_schema,
    extract_param_descriptions,
)


@pytest.fixture(autouse=True)
def _clean_console_and_sync_state():
    """Keep process-wide telemetry, takes and sync caches isolated across test files."""
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    project_sync.reset_sync_tracker()
    variations.reset_takes_store()
    yield
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    project_sync.reset_sync_tracker()
    variations.reset_takes_store()


def _make_scratch_flp(path: Path, *, tempo: float = 136.0, title: str = "Scratch") -> Path:
    flp_builder.build_flp(
        path,
        tempo=tempo,
        title=title,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "808", "kind": "sampler", "mixer_track": 2},
        ],
        patterns=[
            {
                "index": 1,
                "name": "Drums",
                "notes": [{"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.25}],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        dry_run=False,
    )
    return path


# ---------------------------------------------------------------------------
# 1. Search 3.0: Per-token fuzzy typo correction, Round 2 queries & lean schema
# ---------------------------------------------------------------------------


MULTI_WORD_TYPO_CASES: tuple[tuple[str, set[str]], ...] = (
    ("unod last step", {"project_undo", "fl_rollback"}),
    ("quantzie notes", {"piano_roll_quantize"}),
    ("tranpose pattern", {"piano_roll_transpose", "project_tx_queue"}),
    ("check loudnes for spotify", {"audio_delivery_check"}),
    ("revarb send", {"mixer_setup_send"}),
    ("siedchain", {"mixer_setup_sidechain"}),
)

ROUND2_SEARCH_CASES: tuple[tuple[str, set[str]], ...] = (
    ("check if mix clips for spotify", {"audio_delivery_check"}),
    ("make beat", {"project_flp_sketch_beat"}),
    ("sketch a dark trap beat", {"project_flp_sketch_beat"}),
    ("beat sketch", {"project_flp_sketch_beat"}),
    ("swap my snare sample", {"project_tx_queue"}),
    ("swap kick sample", {"project_tx_queue"}),
    ("replace snare sample", {"project_tx_queue"}),
    ("generate buildup snare roll", {"fl_script_generate"}),
    ("pr_buildup_snare_roll", {"fl_script_generate"}),
    ("vfx_sidechain_lfo", {"fl_script_generate"}),
    ("vfx_trance_gate_ctrl", {"fl_script_generate"}),
    ("vfx_wobble_lfo", {"fl_script_generate"}),
    ("vfx_macro_morph", {"fl_script_generate"}),
    ("pr_chord_arp_progression", {"fl_script_generate"}),
    ("trance gate", {"fl_script_generate", "fl_script_list"}),
    ("lfo controller", {"fl_script_generate", "fl_script_list"}),
    ("detect bpm and key", {"audio_analyze"}),
    ("open session console", {"fl_session_console"}),
    ("session console", {"fl_session_console"}),
    ("mute track 3", {"mixer_mute", "channel_mute"}),
    ("solo drums", {"mixer_solo", "channel_solo"}),
    ("freeze track", {"mixer_bounce_stems", "project_render"}),
    ("pitch shift sample", {"channel_set_pitch", "piano_roll_transpose"}),
    ("make hihat triplet rolls", {"gen_emit_drum_pattern_notes"}),
    ("sidechain kick to 808", {"mixer_setup_sidechain"}),
)


def test_search_3_multi_word_typos_and_round2_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            for query, expected in (*MULTI_WORD_TYPO_CASES, *ROUND2_SEARCH_CASES):
                res = (await client.call_tool("fl_search_tools", {"query": query, "limit": 5})).structured_content
                names = [row["name"] for row in res["tools"]]
                assert names, f"Zero matches for {query!r}"
                assert names[0] in expected, f"{query!r} ranked {names[:3]}, expected Top-1 in {expected}"

            # Gibberish still yields zero hits
            empty = (await client.call_tool("fl_search_tools", {"query": "zzzzqqqqxxxx"})).structured_content
            assert empty["tools"] == []

            # Lean fl_search_tools response: default limit=6 (Search 4.0), redundant `params` omitted,
            # full_schema=True includes Pydantic `param_descriptions`.
            default_res = (await client.call_tool("fl_search_tools", {"query": ""})).structured_content
            assert default_res["returned"] == 6
            assert all("params" not in row and "args" in row for row in default_res["tools"])
            assert all("param_descriptions" not in row["args"] for row in default_res["tools"])

            full_res = (
                await client.call_tool(
                    "fl_search_tools", {"query": "piano_roll_add_notes", "limit": 1, "full_schema": True},
                )
            ).structured_content
            row = full_res["tools"][0]
            assert row["name"] == "piano_roll_add_notes"
            pdescs = row["args"].get("param_descriptions")
            assert isinstance(pdescs, dict) and "notes" in pdescs and len(pdescs["notes"]) > 20

    run(exercise)


# ---------------------------------------------------------------------------
# 2. Compact Schema Budget, Single-Action Field Descriptions, Lean Help & Aliases
# ---------------------------------------------------------------------------


def test_compact_schema_under_26500_lean_help_and_param_descriptions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            tools = (await client.list_tools()).tools
            assert len(tools) == 15
            schema_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools]))
            assert schema_chars < 26_500, f"compact_schema_chars={schema_chars} (expected < 26500)"
            for t in tools:
                assert len(t.description or "") >= 120, f"{t.name} description too short"

            # List-mode fl_mixer(help) text payload is trimmed well under 10 KB while keeping full structured fields
            mixer_help = await client.call_tool("fl_mixer", {"action": "help"})
            assert not mixer_help.is_error
            text_bytes = len(mixer_help.content[0].text.encode("utf-8"))
            assert text_bytes < 10_000, f"fl_mixer(help) text too large: {text_bytes} bytes"
            parsed_text = json.loads(mixer_help.content[0].text)
            assert parsed_text["router"] == "fl_mixer" and parsed_text["action_count"] == 53
            sc = mixer_help.structured_content
            assert sc["action_count"] == 53
            for row in sc["actions"]:
                assert {"action", "tool", "read_only", "destructive", "params", "summary"} <= set(row)
                assert len(row["summary"]) <= 100

            # Single-action help exposes complete Field(description=...) param_descriptions
            pr_help = (
                await client.call_tool("fl_piano_roll", {"action": "help", "args": {"action": "add_notes"}})
            ).structured_content
            assert "param_descriptions" in pr_help
            assert "notes" in pr_help["param_descriptions"]
            assert "midi" in pr_help["param_descriptions"]["notes"].lower()

            tx_help = (
                await client.call_tool("fl_flp", {"action": "help", "args": {"action": "tx_queue"}})
            ).structured_content
            assert "param_descriptions" in tx_help
            assert "op" in tx_help["param_descriptions"] and "payload" in tx_help["param_descriptions"]

    run(exercise)


def test_flp_stripped_aliases_redirects_fuzzy_synonyms_and_extended_aliases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    flp = _make_scratch_flp(tmp_path / "AliasTest.flp")

    # Unit checks for extended safe aliases
    assert apply_canonical_aliases({"bars": 8}, {"length_bars"}, tool_name="gen_emit_melody") == {"length_bars": 8}
    assert apply_canonical_aliases({"length_bars": 4}, {"bars"}, tool_name="pattern_set_length") == {"bars": 4}
    assert apply_canonical_aliases({"key": "C4"}, {"root"}, tool_name="gen_chord_notes") == {"root": "C4"}
    assert apply_canonical_aliases({"root": "Am"}, {"key"}, tool_name="project_flp_sketch_beat") == {"key": "Am"}
    assert apply_canonical_aliases({"genre": "trap"}, {"style"}, tool_name="project_flp_sketch_beat") == {"style": "trap"}
    assert apply_canonical_aliases({"style": "drill"}, {"pattern_style"}, tool_name="gen_emit_bassline") == {"pattern_style": "drill"}
    assert apply_canonical_aliases({"max_duration_sec": 6.0}, {"max_seconds"}, tool_name="project_flp_preview") == {"max_seconds": 6.0}
    assert apply_canonical_aliases({"dry_run": True}, {"commit"}, tool_name="audio_build_kit") == {"commit": False}
    assert apply_canonical_aliases({"dry_run": False}, {"commit"}, tool_name="audio_build_kit") == {"commit": True}

    plugin_calls: list[tuple[str, dict[str, Any]]] = []

    class _OnlineBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            plugin_calls.append((action, params))
            if action == "mixer.allTracks":
                return {"tracks": [{"index": 0, "name": "Master"}, {"index": 3, "name": "Vox Bus"}]}
            if action == "channels.all":
                return {"channels": [{"index": 0, "name": "Kick"}, {"index": 2, "name": "Lead Synth"}]}
            return {"ok": True, "name": "Fruity Limiter", **params}

    monkeypatch.setattr(bridge_client, "get_client", _OnlineBridge)
    monkeypatch.setattr(plugin_tools, "get_client", _OnlineBridge)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # 1) flp_-stripped aliases work seamlessly while canonical flp_* remain in enum
            flp_tool = next(t for t in (await client.list_tools()).tools if t.name == "fl_flp")
            flp_enum = flp_tool.input_schema["properties"]["action"]["enum"]
            assert "flp_sketch_beat" in flp_enum and "sketch_beat" not in flp_enum
            for short_alias, canonical in (
                ("sketch_beat", "flp_sketch_beat"),
                ("preview", "flp_preview"),
                ("build", "flp_build"),
                ("arrange", "flp_arrange"),
                ("add_automation", "flp_add_automation"),
            ):
                h = (await client.call_tool("fl_flp", {"action": "help", "args": {"action": short_alias}})).structured_content
                assert h["action"] == canonical

            built = await client.call_tool(
                "fl_flp",
                {"action": "build", "args": {"output_path": str(tmp_path / "dry.flp"), "dry_run": True}},
            )
            assert not built.is_error and built.structured_content["dry_run"] is True

            sketched = await client.call_tool(
                "fl_flp",
                {"action": "sketch_beat", "args": {"output_path": str(tmp_path / "sk.flp"), "genre": "trap", "length_bars": 4, "dry_run": True}},
            )
            assert not sketched.is_error and sketched.structured_content["dry_run"] is True

            # 2) Local rename synonym takes priority over fl_patterns(action='rename')
            for router, expected_act in (
                ("fl_mixer", "set_name"),
                ("fl_channels", "set_name"),
                ("fl_playlist", "set_track_name"),
            ):
                err = await client.call_tool(router, {"action": "rename"})
                assert err.is_error
                msg = err.content[0].text
                assert f"Did you mean: {expected_act}" in msg
                assert "fl_patterns" not in msg

            # 3) Fuzzy synonym suggestion for typos like add_revreb
            rev = await client.call_tool("fl_mixer", {"action": "add_revreb"})
            assert rev.is_error
            rev_msg = rev.content[0].text
            assert "Did you mean:" in rev_msg
            assert any(cand in rev_msg for cand in ("setup_send", "apply_intent", "load_effect"))

            # 4) Playlist clip placement/deletion redirects cleanly to fl_flp
            for bad_pl in ("place_clip", "add_clip", "delete_clip"):
                pl_err = await client.call_tool("fl_playlist", {"action": bad_pl})
                assert pl_err.is_error
                pl_msg = pl_err.content[0].text
                assert "fl_flp(action='flp_arrange')" in pl_msg and "fl_flp(action='tx_queue')" in pl_msg

            # 5) plugin_* friendly names: 'Master' -> 0 and live mixer/channel name lookup
            p_master = await client.call_tool(
                "fl_plugins", {"action": "name", "args": {"index": "Master", "slot": 0, "location": "mixer"}},
            )
            assert not p_master.is_error, p_master.content[0].text

            p_vox = await client.call_tool(
                "fl_plugins", {"action": "name", "args": {"index": "Vox Bus", "slot": 1, "location": "mixer"}},
            )
            assert not p_vox.is_error, p_vox.content[0].text

            p_ch = await client.call_tool(
                "fl_plugins", {"action": "name", "args": {"index": "Lead Synth", "location": "channel"}},
            )
            assert not p_ch.is_error, p_ch.content[0].text

            # 6) flp_preview alias max_duration_sec -> max_seconds (validate no unknown arg error)
            prev_res = await client.call_tool(
                "fl_flp", {"action": "preview", "args": {"path": str(flp), "max_duration_sec": 2.0}},
            )
            # Even if optional [audio] extra isn't installed, it must NOT fail with Unknown argument(s)
            if prev_res.is_error:
                assert "Unknown argument(s)" not in prev_res.content[0].text

    run(exercise)
    assert any(a == "plugins.name" and p.get("index") == 0 and p.get("slot") == 0 for a, p in plugin_calls)
    assert any(a == "plugins.name" and p.get("index") == 3 and p.get("slot") == 1 for a, p in plugin_calls)
    assert any(a == "plugins.name" and p.get("index") == 2 and p.get("slot") == -1 for a, p in plugin_calls)


def test_extract_param_descriptions_helper_and_compact_args_schema() -> None:
    from fl_studio_mcp.tools._meta import ToolSpec
    from mcp.types import ToolAnnotations

    def sample_fn(
        x: Annotated[int, Field(description="First integer arg.")],
        y: Annotated[str, Field(description="Second string arg.")] = "hi",
    ) -> dict[str, Any]:
        return {"x": x, "y": y}

    spec = ToolSpec(
        name="demo_tool",
        group="meta",
        fn=sample_fn,
        wrapped=sample_fn,
        title="Demo",
        description="Demo tool.",
        annotations=ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False),
    )
    assert extract_param_descriptions(spec) == {"x": "First integer arg.", "y": "Second string arg."}
    without = compact_args_schema(spec, include_descriptions=False)
    assert "param_descriptions" not in without
    with_desc = compact_args_schema(spec, include_descriptions=True)
    assert with_desc["param_descriptions"] == {"x": "First integer arg.", "y": "Second string arg."}


# ---------------------------------------------------------------------------
# 3. Prompts & Compact-First Server Instructions
# ---------------------------------------------------------------------------


def test_prompts_mp21_updates_and_compact_server_instructions() -> None:
    app = build_app()
    inst = app.instructions or ""
    assert 2_000 <= len(inst) <= 2_900, f"server.instructions len={len(inst)}"
    for needle in ("flp_sketch_beat", "delivery_check", "curve_preset", "flp_preview", "sync_handoff"):
        assert needle in inst, f"Missing {needle!r} in server.instructions"

    async def exercise() -> None:
        async with Client(app) as client:
            # arrange_from_reference includes reference_path in Step 2 JSON args when provided
            with_ref = (
                await client.get_prompt(
                    "arrange_from_reference",
                    {"project_path": "Song.flp", "reference_path": "Ref.wav", "template": "trap_banger"},
                )
            ).messages[0].content.text
            assert '"reference_path": \'Ref.wav\'' in with_ref or '"reference_path": "Ref.wav"' in with_ref
            assert 'fl_flp(action="arrange_song"' in with_ref

            no_ref = (
                await client.get_prompt("arrange_from_reference", {"project_path": "Song.flp"})
            ).messages[0].content.text
            assert '"reference_path"' not in no_ref

            beat = (
                await client.get_prompt("make_beat", {"genre": "trap", "bpm": "140", "bars": "8"})
            ).messages[0].content.text
            assert 'fl_flp(action="flp_sketch_beat"' in beat
            assert 'fl_flp(action="flp_preview"' in beat

            master = (
                await client.get_prompt("master_to_reference", {"reference_path": "Ref.wav"})
            ).messages[0].content.text
            assert 'fl_audio(action="delivery_check")' in master

            mix = (await client.get_prompt("mix_check", {})).messages[0].content.text
            assert 'fl_audio(action="delivery_check")' in mix

            vsa = (
                await client.get_prompt("version_safe_arrange", {"project_path": "Song.flp"})
            ).messages[0].content.text
            assert "curve_preset" in vsa and 'fl_flp(action="flp_preview"' in vsa

            kit = (await client.get_prompt("build_kit_workflow", {})).messages[0].content.text
            step5 = kit.split("5. ", 1)[1]
            assert 'fl_audio(action="build_kit")' in step5
            assert 'fl_mixer(action="apply_chain")' in step5
            assert 'fl_flp(action="memory_update")' in step5

            setup = (await client.get_prompt("first_run_setup", {})).messages[0].content.text
            assert '{"action": "self_test", "test_audio_loopback": true}' in setup
            assert "'test_audio_loopback': True" not in setup
            assert "flmcp console" in setup

    run(exercise)


# ---------------------------------------------------------------------------
# 4. Win32 Toolhelp Reliability, Setup SHA Mismatch, Sync Note & Memory Guard
# ---------------------------------------------------------------------------


def test_cli_win32_toolhelp_error_checking_and_tasklist_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "win32":
        from ctypes import wintypes

        cli._WIN32_TOOLHELP = None
        bindings = cli._get_win32_toolhelp()
        assert bindings is not None
        assert bindings[0].CloseHandle.restype is wintypes.BOOL

    class _FakeEntry:
        dwSize: int = 0
        szExeFile: str = ""

    def _run_with_fake_k32(first_ok: int, next_seq: list[tuple[int, str]], last_err: int) -> int | None:
        idx = [0]
        closed = [0]

        class _FakeK32:
            def CreateToolhelp32Snapshot(self, _flags: int, _pid: int) -> int:
                return 42

            def Process32FirstW(self, _snap: int, _ref: Any) -> int:
                if not first_ok:
                    return 0
                if next_seq:
                    _ref._obj.szExeFile = next_seq[0][1]
                return 1

            def Process32NextW(self, _snap: int, _ref: Any) -> int:
                idx[0] += 1
                if idx[0] < len(next_seq):
                    ok_val, exe = next_seq[idx[0]]
                    _ref._obj.szExeFile = exe
                    return ok_val
                return 0

            def CloseHandle(self, _snap: int) -> int:
                closed[0] += 1
                return 1

        monkeypatch.setattr(cli, "_get_win32_toolhelp", lambda: (_FakeK32(), _FakeEntry))
        monkeypatch.setattr(ctypes, "sizeof", lambda _cls: 568)
        monkeypatch.setattr(ctypes, "byref", lambda obj: SimpleNamespace(_obj=obj))
        monkeypatch.setattr(ctypes, "get_last_error", lambda: last_err, raising=False)
        res = cli._win32_fl_instance_count()
        assert closed[0] == 1
        return res

    # Process32FirstW returning 0 -> None (triggers tasklist fallback)
    assert _run_with_fake_k32(0, [], 0) is None
    # Non-ERROR_NO_MORE_FILES error after loop (e.g. 5 = ACCESS_DENIED) -> None
    assert _run_with_fake_k32(1, [(1, "FL64.exe")], 5) is None
    # ERROR_NO_MORE_FILES (18) -> accurate count
    assert _run_with_fake_k32(1, [(1, "FL64.exe"), (1, "notepad.exe"), (1, "FL64 (scaled).exe")], 18) == 2

    # When _win32_fl_instance_count returns None on win32, fl_instance_count falls back to _tasklist_fl_instance_count
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli, "_fl_count_cache", None)
    monkeypatch.setattr(cli, "_win32_fl_instance_count", lambda: None)
    monkeypatch.setattr(cli, "_tasklist_fl_instance_count", lambda: 3)
    assert cli.fl_instance_count(fresh=True) == 3


def test_setup_service_sha_mismatch_message_and_compact_next_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "Image-Line"))
    for var in ("FLMCP_BRIDGE_DIR", "FLMCP_MIDI_PORT"):
        monkeypatch.delenv(var, raising=False)
    paths.settings_dir().mkdir(parents=True)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [])
    monkeypatch.setattr(cli, "installed_fl_version", lambda: (26, 2, 0))
    monkeypatch.setattr(cli, "enable_fl_controller", lambda *a, **k: [])
    monkeypatch.setattr(cli, "ensure_loopmidi_port", lambda *a, **k: "MIDI port 'fLMCP' exists")
    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: True)
    monkeypatch.setattr(cli, "audio_extra_status", lambda modules=None: {m: True for m in modules})

    # Install scripts, then mutate installed bridge content WITHOUT changing BRIDGE_VERSION
    setup_service.setup_install_bridge()
    bridge_path = paths.bridge_dir() / cli.BRIDGE_SCRIPT
    orig_text = bridge_path.read_text(encoding="utf-8")
    bridge_path.write_text(orig_text + "\n# local edit causing SHA mismatch\n", encoding="utf-8")

    report = setup_service.setup_check()
    outdated = next(i for i in report["issues"] if i["id"] == "bridge_script_outdated")
    bundled_ver = report["checks"]["bridge_script"]["bundled_version"]
    assert outdated["message"] == f"Bridge script content differs from bundled {bundled_ver} (SHA mismatch)"
    assert any("fl_project(action='setup', args={'action': 'fix'})" in s for s in report["next_steps"])


def test_project_sync_windows_reload_mentions_allow_restart_only_when_clean(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(project_sync.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    flp = tmp_path / "WinSync.flp"
    flp.write_bytes(b"FLhd-v1")
    tracker = project_sync.ProjectSyncTracker(persist=False)
    tracker.record_live_baseline(flp, version_id="v0001")
    flp.write_bytes(b"FLhd-v2")
    tracker.record_disk_commit(flp, version_id="v0002", summary="added drums")

    clean_res = tracker.execute_reload_handoff(flp, fl_running=True, fl_title="WinSync.flp - FL Studio 2026")
    assert clean_res["manual_reload_required"] is True
    assert "allow_restart=True" in clean_res["hint"]

    dirty_res = tracker.execute_reload_handoff(flp, fl_running=True, fl_title="WinSync.flp* - FL Studio 2026")
    assert dirty_res["manual_reload_required"] is True
    assert "allow_restart=True" not in dirty_res["hint"]


def test_project_memory_enforces_path_guard_on_save_and_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    # Allowed inside FLMCP_ALLOWED_DIRS works cleanly
    ok_flp = allowed / "Beat.flp"
    mem = project_memory.default_memory("Beat", ok_flp)
    saved = project_memory.save_memory(mem, flp_path=ok_flp)
    assert saved.is_file() and saved.parent == allowed.resolve()
    loaded = project_memory.load_memory(flp_path=ok_flp)
    assert loaded["project_name"] == "Beat"

    # Outside FLMCP_ALLOWED_DIRS blocked on BOTH save_memory and explicit load_memory
    bad_flp = outside / "Secret.flp"
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        project_memory.save_memory(project_memory.default_memory("Secret", bad_flp), flp_path=bad_flp)
    assert not (outside / "Secret.flmcp.json").exists()

    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        project_memory.load_memory(flp_path=bad_flp)

    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        project_memory.load_memory(path=outside / "arbitrary.flmcp.json")

    # Sensitive credential path blocked even when FLMCP_ALLOWED_DIRS is unset
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    fake_home = tmp_path / "fake_home"
    (fake_home / ".ssh").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    with pytest.raises(ValueError, match="sensitive"):
        project_memory.save_memory(
            project_memory.default_memory("Bad"),
            path=fake_home / ".ssh" / "evil.flmcp.json",
        )


# ---------------------------------------------------------------------------
# 5. Meta Console 3.0 Parity, Honest fl_take_keep + Offline commit_to_flp & Sync Fallback
# ---------------------------------------------------------------------------


def test_meta_console_journal_transport_peaks_and_tools_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class _LiveMetaBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            if action == "project.metadata":
                return {
                    "title": "Live Parity",
                    "tempo": 172.0,
                    "is_playing": True,
                    "is_recording": False,
                    "bar": 12,
                    "song_pos_bars": 12,
                    "time_str": "00:16.7",
                    "peak_l": 0.5,
                    "peak_r": 0.25,
                }
            return {"ok": True}

    monkeypatch.setattr(meta_tools, "get_client", _LiveMetaBridge)
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    flp = tmp_path / "Parity.flp"

    # Console tool maps include transport_play, transport_stop, project_save
    compact_tools = meta_tools.console_tool_names(True)
    compact_actions = meta_tools.console_tool_actions(True)
    flat_tools = meta_tools.console_tool_names(False)
    for k in ("transport_play", "transport_stop", "project_save"):
        assert k in compact_tools and k in compact_actions and k in flat_tools
    assert compact_tools["transport_play"] == "fl_transport" and compact_actions["transport_play"] == "play"
    assert compact_tools["transport_stop"] == "fl_transport" and compact_actions["transport_stop"] == "stop"
    assert compact_tools["project_save"] == "fl_project" and compact_actions["project_save"] == "save"

    # _console_journal includes strategy and rolled_back
    j = action_journal.ActionJournal(persist=False)
    j.record("mixer_mute", {"track": 1}, result={"ok": True}, ok=True)
    j_rows = meta_tools._console_journal(j.history(limit=5))
    assert j_rows[0]["strategy"] == "fl_undo"
    assert j_rows[0]["rolled_back"] is False

    async def exercise() -> None:
        async with Client(build_app()) as client:
            res = (
                await client.call_tool("fl_project", {"action": "session_console", "args": {"project_path": str(flp)}})
            ).structured_content
            assert res["bridge"]["connected"] is True
            assert res["transport"]["playing"] is True
            assert res["transport"]["bar"] == 12
            assert res["transport"]["time_str"] == "00:16.7"
            assert res["meters"]["peak_l"] == pytest.approx(-6.02, abs=0.05)
            assert res["meters"]["peak_r"] == pytest.approx(-12.04, abs=0.05)
            assert res["tools"]["transport_play"] == "fl_transport"
            assert res["tool_actions"]["project_save"] == "save"

    run(exercise)


def test_take_keep_honest_fl_applied_and_offline_commit_to_flp(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    store = variations.TakesStore(persist=False)
    monkeypatch.setattr(variations, "get_takes_store", lambda: store)
    project_sync.reset_sync_tracker()

    class _Disconnected:
        def is_connected(self) -> bool:
            return False

        def call(self, *a: Any, **k: Any) -> Any:
            raise AssertionError("Should not call bridge when is_connected() is False")

    monkeypatch.setattr(meta_tools, "get_client", _Disconnected)
    assert meta_tools._live_bridge() is None

    # Register an offline compose batch (no live pattern_index, contains real notes)
    notes = [
        {"midi": 48, "time_bars": 0.0, "duration_bars": 0.5, "velocity": 0.85},
        {"midi": 51, "time_bars": 0.5, "duration_bars": 0.5, "velocity": 0.8},
        {"midi": 55, "time_bars": 1.0, "duration_bars": 1.0, "velocity": 0.9},
    ]
    b1 = store.register_batch(
        kind="compose",
        label="offline_bass",
        takes=[
            {"label": "bass_v1", "notes": notes, "note_count": 3},
            {"label": "bass_v2", "notes": notes[:2], "note_count": 2},
        ],
    )
    t1_id = b1["takes"][0]["take_id"]

    # Even with an online-looking bridge, a take with no live pattern_index must report fl_applied=False!
    b2 = store.register_batch(
        kind="compose",
        label="no_target_batch",
        takes=[{"label": "v1", "notes": notes, "note_count": 3}, {"label": "v2", "notes": notes[:1], "note_count": 1}],
    )
    t2_id = b2["takes"][0]["take_id"]

    flp = _make_scratch_flp(tmp_path / "OfflineTakeTarget.flp")
    monkeypatch.setattr(project_tools, "_changed_flag_check", lambda: (lambda: False))
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # 1) Offline commit_to_flp=True commits notes into a new versioned pattern on channel 1
            res = await client.call_tool(
                "fl_project",
                {
                    "action": "take_keep",
                    "args": {
                        "take_id": t1_id,
                        "flp_path": str(flp),
                        "commit_to_flp": True,
                        "target_channel": 1,
                    },
                },
            )
            assert not res.is_error, res.content[0].text
            data = res.structured_content
            assert data["ok"] is True
            assert data["fl_applied"] is False
            assert data["flp_committed"] is True
            fc = data["flp_commit"]
            assert fc["pattern_index"] == 2
            assert fc["channel"] == 1
            assert fc["note_count"] == 3
            assert fc["version_id"]

            # Verify FLP on disk actually contains Pattern 2 with the 3 notes on channel 1
            insp = flp_parser.inspect_flp(flp)
            assert insp["ok"] is True
            pat2 = next(p for p in insp["patterns"] if p["index"] == 2)
            assert [n["midi"] for n in pat2["notes"]] == [48, 51, 55]
            assert all(n["channel"] == 1 for n in pat2["notes"])

            # Verify project_sync recorded the disk commit
            rec = project_sync.get_sync_tracker().get_record(flp)
            assert rec is not None and rec["disk_ahead"] is True and rec["commit_source"] == "take_keep"

            # 2) Connected bridge + take with no pattern_index still reports fl_applied=False (never falsely True!)
            class _ConnectedNoop:
                def is_connected(self) -> bool:
                    return True

                def call(self, *a: Any, **k: Any) -> dict[str, Any]:
                    return {"ok": True}

            monkeypatch.setattr(meta_tools, "get_client", _ConnectedNoop)
            res2 = (
                await client.call_tool("fl_project", {"action": "take_keep", "args": {"take_id": t2_id}})
            ).structured_content
            assert res2["ok"] is True and res2["fl_applied"] is False

            # 3) FL refuses the take, so nothing is committed, and the reply says why
            class _RefusesSelect(_ConnectedNoop):
                def call(self, action: str, *a: Any, **k: Any) -> dict[str, Any]:
                    if action == "patterns.select":
                        raise RuntimeError("FL is busy")
                    return {"ok": True}

            monkeypatch.setattr(meta_tools, "get_client", _RefusesSelect)
            b3 = store.register_batch(kind="compose", takes=[
                {"label": "v1", "notes": notes, "pattern_index": 4}, {"label": "v2", "notes": notes[:1]},
            ])
            before = flp.read_bytes()
            res3 = (await client.call_tool("fl_project", {"action": "take_keep", "args": {
                "take_id": b3["takes"][0]["take_id"], "flp_path": str(flp), "commit_to_flp": True,
            }})).structured_content
            assert res3["flp_committed"] is False and "did not take" in res3["flp_commit"]["error"]
            assert res3["discarded"] == [] and flp.read_bytes() == before

    run(exercise)
    project_sync.reset_sync_tracker()


def test_resolve_project_path_falls_back_to_project_sync_tracked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    project_sync.reset_sync_tracker()
    flp_a = _make_scratch_flp(tmp_path / "AlphaBeat.flp", title="Alpha")
    flp_b = _make_scratch_flp(tmp_path / "BetaBeat.flp", title="Beta")

    project_sync.record_disk_commit(flp_a, summary="a")
    project_sync.record_disk_commit(flp_b, summary="b")

    unsaved = {"ok": False, "error": "unsaved_project", "reason": "not_in_recent_projects", "hint": "Save first"}
    monkeypatch.setattr(flp_transaction, "resolve_live_project_path", lambda *, window_title: dict(unsaved))

    # 1) Live FL window title matches AlphaBeat stem -> returns AlphaBeat even though BetaBeat is newer!
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "AlphaBeat.flp - FL Studio 2026", raising=False)
    path_a, err_a = project_tools._resolve_project_path(None)
    assert err_a is None and Path(path_a).resolve() == flp_a.resolve()

    # 2) FL closed (no window title) -> returns most recently touched existing tracked .flp (BetaBeat)
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: None, raising=False)
    path_b, err_b = project_tools._resolve_project_path(None)
    assert err_b is None and Path(path_b).resolve() == flp_b.resolve()

    # 3) Live FL window has a DIFFERENT project open -> does NOT misdirect to BetaBeat!
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "Unrelated.flp - FL Studio 2026", raising=False)
    path_none, err_none = project_tools._resolve_project_path(None)
    assert path_none is None and err_none is not None and err_none["error"] == "unsaved_project"

    project_sync.reset_sync_tracker()


def test_search_finds_the_instrument_loader_only_when_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    wanted = ("add a bass synth", "load serum", "insert a piano", "open flex", "new instrument channel",
              "add an instrument to the project")
    unwanted = ("load reverb", "load serum preset", "add a synth bassline", "add piano chords", "open plugin editor")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            for query in wanted + unwanted:
                res = (await client.call_tool("fl_search_tools", {"query": query, "limit": 5})).structured_content
                names = [row["name"] for row in res["tools"]]
                assert (names[0] == "channel_load_instrument") is (query in wanted), (query, names)

    run(exercise)
