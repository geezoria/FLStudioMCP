"""Wave MP1-1 tests: Ranked Producer Tool Search 2.0 (50-query benchmark), compact router
name/alias ergonomics, fuzzy action hints, single-action help, clean Pydantic errors,
compact prompts, native Win32 `fl_instance_count` latency, and payload trimming.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import (
    action_journal,
    bridge_client,
    cli,
    fl_render,
    job_manager,
    loudness,
    project_memory,
    session_console,
    variations,
)
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import (
    channels as ch_tools,
    meta as meta_tools,
    mixer as mixer_tools,
    patterns as pat_tools,
    piano_roll as pr_tools,
)
from fl_studio_mcp.tools._compact import apply_canonical_aliases

# ---------------------------------------------------------------------------
# 50-Query 4-Persona Producer Retrieval Benchmark (M1–M4)
# ---------------------------------------------------------------------------

PRODUCER_BENCHMARK_50: tuple[tuple[str, str, set[str]], ...] = (
    # M1: Beatmaker / Hip-Hop / Trap / Drill (13 queries)
    ("M1", "trap", {"audio_build_kit", "gen_emit_drum_pattern_notes", "gen_emit_bassline", "project_flp_build", "audio_remix_to_flp"}),
    ("M1", "uk drill 808 glides", {"gen_compose_companion", "audio_synthesize_oneshot", "piano_roll_edit_notes", "fl_script_generate", "gen_emit_bassline", "audio_build_kit"}),
    ("M1", "hi-hat rolls", {"gen_emit_drum_pattern_notes", "gen_compose_companion", "gen_emit_drum_pattern_step_seq", "audio_synthesize_oneshot"}),
    ("M1", "build dark trap drum kit", {"audio_build_kit", "audio_synthesize_oneshot", "gen_emit_drum_pattern_notes"}),
    ("M1", "find punchy kick sample", {"audio_search_samples", "audio_index_samples", "audio_synthesize_oneshot"}),
    ("M1", "crate digger samples", {"audio_search_samples", "audio_index_samples"}),
    ("M1", "add swing to beat", {"channel_set_swing", "gen_transfer_groove", "audio_extract_groove", "piano_roll_humanize"}),
    ("M1", "humanize drum groove", {"piano_roll_humanize", "gen_transfer_groove", "audio_extract_groove", "channel_set_swing"}),
    ("M1", "set bpm", {"transport_set_tempo"}),
    ("M1", "tempo", {"transport_set_tempo"}),
    ("M1", "synthesise 808 oneshot", {"audio_synthesize_oneshot", "audio_build_kit"}),
    ("M1", "copy last two bars", {"piano_roll_duplicate", "project_tx_queue", "pattern_duplicate_data", "pattern_clone"}),
    ("M1", "hat", {"audio_search_samples", "audio_synthesize_oneshot", "gen_emit_drum_pattern_notes", "gen_compose_companion"}),
    # M2: EDM / DnB / Sound Designer (12 queries)
    ("M2", "duck bass under kick", {"mixer_setup_sidechain", "mixer_auto_unmask", "mixer_converge_mix"}),
    ("M2", "sidechain pumping", {"mixer_setup_sidechain", "mixer_auto_unmask"}),
    ("M2", "arpeggiator pattern", {"gen_emit_arpeggio", "piano_roll_add_arpeggio", "fl_script_generate"}),
    ("M2", "build-up riser sweep", {"audio_synthesize_oneshot", "project_flp_add_automation", "project_arrange_song"}),
    ("M2", "make reese bass warmer", {"plugin_shape_sound", "plugin_design_to_target", "plugin_semantic_map", "mixer_apply_intent"}),
    ("M2", "supersaw lead brighter", {"plugin_shape_sound", "plugin_design_to_target", "plugin_semantic_map", "mixer_apply_intent"}),
    ("M2", "search serum preset", {"plugin_patch_mine_search", "plugin_search_presets", "plugin_search"}),
    ("M2", "morph synth patch", {"plugin_patch_morph", "plugin_variations", "plugin_shape_sound"}),
    ("M2", "flip song to dnb", {"song_to_dnb_flip", "audio_remix_to_flp", "gen_emit_dnb_groove"}),
    ("M2", "dnb_roller", {"project_arrange_song", "gen_emit_dnb_groove", "song_to_dnb_flip"}),
    ("M2", "lfo", {"fl_script_generate", "project_flp_add_automation", "automation_record_plugin_param"}),
    ("M2", "euclidean rhythm vfx script", {"fl_script_generate", "fl_script_list", "fl_script_install"}),
    # M3: Songwriter / Vocalist / Arranger (12 queries)
    ("M3", "hum melody into mic", {"voice_record_and_transcribe", "voice_to_piano_roll", "audio_melody_to_piano_roll"}),
    ("M3", "vocal chain de-esser", {"mixer_vocal_chain", "mixer_vocal_balance", "mixer_converge_mix"}),
    ("M3", "vocal_pocket", {"mixer_converge_mix", "mixer_vocal_balance", "mixer_vocal_chain"}),
    ("M3", "harmonize vocal melody", {"gen_compose_companion", "fl_script_generate", "gen_compose_variations"}),
    ("M3", "match acapella bpm and key", {"audio_acapella_match", "audio_analyze"}),
    ("M3", "write dreamy chord progression", {"gen_emit_chord_progression", "piano_roll_add_chord", "gen_chord_notes"}),
    ("M3", "strum guitar chords", {"fl_script_generate", "piano_roll_humanize", "gen_emit_chord_progression"}),
    ("M3", "arrange verse chorus bridge", {"project_arrange_song", "audio_extract_structure", "project_flp_arrange", "project_tx_queue"}),
    ("M3", "extract song structure", {"audio_extract_structure", "project_arrange_song", "mixer_analyze_sections"}),
    ("M3", "hear my project without closing fl", {"project_flp_preview", "mixer_listen", "audio_capture_live"}),
    ("M3", "separate vocals with bs_roformer", {"audio_separate_stems", "audio_remix_to_flp"}),
    ("M3", "transcribe bass audio to midi", {"audio_transcribe_bass", "audio_melody_to_piano_roll"}),
    # M4: Mix & Mastering Engineer (13 queries)
    ("M4", "eq", {"mixer_set_eq_band", "mixer_get_eq", "mixer_fit_eq2_master"}),
    ("M4", "low cut high pass filter", {"mixer_set_eq_band", "mixer_apply_intent", "mixer_get_eq", "mixer_fit_eq2_master"}),
    ("M4", "check clipping", {"mixer_diagnose"}),
    ("M4", "fix muddy boxy mix", {"mixer_diagnose", "mixer_critique_mix", "mixer_auto_fix", "audio_musical_critique", "mixer_apply_intent"}),
    ("M4", "make chorus hit harder", {"mixer_analyze_sections", "mixer_diagnose", "mixer_critique_mix", "mixer_converge_mix", "mixer_fit_eq2_master", "mixer_auto_match_reference"}),
    ("M4", "master for spotify -14 lufs", {"mixer_fit_eq2_master", "audio_loudness_report", "mixer_auto_match_reference", "mixer_converge_mix"}),
    ("M4", "check sub bass mono", {"mixer_critique_mix", "audio_musical_critique", "audio_loudness_report", "mixer_apply_chain"}),
    ("M4", "add reverb send", {"mixer_setup_send", "mixer_load_effect", "mixer_apply_intent"}),
    ("M4", "export mp3", {"project_render"}),
    ("M4", "bounce stems for client", {"mixer_bounce_stems", "project_render", "audio_separate_stems"}),
    ("M4", "undo", {"project_undo"}),
    ("M4", "compare project versions", {"project_version_diff", "project_diff_flp", "project_versions"}),
    ("M4", "revert to previous version", {"project_version_rollback", "project_undo", "fl_rollback"}),
)


def test_50_query_producer_retrieval_benchmark(monkeypatch):
    assert len(PRODUCER_BENCHMARK_50) == 50
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        async with Client(build_app()) as client:
            top1 = 0
            top3 = 0
            zero_matches = 0
            misses: list[tuple[str, str, list[str]]] = []
            for persona, query, expected in PRODUCER_BENCHMARK_50:
                res = (await client.call_tool("fl_search_tools", {"query": query, "limit": 10})).structured_content
                names = [row["name"] for row in res["tools"]]
                if not names:
                    zero_matches += 1
                if names and names[0] in expected:
                    top1 += 1
                if any(name in expected for name in names[:3]):
                    top3 += 1
                else:
                    misses.append((persona, query, names[:5]))
            return top1, top3, zero_matches, misses

    top1, top3, zero_matches, misses = run(exercise)
    assert zero_matches == 0, f"Unexpected zero-match queries: {misses}"
    recall_top3 = top3 / len(PRODUCER_BENCHMARK_50)
    recall_top1 = top1 / len(PRODUCER_BENCHMARK_50)
    assert recall_top3 >= 0.94, f"Top-3 recall {recall_top3:.1%} < 94%: misses={misses}"
    assert recall_top1 >= 0.90, f"Top-1 recall {recall_top1:.1%} < 90%"


def test_word_boundary_precision_primary_ranking_and_fuzzy_fallback(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        async with Client(build_app()) as client:
            async def search(q: str, **kw: Any) -> list[dict[str, Any]]:
                res = await client.call_tool("fl_search_tools", {"query": q, **kw})
                assert not res.is_error
                return res.structured_content["tools"]

            # 1. Word-boundary precision: no substring collisions
            eq_names = [t["name"] for t in await search("eq", limit=15)]
            assert eq_names[0] == "mixer_set_eq_band"
            assert all("step_sequence" not in n for n in eq_names), eq_names

            trap_names = [t["name"] for t in await search("trap", limit=15)]
            assert "fl_setup" not in trap_names, trap_names

            hat_names = [t["name"] for t in await search("hat", limit=15)]
            assert hat_names and "fl_ping" not in hat_names[:5]
            assert any(n in hat_names[:5] for n in ("audio_search_samples", "audio_synthesize_oneshot", "gen_emit_drum_pattern_notes"))

            lfo_names = [t["name"] for t in await search("lfo", limit=15)]
            assert "channel_set_color" not in lfo_names, lfo_names
            assert any(n in lfo_names[:3] for n in ("fl_script_generate", "project_flp_add_automation"))

            # 2. Primary action tools beat automation/secondary tools
            assert (await search("set bpm", limit=5))[0]["name"] == "transport_set_tempo"
            assert (await search("bpm", limit=5))[0]["name"] == "transport_set_tempo"
            assert (await search("undo", limit=5))[0]["name"] == "project_undo"
            assert (await search("check clipping", limit=5))[0]["name"] == "mixer_diagnose"
            assert (await search("export mp3", limit=5))[0]["name"] == "project_render"

            # 3. Literal enum indexing works directly
            assert "plugin_shape_sound" in [t["name"] for t in await search("reese_bass", limit=3)]
            assert "mixer_converge_mix" in [t["name"] for t in await search("vocal_pocket", limit=3)]
            assert "audio_separate_stems" in [t["name"] for t in await search("bs_roformer", limit=3)]

            # 4. Edit-distance fuzzy fallback catches realistic typos while rejecting gibberish
            assert "mixer_setup_sidechain" in [t["name"] for t in await search("sidchain", limit=5)]
            assert "mixer_set_volume_db" in [t["name"] for t in await search("set_volme_db", limit=5)]
            assert "piano_roll_quantize" in [t["name"] for t in await search("quantze", limit=5)]
            assert await search("zzzzqqqqxxxx", limit=5) == []

            # 5. full_schema=True and limit<=2 return untruncated optional args & Literal enums
            full_build = (await search("flp_build", limit=5, full_schema=True))[0]
            assert full_build["name"] == "project_flp_build"
            assert "optional_omitted" not in full_build["args"]
            assert len(full_build["args"]["optional"]) > 12

            lim2_build = (await search("flp_build", limit=2))[0]
            assert "optional_omitted" not in lim2_build["args"]
            assert len(lim2_build["args"]["optional"]) > 12

            full_shape = (await search("plugin_shape_sound", limit=1))[0]
            intent_type = full_shape["args"]["optional"]["intent"]
            assert "...(+" not in intent_type
            assert "'reese_bass'" in intent_type and "'gritty'" in intent_type

            # 6. Compact schema footprint stays strictly under 30,000 chars
            compact_tools = (await client.list_tools()).tools
            schema_chars = len(
                json.dumps([t.model_dump(mode="json", exclude_none=True) for t in compact_tools])
            )
            assert schema_chars < 30_000, f"compact_schema_chars={schema_chars}"

    run(exercise)


# ---------------------------------------------------------------------------
# Compact Router Ergonomics, Friendly Names, Fuzzy Actions, Single Help & Errors
# ---------------------------------------------------------------------------


def test_expanded_aliases_and_note_dict_normalization(monkeypatch, tmp_path: Path):
    # Unit checks for newly added canonical aliases
    assert apply_canonical_aliases({"channel": 2, "muted": True}, {"index", "muted"}, tool_name="channel_mute") == {
        "index": 2, "muted": True,
    }
    assert apply_canonical_aliases({"channel_index": 3}, {"index"}, tool_name="channel_info") == {"index": 3}
    assert apply_canonical_aliases({"pattern": 4}, {"index"}, tool_name="pattern_select") == {"index": 4}
    assert apply_canonical_aliases({"pattern_index": 5}, {"index"}, tool_name="pattern_clear") == {"index": 5}
    assert apply_canonical_aliases({"track": 1, "volume_db": -4.5}, {"track", "db"}, tool_name="mixer_set_volume_db") == {
        "track": 1, "db": -4.5,
    }
    assert apply_canonical_aliases({"track": 1, "band": 0, "freq": 120.0}, {"track", "band", "freq_hz", "frequency"}, tool_name="mixer_set_eq_band") == {
        "track": 1, "band": 0, "freq_hz": 120.0,
    }
    assert apply_canonical_aliases({"audio_path": "beat.wav"}, {"path"}, tool_name="audio_analyze") == {"path": "beat.wav"}
    assert apply_canonical_aliases({"acapella_path": "vox.wav"}, {"path", "target_lufs"}, tool_name="audio_loudness_report") == {
        "path": "vox.wav",
    }

    # Note dict normalization (`pitch` -> `midi`, `start_bar` <-> `time_bars`)
    pr_norm = apply_canonical_aliases(
        {"notes": [{"pitch": 60, "start_bar": 0.5, "length_bars": 0.25}]},
        {"notes", "clear_first", "channel", "pattern"},
        tool_name="piano_roll_add_notes",
    )
    assert pr_norm["notes"] == [{"midi": 60, "time_bars": 0.5, "duration_bars": 0.25}]

    del_norm = apply_canonical_aliases(
        {"notes": [{"pitch": 64, "start_bar": 1.0}]},
        {"notes", "channel", "pattern"},
        tool_name="piano_roll_delete_notes",
    )
    assert del_norm["notes"] == [{"midi": 64, "time_bars": 1.0}]

    flp_norm = apply_canonical_aliases(
        {"patterns": [{"index": 1, "notes": [{"channel": 0, "pitch": 36, "time_bars": 0.0, "duration_bars": 0.25}]}]},
        {"output_path", "patterns"},
        tool_name="project_flp_build",
    )
    assert flp_norm["patterns"][0]["notes"] == [{"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.25}]

    # End-to-end through compact routers
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    bridge_calls: list[tuple[str, dict[str, Any]]] = []
    staged: list[Any] = []

    class _StubBridge:
        def is_connected(self) -> bool:
            return False

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            bridge_calls.append((action, params))
            return {"ok": True, **params}

    for mod in (ch_tools, pat_tools, mixer_tools):
        monkeypatch.setattr(mod, "get_client", _StubBridge)
    monkeypatch.setattr(pr_tools, "stage_and_run", lambda actions, **kw: staged.append(actions) or {"ok": True})
    monkeypatch.setattr(loudness, "report", lambda p, target_lufs=-14.0: {"ok": True, "path": p})
    wav_stub = tmp_path / "stub.wav"
    wav_stub.write_bytes(b"RIFF")

    async def exercise():
        async with Client(build_app()) as client:
            r_ch = await client.call_tool("fl_channels", {"action": "mute", "args": {"channel": 2, "muted": True}})
            assert not r_ch.is_error, r_ch.content[0].text

            r_pat = await client.call_tool("fl_patterns", {"action": "select", "args": {"pattern": 3}})
            assert not r_pat.is_error, r_pat.content[0].text

            r_vol = await client.call_tool("fl_mixer", {"action": "set_volume_db", "args": {"track": "Master", "volume_db": -3.0}})
            assert not r_vol.is_error, r_vol.content[0].text

            r_aud = await client.call_tool("fl_audio", {"action": "loudness_report", "args": {"audio_path": str(wav_stub)}})
            assert not r_aud.is_error, r_aud.content[0].text
            assert r_aud.structured_content["path"] == str(wav_stub)

            r_pr = await client.call_tool(
                "fl_piano_roll",
                {"action": "add_notes", "args": {"notes": [{"pitch": 60, "start_bar": 0.25, "length_bars": 0.5}]}},
            )
            assert not r_pr.is_error, r_pr.content[0].text

    run(exercise)
    assert ("channels.mute", {"index": 2, "muted": True}) in bridge_calls
    assert ("patterns.select", {"index": 3}) in bridge_calls
    assert any(act == "mixer.setVolumeDb" and p.get("track") == 0 and p.get("db") == -3.0 for act, p in bridge_calls)
    assert staged and staged[0][0]["notes"][0]["midi"] == 60 and staged[0][0]["notes"][0]["time_bars"] == 0.25


def test_idle_named_send_wakes_and_checks_all_names_once_per_call(monkeypatch, tmp_path):
    bridge = bridge_client.BridgeClient(bridge_dir=tmp_path)
    bridge._wake_sender = lambda: True
    assert not bridge.is_connected()
    calls = []
    tracks = [{"index": 1, "name": "Lead"}, {"index": 2, "name": "Insert Delay"}]

    def call(action, **params):
        calls.append((action, params))
        if action == "mixer.allTracks":
            assert params == {"include_empty": True}
            return {"tracks": list(tracks)}
        assert action == "mixer.setSendLevel"
        return {"ok": True}

    monkeypatch.setattr(bridge, "call", call)
    monkeypatch.setattr(bridge_client, "get_client", lambda: bridge)
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)

    async def exercise():
        args = {"src_track": "lead", "dst_track": "Insert Delay", "level": 0.6}
        async with Client(build_app(toolsets="compact")) as client:
            result = await client.call_tool("fl_mixer", {"action": "set_send_level", "args": args})
            assert not result.is_error, result.content
            assert calls == [("mixer.allTracks", {"include_empty": True}),
                             ("mixer.setSendLevel", {"src_track": 1, "dst_track": 2, "level": 0.6})]
            tracks.append({"index": 3, "name": "insert DELAY"})
            result = await client.call_tool("fl_mixer", {"action": "set_send_level", "args": args})
            assert result.is_error and len(calls) == 3 and calls[-1][0] == "mixer.allTracks"

    run(exercise)


def test_friendly_track_and_channel_name_resolution_online_and_offline(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    calls: list[tuple[str, dict[str, Any]]] = []

    class _OnlineBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            calls.append((action, params))
            if action == "mixer.allTracks":
                return {"tracks": [{"index": 0, "name": "Master"}, {"index": 1, "name": "Kick"}, {"index": 2, "name": "808"}]}
            if action == "channels.all":
                return {"channels": [{"index": 0, "name": "Kick"}, {"index": 1, "name": "808 Bass"}]}
            return {"ok": True, **params}

    class _OfflineBridge:
        def is_connected(self) -> bool:
            return False

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            calls.append((action, params))
            return {"ok": True, **params}

    # 1. Online: resolves "Master" -> 0, "Kick" -> 1, "808 Bass" -> 1
    monkeypatch.setattr(bridge_client, "get_client", _OnlineBridge)
    monkeypatch.setattr(mixer_tools, "get_client", _OnlineBridge)
    monkeypatch.setattr(ch_tools, "get_client", _OnlineBridge)

    async def exercise_online():
        async with Client(build_app()) as client:
            r_master = await client.call_tool("fl_mixer", {"action": "mute", "args": {"track": "master", "muted": True}})
            assert not r_master.is_error, r_master.content[0].text

            r_kick = await client.call_tool("fl_mixer", {"action": "mute", "args": {"track": "kick", "muted": True}})
            assert not r_kick.is_error, r_kick.content[0].text

            r_ch = await client.call_tool("fl_channels", {"action": "mute", "args": {"index": "808 bass", "muted": True}})
            assert not r_ch.is_error, r_ch.content[0].text

            r_miss = await client.call_tool("fl_mixer", {"action": "mute", "args": {"track": "Nonexistent"}})
            assert r_miss.is_error
            err = r_miss.content[0].text
            assert "integer mixer track index" in err
            assert "fl_project(action='snapshot')" in err
            assert "errors.pydantic.dev" not in err

    run(exercise_online)
    assert ("mixer.mute", {"track": 0, "muted": True}) in calls
    assert ("mixer.mute", {"track": 1, "muted": True}) in calls
    assert ("channels.mute", {"index": 1, "muted": True}) in calls

    # 2. Offline: "Master" still resolves to 0; "Kick" gives crisp 1-line actionable error (no Pydantic URL noise)
    calls.clear()
    monkeypatch.setattr(bridge_client, "get_client", _OfflineBridge)
    monkeypatch.setattr(mixer_tools, "get_client", _OfflineBridge)

    async def exercise_offline():
        async with Client(build_app()) as client:
            r_master = await client.call_tool("fl_mixer", {"action": "mute", "args": {"track": "Master", "muted": False}})
            assert not r_master.is_error

            r_kick = await client.call_tool("fl_mixer", {"action": "mute", "args": {"track": "Kick", "muted": True}})
            assert r_kick.is_error
            msg = r_kick.content[0].text
            assert "track 'Kick' must be an integer mixer track index" in msg
            assert "fl_project(action='snapshot')" in msg
            assert "errors.pydantic.dev" not in msg

    run(exercise_offline)
    assert ("mixer.mute", {"track": 0, "muted": False}) in calls


def test_fuzzy_action_suggestions_single_action_help_and_clean_pydantic_errors(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        async with Client(build_app()) as client:
            # 1. Fuzzy "Did you mean?" instead of dumping 52 actions
            typo1 = await client.call_tool("fl_mixer", {"action": "set_volme_db"})
            assert typo1.is_error
            t1 = typo1.content[0].text
            assert "Unknown fl_mixer action 'set_volme_db'" in t1
            assert "Did you mean: set_volume_db" in t1
            assert "Call fl_mixer(action='help')" in t1
            assert len(t1) < 260, f"Error dumped too many actions ({len(t1)} chars): {t1}"

            typo2 = await client.call_tool("fl_piano_roll", {"action": "add_note"})
            assert typo2.is_error
            assert "Did you mean:" in typo2.content[0].text and "add_notes" in typo2.content[0].text

            # 2. Single-action full help returns untruncated schema & docstring
            single = await client.call_tool("fl_flp", {"action": "help", "args": {"action": "flp_build"}})
            assert not single.is_error, single.content[0].text
            sd = single.structured_content
            assert sd["router"] == "fl_flp"
            assert sd["action"] == "flp_build"
            assert sd["tool"] == "project_flp_build"
            assert "actions" not in sd
            assert "optional_omitted" not in sd["args"]
            assert len(sd["args"]["optional"]) > 12
            assert len(sd["description"]) > 80

            single_enum = await client.call_tool("fl_mixer", {"action": "help", "args": {"action": "bulk"}})
            assert not single_enum.is_error
            act_sig = single_enum.structured_content["args"]["required"][0]
            assert "...(+" not in act_sig and "'reset_solos'" in act_sig

            # 3. Clean Pydantic ValidationError with zero errors.pydantic.dev noise
            bad_lit = await client.call_tool("fl_project", {"action": "setup", "args": {"action": "bogus_mode"}})
            assert bad_lit.is_error
            err_lit = bad_lit.content[0].text
            assert "ValidationError:" in err_lit
            assert "errors.pydantic.dev" not in err_lit
            assert len(err_lit.splitlines()) <= 3

            bad_missing = await client.call_tool("fl_flp", {"action": "inspect_flp", "args": {}})
            assert bad_missing.is_error
            err_miss = bad_missing.content[0].text
            assert "ValidationError:" in err_miss
            assert "errors.pydantic.dev" not in err_miss
            assert len(err_miss.splitlines()) <= 3

    run(exercise)


# ---------------------------------------------------------------------------
# Compact Prompts, Native Win32 fl_instance_count, and Payload Trimming
# ---------------------------------------------------------------------------


def test_all_15_prompts_teach_compact_syntax_and_fix_build_kit_tx_id():
    sample_args = {
        "make_beat": {"genre": "trap", "bpm": "140", "bars": "4"},
        "write_chord_progression": {"key": "A minor", "mood": "dark"},
        "hum_to_melody": {},
        "flip_song_to_dnb": {"path": "song.wav"},
        "mix_check": {},
        "project_overview": {},
        "version_safe_arrange": {"project_path": "Beat.flp"},
        "master_to_reference": {"reference_path": "ref.wav"},
        "vocal_production": {"track": "3"},
        "build_kit_workflow": {"style": "trap", "project_path": "Beat.flp"},
        "arrange_from_reference": {"project_path": "Beat.flp"},
        "first_run_setup": {},
        "match_reference_mix": {"reference_path": "ref.wav"},
        "export_release_pack": {"flp_path": "Beat.flp", "output_dir": "out"},
        "create_fl_script": {"goal": "euclidean chord arp", "kind": "vfx"},
    }

    async def exercise():
        async with Client(build_app()) as client:
            listed = (await client.list_prompts()).prompts
            assert len(listed) == 15
            for p in listed:
                res = await client.get_prompt(p.name, sample_args[p.name])
                text = res.messages[0].content.text
                _, body = text.split("\n\n", 1)
                assert "(action=" in body, f"Prompt {p.name} body missing compact router syntax"
                if p.name == "build_kit_workflow":
                    assert "top-level" in body and "tx_id" in body
                    assert 'fl_audio(action="build_kit"' in body
                    assert 'fl_flp(action="tx_preview"' in body
                    assert 'fl_flp(action="tx_commit"' in body

    run(exercise)


@pytest.mark.timing
def test_fl_instance_count_native_win32_fast_ttl_cache_and_mock_compat(monkeypatch):
    # 1. Real Windows call latency (native Toolhelp32 + 1s TTL cache; no 550 ms tasklist spawn!)
    cli._fl_count_cache = None
    t0 = time.perf_counter()
    first_val = cli.fl_instance_count(fresh=True)
    first_ms = (time.perf_counter() - t0) * 1000.0
    assert isinstance(first_val, int) and first_val >= 0

    # Cached call MUST be sub-millisecond, and repeated calls average well under 15 ms!
    t_cache = time.perf_counter()
    for _ in range(10):
        val = cli.fl_instance_count()
        assert val == first_val
    cached_avg_ms = ((time.perf_counter() - t_cache) * 1000.0) / 10.0
    assert cached_avg_ms < 1.0, f"Cached fl_instance_count too slow: {cached_avg_ms:.3f} ms"
    if sys.platform == "win32":
        assert first_ms < 100.0, f"Native Win32 fl_instance_count(fresh=True) too slow: {first_ms:.2f} ms"
        # End-to-end 10-call average including cold Toolhelp32 call < 15 ms
        assert (first_ms + cached_avg_ms * 10) / 11.0 < 15.0

    # 2. Monkeypatching subprocess.run is respected directly (existing test compatibility)
    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmds.append(list(cmd))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout='"FL64.exe","1234","Console","1","500,000 K"\n"FL64 (scaled).exe","5678","Console","1","400,000 K"\n',
        )

    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli.subprocess, "run", _fake_run)
    assert cli.fl_instance_count() == 2
    assert seen_cmds and seen_cmds[0][0] == "tasklist"
    assert fl_render._cli_fl_instance_count() == 2


def test_session_console_payload_trimmed_under_3kb_and_journal_truncates_errors(monkeypatch, tmp_path: Path):
    flp = tmp_path / "HeavyMemory.flp"
    flp.write_bytes(b"FLhd-stub")

    # Save a bloated ~15 KB project memory sidecar (many roles + long decision notes)
    mem = project_memory.default_memory("HeavyMemory", flp)
    for i in range(1, 45):
        mem["mixer_roles"][str(i)] = {
            "role": "lead",
            "name": f"Layer {i}",
            "notes": "X" * 240,
            "locked": True,
        }
    mem["decisions"] = [{"summary": "D" * 200, "timestamp": "2026-01-01T00:00:00Z"} for _ in range(25)]
    project_memory.save_memory(mem, flp_path=flp)
    raw_mem_bytes = len(json.dumps(mem))
    assert raw_mem_bytes > 12_000

    # These are process-wide and part of the payload: start clean whatever ran before.
    monkeypatch.setattr(action_journal, "_DEFAULT_JOURNAL", action_journal.ActionJournal())
    monkeypatch.setattr(variations, "get_takes_store", variations.TakesStore)
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    session_console.clear_telemetry()
    job_manager.reset_job_manager(wait=True)

    class _Offline:
        def is_connected(self) -> bool:
            return False

        def call(self, *a: Any, **k: Any) -> Any:
            raise ConnectionError("offline")

    monkeypatch.setattr(meta_tools, "get_client", lambda: _Offline())
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise():
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_project", {"action": "session_console", "args": {"project_path": str(flp)}})
            assert not res.is_error, res.content[0].text
            data = res.structured_content
            assert "memory" not in data
            assert data["memory_summary"] == {"exists": True, "track_roles_count": 44}
            assert len(json.dumps(data["memory_summary"])) < 120
            payload_bytes = len(json.dumps(data))
            assert payload_bytes < 3_000, f"fl_session_console payload too big: {payload_bytes} bytes"

    run(exercise)

    # ActionJournal truncates stored error strings to <= 180 chars
    journal = action_journal.ActionJournal()
    long_error = "ValidationError: " + ("field_error_detail " * 40)
    entry = journal.record("mixer_mute", {"track": "bad"}, ok=False, error=long_error)
    assert entry is not None and entry.error is not None
    assert len(entry.error) <= action_journal.MAX_ERROR_CHARS == 180
    assert entry.error.endswith("…")
    hist = journal.history(limit=5)
    assert len(hist["entries"][0]["error"]) <= 180
