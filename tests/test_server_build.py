"""Offline discovery and invocation through the MCP 2 client."""
from __future__ import annotations

import json
from importlib.metadata import version
from threading import Lock, get_ident
from time import sleep

import pytest
from anyio import create_task_group, run
from mcp.client import Client

from fl_studio_mcp import __version__
from fl_studio_mcp.resources import project as project_resources
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import meta as meta_tools, piano_roll


@pytest.fixture(autouse=True)
def default_toolsets(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)


def test_build_app():
    app = build_app()
    tools = run(app.list_tools)
    assert len(tools) == 273
    names = {t.name for t in tools}
    from fl_studio_mcp.tools._toolsets import UNSUPPORTED
    assert names.isdisjoint(UNSUPPORTED)
    # Spot-check coverage across every module
    for required in [
        "fl_ping", "fl_setup", "fl_introspect", "fl_search_tools", "fl_enable_toolsets",
        "fl_history", "fl_rollback", "fl_job_list", "fl_job_status", "fl_job_cancel", "fl_job_result",
        "fl_take_list", "fl_take_keep", "fl_take_discard",
        "channel_fill_steps", "channel_get_step_params",
        "channel_set_step_param", "pattern_move", "pattern_duplicate_data", "plugin_fpc_pads",
        "plugin_search_presets", "plugin_map_controls", "plugin_shape_sound", "plugin_patch_morph",
        "plugin_variations",
        "piano_roll_edit_notes", "project_inspect_flp",
        "project_audit_flp", "project_diff_flp", "project_flp_arrange", "project_flp_build",
        "project_midi_to_flp", "project_arrange_song", "project_style_dna",
        "mix_checkpoint_delete", "mixer_listen", "mixer_compare_masking",
        "mixer_auto_match_reference", "mixer_auto_unmask", "mixer_balance", "mixer_bounce_stems",
        "mixer_vocal_chain", "mixer_vocal_balance",
        "mixer_setup_sidechain", "mixer_setup_send", "mixer_auto_fix",
        "audio_list_loopback_devices", "audio_capture_live", "audio_index_samples", "audio_search_samples",
        "audio_separate_stems", "audio_remix_to_flp", "audio_build_kit", "audio_extract_structure",
        "audio_acapella_match",
        "gen_analyze_musical_context", "gen_compose_companion", "gen_compose_variations", "gen_transfer_groove",
        "transport_play", "transport_set_tempo", "transport_set_time_signature",
        "pattern_create", "pattern_clone",
        "channel_set_step_sequence", "channel_quick_quantize",
        "mixer_set_volume", "mixer_set_eq_band", "mixer_route",
        "plugin_find_param", "plugin_list_mixer_track",
        "piano_roll_add_notes", "piano_roll_add_arpeggio", "piano_roll_humanize",
        "piano_roll_clear", "piano_roll_read", "piano_roll_import_midi", "piano_roll_export_midi",
        "piano_roll_set_timeline_selection", "channel_reroll_loop_starter",
        "playlist_add_marker", "playlist_select_tool",
        "arrangement_set_selection", "arrangement_clear_selection",
        "automation_record_tempo", "automation_record_plugin_param",
        "project_save", "project_undo", "project_render",
        "ui_show_window", "ui_hint",
        "gen_emit_chord_progression",
        "gen_emit_drum_pattern_notes", "gen_emit_drum_pattern_step_seq",
        "gen_emit_bassline", "gen_emit_melody", "gen_emit_arpeggio",
        "piano_roll_status",
        # voice + audio tools (registered without their heavy deps installed)
        "voice_to_piano_roll", "voice_notes_to_piano_roll", "voice_list_devices",
        "audio_analyze", "audio_slice", "audio_melody_to_piano_roll",
        "gen_emit_dnb_groove", "song_to_dnb_flip", "gen_list_dnb_styles",
    ]:
        assert required in names, f"missing tool: {required}"


def test_piano_roll_tools_accept_channel_and_pattern():
    """The piano-roll tools document channel/pattern routing — verify the params
    actually exist on the registered tool schemas."""
    app = build_app()
    tools = {t.name: t for t in run(app.list_tools)}
    for name in ("piano_roll_add_notes", "piano_roll_clear", "piano_roll_quantize",
                 "audio_melody_to_piano_roll", "gen_emit_dnb_groove", "song_to_dnb_flip",
                 "voice_to_piano_roll", "voice_notes_to_piano_roll", "gen_emit_drum_pattern_notes",
                 "piano_roll_import_midi", "piano_roll_export_midi", "piano_roll_set_timeline_selection"):
        props = tools[name].input_schema.get("properties", {})
        assert "channel" in props, f"{name} missing channel param"
        assert "pattern" in props, f"{name} missing pattern param"


def test_mcp_discovery_and_pure_tool():
    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            assert client.server_info is not None
            assert client.server_info.title == "fLMCP — FL Studio MCP"
            assert client.server_info.version == __version__ == version("flmcp-studio")
            assert client.server_info.website_url == "https://github.com/geezoria/FLStudioMCP"

            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert len(tools) == 273
            assert (tools["fl_session_console"].meta or {}).get("ui") == {
                "resourceUri": "ui://flmcp/session-console"
            }
            for tool in tools.values():
                assert tool.title and tool.title.strip()
                assert tool.description and tool.description.strip()
                assert tool.annotations is not None
                assert tool.annotations.open_world_hint is False
                assert tool.annotations.read_only_hint is not None
                assert tool.annotations.destructive_hint is not None
                assert tool.annotations.idempotent_hint is not None

            assert tools["fl_ping"].annotations.read_only_hint is True
            assert tools["mixer_list_intents"].annotations.read_only_hint is True
            assert tools["mixer_set_volume"].annotations.idempotent_hint is True
            assert tools["mixer_set_volume"].annotations.read_only_hint is False
            for name in ("transport_play", "mixer_mute", "plugin_show_editor"):
                assert tools[name].annotations.idempotent_hint is False
            for name in ("fl_call_raw", "project_save_as", "piano_roll_clear", "channel_set_step_sequence",
                         "mixer_apply_intent", "mixer_bulk", "mixer_organize"):
                assert tools[name].annotations.destructive_hint is True

            resources = (await client.list_resources()).resources
            assert {resource.uri for resource in resources} == {
                "fl://status", "fl://project", "fl://transport", "fl://channels",
                "fl://mixer", "fl://patterns", "fl://playlist", "fl://profile",
                "fl://telemetry", "ui://flmcp/session-console",
            }
            assert all(
                resource.title and resource.mime_type == "application/json"
                for resource in resources if str(resource.uri).startswith("fl://")
            )
            console = next(r for r in resources if str(r.uri) == "ui://flmcp/session-console")
            assert console.title == "fLMCP Session Console"
            assert console.mime_type == "text/html;profile=mcp-app"
            assert "version timeline" in (console.description or "")

            result = await client.call_tool("gen_chord_notes", {"root": "C4", "quality": "maj"})
            assert not result.is_error
            assert result.structured_content == {"notes": [60, 64, 67]}

    run(exercise)


def test_mcp_prompts_list_and_render():
    workflows = {
        "make_beat": (
            {"genre": "house", "bpm": "124", "bars": "8"},
            ("house", "124 BPM", "8 bars", "gen_emit_drum_pattern_step_seq", "channel_get_step_sequence"),
        ),
        "write_chord_progression": (
            {"key": "F# minor", "mood": "dreamy"},
            ("F# minor", "dreamy", "gen_emit_chord_progression", "piano_roll_read"),
        ),
        "hum_to_melody": ({}, ("voice_record_and_transcribe", "voice_notes_to_piano_roll", "piano_roll_read")),
        "flip_song_to_dnb": (
            {"path": r"C:\Music\Example track.wav"},
            (r"C:\Music\Example track.wav", "audio_analyze", "song_to_dnb_flip", "piano_roll_read",
             "audio_remix_to_flp"),
        ),
        "mix_check": ({}, ("read-only", "mixer_diagnose", "agreement before changing", "project_memory_get",
                           "mixer_analyze_sections", "mixer_fit_eq2_master")),
        "project_overview": ({}, ("read-only", "project_snapshot", "routing")),
        "version_safe_arrange": (
            {"project_path": r"C:\Music\Song.flp"},
            (r"C:\Music\Song.flp", "add drop variation and markers", "project_memory_get", "project_tx_begin",
             "plugin_patch_mine_search", "project_tx_queue", "project_tx_preview", "confirmation",
             "project_tx_commit", "project_memory_update"),
        ),
        "master_to_reference": (
            {"reference_path": r"C:\Music\Reference.wav"},
            (r"C:\Music\Reference.wav", "-14.0 LUFS", "project_memory_get", "mixer_diagnose", "mixer_listen",
             "mixer_analyze_sections", "mixer_fit_eq2_master", "mixer_auto_match_reference",
             "audio_loudness_report", "project_memory_update"),
        ),
        "vocal_production": (
            {"track": "3"},
            ("mixer track `3`", "project_memory_get", "mixer_vocal_chain", "mixer_vocal_balance",
             "mixer_listen", "project_memory_update"),
        ),
        "build_kit_workflow": (
            {},
            ("project_memory_get", "audio_build_kit", "project_tx_preview", "project_tx_commit"),
        ),
        "arrange_from_reference": (
            {"project_path": r"C:\Music\Song.flp"},
            (r"C:\Music\Song.flp", "project_arrange_song", "project_tx_preview", "project_tx_commit"),
        ),
        "first_run_setup": (
            {},
            ("fl_ping", "fl_setup", "[audio]"),
        ),
    }
    assert len(workflows) == 12

    async def exercise():
        async with Client(build_app()) as client:
            prompts = {prompt.name: prompt for prompt in (await client.list_prompts()).prompts}
            assert prompts.keys() == workflows.keys()
            for name, (arguments, expected_text) in workflows.items():
                prompt = prompts[name]
                assert prompt.title and prompt.description
                assert {arg.name for arg in (prompt.arguments or []) if arg.required} == arguments.keys()
                result = await client.get_prompt(name, arguments)
                (message,) = result.messages
                assert message.role == "user"
                assert message.content.text.startswith("Start with fl_ping.")
                assert all(text in message.content.text for text in expected_text)

    run(exercise)


@pytest.mark.parametrize(
    ("selection", "disabled", "count", "present", "absent"),
    [
        ("compact", "", 15, {"fl_mixer", "fl_piano_roll", "fl_flp", "fl_project", "fl_compose", "fl_search_tools", "fl_enable_toolsets"},
         {"mixer_set_volume", "gen_emit_bassline", "project_new"}),
        ("lean", "", 64, {"gen_emit_bassline", "gen_compose_companion", "gen_compose_variations", "piano_roll_read", "mixer_set_volume", "mixer_listen", "plugin_search_presets", "fl_history", "fl_rollback",
                          "project_memory_get", "project_memory_update"},
         {"fl_call_raw", "voice_to_piano_roll", "mixer_set_eq_band", "project_save"}),
        ("mix", "", 81, {"audio_compare_reference", "audio_capture_live", "project_render", "mix_checkpoint_restore",
                         "mix_checkpoint_delete", "mixer_gain_stage", "mixer_apply_chain", "plugin_set_param_value",
                         "plugin_search_presets", "mixer_apply_intent", "mixer_list_intents", "mixer_bulk",
                         "mixer_organize", "mixer_listen", "mixer_compare_masking", "mixer_auto_match_reference",
                         "mixer_auto_unmask", "mixer_balance", "mixer_bounce_stems", "mixer_vocal_chain",
                         "mixer_vocal_balance", "mixer_setup_sidechain",
                         "mixer_setup_send", "mixer_auto_fix", "fl_history", "fl_rollback",
                         "project_memory_get", "project_memory_update"},
         {"channel_all", "gen_emit_bassline", "project_new"}),
        ("unsupported", "", 13, {"project_new", "plugin_set_preset"}, {"project_render"}),
        ("all,unsupported", "", 282, {"project_new", "project_render"}, set()),
        ("core", "", 56, {"fl_setup", "fl_job_list", "fl_take_list", "transport_tap_tempo", "transport_step_edit", "project_undo", "project_save", "project_audit_flp", "project_diff_flp",
                          "project_memory_get", "project_memory_update", "project_tx_begin", "project_tx_queue",
                          "project_tx_preview", "project_tx_commit", "project_tx_abort", "project_versions",
                          "project_version_diff", "project_version_rollback"},
         {"project_render", "channel_all"}),
        (" patterns, MIXER ", "", 70, {"pattern_list", "mixer_get_eq", "mixer_organize", "mixer_auto_unmask", "mixer_balance"},
         {"fl_bridge_info", "channel_all", "transport_play"}),
        ("core, patterns", "project_save, pattern_list", 70, {"pattern_create", "transport_play"},
         {"project_save", "pattern_list"}),
        ("all", "fl_ping, gen_chord_notes", 271, {"channel_all"}, {"fl_ping", "gen_chord_notes"}),
    ],
)
def test_toolset_selection(monkeypatch, selection, disabled, count, present, absent):
    monkeypatch.setenv("FLMCP_TOOLSETS", selection)
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", disabled)

    async def exercise():
        async with Client(build_app()) as client:
            names = {tool.name for tool in (await client.list_tools()).tools}
            assert len(names) == count
            assert present | {"fl_list_toolsets"} <= names
            assert names.isdisjoint(absent)
            result = await client.call_tool("fl_list_toolsets")
            assert not result.is_error
            details = result.structured_content
            assert details["enabled_tool_count"] == count
            assert {name for group in details["groups"].values()
                    for name in group["enabled_tools"]} == names
            assert details["disabled_tools"] == sorted(
                name.strip() for name in disabled.split(",") if name.strip()
            )

    run(exercise)


def test_playlist_resource_preserves_partial_state(monkeypatch):
    class PartialBridge:
        def call(self, action, **params):
            if action == "playlist.allTracks":
                assert params == {"include_empty": False}
                return {"tracks": [{"index": 1, "name": "Drums"}]}
            if action == "playlist.listClips":
                assert params == {"track": None}
                raise RuntimeError("Clip enumeration unavailable")
            assert action == "playlist.listMarkers"
            return {"markers": [], "note": "Marker enumeration unavailable"}

    monkeypatch.setattr(project_resources, "get_client", PartialBridge)

    async def exercise():
        async with Client(build_app()) as client:
            result = await client.read_resource("fl://playlist")
            (content,) = result.contents
            assert content.mime_type == "application/json"
            assert json.loads(content.text) == {
                "tracks": {"tracks": [{"index": 1, "name": "Drums"}]},
                "clips": {"ok": False, "error": "Clip enumeration unavailable"},
                "markers": {"markers": [], "note": "Marker enumeration unavailable"},
            }

    run(exercise)


def test_piano_roll_calls_serialize_off_the_event_loop(monkeypatch):
    event_loop_thread = get_ident()
    in_flight = Lock()
    edited_channels = []

    def fake_stage_and_run(actions, *, channel, pattern):
        assert get_ident() != event_loop_thread
        assert in_flight.acquire(blocking=False), "overlapping piano-roll commands"
        try:
            sleep(0.025)
            edited_channels.append(channel)
            return {"ok": True}
        finally:
            in_flight.release()

    monkeypatch.setattr(piano_roll, "stage_and_run", fake_stage_and_run)

    async def exercise():
        async with Client(build_app()) as client:
            await client.list_tools()

            async def append_note(channel):
                result = await client.call_tool(
                    "piano_roll_add_notes", {"notes": [{"midi": 60}], "channel": channel},
                )
                assert not result.is_error
                assert result.structured_content == {"ok": True}

            async with create_task_group() as tasks:
                tasks.start_soon(append_note, 0)
                tasks.start_soon(append_note, 1)

    run(exercise)
    assert sorted(edited_channels) == [0, 1]


def test_ping_flags_outdated_bridge_and_introspect_filters(monkeypatch):
    class FakeBridge:
        def ping(self):
            return {"ok": True, "bridge_version": "0.3.9", "api_version": 45}

        def call(self, action, **params):
            assert action == "meta.introspect"
            assert params == {"modules": ["patterns"]}
            return {
                "fl_version": "26.0", "api_version": 45, "python_version": "3.12.1 (tags)",
                "modules": {"patterns": {"callables": [
                    {"name": "setPatternLength", "doc": "Set length"},
                    {"name": "patternCount", "doc": "Count"},
                ]}},
            }

    monkeypatch.setattr(meta_tools, "get_client", FakeBridge)

    async def exercise():
        async with Client(build_app()) as client:
            ping = (await client.call_tool("fl_ping")).structured_content
            assert ping["midi_bridge"]["online"] is True
            assert "flmcp install" in ping["midi_bridge"]["update_hint"]

            result = await client.call_tool(
                "fl_introspect", {"module": "patterns", "search": "LENGTH"})
            assert result.structured_content == {
                "fl_version": "26.0", "api_version": 45, "python_version": "3.12.1",
                "modules": {"patterns": ["setPatternLength"]},
            }

    run(exercise)


def test_tool_errors_reach_the_model(monkeypatch):
    from fl_studio_mcp.protocol import RPCError
    from fl_studio_mcp.tools import mixer as mixer_tools

    class FailingBridge:
        def call(self, action, **params):
            raise RPCError(action, "ValueError: mixer track 101 out of range (0 = Master, 1-16 ...)")

    monkeypatch.setattr(mixer_tools, "get_client", FailingBridge)

    async def exercise():
        async with Client(build_app()) as client:
            result = await client.call_tool("mixer_route", {"src_track": 100, "dst_track": 101})
            assert result.is_error
            assert "mixer.route: ValueError: mixer track 101 out of range" in result.content[0].text
            # Argument checks inside a tool body reach the model too.
            result = await client.call_tool("pattern_set_length", {"index": 1})
            assert result.is_error
            assert "ValueError: give exactly one of bars, beats or steps" in result.content[0].text

    run(exercise)


def test_batch_validates_all_items_before_sending_and_preserves_results(monkeypatch):
    from types import SimpleNamespace
    from test_fl_windows import Registrar
    calls = []
    def batch(items):
        calls.append(items)
        return [{"ok": True}, {"ok": False, "error": "bad action"}]
    monkeypatch.setattr(meta_tools, "get_client", lambda: SimpleNamespace(call_batch=batch))
    reg = Registrar()
    meta_tools.register(reg, lambda: {})
    fn = reg.tools["fl_batch"]
    for invalid in ([], [{"action": "a"}]*33, [{"action": "good"}, {"params": []}]):
        with pytest.raises(ValueError):
            fn(invalid)
    assert not calls
    out = fn([{"action": "a"}, {"action": "b", "params": {"index": 0}}])
    assert calls == [[("a", {}), ("b", {"index": 0})]]
    assert not out["results"][1]["ok"]


def test_tool_schema_and_description_quality(monkeypatch):
    """Every tool parameter (including nested $defs) and prompt argument has a schema description,
    and every tool description is dedented and complete."""
    monkeypatch.setenv("FLMCP_TOOLSETS", "all,unsupported")

    async def exercise():
        async with Client(build_app()) as client:
            tools = (await client.list_tools()).tools
            assert len(tools) == 282
            for tool in tools:
                doc = tool.description or ""
                assert len(doc) >= 120, f"{tool.name} description too short ({len(doc)} chars)"
                assert "\n        " not in doc, f"{tool.name} description has raw docstring indentation"
                schema = tool.input_schema or {}
                for pname, pspec in (schema.get("properties") or {}).items():
                    assert pspec.get("description", "").strip(), f"{tool.name}.{pname} missing schema description"
                for dname, dspec in (schema.get("$defs") or {}).items():
                    for pname, pspec in (dspec.get("properties") or {}).items():
                        assert pspec.get("description", "").strip(), (
                            f"{tool.name}.$defs.{dname}.{pname} missing schema description"
                        )
            for prompt in (await client.list_prompts()).prompts:
                for arg in prompt.arguments or []:
                    assert arg.description and arg.description.strip(), (
                        f"prompt {prompt.name}.{arg.name} missing description"
                    )

    run(exercise)


class MixerLayoutClient:
    def __init__(self, names=()):
        self.tracks = [{"index": 0, "name": "Master", "color": "#636C71", "sends": None}]
        self.tracks += [{"index": i, "name": name or f"Insert {i}", "color": "#636C71", "sends": [0],
                         "master_send_level": .8} for i, name in enumerate(names, 1)]
        self.channels = []
        self.batches = []
        self.events = []
        self.reject_bus_source = None

    def call(self, action, **p):
        from copy import deepcopy

        self.events.append((action, p))
        if action == "mixer.allTracks":
            return {"tracks": deepcopy(self.tracks), "routing_known": True,
                    "named_colors": {"orange": "#FFA500", "purple": "#800080", "cyan": "#00FFFF",
                                     "blue": "#0000FF", "yellow": "#FFFF00"}}
        if action == "channels.all":
            return {"channels": deepcopy(self.channels)}
        if action == "mixer.colorValue":
            assert p["color"].casefold() == "purple"
            return {"color": "#800080"}
        return {}

    def call_batch(self, edits):
        self.batches.append(edits)
        results = []
        for action, p in edits:
            if action == "mixer.route":
                sends = set(self.tracks[p["src_track"]]["sends"])
                if p["enabled"]:
                    if p["dst_track"] and p["src_track"] == self.reject_bus_source:
                        results.append({"ok": False, "error": "Rejected test route"})
                        continue
                    sends.add(p["dst_track"])
                else:
                    sends.discard(p["dst_track"])
                self.tracks[p["src_track"]]["sends"] = sorted(sends)
            elif action == "channels.routeToMixer":
                next(c for c in self.channels if c["index"] == p["index"])["fx_track"] = p["mixer_track"]
            else:
                field, arg = {"mixer.setColor": ("color", "color"), "mixer.setName": ("name", "name"),
                              "mixer.mute": ("is_muted", "muted"), "mixer.solo": ("is_solo", "solo")}[action]
                self.tracks[p["track"]][field] = p[arg]
            results.append({"ok": True, "result": {}})
        return results


def _mixer_tool(monkeypatch, name, client):
    from fl_studio_mcp.tools import mixer
    from test_fl_windows import Registrar

    registrar = Registrar()
    mixer.register(registrar)
    monkeypatch.setattr(mixer, "get_client", lambda: client)
    monkeypatch.setattr(mixer.mix_session, "save", lambda name, **_: client.events.append(("save", name)))
    return registrar.tools[name]


def test_bulk_intersects_selectors_validates_all_and_chunks_in_order(monkeypatch):
    client = MixerLayoutClient([f"Kick {i}" for i in range(1, 70)] + ["Vox"])
    fn = _mixer_tool(monkeypatch, "mixer_bulk", client)
    preview = fn("color", tracks=[70, 5, 1], name_pattern="^KiCK", color="Purple", dry_run=True)
    assert preview["ok"] and [t["index"] for t in preview["matched"]] == [1, 5]
    assert client.batches == [] and preview["plan"][0]["params"]["color"] == "#800080"
    with pytest.raises(ValueError, match="out of range"):
        fn("mute", tracks=[1, 71])
    with pytest.raises(ValueError, match="distinct non-Master"):
        fn("route", tracks=[1, 2], dst_track=1)
    with pytest.raises(ValueError, match="Supply tracks or name_pattern"):
        fn("mute")
    assert client.batches == []
    done = fn("mute", name_pattern="kick")
    assert done["ok"] and [len(b) for b in client.batches] == [32, 32, 5]
    assert [r["params"]["track"] for r in done["results"]] == list(range(1, 70))


def test_bulk_resets_only_soloed_and_unmutes_only_muted_active_inserts(monkeypatch):
    client = MixerLayoutClient(["Kick", "", "", "Vocals"])
    for t in client.tracks:
        t["is_muted"] = True
    client.tracks[0]["is_solo"] = True
    client.tracks[2]["is_solo"] = True
    client.tracks[4]["is_muted"] = False
    client.channels = [{"index": 0, "fx_track": 2}]
    fn = _mixer_tool(monkeypatch, "mixer_bulk", client)
    reset = fn("reset_solos")
    assert reset["ok"] and [t["index"] for t in reset["matched"]] == [2]
    unmute = fn("unmute_all")
    assert unmute["ok"] and [t["index"] for t in unmute["matched"]] == [1, 2]
    assert client.tracks[0]["is_muted"] and client.tracks[3]["is_muted"]


def test_group_solo_keeps_matches_and_their_routes_audible(monkeypatch):
    client = MixerLayoutClient(["Kick", "Hat", "Drums Bus", "Vocal"])
    client.tracks[2]["sends"] = [3]
    fn = _mixer_tool(monkeypatch, "mixer_bulk", client)
    done = fn("solo", name_pattern="^(kick|hat)$")
    assert done["ok"]
    assert client.batches[0] == [("mixer.solo", {"track": 1, "solo": True})]
    assert [p["track"] for _, p in client.batches[1]] == [0, 2, 3]


@pytest.mark.parametrize("pattern", ["(a+)+$", r"(a)\1", "a(?=b)", "a" * 201, "(a|aa)" * 16,
                                    ".*a.*b", "(kick.*|snare).*"])
def test_bulk_rejects_unsafe_selectors_before_any_bridge_call(monkeypatch, pattern):
    client = MixerLayoutClient(["Kick"])
    fn = _mixer_tool(monkeypatch, "mixer_bulk", client)
    with pytest.raises(ValueError, match="name_pattern"):
        fn("mute", name_pattern=pattern)
    assert not client.events and not client.batches


def test_bulk_accepts_one_variable_quantifier_in_each_alternative(monkeypatch):
    client = MixerLayoutClient(["Kick 1", "SNARE 2", "Hat", "x" * 256 + "kick"])
    fn = _mixer_tool(monkeypatch, "mixer_bulk", client)
    result = fn("mute", name_pattern="kick.*|snare.*", dry_run=True)
    assert [row["name"] for row in result["matched"]] == ["Kick 1", "SNARE 2"]


@pytest.mark.parametrize("pattern", ["(ab){2}", "(?:ab){2}", "((ab)){2}"])
def test_bulk_accepts_capturing_and_non_capturing_fixed_group_quantifiers(monkeypatch, pattern):
    client = MixerLayoutClient(["ABAB Bus", "AB Bus", "Kick"])
    fn = _mixer_tool(monkeypatch, "mixer_bulk", client)
    result = fn("mute", name_pattern=pattern, dry_run=True)
    assert [row["name"] for row in result["matched"]] == ["ABAB Bus"]


def test_bulk_linear_matcher_matches_python_regex_and_stays_fast():
    import re
    import time

    from fl_studio_mcp.tools.mixer import _bulk_match, _compile_bulk_pattern

    patterns = [
        r".*Bus$", r"^.*Bus$", r"a.*b", r"a.+b", r"a+b", r"a*b", r"a?b", r"a{2,4}b",
        r"a[a-z]+b$", r"\bvo[a-z]+\b", r"kick.*|snare.*|hat.*", r"(ab)+c", r"a(ab){1,3}c",
        r"x(ab){2,}a", r"(aba)+c", r"(aba){0,2}c", r"(ab){2}", r"(?-i:Bus)$",
        r"(?s).*bus", r"(?m).+^bus", r"(?s:.*bus)", r"a(?-i:b)+c", r"\b(ab)+\b",
        r"^(?:kick|vox)\d+$", r"foo(?:bar)?baz", r"a{0,3}b", r"^$", r"a*",
    ]
    samples = [
        "", "a", "b", "ab", "abab", "Bus", "bus", "Sub Bus", "a\nbus", "xababa",
        "kick 1", "vox12", "vocal", "ababc", "aababc", "ababac", "foobaz",
        "foobarbaz", "a" * 30 + " " + "b", "a" * 30 + "b", "abBc", "abbc",
    ]
    for pat in patterns:
        matcher = _compile_bulk_pattern(pat)
        rx = re.compile(pat, re.IGNORECASE)
        for sample in samples:
            assert bool(matcher.search(sample)) == bool(rx.search(sample)), (pat, sample)

    # Worst-case 125 x 254-char nonmatching tracks must stay linear-time (no O(n^2) stall).
    tracks = {i: {"index": i, "name": "a" * 254} for i in range(1, 126)}
    gap_tracks = {i: {"index": i, "name": "x " + "ab" * 60 + "c" * 60} for i in range(1, 126)}
    for pat, target in [(r".*Bus$", tracks), (r"a+b", tracks), (r"a.*b", tracks), (r"x(ab)+c", gap_tracks)]:
        matcher = _compile_bulk_pattern(pat)
        t0 = time.perf_counter()
        assert _bulk_match(target, None, pat, matcher) == []
        elapsed_ms = (time.perf_counter() - t0) * 1000
        assert elapsed_ms < 50, f"{pat} took {elapsed_ms:.2f} ms"


def test_bulk_regex_preflight_bypasses_the_fl_state_lock(monkeypatch):
    from threading import Event

    from anyio import fail_after, to_thread

    from fl_studio_mcp.tools import mixer

    running, release = Event(), Event()

    class ClientStub:
        def call(self, action, **_):
            assert action == "mixer.count"
            running.set()
            release.wait(5)
            return {"count": 3}

    monkeypatch.setattr(mixer, "get_client", ClientStub)

    async def exercise():
        async with Client(build_app()) as mcp, create_task_group() as tasks:
            tasks.start_soon(mcp.call_tool, "mixer_count", {})
            try:
                assert await to_thread.run_sync(running.wait, 2)
                with fail_after(2):
                    outcome = await mcp.call_tool("mixer_bulk", {"action": "mute", "name_pattern": "(a+)+$"})
                assert outcome.is_error and "unsafe repetition" in outcome.content[0].text
            finally:
                release.set()

    run(exercise)


@pytest.mark.parametrize("reject", [None, 2])
def test_organize_previews_then_checkpoints_safe_allocations_and_routes(monkeypatch, reject):
    client = MixerLayoutClient(["", "", "Send", "", "", "Named Synth", "", "Perc Loops"])
    client.tracks[3]["sends"] = [0, 7]  # 7 receives a send and cannot be allocated.
    client.tracks[4]["customized"] = True
    client.tracks[8]["master_send_level"] = .57  # Preserve an explicitly trimmed Master send.
    client.channels = [{"index": 0, "name": "808 Kick", "type": 0, "fx_track": 1},
                       {"index": 1, "name": "Snare", "type": 0, "fx_track": 2},
                       {"index": 2, "name": "Lead Vox", "type": 2, "fx_track": 0},
                       {"index": 3, "name": "Cutoff automation", "type": 5, "fx_track": 0}]
    client.reject_bus_source = reject
    fn = _mixer_tool(monkeypatch, "mixer_organize", client)
    preview = fn(create_buses=True)
    assert preview["ok"] and client.batches == []
    assert preview["channel_assignments"] == [{"channel": 2, "previous_fx_track": 0, "track": 5}]
    assert preview["buses"] == []  # Customized, occupied and pre-routed inserts are unavailable.
    client.tracks.append({"index": 9, "name": "Insert 9", "color": "#636C71", "sends": [0],
                          "master_send_level": .8})
    preview = fn(create_buses=True)
    assert preview["buses"] == [{"track": 9, "name": "Drums Bus", "role": "drums", "sources": [1, 2]}]
    done = fn(create_buses=True, dry_run=False)
    assert done["ok"] is (reject is None)
    assert done["checkpoint"].startswith("pre-organize-")
    assert [action for action, _ in client.events].index("save") < [action for action, _ in client.events].index("project.saveUndo")
    assert client.channels[2]["fx_track"] == 5 and client.channels[3]["fx_track"] == 0
    assert client.tracks[1]["color"] == "#FFA500" and client.tracks[5]["color"] == "#00FFFF"
    assert client.tracks[1]["sends"] == [9]
    assert client.tracks[2]["sends"] == ([9] if reject is None else [0])
    assert client.tracks[7]["name"] == "Insert 7" and client.tracks[8]["sends"] == [0]


def test_organize_checkpoint_restores_tracks_and_channel_assignments(tmp_path, monkeypatch):
    from copy import deepcopy

    from fl_studio_mcp import mix_session
    from fl_studio_mcp.tools import mixer
    from test_fl_windows import Registrar

    class CheckpointMixer(MixerLayoutClient):
        def call(self, action, **kwargs):
            if action == "project.metadata":
                return {"mixer_tracks": len(self.tracks) + 1, "title": "Scratch"}
            return super().call(action, **kwargs)

        def call_batch(self, edits):
            if edits[0][0] == "mixer.checkpointTrack":
                return [{"ok": True, "result": {**deepcopy(self.tracks[p["track"]]),
                         "slots": {}, "routes": {"0": .8} if p["track"] else None, "eq": {}}}
                        for _, p in edits]
            return super().call_batch(edits)

    client = CheckpointMixer(["", ""])
    client.channels = [{"index": 0, "name": "Kick", "type": 0, "fx_track": 0},
                       {"index": 1, "name": "Snare", "type": 0, "fx_track": 2}]
    before_tracks, before_channels = deepcopy(client.tracks), deepcopy(client.channels)
    for module in (mixer, mix_session):
        monkeypatch.setattr(module, "get_client", lambda: client)
    monkeypatch.setenv("FLMCP_CHECKPOINT_DIR", str(tmp_path))
    registrar = Registrar()
    mixer.register(registrar)
    legacy = mix_session.save("Legacy")
    applied = registrar.tools["mixer_organize"](dry_run=False)
    assert applied["ok"] and client.channels[0]["fx_track"] == 1
    assert client.tracks[1]["name"] == "Kick" and client.tracks[1]["color"] == "#FFA500"
    saved = mix_session._load(applied["checkpoint"])
    assert saved["channel_routes"] == {"0": {"name": "Kick", "target_fx_track": 0}}
    preview = mix_session.restore(applied["checkpoint"], dry_run=True)
    assert {"channel": 0, "field": "fx_track", "before": 1, "after": 0} in preview["changes"]
    assert any(change["track"] == 1 and change["field"] == "name"
               for change in preview["changes"] if "track" in change)
    restored = mix_session.restore(applied["checkpoint"])
    assert restored["ok"] and restored["remaining"] == []
    assert client.tracks == before_tracks and client.channels == before_channels
    client.channels[0]["fx_track"] = 1
    assert mix_session.restore(legacy["name"])["ok"]
    assert client.channels[0]["fx_track"] == 1  # The old checkpoint had no channel data.


@pytest.mark.parametrize("toolsets, rollback_tool", [("all", "project_version_rollback"), ("compact", "fl_flp")])
def test_session_console_resource_is_csp_hardened(monkeypatch, toolsets, rollback_tool):
    monkeypatch.setenv("FLMCP_TOOLSETS", toolsets)

    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            result = await client.read_resource("ui://flmcp/session-console")
            (content,) = result.contents
            assert content.mime_type == "text/html;profile=mcp-app"
            html = content.text
            assert html.lstrip().lower().startswith("<!doctype html")
            assert "Content-Security-Policy" in html
            assert "default-src 'none'" in html
            assert rollback_tool in html
            meta = content.meta or {}
            assert meta.get("ui", {}).get("csp") == {"connectDomains": [], "resourceDomains": []}

    run(exercise)


def test_session_console_tool_offline(monkeypatch, tmp_path):
    from fl_studio_mcp.tools import meta as meta_mod

    class Offline:
        def is_connected(self):
            return False

        def call(self, *a, **k):
            raise ConnectionError("offline")

    monkeypatch.setattr(meta_mod, "get_client", lambda: Offline())
    flp = tmp_path / "Song.flp"

    async def exercise():
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_session_console", {"project_path": str(flp), "include_html": True})
            assert not res.is_error
            data = res.structured_content
            assert data["ok"] is True
            assert data["resource_uri"] == "ui://flmcp/session-console"
            assert data["bridge"]["connected"] is False
            assert data["project"]["name"] == "Song"
            assert data["tools"]["rollback"] == "project_version_rollback"
            assert "Content-Security-Policy" in data["html"]

    run(exercise)


_CONSOLE_STATE_HARNESS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const stateMatch = html.match(/<script type="application\/json" id="flmcp-initial-state">([\s\S]*?)<\/script>/);
const script = html.slice(html.lastIndexOf("<script>") + 8, html.lastIndexOf("</script>"));
const posted = [], elements = {}, listeners = [];
function makeEl(tag) {
  return {
    tag, className: "", textContent: "", title: "", value: "35", disabled: false, hidden: false,
    dataset: {}, style: {}, children: [], listeners: {},
    classList: { add() {}, remove() {} }, setAttribute() {},
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren() { this.children = []; },
    addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); },
  };
}
global.document = {
  body: makeEl("body"), documentElement: { scrollHeight: 400 },
  getElementById(id) {
    if (id === "flmcp-initial-state") return { textContent: stateMatch[1] };
    return elements[id] || (elements[id] = makeEl("div"));
  },
  createElement: makeEl, createElementNS: (_ns, tag) => makeEl(tag),
};
const parentObj = {
  postMessage(msg) {
    posted.push(msg);
    if (msg.id == null) return;
    const reply = { jsonrpc: "2.0", id: msg.id, result: { structuredContent: { ok: true } } };
    Promise.resolve().then(() => listeners.forEach(fn => fn({ source: parentObj, data: reply })));
  },
};
global.window = { parent: parentObj, addEventListener(ev, fn) { if (ev === "message") listeners.push(fn); } };
eval(script);
const tick = () => new Promise(r => setImmediate(() => setImmediate(r)));
const push = sc => listeners.forEach(fn => fn({ source: parentObj,
  data: { jsonrpc: "2.0", method: "ui/notifications/tool-result", params: { structuredContent: sc } } }));
const rows = () => elements["versions"].children;
const buttons = i => rows()[i].children.filter(c => c.tag === "button");
const calls = () => posted.filter(m => m.method === "tools/call").map(m => m.params);
(async () => {
  await tick();
  const out = {};
  out.rootDiffDisabled = buttons(0)[0].disabled;
  out.childDiffDisabled = buttons(1)[0].disabled;
  buttons(0)[0].listeners.click[0]();  // a disabled root Diff sends nothing
  await tick();
  out.callsAfterRootDiff = calls().length;

  // Arm Rollback, let a telemetry push rebuild the rows, then confirm on the NEW button.
  buttons(1)[1].listeners.click[0]();
  out.armedLabel = buttons(1)[1].textContent;
  push({ resource_uri: "ui://flmcp/session-console", meters: { lufs_integrated: -9 } });
  out.armedAfterPush = buttons(1)[1].textContent;
  buttons(1)[1].listeners.click[0]();
  await tick();
  out.rollbackCalls = calls().map(c => c.arguments.action);

  // Compact -> flat: the stale router actions must be dropped, not merged.
  push({ resource_uri: "ui://flmcp/session-console",
         tools: { refresh: "fl_session_console", diff: "project_version_diff",
                  rollback: "project_version_rollback", morph: "plugin_patch_morph",
                  checkpoint_rollback: "fl_rollback" }, tool_actions: {} });
  elements["refresh"].listeners.click[0]();
  await tick();
  out.flatRefresh = calls().slice(-1)[0];
  console.log(JSON.stringify(out));
  process.exit(0);
})();
"""


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="node not installed")
def test_session_console_root_diff_armed_state_and_flat_switch(tmp_path):
    import subprocess

    from fl_studio_mcp import session_console
    from fl_studio_mcp.tools.meta import console_tool_actions, console_tool_names

    html = session_console.build_console_html({
        "project": {"name": "Track", "path": "/tmp/Track.flp"},
        "versions": [{"id": "v0001", "parent": None, "label": "Start"},
                     {"id": "v0002", "parent": "v0001", "label": "Drop"}],
        "tools": console_tool_names(True),
        "tool_actions": console_tool_actions(True),
    })
    script = html.rsplit("<script>", 1)[1].split("</script>", 1)[0]
    (tmp_path / "console.js").write_text(script, encoding="utf-8")
    check = subprocess.run(["node", "--check", str(tmp_path / "console.js")], capture_output=True, text=True, timeout=60)
    assert check.returncode == 0, check.stderr

    page = tmp_path / "page.html"
    page.write_text(html, encoding="utf-8")
    harness = tmp_path / "harness.js"
    harness.write_text(_CONSOLE_STATE_HARNESS, encoding="utf-8")
    proc = subprocess.run(["node", str(harness), str(page)], capture_output=True, text=True,
                          timeout=15, encoding="utf-8")
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)

    assert out["rootDiffDisabled"] is True and out["childDiffDisabled"] is False
    assert out["callsAfterRootDiff"] == 0
    assert out["armedLabel"] == "Confirm?" and out["armedAfterPush"] == "Confirm?"
    # The confirm survived the re-render: rollback, then the quiet refresh that follows it.
    assert out["rollbackCalls"] == ["version_rollback", "session_console"]
    assert out["flatRefresh"] == {"name": "fl_session_console", "arguments": {"project_path": "/tmp/Track.flp"}}
