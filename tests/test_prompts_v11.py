"""v1.1 guided prompts and MCP prompt-argument completions, end to end against a real MCPServer."""
from __future__ import annotations

import pytest
from anyio import run
from mcp.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.types import PromptReference, ResourceTemplateReference

from fl_studio_mcp import prompts

ORIGINAL = {"make_beat", "write_chord_progression", "hum_to_melody", "flip_song_to_dnb", "mix_check",
            "project_overview", "version_safe_arrange", "master_to_reference"}
NEW = {"vocal_production", "build_kit_workflow", "arrange_from_reference", "first_run_setup"}
MP9 = {"match_reference_mix", "export_release_pack", "create_fl_script"}


def _server() -> MCPServer:
    mcp = MCPServer("prompts-test")
    prompts.register(mcp)
    return mcp


async def _render(client: Client, name: str, arguments: dict[str, str]) -> str:
    (message,) = (await client.get_prompt(name, arguments)).messages
    assert message.role == "user"
    text = message.content.text
    assert text.startswith("Start with fl_ping.")
    return text


def test_prompt_inventory_and_titles():
    async def exercise():
        async with Client(_server()) as client:
            listed = {p.name: p for p in (await client.list_prompts()).prompts}
            assert set(listed) == ORIGINAL | NEW | MP9
            assert len(listed) == 15
            titles = {name: listed[name].title for name in NEW}
            assert titles == {
                "vocal_production": "Vocal Production Pass",
                "build_kit_workflow": "Build a Custom Drum & 808 Kit",
                "arrange_from_reference": "Arrange Song from Reference",
                "first_run_setup": "Setup & Troubleshoot FL Studio",
            }
            required = {name: {a.name for a in listed[name].arguments or [] if a.required} for name in NEW}
            assert required == {"vocal_production": {"track"}, "build_kit_workflow": set(),
                                "arrange_from_reference": {"project_path"}, "first_run_setup": set()}
            for prompt in listed.values():
                assert prompt.title and prompt.description
                for arg in prompt.arguments or []:
                    assert arg.description, f"{prompt.name}.{arg.name} has no description"

    run(exercise)


def test_vocal_production_flow():
    async def exercise():
        async with Client(_server()) as client:
            text = await _render(client, "vocal_production", {"track": "Lead Vox"})
            order = ["project_memory_get", "mixer_all_tracks", "mixer_track_info(track=<int>)",
                     "mixer_vocal_chain(track=<int>", "dry_run=true", "confirmation",
                     "dry_run=false", "mixer_vocal_balance", "read-only measurement",
                     "mixer_set_volume_db", "mixer_listen", "project_memory_update"]
            positions = [text.index(step) for step in order]
            assert positions == sorted(positions)
            assert "Lead Vox" in text and "modern_pop" in text and "song is in" not in text
            assert "project_snapshot" in text
            assert "track='Lead Vox'" not in text
            keyed = await _render(client, "vocal_production", {"track": "3", "style": "rap", "key": "A minor"})
            assert "rap vocal production pass" in keyed and "A minor" in keyed
            assert "mixer_track_info(track=3)" in keyed
            assert "mixer_vocal_chain(track=3" in keyed and "vocal_track=3" in keyed

    run(exercise)


def test_build_kit_flow():
    async def exercise():
        async with Client(_server()) as client:
            text = await _render(client, "build_kit_workflow", {})
            order = ["project_memory_get", "audio_build_kit", "project_path=<saved .flp path>",
                     "preview WAV", "project_tx_preview", "approval",
                     "project_tx_commit with reopen=true", "live_fx_plan"]
            positions = [text.index(step) for step in order]
            assert positions == sorted(positions)
            assert "style='trap'" in text and "key=" not in text
            assert "Step 2's `audio_build_kit` result" in text
            assert "not from" in text and "project_tx_commit" in text

            keyed = await _render(client, "build_kit_workflow", {"style": "drill", "key": "F minor"})
            assert "style='drill', key='F minor'" in keyed and "tuned to F minor" in keyed

            song = r"C:\Music\Beat.flp"
            with_path = await _render(client, "build_kit_workflow", {"style": "trap", "project_path": song})
            assert song in with_path and f"project_path={song!r}" in with_path

    run(exercise)


def test_arrange_from_reference_flow():
    async def exercise():
        async with Client(_server()) as client:
            song = r"C:\Music\Song.flp"
            ref = r"C:\Music\Reference.wav"
            text = await _render(client, "arrange_from_reference", {"project_path": song, "reference_path": ref})
            order = ["audio_extract_structure", "project_arrange_song", "Session Console", "project_tx_preview",
                     "confirmation", "project_tx_commit with reopen=true"]
            positions = [text.index(step) for step in order]
            assert positions == sorted(positions)
            assert song in text and ref in text and "pop_standard" in text
            bare = await _render(client, "arrange_from_reference", {"project_path": song, "template": "dnb_roller"})
            assert "audio_extract_structure" not in bare
            assert "dnb_roller" in bare and "project_arrange_song" in bare

    run(exercise)


def test_first_run_setup_flow():
    async def exercise():
        async with Client(_server()) as client:
            text = await _render(client, "first_run_setup", {})
            header, body = text.split("\n\n", 1)
            for meta_tool in ("fl_setup", "fl_job_*", "fl_take_*", "fl_history", "fl_rollback", "fl_session_console"):
                assert meta_tool in header
            assert "fl_project(action='setup', args={'action': 'check'})" in header
            assert "fl_project(action='setup', args={'action': 'check'})" in body
            assert "fl_project(action='setup', args={'action': 'fix'})" in body
            order = ["fl_ping", "action='check'", "action='fix'", "Call fl_ping again", "capabilities", "[audio]"]
            positions = [body.index(step) for step in order]
            assert positions == sorted(positions)

    run(exercise)


# --- completions ---------------------------------------------------------------------------


def test_key_list_has_all_24_keys():
    assert len(prompts.KEYS) == len(set(prompts.KEYS)) == 24
    assert {"A minor", "C minor", "F minor", "F# minor", "C major"} <= set(prompts.KEYS)


@pytest.mark.parametrize(
    ("prompt", "argument", "value", "expected"),
    [
        ("make_beat", "genre", "", prompts.DRUM_GENRES),
        ("make_beat", "genre", "TR", ("trap", "dark_trap")),
        ("make_beat", "bpm", "1", ("120", "124", "128", "140", "150", "174")),
        ("make_beat", "bars", "", ("4", "8", "16", "32")),
        ("write_chord_progression", "mood", "", prompts.MOODS),
        ("write_chord_progression", "mood", "EU", ("euphoric",)),
        ("master_to_reference", "target_lufs", "-1", ("-14", "-11")),
        ("arrange_from_reference", "template", "", prompts.TEMPLATES),
        ("arrange_from_reference", "template", "club", ("house_club",)),
        ("vocal_production", "style", "r", ("rap_dry", "rock", "radio_podcast", "modern_pop", "airy_rnb", "aggressive_trap")),
        ("build_kit_workflow", "style", "", prompts.KIT_STYLES),
        ("build_kit_workflow", "key", "f# m", ("F# minor", "F# major")),
        ("build_kit_workflow", "project_path", "", ()),
        ("vocal_production", "track", "Lead", ()),
        ("arrange_from_reference", "project_path", "", ()),
    ],
)
def test_complete_prompt_argument(prompt, argument, value, expected):
    result = prompts.complete_prompt_argument(prompt, argument, value)
    assert tuple(result.values) == tuple(expected)[: prompts.MAX_COMPLETIONS]
    assert result.total == len(expected)
    assert result.has_more is (len(expected) > prompts.MAX_COMPLETIONS)


def test_style_completion_depends_on_prompt():
    vocal = prompts.complete_prompt_argument("vocal_production", "style", "").values
    kit = prompts.complete_prompt_argument("build_kit_workflow", "style", "").values
    assert "modern_pop" in vocal and "modern_pop" not in kit
    assert "dark_trap" in kit and "dark_trap" not in vocal


def test_completion_is_capped_and_prefix_first():
    keys = prompts.complete_prompt_argument("write_chord_progression", "key", "")
    assert len(keys.values) == prompts.MAX_COMPLETIONS
    assert keys.total == 24 and keys.has_more is True
    minor = prompts.complete_prompt_argument("write_chord_progression", "key", "minor")
    assert minor.total == 12 and minor.has_more is False
    # "c" prefix matches (C, C#) come before substring hits such as "Ab major"/"... minor".
    c = prompts.complete_prompt_argument("write_chord_progression", "key", "c").values
    assert c[:4] == ["C minor", "C# minor", "C major", "C# major"]


def test_completions_end_to_end():
    async def exercise():
        async with Client(_server()) as client:
            assert client.server_capabilities.completions is not None
            beat = PromptReference(type="ref/prompt", name="make_beat")
            result = await client.complete(beat, {"name": "genre", "value": "ho"})
            assert result.completion.values == ["house", "phonk"]
            assert result.completion.total == 2 and result.completion.has_more is False

            keys = await client.complete(PromptReference(type="ref/prompt", name="write_chord_progression"),
                                         {"name": "key", "value": ""})
            assert len(keys.completion.values) == 20 and keys.completion.has_more is True

            vocal = await client.complete(PromptReference(type="ref/prompt", name="vocal_production"),
                                          {"name": "style", "value": "MOD"}, {"track": "3"})
            assert vocal.completion.values == ["modern_pop"]

            lufs = await client.complete(PromptReference(type="ref/prompt", name="master_to_reference"),
                                         {"name": "target_lufs", "value": "-9"})
            assert lufs.completion.values == ["-9"]

            free = await client.complete(PromptReference(type="ref/prompt", name="flip_song_to_dnb"),
                                         {"name": "path", "value": "C:"})
            assert free.completion.values == []

            template = ResourceTemplateReference(type="ref/resource", uri="fl://channel/{index}")
            other = await client.complete(template, {"name": "index", "value": "1"})
            assert other.completion.values == []

    run(exercise)
