"""Wave MP8-3 tests: Blind Copilot 9.2+ Polish — Czech/UTF-8 VFX Simulation & Search 4.0 Ranking.

Covers:
1. [R8-UX-2 P2] Deterministic UTF-8 binary stdio IPC under `python -I` for Czech/Unicode
   `custom_name` & dialog controls in `fl_script_studio.py` (VFX + Piano Roll), plus
   surrogate/quoting sanitization.
2. [R8-UX-3a P1] Search 4.0 ranking fixes in `tools/_toolsets.py`:
   - Musical/motif/melody/audition variation queries -> `gen_compose_variations` #1
     (with `fl_availability == "offline_and_live"`), while plugin/synth/preset patch
     variation queries -> `plugin_variations` #1 (with `fl_availability == "live_fl_required"`).
   - FLP diff/compare queries -> `project_diff_flp` #1, while version/snapshot/history
     diff queries -> `project_version_diff` #1.
   - Zero regressions across prior Search 3.0/3.5/4.0 queries and `compact_schema_chars < 26_500`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import fl_script_studio as studio
from fl_studio_mcp import path_guard, session_console, variations
from fl_studio_mcp.server import build_app


@pytest.fixture(autouse=True)
def _isolate_env_and_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()
    yield
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()


# ---------------------------------------------------------------------------
# 1. [R8-UX-2 P2] Windows UTF-8 / Czech `custom_name` Simulation & Sanitization
# ---------------------------------------------------------------------------


UNICODE_CUSTOM_NAMES: tuple[str, ...] = (
    "Píseň_č1",
    "Příliš žluťoučký kůň úpěl ďábelské ódy",
    "音楽_アルペジオ—v2",
    "🔥_Arp_🎵",
    "Übung_Łódź_Café",
)


@pytest.mark.parametrize("custom_name", UNICODE_CUSTOM_NAMES)
def test_unicode_custom_name_vfx_and_pr_simulation_and_fst_roundtrip(
    custom_name: str,
    tmp_path: Path,
) -> None:
    # Keep worker code strictly ASCII so `python -I -c ...` never suffers Windows argv codepage issues.
    assert studio._SIM_WORKER_CODE.isascii()

    # 1) VFX script generation, AST audit, isolated `-I` simulation, and `.fst` install/extract
    for tpl_id in ("vfx_euclidean_arp", "vfx_sidechain_lfo"):
        gen_vfx = studio.generate_fl_script(tpl_id, custom_name=custom_name)
        assert gen_vfx["ok"] is True
        assert gen_vfx["name"] == custom_name
        assert gen_vfx["filename_suggestion"].endswith(".fst")

        val_vfx = studio.validate_fl_script(gen_vfx["code"], kind="vfx")
        assert val_vfx["ok"] is True, (tpl_id, custom_name, val_vfx)

        sim_vfx = studio.simulate_vfx_script(gen_vfx["code"])
        assert sim_vfx["ok"] is True, (tpl_id, custom_name, sim_vfx)
        assert sim_vfx["dialog_title"] == custom_name
        assert sim_vfx["emitted_count"] >= 1
        assert len(sim_vfx["dialog_controls"]) >= 3

    # Round-trip install for valid Unicode filename (`Píseň_č1.fst`, etc.)
    gen_one = studio.generate_fl_script("vfx_euclidean_arp", custom_name=custom_name)
    inst = studio.install_fl_script(
        gen_one["code"],
        name=gen_one["filename_suggestion"],
        kind="vfx",
        target_dir=tmp_path,
        overwrite=True,
        dry_run=False,
    )
    assert inst["ok"] is True and inst["installed"] is True
    extracted = studio.extract_vfx_fst_source(Path(inst["path"]).read_bytes())
    assert extracted == gen_one["code"]

    # 2) Piano Roll script generation, AST audit, and isolated `-I` simulation
    for tpl_id in ("pr_euclidean_rhythm", "pr_buildup_snare_roll"):
        gen_pr = studio.generate_fl_script(tpl_id, custom_name=custom_name)
        assert gen_pr["ok"] is True
        assert gen_pr["name"] == custom_name
        assert gen_pr["filename_suggestion"].endswith(".pyscript")

        val_pr = studio.validate_fl_script(gen_pr["code"], kind="piano_roll")
        assert val_pr["ok"] is True, (tpl_id, custom_name, val_pr)

        sim_pr = studio.simulate_piano_roll_script(gen_pr["code"])
        assert sim_pr["ok"] is True, (tpl_id, custom_name, sim_pr)
        assert sim_pr["dialog_title"] == custom_name
        assert sim_pr["output_count"] >= 1


def test_mcp_fl_plugins_and_fl_piano_roll_czech_script_generate_end_to_end(
    tmp_path: Path,
) -> None:
    """Reproduces the exact Round-8 blind copilot call with Czech `custom_name='Píseň_č1'`."""

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # 1) fl_plugins(action='script_generate', custom_name='Píseň_č1', simulate=True)
            res_vfx = await client.call_tool(
                "fl_plugins",
                {
                    "action": "script_generate",
                    "args": {
                        "template_id": "vfx_euclidean_arp",
                        "custom_name": "Píseň_č1",
                        "simulate": True,
                    },
                },
            )
            assert not res_vfx.is_error, res_vfx.content[0].text
            data_vfx = res_vfx.structured_content
            assert data_vfx["ok"] is True
            assert data_vfx["name"] == "Píseň_č1"
            assert data_vfx["filename_suggestion"] == "Píseň_č1.fst"
            assert data_vfx["validation"]["ok"] is True
            assert data_vfx["simulation"]["ok"] is True
            assert data_vfx["simulation"]["dialog_title"] == "Píseň_č1"
            assert data_vfx["simulation"]["emitted_count"] >= 1

            # 2) fl_plugins(action='vfx_script_generate', ...) alias also succeeds cleanly
            res_alias = await client.call_tool(
                "fl_plugins",
                {
                    "action": "vfx_script_generate",
                    "args": {
                        "template_id": "vfx_sidechain_lfo",
                        "custom_name": "Píseň_č1",
                        "simulate": True,
                    },
                },
            )
            assert not res_alias.is_error, res_alias.content[0].text
            data_alias = res_alias.structured_content
            assert data_alias["ok"] is True
            assert data_alias["simulation"]["ok"] is True
            assert data_alias["simulation"]["dialog_title"] == "Píseň_č1"

            # 3) fl_piano_roll(action='script_generate', ...) with Czech custom_name succeeds
            res_pr = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "script_generate",
                    "args": {
                        "template_id": "pr_euclidean_rhythm",
                        "custom_name": "Píseň_č1",
                        "simulate": True,
                    },
                },
            )
            assert not res_pr.is_error, res_pr.content[0].text
            data_pr = res_pr.structured_content
            assert data_pr["ok"] is True
            assert data_pr["filename_suggestion"] == "Píseň_č1.pyscript"
            assert data_pr["simulation"]["ok"] is True
            assert data_pr["simulation"]["dialog_title"] == "Píseň_č1"

            # 4) Install the Czech-named VFX `.fst` through fl_plugins and verify bytes
            inst = await client.call_tool(
                "fl_plugins",
                {
                    "action": "script_install",
                    "args": {
                        "name": "Píseň_č1",
                        "template_id": "vfx_euclidean_arp",
                        "target_dir": str(tmp_path),
                        "dry_run": False,
                    },
                },
            )
            assert not inst.is_error, inst.content[0].text
            idata = inst.structured_content
            assert idata["ok"] is True and idata["installed"] is True
            assert idata["filename"] == "Píseň_č1.fst"
            assert Path(idata["path"]).is_file()

    run(exercise)


def test_custom_unicode_dialog_controls_and_surrogate_sanitization() -> None:
    # 1) Custom VFX script with Czech/Japanese/emoji dialog labels & text overrides round-trips cleanly
    custom_vfx = (
        'import flvfx as vfx\n'
        'def createDialog():\n'
        '    form = vfx.ScriptDialog("Píseň_č1 — 音楽 🎵", "Český popis řady")\n'
        '    form.addInputText("Název_č1", "Výchozí_ň")\n'
        '    return form\n'
        'def onTriggerVoice(v):\n'
        '    out = vfx.Voice(v)\n'
        '    out.trigger()\n'
    )
    sim_custom = studio.simulate_vfx_script(
        custom_vfx,
        form_values={"Název_č1": "Řeřicha_ů — 🎵"},
        ticks=4,
    )
    assert sim_custom["ok"] is True, sim_custom
    assert sim_custom["dialog_title"] == "Píseň_č1 — 音楽 🎵"
    assert sim_custom["dialog_controls"][0]["name"] == "Název_č1"
    assert sim_custom["dialog_controls"][0]["default"] == "Výchozí_ň"
    assert sim_custom["dialog_controls"][0]["value"] == "Řeřicha_ů — 🎵"

    # 2) Unsafe custom_name characters (lone surrogates, quotes, backslashes, bidi, controls) are stripped
    for tricky in (
        "Píseň\udc88_č1",
        'My "Quoted" \\ Arp',
        '"""Triple"""\nLine2\x00',
        "Spoof\u202eArp\x7f",
    ):
        gen = studio.generate_fl_script("vfx_euclidean_arp", custom_name=tricky)
        assert gen["ok"] is True
        assert not any(0xD800 <= ord(c) <= 0xDFFF for c in gen["code"])
        assert studio.validate_fl_script(gen["code"], kind="vfx")["ok"] is True
        sim = studio.simulate_vfx_script(gen["code"])
        assert sim["ok"] is True, (tricky, sim)

    # 3) Raw lone surrogate inside custom `code` is rejected cleanly without uncaught UnicodeEncodeError
    bad_surrogate_code = 'import flvfx as vfx\n# ' + chr(0xDC88) + '\ndef onTick():\n    pass\n'
    val_bad = studio.validate_fl_script(bad_surrogate_code, kind="vfx")
    assert val_bad["ok"] is False
    assert any("surrogate" in err.lower() for err in val_bad["errors"])

    sim_bad = studio.simulate_vfx_script(bad_surrogate_code)
    assert sim_bad["ok"] is False

    with pytest.raises(ValueError, match="surrogate"):
        studio.build_vfx_fst_bytes(bad_surrogate_code)


# ---------------------------------------------------------------------------
# 2. [R8-UX-3a P1] Search 4.0 Ranking Fixes & FL Runtime Availability Clarity
# ---------------------------------------------------------------------------


MUSICAL_VARIATION_QUERIES: tuple[str, ...] = (
    "variations audition",
    "variation audition motif",
    "audition variations",
    "motif variations",
    "melody variations",
    "musical variations",
    "compose variations",
    "chord variations",
    "drum variations",
    "bassline variations",
    "audition melody motif variations offline",
)

PLUGIN_VARIATION_QUERIES: tuple[str, ...] = (
    "plugin patch variations",
    "synth patch variations",
    "preset variations",
    "plugin variations",
    "serum patch variations",
    "plugin variations audition",
)

FLP_DIFF_QUERIES: tuple[str, ...] = (
    "FLP diff",
    "diff flp",
    "diff two flp files",
    "compare two flp files",
    "compare flp files",
    "flp compare",
    "diff two projects",
    "flp_diff",
)

VERSION_DIFF_QUERIES: tuple[str, ...] = (
    "version diff",
    "snapshot diff",
    "history diff",
    "compare project versions",
    "diff versions",
    "diff flp versions",
)


def test_search_40_variations_ranking_and_fl_availability_clarity() -> None:
    async def exercise() -> None:
        async with Client(build_app()) as client:
            async def search(query: str, limit: int = 5) -> list[dict[str, Any]]:
                res = await client.call_tool("fl_search_tools", {"query": query, "limit": limit})
                assert not res.is_error, res.content[0].text
                return res.structured_content["tools"]

            # 1) Musical/motif/melody/audition variation queries rank gen_compose_variations #1
            for q in MUSICAL_VARIATION_QUERIES:
                rows = await search(q)
                names = [r["name"] for r in rows]
                assert names and names[0] == "gen_compose_variations", f"{q!r} -> {names}"

            # 2) Plugin/synth/preset patch variation queries rank plugin_variations #1
            for q in PLUGIN_VARIATION_QUERIES:
                rows = await search(q)
                names = [r["name"] for r in rows]
                assert names and names[0] == "plugin_variations", f"{q!r} -> {names}"

            # 3) Morph synth patch continues to rank plugin_patch_morph #1
            morph_rows = await search("morph synth patch")
            assert morph_rows[0]["name"] == "plugin_patch_morph"

            # 4) availability / fl_availability / call_now clearly distinguish offline_and_live vs live_fl_required
            var_rows = await search("variations audition", limit=4)
            by_name = {r["name"]: r for r in var_rows}
            assert "gen_compose_variations" in by_name and "plugin_variations" in by_name

            gen_row = by_name["gen_compose_variations"]
            assert gen_row["availability"] == "via_router"
            assert gen_row["fl_availability"] == "offline_and_live"
            assert gen_row["call_now"] == "fl_compose(action='compose_variations', args={...})"

            plug_row = by_name["plugin_variations"]
            assert plug_row["availability"] == "via_router"
            assert plug_row["fl_availability"] == "live_fl_required"
            assert plug_row["call_now"] == "fl_plugins(action='variations', args={...})"

            # Also verify representative offline_only, offline_and_live, and live_fl_required classifications
            render_row = (await search("project_render", limit=1))[0]
            assert render_row["name"] == "project_render"
            assert render_row["fl_availability"] == "offline_only"

            diff_row = (await search("project_diff_flp", limit=1))[0]
            assert diff_row["name"] == "project_diff_flp"
            assert diff_row["fl_availability"] == "offline_and_live"

            tempo_row = (await search("transport_set_tempo", limit=1))[0]
            assert tempo_row["name"] == "transport_set_tempo"
            assert tempo_row["fl_availability"] == "live_fl_required"

    run(exercise)


def test_search_40_flp_diff_vs_version_diff_ranking() -> None:
    async def exercise() -> None:
        async with Client(build_app()) as client:
            async def search_names(query: str, limit: int = 5) -> list[str]:
                res = await client.call_tool("fl_search_tools", {"query": query, "limit": limit})
                assert not res.is_error, res.content[0].text
                return [r["name"] for r in res.structured_content["tools"]]

            for q in FLP_DIFF_QUERIES:
                names = await search_names(q)
                assert names and names[0] == "project_diff_flp", f"{q!r} -> {names}"

            for q in VERSION_DIFF_QUERIES:
                names = await search_names(q)
                assert names and names[0] == "project_version_diff", f"{q!r} -> {names}"

            # Unrelated diff/compare domains stay intact
            assert (await search_names("mix checkpoint diff"))[0] == "mix_checkpoint_diff"
            assert (await search_names("compare mix to reference"))[0] == "audio_compare_reference"

    run(exercise)


def test_compact_schema_budget_and_all_prior_search_benchmarks_pass() -> None:
    from test_mp6_copilot_ux_search_router import SEARCH_40_CASES
    from test_producer_ux_discovery import PRODUCER_BENCHMARK_50
    from test_search_and_ux_v21 import MULTI_WORD_TYPO_CASES, ROUND2_SEARCH_CASES

    async def exercise() -> None:
        async with Client(build_app()) as client:
            tools = (await client.list_tools()).tools
            assert len(tools) == 15
            dumped = [t.model_dump(mode="json", exclude_none=True) for t in tools]
            schema_chars = len(json.dumps(dumped))
            wire_chars = len(json.dumps(dumped, separators=(",", ":")))
            assert schema_chars < 26_500, f"compact_schema_chars={schema_chars}"
            assert wire_chars < 26_000, f"compact_wire_chars={wire_chars}"

            for _persona, query, expected in PRODUCER_BENCHMARK_50:
                hits = (await client.call_tool("fl_search_tools", {"query": query})).structured_content["tools"]
                names = [h["name"] for h in hits]
                assert any(n in expected for n in names[:3]), f"50-bench miss {query!r}: {names[:3]}"

            for query, expected in (*MULTI_WORD_TYPO_CASES, *ROUND2_SEARCH_CASES, *SEARCH_40_CASES):
                hits = (await client.call_tool("fl_search_tools", {"query": query})).structured_content["tools"]
                names = [h["name"] for h in hits]
                assert names and names[0] in expected, f"Top-1 miss {query!r}: {names[:3]} vs {expected}"

    run(exercise)
