"""Wave MP9-3 verification suite:

1. Creator Prompts 2.0 (`prompts.py`):
   - Sync all 13 canonical genres/styles and 12 arrangement templates (0 stale fallbacks).
   - 3 new Studio prompts (`match_reference_mix`, `export_release_pack`, `create_fl_script`)
     with complete `Field(description=...)` metadata and `_PER_PROMPT` autocomplete.
   - All 12 existing prompts remain 100% backwards compatible.
2. `flmcp doctor` Welcome-Modal Detection (`cli.py`):
   - Detects FL Studio's modal "Welcome to FL Studio" dialog for returning users whenever
     FL is running and the bridge is offline (absent, stopped, stale heartbeat, or macOS
     unverified virtual source), without false-firing when ping succeeds or FL is closed.
3. Slide-Safe `sparse` / `legato` / `push` / `laid_back` Treatments (`variations.py`):
   - 0 orphaned FL native slide notes across all treatments, including all 6 `bass_locked`
     treatments (`count=6`) on `dark_trap`, `uk_drill`, `trap`, and `phonk`.
4. Standalone `chord_notes("F13", octave=3, voicing="quartal")` (`music_theory.py`):
   - Clash-free ordering keeping `13` (`D5`) cleanly above `b7` (`Eb4`) with 0 semitone rubs
     and 0 minor-9th clashes against `b7`.
5. Passthrough Alias Advertising in Compact `help` (`tools/_compact.py`):
   - `fl_plugins(action='help')` and `fl_project(action='help')` advertise active
     `passthrough_aliases`, strictly respect `FLMCP_DISABLE_TOOLS` & runtime toggles, and
     add 0 chars to the top-level MCP tool schema (`compact_schema_chars < 26_500`).
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from anyio import run
from mcp.client import Client
from mcp.types import PromptReference

from fl_studio_mcp import (
    cli,
    compose_context,
    fl_windows,
    flp_builder,
    kit_builder,
    music_theory,
    prompts,
    session_console,
    song_arranger,
    variations,
)
from fl_studio_mcp.server import build_app

HAS_DSP = all(importlib.util.find_spec(p) is not None for p in ("numpy", "scipy", "soundfile"))
needs_dsp = pytest.mark.skipif(not HAS_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")


@pytest.fixture(autouse=True)
def _isolate_env_and_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()
    yield
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()


def _assert_zero_orphaned_slides(notes: list[dict[str, Any]], label: str = "") -> None:
    carriers = [n for n in notes if not n.get("slide")]
    slides = [n for n in notes if n.get("slide")]
    for sl in slides:
        s0 = float(sl["time_bars"])
        s1 = s0 + float(sl["duration_bars"])
        s_col = int(sl.get("color", 0))
        covered = any(
            int(c.get("color", 0)) == s_col
            and float(c["time_bars"]) - 1e-4 <= s0 < float(c["time_bars"]) + float(c["duration_bars"]) - 1e-4
            and s1 <= float(c["time_bars"]) + float(c["duration_bars"]) + 1e-4
            for c in carriers
        )
        assert covered, f"{label}: orphaned slide {sl} among carriers={carriers}"


# ---------------------------------------------------------------------------
# 1. Creator Prompts 2.0 (`src/fl_studio_mcp/prompts.py`)
# ---------------------------------------------------------------------------


def test_prompts_20_inventory_15_prompts_and_schema_descriptions() -> None:
    expected_original = {
        "make_beat",
        "write_chord_progression",
        "hum_to_melody",
        "flip_song_to_dnb",
        "mix_check",
        "project_overview",
        "version_safe_arrange",
        "master_to_reference",
        "vocal_production",
        "build_kit_workflow",
        "arrange_from_reference",
        "first_run_setup",
    }
    expected_new = {
        "match_reference_mix",
        "export_release_pack",
        "create_fl_script",
    }

    async def exercise() -> None:
        async with Client(build_app()) as client:
            listed = {p.name: p for p in (await client.list_prompts()).prompts}
            assert set(listed) == expected_original | expected_new
            assert len(listed) == 15

            for p in listed.values():
                assert p.title and p.title.strip(), f"{p.name} missing title"
                assert p.description and p.description.strip(), f"{p.name} missing description"
                for arg in p.arguments or []:
                    assert arg.description and arg.description.strip(), (
                        f"prompt {p.name}.{arg.name} missing Field(description=...)"
                    )

            required = {
                name: {a.name for a in listed[name].arguments or [] if a.required}
                for name in expected_new
            }
            assert required == {
                "match_reference_mix": {"reference_path"},
                "export_release_pack": {"flp_path", "output_dir"},
                "create_fl_script": {"goal"},
            }

    run(exercise)


def test_prompts_20_all_13_genres_templates_and_zero_stale_fallbacks() -> None:
    canonical_13 = set(flp_builder.SKETCH_STYLES)
    assert len(canonical_13) == 13
    assert prompts._SKETCH_STYLES == frozenset(canonical_13)

    # Every canonical 13 style maps strictly to itself
    for style in flp_builder.SKETCH_STYLES:
        assert prompts._sketch_style_for_genre(style) == style

    # Modern genres and aliases map cleanly with ZERO stale "house" / "boom_bap" fallbacks
    expected_modern_mappings = {
        "afrobeats": "afrobeats",
        "afrobeat": "afrobeats",
        "afro": "afrobeats",
        "uk_garage": "uk_garage",
        "garage": "uk_garage",
        "2step": "uk_garage",
        "2-step": "uk_garage",
        "ukg": "uk_garage",
        "techno": "melodic_techno",
        "melodic_techno": "melodic_techno",
        "afterlife": "melodic_techno",
        "rnb": "rnb_neosoul",
        "r&b": "rnb_neosoul",
        "neosoul": "rnb_neosoul",
        "neo-soul": "rnb_neosoul",
        "rnb_neosoul": "rnb_neosoul",
        "amapiano": "amapiano",
        "piano_house": "amapiano",
        "phonk": "phonk",
        "drift_phonk": "phonk",
        "drift-phonk": "phonk",
        "memphis": "phonk",
    }
    for raw, want in expected_modern_mappings.items():
        got = prompts._sketch_style_for_genre(raw)
        assert got == want, f"_sketch_style_for_genre({raw!r}) = {got!r}, expected {want!r}"

    # Autocomplete constants cover all 13 genres, all kit styles, and all 12 arrangement templates
    assert canonical_13 <= set(prompts.DRUM_GENRES)
    assert len(prompts.DRUM_GENRES) <= prompts.MAX_COMPLETIONS
    assert canonical_13 <= set(prompts.KIT_STYLES)
    assert set(prompts.KIT_STYLES) == set(kit_builder.KIT_STYLES)
    assert len(prompts.KIT_STYLES) <= prompts.MAX_COMPLETIONS
    assert set(prompts.TEMPLATES) == set(song_arranger.ALL_ARRANGEMENT_TEMPLATES)
    assert len(prompts.TEMPLATES) == 12

    # End-to-end make_beat emits the exact canonical flp_sketch_beat style for all 13 genres
    style_re = re.compile(r'"style":\s*[\'"]([a-z0-9_]+)[\'"]')

    async def exercise() -> None:
        async with Client(build_app()) as client:
            for genre in flp_builder.SKETCH_STYLES:
                text = (
                    await client.get_prompt("make_beat", {"genre": genre, "bpm": "120", "bars": "8"})
                ).messages[0].content.text
                m = style_re.search(text)
                assert m is not None and m.group(1) == genre, f"make_beat({genre!r}) -> {m}"

    run(exercise)


def test_prompts_20_new_studio_prompts_render_and_completions() -> None:
    async def exercise() -> None:
        async with Client(build_app()) as client:
            # 1. match_reference_mix (live loopback AND offline .flp)
            ref = r"C:\Refs\TopTrack.wav"
            live_txt = (
                await client.get_prompt("match_reference_mix", {"reference_path": ref})
            ).messages[0].content.text
            assert live_txt.startswith("Start with fl_ping.")
            for token in (
                ref,
                'fl_mixer(action="match_reference"',
                "spotify",
                "dry_run=True",
                "fit_eq2_master",
                "set_eq_band",
                "session_console",
                "checkpoint_save",
                "checkpoint_restore",
            ):
                assert token in live_txt, f"match_reference_mix live missing {token!r}"

            flp = r"C:\Beats\NightDrive.flp"
            off_txt = (
                await client.get_prompt(
                    "match_reference_mix",
                    {"reference_path": ref, "platform": "club", "project_path": flp},
                )
            ).messages[0].content.text
            assert flp in off_txt and '"flp_path":' in off_txt and "club" in off_txt

            # 2. export_release_pack (fast, fl, none)
            out_dir = r"C:\Deliveries\NightDrive"
            fast_txt = (
                await client.get_prompt(
                    "export_release_pack",
                    {"flp_path": flp, "output_dir": out_dir, "platform": "apple_music"},
                )
            ).messages[0].content.text
            assert fast_txt.startswith("Start with fl_ping.")
            for token in (
                flp,
                out_dir,
                'fl_flp(action="delivery_pack"',
                '"dry_run": true',
                '"dry_run": false',
                "Master WAV",
                "Stems ZIP",
                "Type-1",
                "BS.1770",
                'stems_renderer="fl"',
                "apple_music",
            ):
                assert token in fast_txt, f"export_release_pack fast missing {token!r}"

            fl_txt = (
                await client.get_prompt(
                    "export_release_pack",
                    {"flp_path": flp, "output_dir": out_dir, "stems_mode": "fl"},
                )
            ).messages[0].content.text
            assert '"stems_renderer": "fl"' in fl_txt and '"renderer": "fl"' in fl_txt

            none_txt = (
                await client.get_prompt(
                    "export_release_pack",
                    {"flp_path": flp, "output_dir": out_dir, "stems_mode": "none"},
                )
            ).messages[0].content.text
            assert '"include_stems": false' in none_txt and 'stems_renderer="fl"' in none_txt

            # 3. create_fl_script (vfx and piano_roll)
            vfx_txt = (
                await client.get_prompt(
                    "create_fl_script",
                    {"goal": "Euclidean polyrhythm arpeggiator", "kind": "vfx"},
                )
            ).messages[0].content.text
            assert vfx_txt.startswith("Start with fl_ping.")
            for token in (
                "Euclidean polyrhythm arpeggiator",
                'fl_piano_roll(action="script_list"',
                'fl_plugins(action="script_list"',
                'action="script_generate"',
                '"simulate": true',
                'action="script_install"',
                '"dry_run": true',
                ".fst",
            ):
                assert token in vfx_txt, f"create_fl_script vfx missing {token!r}"

            pr_txt = (
                await client.get_prompt(
                    "create_fl_script",
                    {"goal": "808 bass glide generator", "kind": "piano_roll"},
                )
            ).messages[0].content.text
            assert "'piano_roll'" in pr_txt and ".pyscript" in pr_txt

            # 4. Autocomplete for all 3 new prompts + updated genres/templates
            c_plat = await client.complete(
                PromptReference(type="ref/prompt", name="match_reference_mix"),
                {"name": "platform", "value": ""},
            )
            assert tuple(c_plat.completion.values) == prompts.PLATFORMS

            c_stems = await client.complete(
                PromptReference(type="ref/prompt", name="export_release_pack"),
                {"name": "stems_mode", "value": ""},
            )
            assert tuple(c_stems.completion.values) == prompts.STEMS_MODES

            c_kind = await client.complete(
                PromptReference(type="ref/prompt", name="create_fl_script"),
                {"name": "kind", "value": ""},
            )
            assert tuple(c_kind.completion.values) == ("vfx", "piano_roll")

            c_genre = await client.complete(
                PromptReference(type="ref/prompt", name="make_beat"),
                {"name": "genre", "value": ""},
            )
            assert {"amapiano", "afrobeats", "uk_garage", "melodic_techno", "rnb_neosoul", "phonk"} <= set(
                c_genre.completion.values
            )

            c_tpl = await client.complete(
                PromptReference(type="ref/prompt", name="arrange_from_reference"),
                {"name": "template", "value": ""},
            )
            assert {"amapiano", "afrobeats", "uk_garage", "melodic_techno", "rnb_neosoul", "phonk"} <= set(
                c_tpl.completion.values
            )

            # Free-text / path arguments return empty completions
            c_goal = await client.complete(
                PromptReference(type="ref/prompt", name="create_fl_script"),
                {"name": "goal", "value": "arp"},
            )
            assert c_goal.completion.values == []

    run(exercise)


# ---------------------------------------------------------------------------
# 2. `flmcp doctor` Welcome-Modal Detection for Returning Users (`cli.py`)
# ---------------------------------------------------------------------------


class _StubBridge:
    def __init__(self, result: dict[str, Any] | None = None, error: Exception | None = None, **_kw: Any) -> None:
        self._result = result
        self._error = error

    def ping(self) -> dict[str, Any]:
        if self._error is not None:
            raise self._error
        return self._result or {}

    def close(self) -> None:
        pass


@pytest.mark.parametrize("hb_mode", ["absent", "stopped", "stale", "macos_virtual_unverified"])
def test_doctor_detects_welcome_modal_for_returning_users_across_offline_states(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hb_mode: str,
) -> None:
    from fl_studio_mcp import bridge_client

    bdir = tmp_path / "FL Studio" / "Settings" / "Hardware" / "fLMCP Bridge"
    prdir = tmp_path / "FL Studio" / "Settings" / "Piano roll scripts"
    bdir.mkdir(parents=True)
    prdir.mkdir(parents=True)
    bundled = cli.bundled_bridge_dir()
    (bdir / cli.BRIDGE_SCRIPT).write_bytes((bundled / cli.BRIDGE_SCRIPT).read_bytes())
    (prdir / cli.PIANO_ROLL_SCRIPT).write_bytes((bundled / "piano_roll" / cli.PIANO_ROLL_SCRIPT).read_bytes())

    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(bdir))
    monkeypatch.setattr(cli, "_doctor_v1_features", lambda: None)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 1)

    if hb_mode == "macos_virtual_unverified":
        monkeypatch.setenv("FLMCP_MAC_REG_XML", str(tmp_path / "reg.xml"))
        monkeypatch.setenv("FLMCP_MIDI_PORT", "virtual")
        monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="darwin", version=sys.version))
        monkeypatch.setattr(cli, "midi_output_names", lambda: [])
        monkeypatch.setattr(cli, "virtual_wake_available", lambda: True)
        monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [])
        (bdir / "mcp_heartbeat.json").write_text(
            json.dumps({"ts": time.time() - 3600, "protocol": cli.PROTOCOL, "bridge_version": cli.__version__, "midi_wakes": 1}),
            encoding="utf-8",
        )
    else:
        monkeypatch.delenv("FLMCP_MIDI_PORT", raising=False)
        monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="win32", version=sys.version))
        monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
        monkeypatch.setattr(
            cli,
            "fl_midi_inputs",
            lambda: [{"fl": "FL Studio 26", "port": "fLMCP", "Type": "-3", "ScriptFolder": "fLMCP Bridge", "Enabled": "1"}],
        )
        if hb_mode == "stopped":
            (bdir / "mcp_heartbeat.json").write_text(json.dumps({"ts": 0}), encoding="utf-8")
        elif hb_mode == "stale":
            (bdir / "mcp_heartbeat.json").write_text(
                json.dumps({"ts": time.time() - 3600, "fl_version": "26.1.7", "api_version": 45}),
                encoding="utf-8",
            )
            monkeypatch.setattr(
                bridge_client,
                "BridgeClient",
                lambda **kw: _StubBridge(error=TimeoutError("bridge timed out")),
            )

    welcome_calls: list[dict[str, Any]] = []

    def fake_welcome(**kw: Any) -> bool:
        welcome_calls.append(kw)
        return True

    monkeypatch.setattr(fl_windows, "fl_welcome_wizard_open", fake_welcome)

    rc = cli.cmd_doctor(SimpleNamespace(fix=False, self_test=False, audio=False))
    assert rc == 1
    out = capsys.readouterr().out
    assert welcome_calls == [{"bridge_offline": True}]
    assert (
        "FL Studio's 'Welcome to FL Studio' startup modal is open — "
        "press Esc or open a project so MIDI controller scripts initialize."
    ) in out


def test_doctor_skips_welcome_modal_check_when_online_or_fl_not_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fl_studio_mcp import bridge_client

    bdir = tmp_path / "FL Studio" / "Settings" / "Hardware" / "fLMCP Bridge"
    prdir = tmp_path / "FL Studio" / "Settings" / "Piano roll scripts"
    bdir.mkdir(parents=True)
    prdir.mkdir(parents=True)
    bundled = cli.bundled_bridge_dir()
    (bdir / cli.BRIDGE_SCRIPT).write_bytes((bundled / cli.BRIDGE_SCRIPT).read_bytes())
    (prdir / cli.PIANO_ROLL_SCRIPT).write_bytes((bundled / "piano_roll" / cli.PIANO_ROLL_SCRIPT).read_bytes())
    (bdir / "mcp_heartbeat.json").write_text(
        json.dumps({"ts": time.time() - 600, "fl_version": "26.1.7", "api_version": 45}),
        encoding="utf-8",
    )

    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(bdir))
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="win32", version=sys.version))
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
    monkeypatch.setattr(
        cli,
        "fl_midi_inputs",
        lambda: [{"fl": "FL Studio 26", "port": "fLMCP", "Type": "-3", "ScriptFolder": "fLMCP Bridge", "Enabled": "1"}],
    )
    monkeypatch.setattr(cli, "_doctor_v1_features", lambda: None)

    called: list[bool] = []
    monkeypatch.setattr(fl_windows, "fl_welcome_wizard_open", lambda **_kw: (called.append(True) or True))

    # Case 1: FL running AND ping succeeds -> welcome modal check must NOT run
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(
        bridge_client,
        "BridgeClient",
        lambda **kw: _StubBridge(result={"bridge_version": cli.__version__}),
    )
    assert cli.cmd_doctor(SimpleNamespace(fix=False, self_test=False, audio=False)) == 0
    out_ok = capsys.readouterr().out
    assert called == []
    assert "Welcome to FL Studio" not in out_ok

    # Case 2: FL not running AND ping fails -> welcome modal check must NOT run
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(
        bridge_client,
        "BridgeClient",
        lambda **kw: _StubBridge(error=RuntimeError("offline")),
    )
    assert cli.cmd_doctor(SimpleNamespace(fix=False, self_test=False, audio=False)) == 1
    out_closed = capsys.readouterr().out
    assert called == []
    assert "Welcome to FL Studio" not in out_closed


# ---------------------------------------------------------------------------
# 3. Slide-Safe `sparse` / `legato` / `push` / `laid_back` (`variations.py`)
# ---------------------------------------------------------------------------


def test_slide_safe_sparse_keeps_carrier_slide_pair_and_thins_plain_offbeats() -> None:
    notes = [
        # Carrier 0 (downbeat): kept
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.25, "velocity": 0.9, "color": 0},
        # Carrier 1 (odd off-beat, NO slide): should be dropped by sparse
        {"midi": 36, "time_bars": 0.25, "duration_bars": 0.25, "velocity": 0.85, "color": 0},
        # Carrier 2 (even off-beat, NO slide): kept
        {"midi": 36, "time_bars": 0.50, "duration_bars": 0.25, "velocity": 0.85, "color": 0},
        # Carrier 3 (odd off-beat WITH overlapping FL slide): MUST be kept with its slide!
        {"midi": 36, "time_bars": 0.75, "duration_bars": 0.24, "velocity": 0.9, "color": 0},
        {"midi": 48, "time_bars": 0.90, "duration_bars": 0.08, "velocity": 0.85, "slide": True, "color": 0},
    ]
    treated = variations._treat(notes, "sparse", random.Random(7), bars=1)
    carriers = [n for n in treated if not n.get("slide")]
    slides = [n for n in treated if n.get("slide")]
    assert [c["time_bars"] for c in carriers] == [0.0, 0.50, 0.75]
    assert len(slides) == 1 and slides[0]["time_bars"] == pytest.approx(0.90)
    _assert_zero_orphaned_slides(treated, "sparse")


def test_slide_safe_legato_extends_carriers_without_stretching_slides_past_carrier_end() -> None:
    notes = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.25, "velocity": 0.9, "color": 0},
        {"midi": 36, "time_bars": 0.75, "duration_bars": 0.245, "velocity": 0.9, "color": 0},
        {"midi": 48, "time_bars": 0.941, "duration_bars": 0.054, "velocity": 0.85, "slide": True, "color": 0},
    ]
    treated = variations._treat(notes, "legato", random.Random(7), bars=1)
    carriers = [n for n in treated if not n.get("slide")]
    slides = [n for n in treated if n.get("slide")]
    assert len(carriers) == 2 and len(slides) == 1
    assert carriers[0]["duration_bars"] == pytest.approx(0.75)
    assert carriers[1]["duration_bars"] == pytest.approx(0.25)  # extends cleanly to bar end 1.0
    assert slides[0]["duration_bars"] == pytest.approx(0.054)  # slide NOT stretched past carrier
    assert slides[0]["time_bars"] + slides[0]["duration_bars"] <= carriers[1]["time_bars"] + carriers[1]["duration_bars"] + 1e-6
    _assert_zero_orphaned_slides(treated, "legato")


@pytest.mark.parametrize(("treatment", "expected_delta"), [("push", -1 / 16), ("laid_back", 1 / 16)])
def test_slide_safe_push_and_laid_back_shift_slides_with_their_carriers(
    treatment: str,
    expected_delta: float,
) -> None:
    notes = [
        # Downbeat carrier + slide -> must NOT shift
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.35, "velocity": 0.9, "color": 0},
        {"midi": 43, "time_bars": 0.20, "duration_bars": 0.10, "velocity": 0.85, "slide": True, "color": 0},
        # Beat-3 carrier (0.50) + slide (0.70) -> BOTH must shift by exact expected_delta!
        {"midi": 36, "time_bars": 0.50, "duration_bars": 0.35, "velocity": 0.9, "color": 0},
        {"midi": 48, "time_bars": 0.70, "duration_bars": 0.10, "velocity": 0.85, "slide": True, "color": 0},
    ]
    treated = variations._treat(notes, treatment, random.Random(11), bars=1)
    carriers = [n for n in treated if not n.get("slide")]
    slides = [n for n in treated if n.get("slide")]
    assert len(carriers) == 2 and len(slides) == 2

    # Downbeat pair untouched
    assert carriers[0]["time_bars"] == pytest.approx(0.0)
    assert slides[0]["time_bars"] == pytest.approx(0.20)

    # Off-downbeat pair shifted identically
    assert carriers[1]["time_bars"] == pytest.approx(0.50 + expected_delta)
    assert slides[1]["time_bars"] == pytest.approx(0.70 + expected_delta)
    _assert_zero_orphaned_slides(treated, treatment)


@needs_dsp
@pytest.mark.parametrize("style", ("dark_trap", "uk_drill", "trap", "phonk"))
def test_all_6_bass_locked_treatments_have_zero_orphaned_slides_across_genres(
    tmp_path: Path,
    style: str,
) -> None:
    flp = tmp_path / f"{style}_slides.flp"
    flp_builder.sketch_beat_flp(
        flp,
        style=style,
        key="F",
        scale="minor",
        bars=4,
        include_preview=False,
        dry_run=False,
    )
    ext = compose_context.extract_flp_source_notes(flp)
    assert ext["ok"] is True

    # Test both without explicit kick_notes and with quarter-beat kick_notes (triggers `push` beat shifts!)
    kick_sets = [
        None,
        [
            {"midi": 36, "time_bars": b + step, "duration_bars": 0.0625, "velocity": 1.0}
            for b in range(4)
            for step in (0.0, 0.5, 0.75)
        ],
    ]
    for kick_idx, kicks in enumerate(kick_sets):
        res = variations.generate_compose_variations(
            role="bass_locked",
            count=6,
            source_notes=ext["notes"],
            bass_notes=ext["bass_notes"],
            kick_notes=kicks,
            bars=4,
            dry_run=True,
        )
        takes = res["takes"]
        assert len(takes) == 6
        assert len({variations._fingerprint(t["notes"]) for t in takes}) == 6
        assert {t["treatment"] for t in takes} == {
            "as_written",
            "octave_ghosts",
            "staccato",
            "sparse",
            "push",
            "legato",
        }
        for take in takes:
            slides = [n for n in take["notes"] if n.get("slide")]
            assert slides, f"{style} kick={kick_idx} {take['treatment']} unexpectedly lost all slides"
            _assert_zero_orphaned_slides(take["notes"], f"{style}/kick={kick_idx}/{take['treatment']}")


# ---------------------------------------------------------------------------
# 4. Standalone `chord_notes("F13", voicing="quartal")` (`music_theory.py`)
# ---------------------------------------------------------------------------


def test_standalone_quartal_f13_and_extended_chords_clash_free() -> None:
    f13 = music_theory.chord_notes("F13", octave=3, voicing="quartal")
    # All 6 F13 pitch classes preserved: F(5), A(9), C(0), Eb(3), G(7), D(2)
    assert {m % 12 for m in f13} == {5, 9, 0, 3, 7, 2}
    eb_notes = [m for m in f13 if m % 12 == 3]
    d_notes = [m for m in f13 if m % 12 == 2]
    assert eb_notes and d_notes
    # 13 (D5) cleanly above b7 (Eb4)
    assert min(d_notes) > max(eb_notes), f"F13 quartal inverted 13/b7: {[music_theory.midi_to_name(m) for m in f13]}"
    # 0 semitone rubs
    assert not any((b - a) == 1 for a, b in zip(f13, f13[1:]))
    # 0 minor-9th clashes against b7
    assert not any(
        abs(b - a) == 13
        for a in eb_notes
        for b in f13
        if b != a
    ), f"F13 quartal has m9 clash against b7: {[music_theory.midi_to_name(m) for m in f13]}"
    assert music_theory._voicing_clash_penalty(f13, root_pc=5, intervals=music_theory.CHORDS["13"]) == 0.0

    # Consistency across other dominant 13th, slash 13th, and altered chords at octaves 3 & 4
    for sym in ("F13", "G13", "C13", "F13/A", "G7#9", "Dm13"):
        for octv in (3, 4):
            notes = music_theory.chord_notes(sym, octave=octv, voicing="quartal")
            parsed = music_theory.parse_chord(sym, root_octave=octv)
            assert music_theory._voicing_clash_penalty(
                notes, root_pc=parsed["root_pc"], intervals=parsed["intervals"]
            ) == 0.0, f"{sym}@{octv} quartal clash: {[music_theory.midi_to_name(m) for m in notes]}"
            assert not any((b - a) == 1 for a, b in zip(notes, notes[1:]))

    # Matches voice_lead_progression(..., style="quartal") clash-free guarantee
    vl_f13 = music_theory.voice_lead_progression(["F13"], style="quartal")[0]
    assert music_theory._voicing_clash_penalty(vl_f13, root_pc=5, intervals=music_theory.CHORDS["13"]) == 0.0


# ---------------------------------------------------------------------------
# 5. Passthrough Alias Advertising in Compact `help` (`tools/_compact.py`)
# ---------------------------------------------------------------------------


def test_compact_help_advertises_passthrough_aliases_and_preserves_schema_budget() -> None:
    async def exercise() -> None:
        async with Client(build_app()) as client:
            tools = (await client.list_tools()).tools
            assert len(tools) == 15
            schema_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools]))
            assert schema_chars < 26_500, f"compact_schema_chars={schema_chars}"

            # fl_plugins advertises fl_piano_roll VFX Script Studio passthrough cleanly
            pl_res = await client.call_tool("fl_plugins", {"action": "help"})
            assert not pl_res.is_error
            pl_sc = pl_res.structured_content
            pl_text = json.loads(pl_res.content[0].text)
            for payload in (pl_sc, pl_text):
                pt = payload.get("passthrough_aliases")
                assert isinstance(pt, dict)
                assert pt["target_router"] == "fl_piano_roll"
                assert pt["actions"] == ["script_list", "script_generate", "script_install"]
                assert "vfx_script_*" in pt["note"]
                assert "script_validate" in pt["note"] and "script_simulate" in pt["note"]
            # Disjoint actions list is preserved (passthrough NOT duplicated in actions)
            assert {"script_list", "script_generate", "script_install"}.isdisjoint(
                {row["action"] for row in pl_sc["actions"]}
            )

            # fl_project advertises fl_flp backwards-compatible passthrough cleanly
            pr_res = await client.call_tool("fl_project", {"action": "help"})
            assert not pr_res.is_error
            pr_pt = pr_res.structured_content.get("passthrough_aliases")
            assert isinstance(pr_pt, dict)
            assert pr_pt["target_router"] == "fl_flp"
            assert {"inspect_flp", "tx_begin", "flp_sketch_beat", "export_delivery_pack"} <= set(pr_pt["actions"])

            # Routers without passthrough_selector omit passthrough_aliases
            for plain_router in ("fl_mixer", "fl_compose", "fl_flp", "fl_piano_roll"):
                h = await client.call_tool(plain_router, {"action": "help"})
                assert "passthrough_aliases" not in h.structured_content
                assert "passthrough_aliases" not in json.loads(h.content[0].text)

            # Runtime disable/re-enable of fl_piano_roll toggles fl_plugins passthrough_aliases immediately
            await client.call_tool("fl_enable_toolsets", {"disable": ["fl_piano_roll"]})
            pl_off = await client.call_tool("fl_plugins", {"action": "help"})
            assert "passthrough_aliases" not in pl_off.structured_content
            assert "passthrough_aliases" not in json.loads(pl_off.content[0].text)

            await client.call_tool("fl_enable_toolsets", {"enable": ["fl_piano_roll"]})
            pl_on = await client.call_tool("fl_plugins", {"action": "help"})
            assert pl_on.structured_content["passthrough_aliases"]["actions"] == [
                "script_list",
                "script_generate",
                "script_install",
            ]

            # Runtime disable/re-enable of fl_flp toggles fl_project passthrough_aliases immediately
            await client.call_tool("fl_enable_toolsets", {"disable": ["fl_flp"]})
            pr_off = await client.call_tool("fl_project", {"action": "help"})
            assert "passthrough_aliases" not in pr_off.structured_content

            await client.call_tool("fl_enable_toolsets", {"enable": ["fl_flp"]})
            pr_on = await client.call_tool("fl_project", {"action": "help"})
            assert pr_on.structured_content["passthrough_aliases"]["target_router"] == "fl_flp"

    run(exercise)


def test_compact_help_passthrough_aliases_strictly_respect_flmcp_disable_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Disable single passthrough tool (fl_script_install)
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", "fl_script_install")

    async def check_partial_install() -> None:
        async with Client(build_app()) as client:
            pt = (await client.call_tool("fl_plugins", {"action": "help"})).structured_content["passthrough_aliases"]
            assert pt["actions"] == ["script_list", "script_generate"]

    run(check_partial_install)

    # 2. Disable fl_script_generate -> validate/simulate hints must also disappear
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", "fl_script_generate")

    async def check_partial_gen() -> None:
        async with Client(build_app()) as client:
            pt = (await client.call_tool("fl_plugins", {"action": "help"})).structured_content["passthrough_aliases"]
            assert pt["actions"] == ["script_list", "script_install"]
            assert "script_validate" not in pt["note"] and "script_simulate" not in pt["note"]

    run(check_partial_gen)

    # 3. Disable all 3 Script Studio tools -> passthrough_aliases omitted completely
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", "fl_script_list,fl_script_generate,fl_script_install")

    async def check_all_disabled() -> None:
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_plugins", {"action": "help"})
            assert "passthrough_aliases" not in res.structured_content
            assert "passthrough_aliases" not in json.loads(res.content[0].text)

    run(check_all_disabled)

    # 4. Disable target router fl_piano_roll via env -> passthrough_aliases omitted completely
    monkeypatch.setenv("FLMCP_DISABLE_TOOLS", "fl_piano_roll")

    async def check_router_disabled() -> None:
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_plugins", {"action": "help"})
            assert "passthrough_aliases" not in res.structured_content

    run(check_router_disabled)
