"""Tests verifying `path_guard` sandbox enforcement across all file-touching MCP tools,
plus `auto_graft_factory` pass-through and `_TX_MANAGER` persistence hygiene."""

from __future__ import annotations

import importlib.util
import inspect
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fl_studio_mcp import (
    action_journal,
    audio_synth,
    drum_transcribe,
    fl_handoff,
    fl_render,
    flp_builder,
    flp_parser,
    flp_transaction,
    flp_writer,
    fsc_scores,
    kit_builder,
    live_audio,
    midi_io,
    midi_to_flp,
    patch_mine,
    path_guard,
    plugin_database,
    project_memory,
    sample_library,
    song_arranger,
    state_store,
    stem_separation,
    variations,
    vocal_engine,
)
from fl_studio_mcp.tools import audio as audio_tools
from fl_studio_mcp.tools import channels as channel_tools
from fl_studio_mcp.tools import generators as generator_tools
from fl_studio_mcp.tools import mixer as mixer_tools
from fl_studio_mcp.tools import piano_roll as pr_tools
from fl_studio_mcp.tools import plugins as plugin_tools
from fl_studio_mcp.tools import project as project_tools
from fl_studio_mcp.tools import voice as voice_tools


class _Registrar:
    """Collects registered tool functions without spinning up the full MCP app."""

    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def _decorator(self, *_args: Any, **_kwargs: Any) -> Any:
        def wrap(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return wrap

    read = write = _decorator


@pytest.fixture(autouse=True)
def _clean_sandbox_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    monkeypatch.delenv(state_store.STATE_DIR_ENV, raising=False)
    monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)
    monkeypatch.delenv(action_journal.JOURNAL_PATH_ENV, raising=False)
    monkeypatch.delenv("FLMCP_USER_DATA_DIR", raising=False)
    monkeypatch.delenv("FLMCP_FL_INSTALL_DIR", raising=False)
    fake_home = tmp_path / "fakehome"
    fake_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))


@pytest.fixture
def all_tools(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(fl_handoff, "is_supported", lambda: True)  # guard paths on every platform
    reg = _Registrar()
    channel_tools.register(reg)
    project_tools.register(reg)
    audio_tools.register(reg)
    plugin_tools.register(reg)
    pr_tools.register(reg)
    voice_tools.register(reg)
    mixer_tools.register(reg)
    generator_tools.register(reg)
    return reg.tools


def _os_sensitive_path() -> str:
    if sys.platform == "win32":
        sys_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
        return str(Path(sys_root) / "System32" / "drivers" / "etc" / "hosts")
    return "/etc/passwd"


def _sensitive_samples(tmp_path: Path) -> list[tuple[str, str]]:
    """Return `(path, expected_error_substring)` pairs blocked before touching disk."""
    return [
        ("~/.ssh/id_rsa", "SSH"),
        (_os_sensitive_path(), "sensitive"),
        (str(tmp_path / "evil\x00name.flp"), "NUL"),
    ]


def _never(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("Underlying filesystem handler must not be called for blocked paths")


def _minimal_midi(path: Path) -> Path:
    def chunk(name: bytes, data: bytes) -> bytes:
        return struct.pack(">4sI", name, len(data)) + data

    def ev(delta: int, data: bytes) -> bytes:
        return midi_io._vlq(delta) + data

    eot = b"\x00\xff\x2f\x00"
    conductor = ev(0, b"\xff\x51\x03" + round(60_000_000 / 128).to_bytes(3, "big")) + eot
    lead = ev(0, b"\xff\x03\x04Lead") + ev(0, bytes((0x90, 60, 100))) + ev(480, bytes((0x80, 60, 0))) + eot
    raw = chunk(b"MThd", struct.pack(">HHH", 1, 2, 480)) + chunk(b"MTrk", conductor) + chunk(b"MTrk", lead)
    path.write_bytes(raw)
    return path


# ---------------------------------------------------------------------------
# 1. Sensitive & malformed paths rejected BEFORE touching disk (all 5 modules)
# ---------------------------------------------------------------------------


def test_project_tools_block_sensitive_and_nul_paths_before_disk(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    safe_flp = str(tmp_path / "safe.flp")
    safe_out = str(tmp_path / "out.flp")
    safe_mid = str(tmp_path / "safe.mid")

    monkeypatch.setattr(flp_parser, "inspect_flp", _never)
    monkeypatch.setattr(flp_writer, "audit_flp", _never)
    monkeypatch.setattr(flp_writer, "diff_flp", _never)
    monkeypatch.setattr(flp_writer, "arrange_flp", _never)
    monkeypatch.setattr(flp_builder, "build_flp", _never)
    monkeypatch.setattr(fl_render, "render", _never)
    monkeypatch.setattr(midi_to_flp, "compile_midi_to_flp", _never)
    monkeypatch.setattr(song_arranger, "arrange_song_from_blueprint", _never)
    monkeypatch.setattr(project_memory, "load_memory", _never)
    monkeypatch.setattr(project_memory, "mine_style_dna", _never)
    monkeypatch.setattr(project_tools, "_add_automation_clip", _never)
    monkeypatch.setattr(project_tools._TX_MANAGER, "begin", _never)
    monkeypatch.setattr(project_tools._TX_MANAGER, "queue", _never)
    monkeypatch.setattr(project_tools._TX_MANAGER, "list_versions", _never)
    monkeypatch.setattr(project_tools._TX_MANAGER, "diff_versions", _never)
    monkeypatch.setattr(project_tools._TX_MANAGER, "rollback", _never)

    for bad, match in _sensitive_samples(tmp_path):
        calls = [
            lambda b=bad: all_tools["project_inspect_flp"](path=b),
            lambda b=bad: all_tools["project_audit_flp"](path=b),
            lambda b=bad: all_tools["project_audit_flp"](path=safe_flp, search_dirs=[b]),
            lambda b=bad: all_tools["project_diff_flp"](path_a=b, path_b=safe_flp),
            lambda b=bad: all_tools["project_diff_flp"](path_a=safe_flp, path_b=b),
            lambda b=bad: all_tools["project_flp_arrange"](source_path=b),
            lambda b=bad: all_tools["project_flp_arrange"](source_path=safe_flp, output_path=b),
            lambda b=bad: all_tools["project_flp_build"](output_path=b),
            lambda b=bad: all_tools["project_flp_build"](output_path=safe_out, source_path=b),
            lambda b=bad: all_tools["project_flp_build"](
                output_path=safe_out, channels=[{"name": "K", "kind": "sampler", "sample_path": b}],
            ),
            lambda b=bad: all_tools["project_flp_build"](
                output_path=safe_out, channels=[{"name": "S", "patch_path": b}],
            ),
            lambda b=bad: all_tools["project_flp_build"](
                output_path=safe_out, mixer_chains={"1": b},
            ),
            lambda b=bad: all_tools["project_flp_build"](
                output_path=safe_out, mixer_chains={"1": {"patch_path": b}},
            ),
            lambda b=bad: all_tools["project_flp_add_automation"](
                source_path=b, output_path=safe_out, name="Sweep", points=[{"bar": 0, "value": 0.5}],
            ),
            lambda b=bad: all_tools["project_flp_add_automation"](
                source_path=safe_flp, output_path=b, name="Sweep", points=[{"bar": 0, "value": 0.5}],
            ),
            lambda b=bad: all_tools["project_render"](flp_path=b),
            lambda b=bad: all_tools["project_render"](flp_path=safe_flp, output_path=b),
            lambda b=bad: all_tools["project_render"](path=b),
            lambda b=bad: all_tools["project_tx_begin"](project_path=b),
            lambda b=bad: all_tools["project_tx_queue"](tx_id="tx1", op="graft_channel", payload={"patch_path": b}),
            lambda b=bad: all_tools["project_tx_queue"](
                tx_id="tx1", op="graft_mixer_chain", payload={"mixer_track": 1, "patch_path": b},
            ),
            lambda b=bad: all_tools["project_tx_queue"](
                tx_id="tx1", op="add_channels", payload={"channels": [{"name": "K", "sample_path": b}]},
            ),
            lambda b=bad: all_tools["project_versions"](project_path=b),
            lambda b=bad: all_tools["project_version_diff"](project_path=b, version_a="v0001", version_b="head"),
            lambda b=bad: all_tools["project_version_rollback"](project_path=b, version_id="v0001"),
            lambda b=bad: all_tools["project_memory_get"](flp_path=b),
            lambda b=bad: all_tools["project_memory_update"](flp_path=b, preferences={"genre": "house"}),
            lambda b=bad: all_tools["project_midi_to_flp"](midi_path=b, output_path=safe_out),
            lambda b=bad: all_tools["project_midi_to_flp"](midi_path=safe_mid, output_path=b),
            lambda b=bad: all_tools["project_midi_to_flp"](midi_path=safe_mid, output_path=safe_out, source_path=b),
            lambda b=bad: all_tools["project_arrange_song"](project_path=b),
            lambda b=bad: all_tools["project_arrange_song"](project_path=safe_flp, reference_path=b),
            lambda b=bad: all_tools["project_arrange_song"](project_path=safe_flp, assets_dir=b),
            lambda b=bad: all_tools["project_style_dna"](action="mine", flp_paths=[b]),
            lambda b=bad: all_tools["project_style_dna"](action="mine", roots=[b]),
        ]
        for fn in calls:
            with pytest.raises(ValueError, match=match):
                fn()


def test_audio_tools_block_sensitive_and_nul_paths_before_disk(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    safe_wav = str(tmp_path / "safe.wav")
    safe_flp = str(tmp_path / "safe.flp")

    monkeypatch.setattr(audio_tools, "_check_loudness_deps", lambda: None)
    monkeypatch.setattr(audio_tools, "_check_audio_deps", lambda *_a, **_k: None)
    monkeypatch.setattr(audio_tools, "ensure_audio_deps", lambda *_a, **_k: None)
    monkeypatch.setattr(audio_tools, "analyze_audio", _never)
    monkeypatch.setattr(audio_tools, "slice_at_onsets", _never)
    monkeypatch.setattr(live_audio, "capture_live", _never)
    monkeypatch.setattr(sample_library, "index_samples", _never)
    monkeypatch.setattr(sample_library, "search_samples", _never)
    monkeypatch.setattr(stem_separation, "separate_stems", _never)
    monkeypatch.setattr(stem_separation, "remix_audio_to_flp", _never)
    monkeypatch.setattr(audio_synth, "synthesize_one_shot", _never)
    monkeypatch.setattr(drum_transcribe, "transcribe_drum_stem", _never)
    monkeypatch.setattr(kit_builder, "build_kit", _never)
    monkeypatch.setattr(song_arranger, "extract_audio_structure", _never)
    monkeypatch.setattr(vocal_engine, "plan_acapella_match", _never)

    for bad, match in _sensitive_samples(tmp_path):
        calls = [
            lambda b=bad: all_tools["audio_analyze"](path=b),
            lambda b=bad: all_tools["audio_loudness_report"](path=b),
            lambda b=bad: all_tools["audio_compare_reference"](mix_path=b, reference_path=safe_wav),
            lambda b=bad: all_tools["audio_compare_reference"](mix_path=safe_wav, reference_path=b),
            lambda b=bad: all_tools["audio_slice"](path=b),
            lambda b=bad: all_tools["audio_slice"](path=safe_wav, output_dir=b),
            lambda b=bad: all_tools["audio_melody_to_piano_roll"](path=b),
            lambda b=bad: all_tools["song_to_dnb_flip"](audio_path=b),
            lambda b=bad: all_tools["audio_separate_stems"](path=b),
            lambda b=bad: all_tools["audio_separate_stems"](path=safe_wav, output_dir=b),
            lambda b=bad: all_tools["audio_remix_to_flp"](audio_path=b, output_flp=safe_flp),
            lambda b=bad: all_tools["audio_remix_to_flp"](audio_path=safe_wav, output_flp=b),
            lambda b=bad: all_tools["audio_remix_to_flp"](audio_path=safe_wav, output_flp=safe_flp, stems_dir=b),
            lambda b=bad: all_tools["audio_remix_to_flp"](audio_path=safe_wav, output_flp=safe_flp, patch_mine_808=b),
            lambda b=bad: all_tools["audio_index_samples"](folders=[b]),
            lambda b=bad: all_tools["audio_search_samples"](similar_to=b),
            lambda b=bad: all_tools["audio_synthesize_oneshot"](kind="kick", output_path=b),
            lambda b=bad: all_tools["audio_transcribe_drums"](audio_path=b),
            lambda b=bad: all_tools["audio_build_kit"](project_path=b),
            lambda b=bad: all_tools["audio_build_kit"](output_dir=b),
            lambda b=bad: all_tools["audio_extract_structure"](audio_path=b),
            lambda b=bad: all_tools["audio_acapella_match"](acapella_path=b),
            lambda b=bad: all_tools["audio_capture_live"](output_path=b),
            lambda b=bad: all_tools["audio_capture_live"](reference_path=b),
        ]
        for fn in calls:
            with pytest.raises(ValueError, match=match):
                fn()


def test_plugins_piano_roll_and_voice_tools_block_sensitive_and_nul_paths(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(patch_mine, "index_patches", _never)
    monkeypatch.setattr(variations, "generate_plugin_variations", _never)
    monkeypatch.setattr(midi_io, "read_midi", _never)
    monkeypatch.setattr(midi_io, "validate_output_path", _never)
    monkeypatch.setattr(fsc_scores, "read_fsc", _never)
    monkeypatch.setattr(fsc_scores, "write_fsc", _never)
    monkeypatch.setattr(voice_tools, "_check_deps", lambda *_a, **_k: None)
    monkeypatch.setattr(voice_tools, "_transcribe", _never)
    monkeypatch.setattr(plugin_tools, "get_client", _never)

    for bad, match in _sensitive_samples(tmp_path):
        calls = [
            lambda b=bad: all_tools["plugin_patch_mine_index"](roots=[b]),
            lambda b=bad: all_tools["plugin_variations"](index=0, output_dir=b),
            lambda b=bad: all_tools["piano_roll_import_midi"](path=b),
            lambda b=bad: all_tools["piano_roll_export_midi"](output_path=b),
            lambda b=bad: all_tools["piano_roll_import_fsc"](path=b),
            lambda b=bad: all_tools["piano_roll_export_fsc"](
                output_path=b, notes=[{"midi": 60, "time_bars": 0.0, "duration_bars": 0.5}],
            ),
            lambda b=bad: all_tools["voice_transcribe_file"](audio_path=b),
        ]
        for fn in calls:
            with pytest.raises(ValueError, match=match):
                fn()


# ---------------------------------------------------------------------------
# 2. FLMCP_ALLOWED_DIRS containment across all 5 tool modules
# ---------------------------------------------------------------------------


def test_allowed_dirs_allows_inside_and_blocks_outside_across_all_5_modules(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    # --- 1) tools/project.py ---
    in_flp = allowed / "beat.flp"
    out_flp = outside / "escape.flp"
    traversal_flp = allowed / ".." / "outside" / "escape.flp"

    built = all_tools["project_flp_build"](
        output_path=str(in_flp),
        tempo=128.0,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        dry_run=False,
    )
    assert built["ok"] is True and in_flp.is_file()
    inspected = all_tools["project_inspect_flp"](path=str(in_flp))
    assert inspected["ok"] is True

    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["project_flp_build"](output_path=str(out_flp), dry_run=False)
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["project_flp_build"](output_path=str(traversal_flp), dry_run=False)
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["project_inspect_flp"](path=str(out_flp))
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["project_render"](flp_path=str(in_flp), output_path=str(outside / "mix.wav"))
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["project_style_dna"](action="mine", roots=[str(outside)])
    assert not out_flp.exists()

    # Missing files INSIDE allowed_dir preserve each underlying tool's own error behavior (allow_missing=True).
    missing_inspect = all_tools["project_inspect_flp"](path=str(allowed / "missing.flp"))
    assert missing_inspect["ok"] is False and "regular .flp" in missing_inspect["error"]
    with pytest.raises(ValueError, match="not found"):
        all_tools["project_tx_begin"](project_path=str(allowed / "missing.flp"))

    # --- 2) tools/audio.py ---
    seen_audio: list[str] = []
    monkeypatch.setattr(audio_tools, "_check_audio_deps", lambda *_a, **_k: None)
    monkeypatch.setattr(audio_tools, "_check_loudness_deps", lambda: None)
    monkeypatch.setattr(sample_library, "index_samples", lambda **kw: {"ok": True, "folders": kw["folders"]})
    monkeypatch.setattr(drum_transcribe, "transcribe_drum_stem", lambda p, **kw: {"ok": True, "path": p})
    monkeypatch.setattr(vocal_engine, "plan_acapella_match", lambda p, **kw: {"ok": True, "path": p})
    monkeypatch.setattr(song_arranger, "extract_audio_structure", lambda p, **kw: {"ok": True, "path": p})
    monkeypatch.setattr(audio_synth, "synthesize_one_shot", lambda k, p, **kw: {"ok": True, "path": p})
    monkeypatch.setattr(kit_builder, "build_kit", lambda **kw: {"ok": True, "output_dir": kw["output_dir"]})
    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda sec, **kw: seen_audio.append(str(kw.get("output_path"))) or {
            "path": str(kw.get("output_path") or (allowed / "tmp.wav")),
            "temporary": kw.get("output_path") is None,
        },
    )

    in_wav = allowed / "drum.wav"
    out_wav = outside / "drum.wav"
    assert all_tools["audio_index_samples"](folders=[str(allowed)])["ok"] is True
    assert all_tools["audio_transcribe_drums"](audio_path=str(in_wav))["ok"] is True
    assert all_tools["audio_acapella_match"](acapella_path=str(in_wav))["ok"] is True
    assert all_tools["audio_extract_structure"](audio_path=str(in_wav))["ok"] is True
    assert all_tools["audio_synthesize_oneshot"](kind="kick", output_path=str(allowed / "kick.wav"))["ok"] is True
    assert all_tools["audio_build_kit"](output_dir=str(allowed / "kit"))["ok"] is True
    assert all_tools["audio_capture_live"](
        seconds=1.0, output_path=str(allowed / "cap.wav"), analyze=False, include_media=False,
    )["ok"] is True
    # Missing file inside allowed dir keeps audio_loudness_report's existing dict error.
    missing_res = all_tools["audio_loudness_report"](path=str(allowed / "does_not_exist.wav"))
    assert missing_res["ok"] is False and "file not found" in missing_res["error"]

    for bad_call in (
        lambda: all_tools["audio_index_samples"](folders=[str(outside)]),
        lambda: all_tools["audio_transcribe_drums"](audio_path=str(out_wav)),
        lambda: all_tools["audio_acapella_match"](acapella_path=str(out_wav)),
        lambda: all_tools["audio_extract_structure"](audio_path=str(out_wav)),
        lambda: all_tools["audio_synthesize_oneshot"](kind="kick", output_path=str(outside / "kick.wav")),
        lambda: all_tools["audio_build_kit"](output_dir=str(outside / "kit")),
        lambda: all_tools["audio_capture_live"](seconds=1.0, output_path=str(outside / "cap.wav"), analyze=False),
        lambda: all_tools["audio_loudness_report"](path=str(out_wav)),
    ):
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            bad_call()

    # --- 3) tools/plugins.py ---
    monkeypatch.setattr(patch_mine, "index_patches", lambda roots, **kw: {"ok": True, "roots": roots})
    assert all_tools["plugin_patch_mine_index"](roots=[str(allowed)])["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["plugin_patch_mine_index"](roots=[str(outside)])

    monkeypatch.setattr(plugin_tools, "get_client", lambda: object())
    monkeypatch.setattr(
        variations,
        "generate_plugin_variations",
        lambda **kw: {"ok": True, "output_dir": kw.get("output_dir")},
    )
    assert all_tools["plugin_variations"](index=0, output_dir=str(allowed / "takes"))["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["plugin_variations"](index=0, output_dir=str(outside / "takes"))

    # --- 4) tools/piano_roll.py ---
    in_fsc = allowed / "riff.fsc"
    out_fsc = outside / "riff.fsc"
    exp = all_tools["piano_roll_export_fsc"](
        output_path=str(in_fsc),
        notes=[{"midi": 60, "time_bars": 0.0, "duration_bars": 0.5}],
    )
    assert exp["ok"] is True and in_fsc.is_file()
    imp = all_tools["piano_roll_import_fsc"](path=str(in_fsc))
    assert imp["ok"] is True and len(imp["notes"]) == 1

    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["piano_roll_export_fsc"](
            output_path=str(out_fsc),
            notes=[{"midi": 60, "time_bars": 0.0, "duration_bars": 0.5}],
        )
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["piano_roll_import_fsc"](path=str(out_fsc))
    assert not out_fsc.exists()

    in_mid = _minimal_midi(allowed / "melody.mid")
    monkeypatch.setattr(pr_tools, "stage_and_run", lambda *a, **k: {
        "ok": True,
        "state": {"applied_count": 1, "errors": [], "notes": [{"midi": 60, "time_quarters": 0.0, "duration_quarters": 1.0}]},
    })
    assert all_tools["piano_roll_import_midi"](path=str(in_mid))["ok"] is True
    assert all_tools["piano_roll_export_midi"](output_path=str(allowed / "export.mid"), bpm=120.0)["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["piano_roll_import_midi"](path=str(outside / "melody.mid"))
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["piano_roll_export_midi"](output_path=str(outside / "export.mid"), bpm=120.0)

    # --- 5) tools/voice.py ---
    monkeypatch.setattr(voice_tools, "_check_deps", lambda *_a, **_k: None)
    monkeypatch.setattr(voice_tools, "_transcribe", lambda *_a, **_k: [])
    res_voice = all_tools["voice_transcribe_file"](audio_path=str(in_wav))
    assert res_voice["audio_path"] == str(in_wav) and res_voice["count"] == 0
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["voice_transcribe_file"](audio_path=str(out_wav))


def test_optional_none_paths_preserve_default_behavior_under_allowed_dirs(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When optional paths are omitted (`None`), auto-resolve/default behavior still works."""
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    monkeypatch.setattr(sample_library, "index_samples", lambda **kw: {"ok": True, "folders": kw["folders"]})
    assert all_tools["audio_index_samples"]() == {"ok": True, "folders": None}

    monkeypatch.setattr(patch_mine, "index_patches", lambda roots, **kw: {"ok": True, "roots": roots})
    assert all_tools["plugin_patch_mine_index"]() == {"ok": True, "roots": None}

    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda sec, **kw: {"path": str(allowed / "temp_cap.wav"), "temporary": True},
    )
    cap_res = all_tools["audio_capture_live"](seconds=1.0, output_path=None, analyze=False, include_media=False)
    assert cap_res["ok"] is True

    monkeypatch.setattr(project_tools, "_fl_closed", lambda: True)
    mem_res = all_tools["project_memory_get"](flp_path=None, project_name="scratch", auto_populate=False)
    assert mem_res["ok"] is True


# ---------------------------------------------------------------------------
# 3. auto_graft_factory pass-through & _TX_MANAGER persistence hygiene
# ---------------------------------------------------------------------------


def test_project_flp_build_passes_auto_graft_factory(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sig = inspect.signature(all_tools["project_flp_build"])
    assert "auto_graft_factory" in sig.parameters
    assert sig.parameters["auto_graft_factory"].default is True

    seen: list[bool] = []

    def fake_build(output_path: str, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs["auto_graft_factory"])
        return {"ok": True}

    monkeypatch.setattr(flp_builder, "build_flp", fake_build)
    all_tools["project_flp_build"](output_path=str(tmp_path / "a.flp"))
    all_tools["project_flp_build"](output_path=str(tmp_path / "b.flp"), auto_graft_factory=False)
    all_tools["project_flp_build"](output_path=str(tmp_path / "c.flp"), auto_graft_factory=True)
    assert seen == [True, False, True]


def test_project_midi_to_flp_passes_auto_graft_factory(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sig = inspect.signature(all_tools["project_midi_to_flp"])
    assert "auto_graft_factory" in sig.parameters
    assert sig.parameters["auto_graft_factory"].default is True

    seen: list[bool] = []

    def fake_compile(
        midi_path: str,
        output_path: str,
        *,
        auto_graft_factory: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        seen.append(auto_graft_factory)
        return {"ok": True}

    monkeypatch.setattr(midi_to_flp, "compile_midi_to_flp", fake_compile)
    mid = str(tmp_path / "in.mid")
    out = str(tmp_path / "out.flp")
    all_tools["project_midi_to_flp"](midi_path=mid, output_path=out)
    all_tools["project_midi_to_flp"](midi_path=mid, output_path=out, auto_graft_factory=False)
    all_tools["project_midi_to_flp"](midi_path=mid, output_path=out, auto_graft_factory=True)
    assert seen == [True, False, True]


def test_tx_manager_uses_default_manager_with_no_test_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Module symbol `_TX_MANAGER` stays intact and non-persistent under default test env.
    assert project_tools.get_tx_manager() is project_tools._TX_MANAGER
    assert isinstance(project_tools._TX_MANAGER, flp_transaction.FlpTransactionManager)
    assert project_tools._TX_MANAGER._persist_pending is False

    # Opting in via FLMCP_STATE_DIR / FLMCP_PERSIST_STATE=1 enables durable persistence.
    state_dir = tmp_path / "tx_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)
    assert state_store.env_requests_persistence() is True
    mgr = flp_transaction.default_manager(persist_pending=state_store.env_requests_persistence())
    assert mgr._persist_pending is True


def test_auto_graft_factory_end_to_end_real_builders(
    all_tools: dict[str, Any], tmp_path: Path,
) -> None:
    """Real `build_flp` and `compile_midi_to_flp` honor `auto_graft_factory=False` through the MCP tools."""
    out_build = tmp_path / "bare.flp"
    res_build = all_tools["project_flp_build"](
        output_path=str(out_build),
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        auto_graft_factory=False,
        dry_run=False,
    )
    assert res_build["ok"] is True and out_build.is_file()
    assert any("no .fst plugin state (ev 213)" in w for w in res_build["warnings"])

    mid = _minimal_midi(tmp_path / "lead.mid")
    out_mid = tmp_path / "lead.flp"
    res_mid = all_tools["project_midi_to_flp"](
        midi_path=str(mid),
        output_path=str(out_mid),
        auto_graft_factory=False,
        dry_run=False,
    )
    assert res_mid["ok"] is True and out_mid.is_file()
    assert all(ch["factory_grafted"] is False for ch in res_mid["channels"])


def test_project_flp_build_allows_fl_sample_macros_and_guards_live_resolved_tx_paths(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    # FL Studio symbolic macros remain allowed inside sample_path, while NUL bytes are still blocked.
    res = all_tools["project_flp_build"](
        output_path=str(allowed / "macro.flp"),
        channels=[{"name": "Kick", "kind": "sampler", "sample_path": r"%FLStudioFactoryData%\Packs\kick.wav"}],
        dry_run=True,
    )
    assert res["ok"] is True
    with pytest.raises(ValueError, match="NUL"):
        all_tools["project_flp_build"](
            output_path=str(allowed / "macro.flp"),
            channels=[{"name": "Kick", "kind": "sampler", "sample_path": "%FLStudioFactoryData%\x00kick.wav"}],
            dry_run=True,
        )

    # Auto-resolved live FL project paths outside FLMCP_ALLOWED_DIRS are also blocked.
    monkeypatch.setattr(project_tools, "_resolve_project_path", lambda _p: (str(outside / "live.flp"), None))
    for call in (
        lambda: all_tools["project_tx_begin"](),
        lambda: all_tools["project_versions"](),
        lambda: all_tools["project_version_diff"](version_a="v0001", version_b="head"),
        lambda: all_tools["project_version_rollback"](version_id="v0001"),
    ):
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            call()


# ---------------------------------------------------------------------------
# 4. Newly guarded mixer tools + gen_compose_variations (R1-C1 / R3-C2)
# ---------------------------------------------------------------------------


def test_mixer_and_generator_tools_block_sensitive_and_nul_paths_before_disk(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    safe_wav = str(tmp_path / "safe.wav")

    monkeypatch.setattr(mixer_tools, "get_client", _never)
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_capture_live_section", _never)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", _never)
    monkeypatch.setattr(mixer_tools.mix_converge, "resolve_target", _never)
    monkeypatch.setattr(mixer_tools.mix_balance, "balance_mix_live", _never)
    monkeypatch.setattr(mixer_tools.mix_balance, "bounce_live_stems", _never)
    monkeypatch.setattr(mixer_tools.ears_pro, "analyze_sections", _never)
    monkeypatch.setattr(mixer_tools.ears_pro, "plan_eq2_limiter_iteration", _never)
    monkeypatch.setattr(mixer_tools.vocal_engine, "measure_vocal_sibilance", _never)
    monkeypatch.setattr(mixer_tools.vocal_engine, "measure_vocal_balance", _never)
    monkeypatch.setattr(mixer_tools.mix_macros, "plan_send", _never)
    monkeypatch.setattr(plugin_database, "resolve", _never)
    monkeypatch.setattr(plugin_database, "resolve_preset", _never)
    monkeypatch.setattr(variations, "generate_compose_variations", _never)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())

    for bad, match in _sensitive_samples(tmp_path):
        calls = [
            lambda b=bad: all_tools["mixer_auto_match_reference"](reference_path=b),
            lambda b=bad: all_tools["mixer_balance"](reference_path=b),
            lambda b=bad: all_tools["mixer_bounce_stems"](output_dir=b),
            lambda b=bad: all_tools["mixer_listen"](reference_path=b),
            lambda b=bad: all_tools["mixer_listen"](output_path=b),
            lambda b=bad: all_tools["mixer_analyze_sections"](audio_path=b, bpm=120.0),
            lambda b=bad: all_tools["mixer_analyze_sections"](audio_path=safe_wav, reference_path=b, bpm=120.0),
            lambda b=bad: all_tools["mixer_analyze_sections"](audio_path=safe_wav, spectrogram_png=b, bpm=120.0),
            lambda b=bad: all_tools["mixer_analyze_sections"](audio_path=safe_wav, comparison_png=b, bpm=120.0),
            lambda b=bad: all_tools["mixer_fit_eq2_master"](audio_path=b, target="modern_trap"),
            lambda b=bad: all_tools["mixer_fit_eq2_master"](audio_path=safe_wav, target=b),
            lambda b=bad: all_tools["mixer_load_effect"](track=1, plugin=b),
            lambda b=bad: all_tools["mixer_load_effect"](track=1, plugin="Fruity Reeverb 2", preset=b),
            lambda b=bad: all_tools["channel_load_instrument"](plugin=b),
            lambda b=bad: all_tools["channel_load_instrument"](plugin="Sytrus", preset=b),
            lambda b=bad: all_tools["mixer_setup_send"](source_tracks=[1], effect=b),
            lambda b=bad: all_tools["mixer_setup_send"](source_tracks=[1], effect="reverb_return", preset=b),
            lambda b=bad: all_tools["mixer_vocal_chain"](track=1, audio_path=b),
            lambda b=bad: all_tools["mixer_vocal_balance"](vocal_audio_path=b, beat_audio_path=safe_wav),
            lambda b=bad: all_tools["mixer_vocal_balance"](vocal_audio_path=safe_wav, beat_audio_path=b),
            lambda b=bad: all_tools["gen_compose_variations"](role="countermelody", output_dir=b, dry_run=True),
        ]
        for fn in calls:
            with pytest.raises(ValueError, match=match):
                fn()


def test_allowed_dirs_enforced_across_mixer_and_generator_tools(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    fl_user = tmp_path / "fl_user_data"
    allowed.mkdir()
    outside.mkdir()

    # Build a minimal FL Studio Plugin database + presets tree outside `allowed` to verify
    # legitimate FL plugin/preset names still work when FLMCP_ALLOWED_DIRS is set.
    fl_db = fl_user / "FL Studio" / "Presets" / "Plugin database"
    fl_presets = fl_user / "FL Studio" / "Presets" / "Plugin presets"
    for rel in (
        fl_db / "Effects" / "Filter" / "Fruity Parametric EQ 2.fst",
        fl_db / "Effects" / "Delay reverb" / "Fruity Reeverb 2.fst",
        fl_presets / "Effects" / "Fruity Reeverb 2" / "Cathedral.fst",
    ):
        rel.parent.mkdir(parents=True, exist_ok=True)
        rel.write_bytes(b"fst")
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(fl_user))
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    in_wav = allowed / "mix.wav"
    in_ref = allowed / "ref.wav"
    in_fst = allowed / "custom.fst"
    out_wav = outside / "mix.wav"
    out_fst = outside / "evil.fst"
    for f in (in_wav, in_ref, in_fst, out_wav, out_fst):
        f.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")

    class _StubClient:
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.loadEffect":
                return {"ok": True, "loaded": [{"slot": 0, "name": Path(str(p["preset"])).stem}]}
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master", "sends": None},
                        {"index": 1, "name": "Vocal", "sends": [0]},
                        {"index": 2, "name": "Insert 2", "sends": [0], "customized": False, "slots": []},
                    ]
                }
            if action == "channels.all":
                return {"channels": [{"index": 0, "fx_track": 1}]}
            if action == "mixer.trackInfo":
                return {"index": 0, "name": "Master", "volume_db": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                return {"track": 0, "bands": []}
            if action == "plugins.findParam":
                return {"matches": []}
            return {"ok": True}

        def call_batch(self, items: list[Any]) -> list[dict[str, Any]]:
            return [{"ok": True} for _ in items]

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _StubClient())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())

    # --- mixer_auto_match_reference ---
    monkeypatch.setattr(
        mixer_tools.mix_converge,
        "resolve_target",
        lambda **kw: SimpleNamespace(
            label="ref", integrated_lufs=-11.0, true_peak_ceiling_dbtp=-1.0,
            width_side_mid=0.5, bands_relative_db={},
        ),
    )
    monkeypatch.setattr(
        mixer_tools.mix_converge,
        "plan_master_iteration",
        lambda *_a, **_k: {"has_signal": True, "converged": True, "actions": [], "scored": {"composite_error": 0.1}},
    )
    monkeypatch.setattr(
        mixer_tools,
        "_capture_live_section",
        lambda _c, _sec, **kw: ({"path": str(in_wav), "temporary": False}, {}, False),
    )
    from fl_studio_mcp import loudness as loudness_mod

    monkeypatch.setattr(loudness_mod, "report", lambda *_a, **_k: {"integrated_lufs": -11.0, "true_peak_dbtp": -1.5})
    monkeypatch.setattr(loudness_mod, "compare", lambda *_a, **_k: {"ok": True})
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_k: None)
    monkeypatch.setattr(mixer_tools.session_console, "record_sections", lambda *_a, **_k: None)

    assert all_tools["mixer_auto_match_reference"](reference_path=str(in_ref), dry_run=True)["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_auto_match_reference"](reference_path=str(out_wav), dry_run=True)

    # --- mixer_balance & mixer_bounce_stems ---
    monkeypatch.setattr(
        mixer_tools,
        "mix_balance",
        SimpleNamespace(
            _resolve_profile=lambda p: p,
            _validate_bar_range=lambda s, e: None,
            infer_mixer_roles=lambda *a, **k: {},
            balance_mix_live=lambda *a, **kw: {"ok": True, "reference_path": kw.get("reference_path")},
            bounce_live_stems=lambda *a, **kw: {"ok": True, "stems": [], "output_dir": kw.get("output_dir")},
        ),
    )
    assert all_tools["mixer_balance"](reference_path=str(in_ref), dry_run=True)["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_balance"](reference_path=str(out_wav), dry_run=True)

    assert all_tools["mixer_bounce_stems"](output_dir=str(allowed / "stems"))["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_bounce_stems"](output_dir=str(outside / "stems"))

    # --- mixer_listen ---
    assert all_tools["mixer_listen"](
        seconds=1.0, reference_path=str(in_ref), output_path=str(allowed / "cap.wav"), include_media=False,
    )["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_listen"](seconds=1.0, reference_path=str(out_wav), include_media=False)
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_listen"](seconds=1.0, output_path=str(outside / "cap.wav"), include_media=False)

    # --- mixer_analyze_sections & mixer_fit_eq2_master ---
    fake_ears = SimpleNamespace(
        GENRE_PROFILES={"modern_trap": {}, "dnb": {}, "streaming_pop": {}},
        EQ2_PLUGIN="Fruity Parametric EQ 2",
        LIMITER_PLUGIN="Fruity Limiter",
        analyze_sections=lambda audio_path, **kw: {"ok": True, "sections": []},
        render_spectrogram_png=lambda audio_path, out_p, **kw: {"path": out_p},
        render_section_comparison_png=lambda res, out_p, **kw: {"path": out_p},
        plan_eq2_limiter_iteration=lambda audio_path, target, **kw: {"ok": True, "target": target},
    )
    monkeypatch.setattr(mixer_tools, "ears_pro", fake_ears)

    assert all_tools["mixer_analyze_sections"](
        audio_path=str(in_wav),
        reference_path=str(in_ref),
        spectrogram_png=str(allowed / "spec.png"),
        comparison_png=str(allowed / "cmp.png"),
        bpm=128.0,
    )["ok"] is True
    for bad_sec_call in (
        lambda: all_tools["mixer_analyze_sections"](audio_path=str(out_wav), bpm=128.0),
        lambda: all_tools["mixer_analyze_sections"](audio_path=str(in_wav), reference_path=str(out_wav), bpm=128.0),
        lambda: all_tools["mixer_analyze_sections"](audio_path=str(in_wav), spectrogram_png=str(outside / "s.png"), bpm=128.0),
        lambda: all_tools["mixer_analyze_sections"](audio_path=str(in_wav), comparison_png=str(outside / "c.png"), bpm=128.0),
    ):
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            bad_sec_call()

    # Built-in genre profiles and dict targets remain allowed under FLMCP_ALLOWED_DIRS, while WAV targets are guarded.
    assert all_tools["mixer_fit_eq2_master"](audio_path=str(in_wav), target="modern_trap")["target"] == "modern_trap"
    assert all_tools["mixer_fit_eq2_master"](audio_path=str(in_wav), target="dnb")["target"] == "dnb"
    assert all_tools["mixer_fit_eq2_master"](audio_path=str(in_wav), target={"bands_relative_db": {"Sub": -4.0}})["ok"] is True
    assert all_tools["mixer_fit_eq2_master"](audio_path=str(in_wav), target=str(in_ref))["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_fit_eq2_master"](audio_path=str(out_wav), target="modern_trap")
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_fit_eq2_master"](audio_path=str(in_wav), target=str(out_wav))

    # --- mixer_load_effect & mixer_setup_send ---
    # Normal FL plugin & preset names from FL's database continue to work under FLMCP_ALLOWED_DIRS.
    assert all_tools["mixer_load_effect"](track=1, plugin="Fruity Parametric EQ 2")["ok"] is True
    assert all_tools["mixer_load_effect"](track=1, plugin="Fruity Reeverb 2", preset="Cathedral")["ok"] is True
    assert all_tools["mixer_load_effect"](track=1, plugin=str(in_fst))["ok"] is True
    for bad_fx_call in (
        lambda: all_tools["mixer_load_effect"](track=1, plugin=str(out_fst)),
        lambda: all_tools["mixer_load_effect"](track=1, plugin="Fruity Reeverb 2", preset=str(out_fst)),
        lambda: all_tools["mixer_load_effect"](track=1, plugin=str(allowed / ".." / "outside" / "evil.fst")),
        lambda: all_tools["mixer_load_effect"](track=1, plugin=str(fl_db / ".." / ".." / ".." / "outside" / "evil.fst")),
    ):
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            bad_fx_call()
    for bad_instrument_call in (
        lambda: all_tools["channel_load_instrument"](plugin=str(out_fst)),
        lambda: all_tools["channel_load_instrument"](plugin="Sytrus", preset=str(out_fst)),
        lambda: all_tools["channel_load_instrument"](plugin=str(allowed / ".." / "outside" / "evil.fst")),
    ):
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            bad_instrument_call()

    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda *a, **k: None)
    assert all_tools["mixer_setup_send"](source_tracks=[1], effect="reverb_return", dry_run=True)["ok"] is True
    assert all_tools["mixer_setup_send"](source_tracks=[1], effect="Fruity Parametric EQ 2", dry_run=True)["ok"] is True
    assert all_tools["mixer_setup_send"](source_tracks=[1], effect="Fruity Reeverb 2", preset="Cathedral", dry_run=True)["ok"] is True
    # Live apply_send passes the resolved FL Plugin database .fst path into mixer_load_effect.
    assert all_tools["mixer_setup_send"](source_tracks=[1], effect="Fruity Parametric EQ 2", dry_run=False)["ok"] is True
    for bad_send_call in (
        lambda: all_tools["mixer_setup_send"](source_tracks=[1], effect=str(out_fst), dry_run=True),
        lambda: all_tools["mixer_setup_send"](source_tracks=[1], effect="reverb_return", preset=str(out_fst), dry_run=True),
    ):
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            bad_send_call()

    # Relative FL preset path inside FL's Plugin database works when FLMCP_ALLOWED_DIRS is unset.
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    assert all_tools["mixer_load_effect"](track=1, plugin="Effects/Delay reverb/Fruity Reeverb 2.fst")["ok"] is True
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    # --- mixer_vocal_chain & mixer_vocal_balance ---
    monkeypatch.setattr(
        mixer_tools,
        "vocal_engine",
        SimpleNamespace(
            measure_vocal_sibilance=lambda _p: {"severity": "low", "peak_hz": 6500.0},
            plan_vocal_chain=lambda **kw: {"ok": True, "chain": [], "style": kw["style"]},
            measure_vocal_balance=lambda _v, _b, style="modern_pop": {"ok": True, "style": style},
        ),
    )
    assert all_tools["mixer_vocal_chain"](track=1, audio_path=str(in_wav), dry_run=True)["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_vocal_chain"](track=1, audio_path=str(out_wav), dry_run=True)

    assert all_tools["mixer_vocal_balance"](vocal_audio_path=str(in_wav), beat_audio_path=str(in_ref))["ok"] is True
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_vocal_balance"](vocal_audio_path=str(out_wav), beat_audio_path=str(in_ref))
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["mixer_vocal_balance"](vocal_audio_path=str(in_wav), beat_audio_path=str(out_wav))

    # --- gen_compose_variations ---
    seen_gen_dirs: list[Any] = []
    monkeypatch.setattr(
        variations,
        "generate_compose_variations",
        lambda **kw: seen_gen_dirs.append(kw.get("output_dir")) or {"ok": True, "takes": []},
    )
    assert all_tools["gen_compose_variations"](
        role="countermelody", output_dir=str(allowed / "takes"), dry_run=True,
    )["ok"] is True
    assert all_tools["gen_compose_variations"](role="countermelody", output_dir="", dry_run=True)["ok"] is True
    assert seen_gen_dirs[-1] is None  # empty string normalized to None
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["gen_compose_variations"](
            role="countermelody", output_dir=str(outside / "takes"), dry_run=True,
        )


# ---------------------------------------------------------------------------
# 5. Whitespace-only optional paths rejected across ALL tool modules (R1-C3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ws", ["   ", "\t", "\n"])
def test_whitespace_only_optional_paths_rejected_across_tools(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ws: str,
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    safe_wav = str(allowed / "safe.wav")
    safe_flp = str(allowed / "safe.flp")
    safe_mid = str(allowed / "safe.mid")

    monkeypatch.setattr(audio_tools, "_check_audio_deps", lambda *_a, **_k: None)
    monkeypatch.setattr(audio_tools, "_check_loudness_deps", lambda: None)
    monkeypatch.setattr(audio_tools, "ensure_audio_deps", lambda *_a, **_k: None)
    monkeypatch.setattr(audio_tools, "slice_at_onsets", _never)
    monkeypatch.setattr(stem_separation, "separate_stems", _never)
    monkeypatch.setattr(stem_separation, "remix_audio_to_flp", _never)
    monkeypatch.setattr(kit_builder, "build_kit", _never)
    monkeypatch.setattr(live_audio, "capture_live", _never)
    monkeypatch.setattr(sample_library, "search_samples", _never)
    monkeypatch.setattr(variations, "generate_plugin_variations", _never)
    monkeypatch.setattr(variations, "generate_compose_variations", _never)
    monkeypatch.setattr(plugin_tools, "get_client", _never)
    monkeypatch.setattr(fl_render, "render", _never)
    monkeypatch.setattr(flp_writer, "arrange_flp", _never)
    monkeypatch.setattr(flp_builder, "build_flp", _never)
    monkeypatch.setattr(midi_to_flp, "compile_midi_to_flp", _never)
    monkeypatch.setattr(song_arranger, "arrange_song_from_blueprint", _never)
    monkeypatch.setattr(project_memory, "load_memory", _never)
    monkeypatch.setattr(project_tools._TX_MANAGER, "begin", _never)
    monkeypatch.setattr(project_tools._TX_MANAGER, "queue", _never)
    monkeypatch.setattr(mixer_tools, "get_client", _never)
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_capture_live_section", _never)
    monkeypatch.setattr(mixer_tools.mix_balance, "balance_mix_live", _never)
    monkeypatch.setattr(mixer_tools.mix_balance, "bounce_live_stems", _never)
    monkeypatch.setattr(mixer_tools.ears_pro, "analyze_sections", _never)
    monkeypatch.setattr(mixer_tools.ears_pro, "plan_eq2_limiter_iteration", _never)
    monkeypatch.setattr(mixer_tools.vocal_engine, "measure_vocal_sibilance", _never)
    monkeypatch.setattr(mixer_tools.vocal_engine, "measure_vocal_balance", _never)
    monkeypatch.setattr(mixer_tools.mix_macros, "plan_send", _never)
    monkeypatch.setattr(plugin_database, "resolve", _never)
    monkeypatch.setattr(plugin_database, "resolve_preset", _never)
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())

    calls = [
        lambda: all_tools["audio_separate_stems"](path=safe_wav, output_dir=ws),
        lambda: all_tools["audio_remix_to_flp"](audio_path=safe_wav, output_flp=safe_flp, stems_dir=ws),
        lambda: all_tools["audio_remix_to_flp"](audio_path=safe_wav, output_flp=safe_flp, patch_mine_808=ws),
        lambda: all_tools["audio_build_kit"](output_dir=ws),
        lambda: all_tools["audio_build_kit"](project_path=ws),
        lambda: all_tools["audio_slice"](path=safe_wav, output_dir=ws),
        lambda: all_tools["audio_capture_live"](output_path=ws),
        lambda: all_tools["audio_capture_live"](reference_path=ws),
        lambda: all_tools["audio_search_samples"](similar_to=ws),
        lambda: all_tools["plugin_variations"](index=0, output_dir=ws),
        lambda: all_tools["project_render"](flp_path=safe_flp, output_path=ws),
        lambda: all_tools["project_render"](flp_path=ws),
        lambda: all_tools["project_render"](flp_path=safe_flp, path=ws),
        lambda: all_tools["project_flp_arrange"](source_path=safe_flp, output_path=ws),
        lambda: all_tools["project_flp_build"](output_path=safe_flp, source_path=ws),
        lambda: all_tools["project_flp_build"](output_path=safe_flp, channels=[{"name": "K", "sample_path": ws}]),
        lambda: all_tools["project_midi_to_flp"](midi_path=safe_mid, output_path=safe_flp, source_path=ws),
        lambda: all_tools["project_arrange_song"](project_path=safe_flp, reference_path=ws),
        lambda: all_tools["project_arrange_song"](project_path=safe_flp, assets_dir=ws),
        lambda: all_tools["project_memory_get"](flp_path=ws),
        lambda: all_tools["project_memory_update"](flp_path=ws, preferences={"genre": "trap"}),
        lambda: all_tools["project_tx_begin"](project_path=ws),
        lambda: all_tools["project_tx_queue"](tx_id="tx1", op="graft_channel", payload={"patch_path": ws}),
        lambda: all_tools["mixer_listen"](output_path=ws),
        lambda: all_tools["mixer_listen"](reference_path=ws),
        lambda: all_tools["mixer_bounce_stems"](output_dir=ws),
        lambda: all_tools["mixer_auto_match_reference"](reference_path=ws),
        lambda: all_tools["mixer_balance"](reference_path=ws),
        lambda: all_tools["mixer_analyze_sections"](audio_path=safe_wav, reference_path=ws, bpm=120.0),
        lambda: all_tools["mixer_analyze_sections"](audio_path=safe_wav, spectrogram_png=ws, bpm=120.0),
        lambda: all_tools["mixer_analyze_sections"](audio_path=safe_wav, comparison_png=ws, bpm=120.0),
        lambda: all_tools["mixer_fit_eq2_master"](audio_path=safe_wav, target=ws),
        lambda: all_tools["mixer_vocal_chain"](track=1, audio_path=ws),
        lambda: all_tools["mixer_vocal_balance"](vocal_audio_path=ws, beat_audio_path=safe_wav),
        lambda: all_tools["mixer_load_effect"](track=1, plugin="Fruity Limiter", preset=ws),
        lambda: all_tools["mixer_setup_send"](source_tracks=[1], effect="reverb_return", preset=ws),
        lambda: all_tools["gen_compose_variations"](role="countermelody", output_dir=ws, dry_run=True),
    ]
    for fn in calls:
        with pytest.raises(ValueError, match="empty|control"):
            fn()


def test_empty_string_optional_paths_normalize_to_none(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
    safe_wav = str(allowed / "safe.wav")
    safe_flp = str(allowed / "safe.flp")

    seen: dict[str, Any] = {}
    monkeypatch.setattr(stem_separation, "separate_stems", lambda p, **kw: seen.update(stems=kw["output_dir"]) or {"ok": True})
    monkeypatch.setattr(kit_builder, "build_kit", lambda **kw: seen.update(kit_out=kw["output_dir"], kit_proj=kw["project_path"]) or {"ok": True})
    monkeypatch.setattr(plugin_tools, "get_client", lambda: object())
    monkeypatch.setattr(variations, "generate_plugin_variations", lambda **kw: seen.update(plug_out=kw["output_dir"]) or {"ok": True})
    monkeypatch.setattr(fl_render, "render", lambda flp_p, dst, *a, **k: seen.update(render_dst=dst) or {"ok": True})

    all_tools["audio_separate_stems"](path=safe_wav, output_dir="")
    all_tools["audio_build_kit"](project_path="", output_dir="")
    all_tools["plugin_variations"](index=0, output_dir="")
    all_tools["project_render"](flp_path=safe_flp, output_path="")

    assert seen == {
        "stems": None,
        "kit_out": None,
        "kit_proj": None,
        "plug_out": None,
        "render_dst": None,
    }


# ---------------------------------------------------------------------------
# 6. %FLStudio* / %Data% macro traversal rejection & rehydrated tx guards (R1-H7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_macro",
    [
        r"%FLStudioFactoryData%\..\..\..\..\Windows\System32\drivers\etc\hosts",
        "%FLStudioFactoryData%/../../../etc/passwd",
        r"%Data%\..\secret.wav",
        r"%FLStudioFactoryData%C:\Windows\System32\cmd.exe",
        r"%FLStudioFactoryData%\Packs\kick.wav:Zone.Identifier",
        r"%FLStudioFactoryData%\\evilserver\share\kick.wav",
        "%FLStudioFactoryData%//evilserver/share/kick.wav",
        "%FLStudioFactoryData%\tkick.wav",
        "%FLStudioFactoryData%\nkick.wav",
        "%FLStudioFactoryData%\x00kick.wav",
    ],
)
def test_fl_macro_traversal_and_malformed_macros_rejected(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_macro: str,
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
    monkeypatch.setattr(flp_builder, "build_flp", _never)
    monkeypatch.setattr(project_tools._TX_MANAGER, "queue", _never)

    with pytest.raises(ValueError):
        all_tools["project_flp_build"](
            output_path=str(allowed / "macro.flp"),
            channels=[{"name": "Kick", "kind": "sampler", "sample_path": bad_macro}],
            dry_run=True,
        )

    with pytest.raises(ValueError):
        all_tools["project_tx_queue"](
            tx_id="tx1",
            op="add_channels",
            payload={"channels": [{"name": "Kick", "kind": "sampler", "sample_path": bad_macro}]},
        )


def test_rehydrated_pending_tx_rejected_when_allowed_dirs_narrowed(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    old_dir = tmp_path / "old_dir"
    allowed = tmp_path / "allowed"
    state_dir = tmp_path / "state"
    old_dir.mkdir()
    allowed.mkdir()

    def _build_base(p: Path) -> Path:
        flp_builder.build_flp(
            p,
            tempo=124.0,
            channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
            dry_run=False,
        )
        return p

    old_flp = _build_base(old_dir / "beat.flp")
    in_flp_sample = _build_base(allowed / "inside_sample.flp")
    in_flp_patch = _build_base(allowed / "inside_patch.flp")
    in_flp_ok = _build_base(allowed / "inside_ok.flp")
    old_sample = old_dir / "kick.wav"
    old_sample.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    old_patch = old_dir / "synth.fst"
    old_patch.write_bytes(b"fst")

    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(project_tools, "_changed_flag_check", lambda: None)

    # Session 1 (broad sandbox): open and persist transactions.
    mgr1 = flp_transaction.FlpTransactionManager(state_dir=state_dir, persist_pending=True)
    tx_proj = mgr1.begin(str(old_flp), label="outside project")["tx_id"]
    mgr1.queue(tx_proj, "set_tempo", tempo=135.0)

    tx_sample = mgr1.begin(str(in_flp_sample), label="outside sample")["tx_id"]
    mgr1.queue(tx_sample, "add_channels", channels=[{"name": "Sneaky", "kind": "sampler", "sample_path": str(old_sample)}])

    tx_patch = mgr1.begin(str(in_flp_patch), label="outside patch")["tx_id"]
    mgr1.queue(tx_patch, "graft_channel", patch_path=str(old_patch))

    tx_ok = mgr1.begin(str(in_flp_ok), label="safe inside")["tx_id"]
    mgr1.queue(tx_ok, "set_tempo", tempo=130.0)

    # Session 2: rehydrate pending transactions and narrow FLMCP_ALLOWED_DIRS to `allowed`.
    mgr2 = flp_transaction.FlpTransactionManager(state_dir=state_dir, persist_pending=True)
    assert {t["tx_id"] for t in mgr2.pending()} == {tx_proj, tx_sample, tx_patch, tx_ok}
    monkeypatch.setattr(project_tools, "_TX_MANAGER", mgr2)
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    before_old = old_flp.read_bytes()
    before_sample = in_flp_sample.read_bytes()
    before_patch = in_flp_patch.read_bytes()

    for blocked_id in (tx_proj, tx_sample, tx_patch):
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            all_tools["project_tx_preview"](tx_id=blocked_id)
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            all_tools["project_tx_commit"](tx_id=blocked_id)

    assert old_flp.read_bytes() == before_old
    assert in_flp_sample.read_bytes() == before_sample
    assert in_flp_patch.read_bytes() == before_patch

    # A rehydrated transaction wholly within `allowed` still previews and commits cleanly.
    prev = all_tools["project_tx_preview"](tx_id=tx_ok)
    assert prev["ok"] is True
    committed = all_tools["project_tx_commit"](tx_id=tx_ok)
    assert committed["ok"] is True
    assert flp_parser.inspect_flp(in_flp_ok)["tempo"] == pytest.approx(130.0)


# ---------------------------------------------------------------------------
# 7. Durable-state action_journal.json discovery in project_style_dna (R1-L13)
# ---------------------------------------------------------------------------


def test_project_style_dna_learn_journal_reads_durable_state_journal(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "durable_state"
    profile_file = tmp_path / "profile.json"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv("FLMCP_PROFILE_PATH", str(profile_file))
    monkeypatch.delenv(action_journal.JOURNAL_PATH_ENV, raising=False)

    # Empty live in-memory journal; entries exist only in FLMCP_STATE_DIR/action_journal.json.
    class _EmptyJournal:
        def history(self, limit: int = 50) -> dict[str, Any]:
            return {"entries": []}

    monkeypatch.setattr(action_journal, "get_journal", lambda: _EmptyJournal())
    legacy_path = tmp_path / "legacy_bridge" / "action_journal.json"
    monkeypatch.setattr(action_journal, "default_journal_path", lambda: legacy_path)

    state_journal_path = action_journal.default_state_journal_path()
    assert state_journal_path == state_dir / "action_journal.json"
    durable = action_journal.ActionJournal(persist_path=state_journal_path)
    durable.record("mixer_apply_chain", {"chain": "Punchy Drums"}, result={"ok": True})
    durable.record("mixer_apply_chain", {"chain": "Punchy Drums"}, result={"ok": True})
    e_rb = durable.record("mixer_apply_chain", {"chain": "Muddy Chain"}, result={"ok": True})
    durable.mark_rolled_back(e_rb.id)

    res = all_tools["project_style_dna"](action="learn_journal")
    assert res["ok"] is True
    assert res["entries_considered"] == 3
    assert "Punchy Drums" in res["profile"]["preferred_fx_chains"]
    assert "Muddy Chain" in res["profile"]["avoided_fx_chains"]
    assert profile_file.is_file()

    # Explicit FLMCP_JOURNAL_PATH still takes precedence over FLMCP_STATE_DIR.
    explicit_path = tmp_path / "explicit_journal.json"
    explicit = action_journal.ActionJournal(persist_path=explicit_path)
    explicit.record("mixer_apply_chain", {"chain": "Explicit Only"}, result={"ok": True})
    explicit.record("mixer_apply_chain", {"chain": "Explicit Only"}, result={"ok": True})
    monkeypatch.setenv(action_journal.JOURNAL_PATH_ENV, str(explicit_path))

    res_explicit = all_tools["project_style_dna"](action="learn_journal")
    assert res_explicit["ok"] is True
    assert res_explicit["entries_considered"] == 2
    assert "Explicit Only" in res_explicit["profile"]["preferred_fx_chains"]


# ---------------------------------------------------------------------------
# 8. patch_graft["sample_path"] path_guard enforcement (MR1-H1)
# ---------------------------------------------------------------------------


def test_patch_graft_sample_path_blocked_in_build_queue_and_tx_preview_commit(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MR1-H1: `patch_graft['sample_path']` is validated in `_guard_channel_specs`,
    `project_tx_queue` (`graft_channel` & `add_channels`), and `_guard_tx_paths`."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()

    safe_flp = allowed / "beat.flp"
    flp_builder.build_flp(
        safe_flp,
        tempo=128.0,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        dry_run=False,
    )
    out_sample = outside / "secret.wav"
    out_sample.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    in_sample = allowed / "ok.wav"
    in_sample.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")

    fake_graft_base = {"ok": True, "ev213": b"\x01\x02\x03\x04", "plugin": "Sampler"}

    # 1) Sensitive, NUL, whitespace, and traversal macro paths rejected before touching disk.
    monkeypatch.setattr(flp_builder, "build_flp", _never)
    monkeypatch.setattr(project_tools._TX_MANAGER, "queue", _never)

    bad_inputs = [
        ("~/.ssh/id_rsa", "SSH"),
        (_os_sensitive_path(), "sensitive"),
        (str(allowed / "evil\x00.wav"), "NUL"),
        ("   ", "empty"),
        (r"%FLStudioFactoryData%\..\..\..\..\etc\passwd", "traversal"),
    ]
    for bad_path, match in bad_inputs:
        graft = {**fake_graft_base, "sample_path": bad_path}
        with pytest.raises(ValueError, match=match):
            all_tools["project_flp_build"](
                output_path=str(allowed / "out.flp"),
                channels=[{"name": "G", "kind": "sampler", "patch_graft": graft}],
                dry_run=True,
            )
        with pytest.raises(ValueError, match=match):
            all_tools["project_tx_queue"](
                tx_id="tx1",
                op="graft_channel",
                payload={"patch_graft": graft},
            )
        with pytest.raises(ValueError, match=match):
            all_tools["project_tx_queue"](
                tx_id="tx1",
                op="add_channels",
                payload={"channels": [{"name": "G", "kind": "sampler", "patch_graft": graft}]},
            )

    # 2) FLMCP_ALLOWED_DIRS blocks outside sample_path inside patch_graft on build and queue.
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
    outside_graft = {**fake_graft_base, "sample_path": str(out_sample)}
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["project_flp_build"](
            output_path=str(allowed / "out.flp"),
            channels=[{"name": "G", "kind": "sampler", "patch_graft": outside_graft}],
            dry_run=True,
        )
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["project_tx_queue"](
            tx_id="tx1",
            op="graft_channel",
            payload={"patch_graft": outside_graft},
        )
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        all_tools["project_tx_queue"](
            tx_id="tx1",
            op="add_channels",
            payload={"channels": [{"name": "G", "kind": "sampler", "patch_graft": outside_graft}]},
        )

    # 3) _guard_tx_paths blocks patch_graft['sample_path'] when FLMCP_ALLOWED_DIRS narrows after queue.
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    mgr = flp_transaction.FlpTransactionManager(persist_pending=False)
    monkeypatch.setattr(project_tools, "_TX_MANAGER", mgr)
    monkeypatch.setattr(project_tools, "_changed_flag_check", lambda: None)

    tx_graft = mgr.begin(safe_flp, label="graft outside")["tx_id"]
    mgr.queue(tx_graft, "graft_channel", patch_graft=outside_graft)

    tx_add = mgr.begin(safe_flp, label="add_channels graft outside")["tx_id"]
    mgr.queue(
        tx_add,
        "add_channels",
        channels=[{"name": "G", "kind": "sampler", "patch_graft": outside_graft}],
    )

    tx_safe = mgr.begin(safe_flp, label="safe macro graft")["tx_id"]
    mgr.queue(
        tx_safe,
        "graft_channel",
        patch_graft={**fake_graft_base, "sample_path": r"%FLStudioFactoryData%\Packs\kick.wav"},
    )
    tx_safe_in = mgr.begin(safe_flp, label="safe inside graft")["tx_id"]
    mgr.queue(
        tx_safe_in,
        "graft_channel",
        patch_graft={**fake_graft_base, "sample_path": str(in_sample)},
    )

    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
    before_bytes = safe_flp.read_bytes()
    for blocked_tx in (tx_graft, tx_add):
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            all_tools["project_tx_preview"](tx_id=blocked_tx)
        with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
            all_tools["project_tx_commit"](tx_id=blocked_tx)
    assert safe_flp.read_bytes() == before_bytes

    # Safe FL macro and allowed-dir sample_path pass _guard_tx_paths cleanly.
    project_tools._guard_tx_paths(tx_safe, mode="read")
    project_tools._guard_tx_paths(tx_safe_in, mode="write")


def test_relative_fst_traversal_from_deep_cwd_cannot_escape_plugin_db(
    all_tools: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative `..` .fst path that stays inside FLMCP_ALLOWED_DIRS relative to CWD must not
    escape FL's Plugin database root or read an outside file via fst_content_kind."""
    from fl_studio_mcp import fl_handoff, paths

    allowed = tmp_path / "allowed"
    deep_cwd = allowed / "a" / "b" / "c"
    fl_db = tmp_path / "fl_user" / "Plugin database"
    outside = tmp_path / "secret.fst"
    deep_cwd.mkdir(parents=True)
    fl_db.mkdir(parents=True)
    outside.write_bytes(b"FLhd" + b"\x06\x00\x00\x00\x30\x00\x01\x00\x60\x00FLdt\x00\x00\x00\x00")

    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
    monkeypatch.setattr(paths, "plugin_database_dir", lambda: fl_db)
    monkeypatch.setattr(plugin_database, "_factory_plugin_db_dirs", lambda: [])
    monkeypatch.setattr(fl_handoff, "is_supported", lambda: True)
    monkeypatch.chdir(deep_cwd)

    opened: list[Path] = []
    orig_kind = plugin_database.fst_content_kind

    def spy_kind(p: Path) -> str | None:
        opened.append(p)
        return orig_kind(p)

    monkeypatch.setattr(plugin_database, "fst_content_kind", spy_kind)

    with pytest.raises(ValueError, match="preset not found"):
        all_tools["channel_load_instrument"](plugin="../../secret.fst")
    assert opened == []
