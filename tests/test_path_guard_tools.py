"""Tests verifying `path_guard` sandbox enforcement across all file-touching MCP tools,
plus `auto_graft_factory` pass-through and `_TX_MANAGER` persistence hygiene."""

from __future__ import annotations

import inspect
import os
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    audio_synth,
    drum_transcribe,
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
    project_memory,
    sample_library,
    song_arranger,
    state_store,
    stem_separation,
    variations,
    vocal_engine,
)
from fl_studio_mcp.tools import audio as audio_tools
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
    fake_home = tmp_path / "fakehome"
    fake_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))


@pytest.fixture
def all_tools() -> dict[str, Any]:
    reg = _Registrar()
    project_tools.register(reg)
    audio_tools.register(reg)
    plugin_tools.register(reg)
    pr_tools.register(reg)
    voice_tools.register(reg)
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
