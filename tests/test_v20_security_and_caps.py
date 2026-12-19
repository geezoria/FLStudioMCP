"""Wave 2 Audit Fix Pass WF2-B regression tests.

Covers all verified findings R2-H7 through R2-L14:
- [R2-H7] project_flp_preview write/destructive annotation & overwrite=False guard
- [R2-H8] path_guard on default <parent>/<stem>_stems & strict stem model validation
- [R2-H9] action_journal _MANUAL_TOOLS for fl_script_install/project_flp_preview
          and plugin_design_to_target iterations_used==0 / dry_run -> noop
- [R2-M10] Payload caps for fl_script_generate, audio_transcribe_bass,
           audio_transcribe_chords, and audio_search_samples
- [R2-M11] OFFLINE_NON_BLOCKING_TOOLS includes all 7 pure-offline Wave 2A tools
- [R2-M12] sample_library rejects NaN/Inf/bool-as-int numeric parameters
- [R2-L13] _compact._is_mixer_track_tool enables mixer_track -> track on plugin track tools
- [R2-L14] cli.cmd_serve validates token / FLMCP_HTTP_TOKEN before printing stderr notice
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import (
    action_journal,
    cli,
    flp_builder,
    flp_preview,
    http_auth,
    path_guard,
    sample_library,
    server as server_mod,
    sound_design,
    stem_separation,
    stem_transcription,
)
from fl_studio_mcp.action_journal import ActionJournal
from fl_studio_mcp.server import OFFLINE_NON_BLOCKING_TOOLS, _is_non_blocking_tool_call, build_app
from fl_studio_mcp.tools import plugins as plugin_tools
from fl_studio_mcp.tools._compact import _is_mixer_track_tool, apply_canonical_aliases


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_wav(path: Path, *, sr: int = 22050, dur_sec: float = 0.25) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * dur_sec)
    buf = bytearray()
    for i in range(n):
        v = int(round(0.4 * math.sin(2.0 * math.pi * 220.0 * (i / sr)) * 32767.0))
        buf.extend(struct.pack("<hh", v, v))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    return path


def _make_demo_flp(path: Path) -> Path:
    flp_builder.build_flp(
        path,
        tempo=128.0,
        title="WF2-B Demo",
        channels=[{"name": "Lead", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[
            {
                "index": 1,
                "name": "Main",
                "notes": [
                    {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.85},
                    {"channel": 0, "midi": 64, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.85},
                ],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        auto_graft_factory=False,
        dry_run=False,
    )
    return path


def _create_dir_link(link_path: Path, target_dir: Path) -> None:
    """Create a directory symlink (POSIX) or NTFS junction / symlink (Windows)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        res = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and link_path.exists():
            return
    os.symlink(str(target_dir), str(link_path), target_is_directory=True)


def _sensitive_path() -> str:
    if sys.platform == "win32":
        sys_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
        return str(Path(sys_root) / "System32" / "drivers" / "etc" / "hosts")
    return "/etc/passwd"


# ---------------------------------------------------------------------------
# [R2-H7] project_flp_preview overwrite guard & @tools.write(destructive=True)
# ---------------------------------------------------------------------------


def test_r2_h7_project_flp_preview_annotations_and_overwrite_guard(monkeypatch, tmp_path: Path):
    flp = _make_demo_flp(tmp_path / "Beat.flp")
    existing_wav = tmp_path / "existing.wav"
    sentinel = b"USER_PRECIOUS_MASTER_WAV_DO_NOT_OVERWRITE"
    existing_wav.write_bytes(sentinel)

    # 1. Direct API: overwrite=False (default) refuses to clobber an existing WAV
    with pytest.raises(FileExistsError, match="overwrite=True"):
        flp_preview.render_flp_preview(flp, output_path=existing_wav, max_seconds=1.0)
    assert existing_wav.read_bytes() == sentinel

    # Non-bool overwrite rejected
    with pytest.raises(ValueError, match="overwrite must be a bool"):
        flp_preview.render_flp_preview(flp, output_path=tmp_path / "x.wav", overwrite="yes")  # type: ignore[arg-type]

    # 2. Direct API: overwrite=True replaces cleanly
    res_ow = flp_preview.render_flp_preview(flp, output_path=existing_wav, overwrite=True, max_seconds=1.0)
    assert res_ow["ok"] is True
    assert existing_wav.read_bytes()[:4] == b"RIFF"

    # 3. Direct API: output_path=None always writes a fresh unique temp file (even with overwrite=False)
    r1 = flp_preview.render_flp_preview(flp, output_path=None, max_seconds=1.0)
    r2 = flp_preview.render_flp_preview(flp, output_path=None, max_seconds=1.0)
    assert r1["ok"] is True and r2["ok"] is True
    assert r1["output_path"] != r2["output_path"]
    for p in (Path(r1["output_path"]), Path(r2["output_path"])):
        assert p.is_file()
        p.unlink(missing_ok=True)

    # 4. Flat MCP annotations & compact router overwrite protection
    existing_wav2 = tmp_path / "existing_mcp.wav"
    existing_wav2.write_bytes(sentinel)

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")
        all_tools = {t.name: t for t in await build_app().list_tools()}
        ann = all_tools["project_flp_preview"].annotations
        assert ann.read_only_hint is False
        assert ann.destructive_hint is True

        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            blocked = await client.call_tool(
                "fl_flp",
                {
                    "action": "flp_preview",
                    "args": {"path": str(flp), "output_path": str(existing_wav2), "max_seconds": 1.0, "include_media": False},
                },
            )
            assert blocked.is_error
            assert "overwrite=true" in blocked.content[0].text.lower()
            assert existing_wav2.read_bytes() == sentinel

            allowed = await client.call_tool(
                "fl_flp",
                {
                    "action": "flp_preview",
                    "args": {
                        "path": str(flp),
                        "output_path": str(existing_wav2),
                        "overwrite": True,
                        "max_seconds": 1.0,
                        "include_media": False,
                    },
                },
            )
            assert not allowed.is_error, allowed.content[0].text
            assert allowed.structured_content["ok"] is True
            assert existing_wav2.read_bytes()[:4] == b"RIFF"

            # output_path omitted writes a fresh temp file cleanly
            temp_res = await client.call_tool(
                "fl_flp",
                {"action": "flp_preview", "args": {"path": str(flp), "max_seconds": 1.0, "include_media": False}},
            )
            assert not temp_res.is_error, temp_res.content[0].text
            tmp_wav = Path(temp_res.structured_content["output_path"])
            assert tmp_wav.is_file()
            tmp_wav.unlink(missing_ok=True)

    run(exercise)


# ---------------------------------------------------------------------------
# [R2-H8] Default stems dir path_guard & strict stem model validation
# ---------------------------------------------------------------------------


def test_r2_h8_default_stems_dir_symlink_escape_blocked(monkeypatch, tmp_path: Path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    song = _write_wav(allowed / "track.wav")
    escaped_target = outside / "escaped_stems"
    track_stems_link = allowed / "track_stems"
    _create_dir_link(track_stems_link, escaped_target)

    out_flp = allowed / "myremix.flp"
    escaped_remix_target = outside / "escaped_remix_stems"
    remix_stems_link = allowed / "myremix_stems"
    _create_dir_link(remix_stems_link, escaped_remix_target)

    try:
        # 1. Direct stem_separation.separate_stems blocks symlinked default <parent>/<stem>_stems
        with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
            stem_separation.separate_stems(song, backend="dsp")
        assert not any(escaped_target.iterdir())

        # 2. Direct stem_separation.remix_audio_to_flp blocks symlinked default <flp>_stems (even dry_run=True)
        with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
            stem_separation.remix_audio_to_flp(song, out_flp, backend="dsp", dry_run=True)
        with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
            stem_separation.remix_audio_to_flp(song, out_flp, backend="dsp", dry_run=False)
        assert not any(escaped_remix_target.iterdir())

        # 3. MCP tools block BEFORE invoking stem_separation
        called: list[str] = []
        monkeypatch.setattr(stem_separation, "separate_stems", lambda *a, **kw: called.append("sep") or {"ok": True})
        monkeypatch.setattr(stem_separation, "remix_audio_to_flp", lambda *a, **kw: called.append("rem") or {"ok": True})

        async def exercise():
            monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
            async with Client(build_app()) as client:
                r_sep = await client.call_tool(
                    "fl_audio",
                    {"action": "separate_stems", "args": {"path": str(song), "backend": "dsp"}},
                )
                assert r_sep.is_error
                assert "FLMCP_ALLOWED_DIRS" in r_sep.content[0].text

                r_rem = await client.call_tool(
                    "fl_audio",
                    {
                        "action": "remix_to_flp",
                        "args": {"audio_path": str(song), "output_flp": str(out_flp), "backend": "dsp", "dry_run": False},
                    },
                )
                assert r_rem.is_error
                assert "FLMCP_ALLOWED_DIRS" in r_rem.content[0].text

        run(exercise)
        assert called == []
    finally:
        for lnk in (track_stems_link, remix_stems_link):
            if lnk.exists() or lnk.is_symlink():
                try:
                    lnk.unlink()
                except OSError:
                    lnk.rmdir()


def test_r2_h8_stem_model_validation_blocks_injection_and_guards_checkpoints(monkeypatch, tmp_path: Path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))

    song = _write_wav(allowed / "song.wav")
    good_ckpt = allowed / "custom_bs.ckpt"
    good_ckpt.write_bytes(b"fake-ckpt")
    good_onnx = allowed / "custom_bs.onnx"
    good_onnx.write_bytes(b"fake-onnx")
    bad_ext = allowed / "evil.py"
    bad_ext.write_text("print('pwn')", encoding="utf-8")
    outside_ckpt = outside / "outside.ckpt"
    outside_ckpt.write_bytes(b"outside-ckpt")

    # Valid bare names pass across all backends
    for ok_bare in ("htdemucs", "htdemucs_ft", "model_bs_roformer_ep_317_sdr_12.9755.ckpt", "mdx_extra_q"):
        assert stem_separation.validate_stem_model(ok_bare, backend="demucs") == ok_bare
        assert stem_separation.validate_stem_model(ok_bare, backend="bs_roformer") == ok_bare
        assert stem_separation.validate_stem_model(ok_bare, backend="auto") == ok_bare

    # Flag injection, traversal, whitespace, control chars, ADS rejected everywhere
    bad_bare_models = [
        "-n",
        "--out=/tmp/pwn",
        "--device=cpu",
        "..",
        "foo..bar",
        "htdemucs; whoami",
        "htdemucs\n--out",
        "htdemucs\x00evil",
        "",
        "   ",
        "bad name",
        "model.ckpt:Zone.Identifier",
    ]
    for bad_m in bad_bare_models:
        for backend in ("demucs", "bs_roformer", "auto", "dsp"):
            with pytest.raises(ValueError):
                stem_separation.validate_stem_model(bad_m, backend=backend)

    # Path-like checkpoints ALWAYS rejected for demucs (and dsp)
    for path_m in (str(good_ckpt), "../htdemucs.ckpt", "sub/model.ckpt", r"sub\model.ckpt"):
        with pytest.raises(ValueError, match="demucs"):
            stem_separation.validate_stem_model(path_m, backend="demucs")
        with pytest.raises(ValueError, match="dsp"):
            stem_separation.validate_stem_model(path_m, backend="dsp")

    # Path-like checkpoints for bs_roformer: guarded + existing + extension-restricted
    assert Path(stem_separation.validate_stem_model(str(good_ckpt), backend="bs_roformer")) == good_ckpt.resolve()
    assert Path(stem_separation.validate_stem_model(str(good_onnx), backend="bs_roformer")) == good_onnx.resolve()

    with pytest.raises(ValueError):
        stem_separation.validate_stem_model(_sensitive_path(), backend="bs_roformer")
    with pytest.raises(ValueError, match="FLMCP_ALLOWED_DIRS"):
        stem_separation.validate_stem_model(str(outside_ckpt), backend="bs_roformer")
    with pytest.raises(ValueError, match="not found"):
        stem_separation.validate_stem_model(str(allowed / "missing.ckpt"), backend="bs_roformer")
    with pytest.raises(ValueError, match="extension"):
        stem_separation.validate_stem_model(str(bad_ext), backend="bs_roformer")

    # backend='auto' resolving to 'demucs' still rejects path-like checkpoints in separate_stems
    monkeypatch.setattr(
        stem_separation,
        "detect_stem_capabilities",
        lambda: {
            "recommended_backend": "demucs",
            "dsp_available": True,
            "bs_roformer_available": False,
            "demucs_available": True,
            "onnxruntime_available": False,
            "torch_device": "cpu",
            "platform": sys.platform,
        },
    )
    with pytest.raises(ValueError, match="demucs"):
        stem_separation.separate_stems(song, output_dir=allowed / "out", backend="auto", model=str(good_ckpt))

    # MCP fl_audio(action='separate_stems') rejects injected models before invoking backend
    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            for bad_args in (
                {"path": str(song), "output_dir": str(allowed / "o1"), "backend": "demucs", "model": "--out=/evil"},
                {"path": str(song), "output_dir": str(allowed / "o2"), "backend": "demucs", "model": str(good_ckpt)},
                {"path": str(song), "output_dir": str(allowed / "o3"), "backend": "bs_roformer", "model": str(outside_ckpt)},
                {"path": str(song), "output_dir": str(allowed / "o4"), "backend": "bs_roformer", "model": str(bad_ext)},
            ):
                rej = await client.call_tool("fl_audio", {"action": "separate_stems", "args": bad_args})
                assert rej.is_error, f"Expected error for {bad_args}"

    run(exercise)


# ---------------------------------------------------------------------------
# [R2-H9] ActionJournal _MANUAL_TOOLS & plugin_design_to_target noop
# ---------------------------------------------------------------------------


def test_r2_h9_action_journal_manual_tools_and_design_noop(monkeypatch):
    assert "fl_script_install" in action_journal._MANUAL_TOOLS
    assert "project_flp_preview" in action_journal._MANUAL_TOOLS

    journal = ActionJournal(persist=False)

    # 1. fl_script_install(dry_run=False) & project_flp_preview -> 'manual' (NEVER invokes project.undo!)
    e_install = journal.record(
        "fl_script_install",
        {"name": "My_Arp", "dry_run": False},
        result={"ok": True, "installed": True, "dry_run": False},
        ok=True,
    )
    assert e_install is not None and e_install.strategy == "manual"

    e_install_dry = journal.record(
        "fl_script_install",
        {"name": "My_Arp", "dry_run": True},
        result={"ok": True, "installed": False, "dry_run": True},
        ok=True,
    )
    assert e_install_dry is not None and e_install_dry.strategy == "noop"

    e_preview = journal.record(
        "project_flp_preview",
        {"path": "beat.flp", "output_path": "beat.wav"},
        result={"ok": True, "output_path": "beat.wav"},
        ok=True,
    )
    assert e_preview is not None and e_preview.strategy == "manual"

    bridge_calls: list[str] = []

    class _SpyClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            bridge_calls.append(action)
            return {"ok": True}

    monkeypatch.setattr(action_journal, "get_client", lambda: _SpyClient())
    rb = journal.rollback(steps=3, dry_run=False, allow_global_undo=True, skip_blocked=True)
    assert bridge_calls == [], f"fl_rollback must NEVER invoke FL project.undo on manual/noop tools: {bridge_calls}"
    assert rb["results"] and all(r.get("skipped") is True and r.get("strategy") == "manual" for r in rb["results"])
    assert set(rb["skipped"]) == {e_install.id, e_preview.id}

    # 2. plugin_design_to_target: iterations_used == 0 or dry_run -> 'noop'; iterations_used > 0 -> 'fl_undo'
    e_zero = journal.record(
        "plugin_design_to_target",
        {"channel": 0, "intent": "plucky_lead", "dry_run": False},
        result={"ok": True, "dry_run": False, "iterations_used": 0},
        ok=True,
    )
    assert e_zero is not None and e_zero.strategy == "noop"

    e_dry = journal.record(
        "plugin_design_to_target",
        {"channel": 0, "intent": "plucky_lead", "dry_run": True},
        result={"ok": True, "dry_run": True, "iterations_used": 0},
        ok=True,
    )
    assert e_dry is not None and e_dry.strategy == "noop"

    e_live = journal.record(
        "plugin_design_to_target",
        {"channel": 0, "intent": "plucky_lead", "dry_run": False},
        result={"ok": True, "dry_run": False, "iterations_used": 4},
        ok=True,
    )
    assert e_live is not None and e_live.strategy == "fl_undo"


# ---------------------------------------------------------------------------
# [R2-M10] Payload Caps (fl_script_generate, transcribe_bass/chords, search_samples)
# ---------------------------------------------------------------------------


def test_r2_m10_fl_script_generate_caps_events_and_omits_custom_code_echo(monkeypatch):
    # Custom Piano Roll script emitting 300 notes
    pr_code = (
        "import flpianoroll as flp\n"
        "def createDialog():\n"
        "    return flp.ScriptDialog('ManyNotes', 'Emits 300 notes')\n"
        "def apply(form):\n"
        "    flp.score.clearNotes()\n"
        "    for i in range(300):\n"
        "        n = flp.Note()\n"
        "        n.number = 60 + (i % 12)\n"
        "        n.time = i * 12\n"
        "        n.length = 12\n"
        "        n.velocity = 0.8\n"
        "        flp.score.addNote(n)\n"
    )
    # Custom VFX script emitting 240 voices (20 per trigger x 12 triggers)
    vfx_code = (
        "import vfx\n"
        "def onTriggerVoice(incomingVoice):\n"
        "    for k in range(20):\n"
        "        v = vfx.Voice(incomingVoice)\n"
        "        v.note = min(127, incomingVoice.note + (k % 12))\n"
        "        v.trigger()\n"
    )
    in_voices = [{"note": 60, "tick": i, "length": 4, "velocity": 0.8} for i in range(12)]

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            # 1. Default cap (128) on Piano Roll custom code + NO code echo
            r_pr = await client.call_tool(
                "fl_piano_roll",
                {"action": "script_generate", "args": {"code": pr_code, "kind": "piano_roll"}},
            )
            assert not r_pr.is_error, r_pr.content[0].text
            pd = r_pr.structured_content
            assert pd["ok"] is True
            assert "code" not in pd
            assert pd["code_provided"] is True
            assert pd["code_chars"] == len(pr_code)
            assert pd["simulation"]["output_count"] == 300
            assert len(pd["simulation"]["output_notes"]) == 128
            assert pd["simulation"]["truncated"] is True

            # 2. Custom max_preview_events=16 on VFX custom code + total_emitted preserved
            r_vfx = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "script_generate",
                    "args": {
                        "code": vfx_code,
                        "kind": "vfx",
                        "trigger_voices": in_voices,
                        "ticks": 16,
                        "max_preview_events": 10,
                    },
                },
            )
            assert not r_vfx.is_error, r_vfx.content[0].text
            vd = r_vfx.structured_content
            assert vd["ok"] is True
            assert "code" not in vd
            assert vd["code_provided"] is True and vd["code_chars"] == len(vfx_code)
            assert vd["simulation"]["emitted_count"] == 240
            assert vd["simulation"]["total_emitted"] == 240
            assert len(vd["simulation"]["emitted_voices"]) == 10
            assert len(vd["simulation"]["input_voices"]) == 10
            assert vd["simulation"]["truncated"] is True

            # 3. Template generation STILL returns `code`
            r_tpl = await client.call_tool(
                "fl_piano_roll",
                {"action": "script_generate", "args": {"template_id": "pr_euclidean_rhythm"}},
            )
            assert not r_tpl.is_error, r_tpl.content[0].text
            td = r_tpl.structured_content
            assert td["ok"] is True
            assert isinstance(td.get("code"), str) and "def apply" in td["code"]
            assert td["simulation"]["truncated"] is False

            # 4. Invalid max_preview_events rejected
            for bad_cap in (True, False, 0, -5, 1025):
                rej = await client.call_tool(
                    "fl_piano_roll",
                    {
                        "action": "script_generate",
                        "args": {"template_id": "pr_euclidean_rhythm", "max_preview_events": bad_cap},
                    },
                )
                assert rej.is_error

    run(exercise)


def test_r2_m10_audio_transcribe_caps_and_search_limit(monkeypatch, tmp_path: Path):
    wav = _write_wav(tmp_path / "stem.wav")

    fake_bass_notes = [
        {"midi": 36 + (i % 12), "time_bars": i * 0.125, "duration_bars": 0.12, "velocity": 0.85}
        for i in range(400)
    ]
    fake_chords = [
        {"root": "C", "quality": "major", "label": "C", "start_bar": float(i), "end_bar": float(i + 1), "confidence": 0.9, "midi_notes": [60, 64, 67]}
        for i in range(300)
    ]
    fake_chord_notes = [
        {"midi": 60 + (i % 7), "time_bars": i * 0.25, "duration_bars": 0.24, "velocity": 0.75}
        for i in range(900)
    ]
    fake_melody_notes = [
        {"midi": 72 + (i % 7), "time_bars": i * 0.25, "duration_bars": 0.2, "velocity": 0.8, "confidence": 0.9}
        for i in range(350)
    ]

    monkeypatch.setattr(
        stem_transcription,
        "transcribe_bass_stem",
        lambda *_a, **_kw: {
            "ok": True,
            "bpm": 120.0,
            "bars": 50.0,
            "notes": list(fake_bass_notes),
            "key_hint": "C minor",
            "note_count": len(fake_bass_notes),
            "slide_count": 0,
        },
    )
    monkeypatch.setattr(
        stem_transcription,
        "transcribe_harmonic_stem",
        lambda *_a, **_kw: {
            "ok": True,
            "bpm": 120.0,
            "bars": 300.0,
            "chords": list(fake_chords),
            "chord_notes": list(fake_chord_notes),
            "melody_notes": list(fake_melody_notes),
            "progression_summary": "C | Am",
        },
    )
    monkeypatch.setattr(sample_library, "search_samples", lambda **kw: {"ok": True, "limit": kw["limit"], "results": []})

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            # Bass default cap = 256
            b_def = await client.call_tool("fl_audio", {"action": "transcribe_bass", "args": {"audio_path": str(wav)}})
            assert not b_def.is_error, b_def.content[0].text
            bd = b_def.structured_content
            assert len(bd["notes"]) == 256
            assert bd["total_notes"] == 400
            assert bd["truncated"] is True

            # Bass explicit cap = 15, and clamping high/low
            b_15 = await client.call_tool(
                "fl_audio", {"action": "transcribe_bass", "args": {"audio_path": str(wav), "max_notes": 15}}
            )
            assert len(b_15.structured_content["notes"]) == 15
            assert b_15.structured_content["truncated"] is True

            b_clamp_lo = await client.call_tool(
                "fl_audio", {"action": "transcribe_bass", "args": {"audio_path": str(wav), "max_notes": 0}}
            )
            assert len(b_clamp_lo.structured_content["notes"]) == 1

            b_clamp_hi = await client.call_tool(
                "fl_audio", {"action": "transcribe_bass", "args": {"audio_path": str(wav), "max_notes": 5000}}
            )
            assert len(b_clamp_hi.structured_content["notes"]) == 400
            assert b_clamp_hi.structured_content["truncated"] is False

            # Bool rejected for max_notes on bass & chords
            for act in ("transcribe_bass", "transcribe_chords"):
                for bad_bool in (True, False):
                    rej = await client.call_tool(
                        "fl_audio", {"action": act, "args": {"audio_path": str(wav), "max_notes": bad_bool}}
                    )
                    assert rej.is_error

            # Chords default cap = 256 across chords, chord_notes, melody_notes
            c_def = await client.call_tool("fl_audio", {"action": "transcribe_chords", "args": {"audio_path": str(wav)}})
            assert not c_def.is_error, c_def.content[0].text
            cd = c_def.structured_content
            assert len(cd["chords"]) == 256
            assert len(cd["chord_notes"]) == 256
            assert len(cd["melody_notes"]) == 256
            assert cd["total_chords"] == 300
            assert cd["total_chord_notes"] == 900
            assert cd["total_melody_notes"] == 350
            assert cd["total_notes"] == 1250
            assert cd["truncated"] is True

            # audio_search_samples limit strictly validated 1..200 (rejects >200, <1, bool)
            ok_200 = await client.call_tool("fl_audio", {"action": "search_samples", "args": {"limit": 200}})
            assert not ok_200.is_error
            for bad_lim in (0, -1, 201, 10000, True, False):
                rej = await client.call_tool("fl_audio", {"action": "search_samples", "args": {"limit": bad_lim}})
                assert rej.is_error, f"Expected limit={bad_lim!r} to fail"

    run(exercise)


# ---------------------------------------------------------------------------
# [R2-M11] Pure-offline Wave 2A tools in OFFLINE_NON_BLOCKING_TOOLS
# ---------------------------------------------------------------------------


def test_r2_m11_wave2a_offline_tools_are_non_blocking():
    expected_offline = {
        "project_flp_preview": ("fl_flp", "flp_preview"),
        "audio_transcribe_bass": ("fl_audio", "transcribe_bass"),
        "audio_transcribe_chords": ("fl_audio", "transcribe_chords"),
        "audio_extract_groove": ("fl_audio", "extract_groove"),
        "fl_script_list": ("fl_piano_roll", "script_list"),
        "fl_script_generate": ("fl_piano_roll", "script_generate"),
        "fl_script_install": ("fl_piano_roll", "script_install"),
    }
    for tool_name, (router_name, action_name) in expected_offline.items():
        assert tool_name in OFFLINE_NON_BLOCKING_TOOLS, f"{tool_name} missing from OFFLINE_NON_BLOCKING_TOOLS"
        assert _is_non_blocking_tool_call(tool_name, {}) is True
        assert _is_non_blocking_tool_call(router_name, {"action": action_name, "args": {}}) is True

    # Live closed-loop tools MUST remain serialized behind fl_state_lock
    for live_tool in ("plugin_design_to_target", "mixer_converge_mix"):
        assert live_tool not in OFFLINE_NON_BLOCKING_TOOLS
        assert _is_non_blocking_tool_call(live_tool, {}) is False


# ---------------------------------------------------------------------------
# [R2-M12] sample_library rejects NaN / Inf / bool-as-int
# ---------------------------------------------------------------------------


def test_r2_m12_sample_library_rejects_nan_inf_and_bool(tmp_path: Path):
    pack = tmp_path / "pack"
    _write_wav(pack / "kick_120bpm.wav")
    db = tmp_path / "samples.sqlite"

    # index_samples max_files validation
    for bad_max in (True, False, 0, -10, float("nan"), float("inf"), float("-inf"), 1.5):
        with pytest.raises(ValueError, match="max_files"):
            sample_library.index_samples(folders=[pack], db_path=db, max_files=bad_max)  # type: ignore[arg-type]

    # Build a valid index so search_samples tests reach validation cleanly
    idx = sample_library.index_samples(folders=[pack], db_path=db, max_files=10)
    assert idx["ok"] is True

    # search_samples limit validation (1..200, no bool/NaN/Inf)
    for bad_lim in (True, False, 0, -1, 201, float("nan"), float("inf"), float("-inf"), 5.5):
        with pytest.raises(ValueError, match="limit"):
            sample_library.search_samples(limit=bad_lim, db_path=db)  # type: ignore[arg-type]

    # bpm, bpm_tolerance, duration_min, duration_max reject bool, NaN, Inf, -Inf
    non_finite_and_bools: tuple[Any, ...] = (True, False, float("nan"), float("inf"), float("-inf"))
    for bad_val in non_finite_and_bools:
        with pytest.raises(ValueError, match="bpm"):
            sample_library.search_samples(bpm=bad_val, db_path=db)
        with pytest.raises(ValueError, match="bpm_tolerance"):
            sample_library.search_samples(bpm_tolerance=bad_val, db_path=db)
        with pytest.raises(ValueError, match="duration_min"):
            sample_library.search_samples(duration_min=bad_val, db_path=db)
        with pytest.raises(ValueError, match="duration_max"):
            sample_library.search_samples(duration_max=bad_val, db_path=db)

    # Negative/zero invalid numeric bounds rejected too
    with pytest.raises(ValueError, match="bpm"):
        sample_library.search_samples(bpm=0.0, db_path=db)
    with pytest.raises(ValueError, match="bpm_tolerance"):
        sample_library.search_samples(bpm_tolerance=-1.0, db_path=db)
    with pytest.raises(ValueError, match="duration_min"):
        sample_library.search_samples(duration_min=-0.1, db_path=db)
    with pytest.raises(ValueError, match="duration_max"):
        sample_library.search_samples(duration_max=-0.1, db_path=db)

    # Valid finite search still succeeds
    ok = sample_library.search_samples(limit=200, bpm=120.0, bpm_tolerance=5.0, duration_min=0.0, duration_max=5.0, db_path=db)
    assert ok["ok"] is True


# ---------------------------------------------------------------------------
# [R2-L13] _compact._is_mixer_track_tool enables mixer_track -> track on plugin track tools
# ---------------------------------------------------------------------------


def test_r2_l13_compact_mixer_track_alias_for_plugin_track_tools(monkeypatch):
    plugin_track_tools = (
        "plugin_list_mixer_track",
        "plugin_design_to_target",
        "plugin_semantic_map",
        "plugin_shape_sound",
    )
    for tname in plugin_track_tools:
        assert _is_mixer_track_tool(tname) is True
        assert apply_canonical_aliases({"mixer_track": 3, "slot": 1}, {"track", "slot"}, tool_name=tname) == {
            "track": 3,
            "slot": 1,
        }

    # Non-mixer track tools remain untouched
    for bad_tname in ("playlist_mute_track", "piano_roll_import_midi", "project_flp_add_automation"):
        assert _is_mixer_track_tool(bad_tname) is False
        assert apply_canonical_aliases({"mixer_track": 3}, {"track"}, tool_name=bad_tname) == {"mixer_track": 3}

    # End-to-end compact router dispatch: fl_plugins(action='semantic_map', args={'mixer_track': 2, 'slot': 0})
    seen: list[tuple[str, dict[str, Any]]] = []

    class _StubClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            seen.append((action, params))
            if action == "plugins.name":
                return {"ok": True, "name": "Fruity Parametric EQ 2"}
            if action == "plugins.params":
                return {"ok": True, "total": 0, "params": []}
            return {"ok": True}

    monkeypatch.setattr(plugin_tools, "get_client", lambda: _StubClient())
    monkeypatch.setattr(
        sound_design,
        "map_plugin_controls",
        lambda _c, **kw: seen.append(("map_controls", kw)) or {"ok": True, "plugin": "PEQ2", "controls": {}},
    )

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            res = await client.call_tool(
                "fl_plugins",
                {"action": "semantic_map", "args": {"mixer_track": 2, "slot": 0}},
            )
            assert not res.is_error, res.content[0].text
            assert res.structured_content["location"] == "mixer"
            assert res.structured_content["index"] == 2

    run(exercise)


# ---------------------------------------------------------------------------
# [R2-L14] CLI validates token / FLMCP_HTTP_TOKEN before printing stderr auth notice
# ---------------------------------------------------------------------------


def test_r2_l14_cli_no_premature_auth_notice_on_invalid_token(monkeypatch, capsys):
    serve_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(server_mod, "main", lambda **kw: serve_calls.append(kw))

    # 1. Empty / whitespace FLMCP_HTTP_TOKEN -> exit 2, NO auth/loopback/ephemeral notice, serve() NOT called
    for bad_env in ("", "   ", "\t\n"):
        monkeypatch.setenv(http_auth.HTTP_TOKEN_ENV, bad_env)
        assert cli.main(["serve", "--http"]) == 2
        cap = capsys.readouterr()
        assert cap.out == ""
        assert "error:" in cap.err.lower()
        assert "bearer authentication enabled" not in cap.err.lower()
        assert "loopback-only" not in cap.err.lower()
        assert "ephemeral bearer token" not in cap.err.lower()
        assert serve_calls == []

    # 2. Too-short FLMCP_HTTP_TOKEN -> exit 2, NO "bearer authentication enabled" notice!
    monkeypatch.setenv(http_auth.HTTP_TOKEN_ENV, "short-tok")
    assert cli.main(["serve", "--http"]) == 2
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "error:" in cap.err.lower()
    assert "too short" in cap.err.lower()
    assert "bearer authentication enabled" not in cap.err.lower()
    assert serve_calls == []

    # 3. Invalid --token (empty / too short / padded whitespace) -> exit 2, NO auth notice!
    monkeypatch.delenv(http_auth.HTTP_TOKEN_ENV, raising=False)
    for bad_tok in ("", "short", "  valid-long-token-123  ", "bad\ttoken-123456"):
        assert cli.main(["serve", "--http", "--token", bad_tok]) == 2
        cap = capsys.readouterr()
        assert cap.out == ""
        assert "error:" in cap.err.lower()
        assert "bearer authentication enabled" not in cap.err.lower()
        assert serve_calls == []

    # 4. Valid FLMCP_HTTP_TOKEN prints notice without leaking token and invokes serve()
    valid_env = "valid-env-bearer-token-2026"
    monkeypatch.setenv(http_auth.HTTP_TOKEN_ENV, valid_env)
    assert cli.main(["serve", "--http"]) == 0
    cap = capsys.readouterr()
    assert cap.out == ""
    assert f"bearer authentication enabled ({http_auth.HTTP_TOKEN_ENV})" in cap.err
    assert valid_env not in cap.err
    assert len(serve_calls) == 1


# ---------------------------------------------------------------------------
# Compact schema budget check (< 30,000 chars)
# ---------------------------------------------------------------------------


def test_compact_schema_stays_under_30k_chars(monkeypatch):
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise():
        tools = await build_app().list_tools()
        assert len(tools) == 15
        compact_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools]))
        assert compact_chars < 30_000, f"compact_schema_chars={compact_chars} >= 30,000"

    run(exercise)
