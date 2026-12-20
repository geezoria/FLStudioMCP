"""Wave MP8-1 tests: Security Sign-Off (R8-F1..F7) + Reference Mix Match & Delivery Pack Hardening."""

from __future__ import annotations

import io
import json
import math
import os
import struct
import sys
import threading
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from anyio import create_task_group, fail_after, run, to_thread
from mcp.client import Client

from fl_studio_mcp import (
    delivery_pack,
    fl_render,
    flp_builder,
    live_audio,
    midi_io,
    path_guard,
    paths,
    reference_mix_match,
    stem_separation,
)
from fl_studio_mcp.server import (
    OFFLINE_NON_BLOCKING_TOOLS,
    _is_non_blocking_arrange_song,
    _is_non_blocking_delivery_pack,
    _is_non_blocking_tool_call,
    build_app,
)
from fl_studio_mcp.tools import mixer as mixer_tools


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_wav(path: Path, stereo: np.ndarray, sr: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    sf.write(str(path), arr, sr, subtype="PCM_24")
    return path


def _synth_mix(
    sr: int = 44100,
    duration: float = 1.5,
    *,
    band_gains_db: dict[str, float] | None = None,
    width: float = 0.35,
    gain_db: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(7)
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / float(sr)
    gains = band_gains_db or {}

    def _g(name: str) -> float:
        return 10.0 ** (float(gains.get(name, 0.0)) / 20.0)

    env = 0.35 + 0.65 * (0.5 * (1.0 + np.sin(2.0 * math.pi * 2.0 * t))) ** 2
    low = (
        0.14 * _g("sub") * np.sin(2.0 * math.pi * 45.0 * t)
        + 0.14 * _g("low_bass") * np.sin(2.0 * math.pi * 90.0 * t)
    ) * env
    mid_hi = (
        0.10 * _g("upper_bass") * np.sin(2.0 * math.pi * 180.0 * t)
        + 0.10 * _g("low_mid") * np.sin(2.0 * math.pi * 400.0 * t)
        + 0.09 * _g("mid") * np.sin(2.0 * math.pi * 1100.0 * t)
        + 0.07 * _g("presence") * np.sin(2.0 * math.pi * 3500.0 * t)
        + 0.05 * _g("air") * np.sin(2.0 * math.pi * 10000.0 * t)
    ) * env
    side_base = (
        0.10 * _g("upper_bass") * np.cos(2.0 * math.pi * 185.0 * t)
        + 0.10 * _g("low_mid") * np.cos(2.0 * math.pi * 412.0 * t)
        + 0.09 * _g("mid") * np.cos(2.0 * math.pi * 1140.0 * t)
        + 0.07 * _g("presence") * np.cos(2.0 * math.pi * 3650.0 * t)
        + 0.05 * _g("air") * np.cos(2.0 * math.pi * 10300.0 * t)
    ) * env
    w = max(0.0, min(0.95, float(width)))
    side = side_base * (w / max(1e-6, 1.0 - w)) if w > 0.0 else np.zeros(n)
    dither_l = 0.001 * rng.standard_normal(n)
    dither_r = dither_l if w == 0.0 else (0.001 * rng.standard_normal(n))
    stereo = np.stack([low + mid_hi + side + dither_l, low + mid_hi - side + dither_r], axis=1)
    stereo *= 10.0 ** (float(gain_db) / 20.0)
    return stereo.astype(np.float32)


def _make_ogg_in_wav(path: Path, sr: int = 44100, duration: float = 0.5) -> Path:
    stereo = _synth_mix(sr=sr, duration=duration, width=0.25)
    ogg_buf = io.BytesIO()
    sf.write(ogg_buf, stereo, sr, format="OGG", subtype="VORBIS")
    ogg_bytes = ogg_buf.getvalue()
    fmt_chunk = struct.pack("<HHIIHH", 0x674F, 2, sr, sr * 4, 4, 16)
    pad = b"\x00" if (len(ogg_bytes) % 2) else b""
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk
        + b"data" + struct.pack("<I", len(ogg_bytes)) + ogg_bytes + pad
    )
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def _build_flp(
    path: Path,
    *,
    channels: list[dict[str, Any]] | None = None,
    notes: list[dict[str, Any]] | None = None,
    placements: list[dict[str, Any]] | None = None,
    mixer_tracks: dict[str, str] | None = None,
) -> Path:
    default_channels = channels or [
        {"name": "Kick", "kind": "generator", "plugin": "FPC", "mixer_track": 1},
        {"name": "808 Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
        {"name": "Lead Synth", "kind": "generator", "plugin": "Sytrus", "mixer_track": 3},
    ]
    default_notes = notes or [
        {"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.125, "velocity": 0.95},
        {"channel": 0, "midi": 36, "start_bar": 0.5, "length_bars": 0.125, "velocity": 0.90},
        {"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 0.45, "velocity": 0.92},
        {"channel": 1, "midi": 41, "start_bar": 0.5, "length_bars": 0.45, "velocity": 0.88},
        {"channel": 2, "midi": 72, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.80},
        {"channel": 2, "midi": 79, "start_bar": 0.5, "length_bars": 0.25, "velocity": 0.84},
    ]
    res = flp_builder.build_flp(
        path,
        tempo=128.0,
        title="MP8 Test Song",
        channels=default_channels,
        patterns=[{"index": 1, "name": "Main", "notes": default_notes}],
        placements=placements,
        mixer_tracks=mixer_tracks or {"1": "Kick", "2": "808 Sub", "3": "Lead Synth"},
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"] is True
    return path


# ---------------------------------------------------------------------------
# 1. [R8-F1 HIGH] Bound MIDI note & channel expansion in delivery_pack.py
# ---------------------------------------------------------------------------

def test_r8_f1_midi_expansion_note_and_channel_bounds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert delivery_pack._MAX_EXPORT_MIDI_NOTES == 200_000
    assert delivery_pack._MAX_EXPORT_MIDI_CHANNELS == 128

    # 1a. Playlist placement loop (6 notes * 3 clips = 18 expanded notes across 3 channels).
    flp_playlist = _build_flp(
        tmp_path / "playlist_bounded.flp",
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0},
            {"pattern": 1, "track": 1, "start_bar": 2.0, "length_bars": 1.0},
            {"pattern": 1, "track": 1, "start_bar": 3.0, "length_bars": 1.0},
        ],
    )
    # Exact limit succeeds.
    monkeypatch.setattr(delivery_pack, "_MAX_EXPORT_MIDI_NOTES", 18)
    monkeypatch.setattr(delivery_pack, "_MAX_EXPORT_MIDI_CHANNELS", 3)
    ok_res = delivery_pack.export_flp_midi_pack(flp_playlist, tmp_path / "midi_ok")
    assert ok_res["ok"] is True and ok_res["note_count"] == 18

    # Exceeding note limit in playlist loop fails BEFORE creating output directory.
    monkeypatch.setattr(delivery_pack, "_MAX_EXPORT_MIDI_NOTES", 17)
    out_over_notes = tmp_path / "midi_over_notes"
    with pytest.raises(ValueError, match="maximum expanded note limit"):
        delivery_pack.export_flp_midi_pack(flp_playlist, out_over_notes)
    assert not out_over_notes.exists()

    # Exceeding channel limit in playlist loop fails cleanly.
    monkeypatch.setattr(delivery_pack, "_MAX_EXPORT_MIDI_NOTES", 100)
    monkeypatch.setattr(delivery_pack, "_MAX_EXPORT_MIDI_CHANNELS", 2)
    with pytest.raises(ValueError, match="maximum channel count"):
        delivery_pack.export_flp_midi_pack(flp_playlist, tmp_path / "midi_over_ch")

    # 1b. Pattern fallback loop (no playlist placements: 6 notes across 3 channels).
    flp_fallback = _build_flp(tmp_path / "fallback_bounded.flp", placements=None)
    monkeypatch.setattr(delivery_pack, "_MAX_EXPORT_MIDI_CHANNELS", 10)
    monkeypatch.setattr(delivery_pack, "_MAX_EXPORT_MIDI_NOTES", 5)
    with pytest.raises(ValueError, match="maximum expanded note limit"):
        delivery_pack.export_flp_midi_pack(flp_fallback, tmp_path / "midi_fb_notes")

    monkeypatch.setattr(delivery_pack, "_MAX_EXPORT_MIDI_NOTES", 100)
    monkeypatch.setattr(delivery_pack, "_MAX_EXPORT_MIDI_CHANNELS", 2)
    with pytest.raises(ValueError, match="maximum channel count"):
        delivery_pack.export_flp_midi_pack(flp_fallback, tmp_path / "midi_fb_ch")


# ---------------------------------------------------------------------------
# 2. [R8-F2 HIGH] Bound audio file size & decoded frame allocation
# ---------------------------------------------------------------------------

def test_r8_f2_audio_size_and_frame_limits_before_decode_and_ogg_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert reference_mix_match._MAX_AUDIO_FILE_BYTES == 256 * 1024 * 1024
    assert reference_mix_match._MAX_AUDIO_FRAMES == 48_000 * 60 * 15

    wav = _write_wav(tmp_path / "sample.wav", _synth_mix(sr=44100, duration=0.5))
    ogg_wav = _make_ogg_in_wav(tmp_path / "fl_ogg.wav", sr=44100, duration=0.5)

    # 2a. Oversized file bytes rejected BEFORE _read_stereo_audio is ever called.
    read_called = False
    real_read = stem_separation._read_stereo_audio

    def _spy_read(p: Path):
        nonlocal read_called
        read_called = True
        return real_read(p)

    monkeypatch.setattr(stem_separation, "_read_stereo_audio", _spy_read)
    monkeypatch.setattr(reference_mix_match, "_MAX_AUDIO_FILE_BYTES", 512)
    with pytest.raises(ValueError, match="byte analysis limit"):
        reference_mix_match.analyze_audio_mix_profile(wav)
    assert read_called is False

    # 2b. Oversized frame count rejected via sf.info() BEFORE _read_stereo_audio is called.
    monkeypatch.setattr(reference_mix_match, "_MAX_AUDIO_FILE_BYTES", 256 * 1024 * 1024)
    monkeypatch.setattr(reference_mix_match, "_MAX_AUDIO_FRAMES", 1000)
    with pytest.raises(ValueError, match="frame limit"):
        reference_mix_match.analyze_audio_mix_profile(wav)
    assert read_called is False

    # 2c. FL Ogg-in-WAV (where direct sf.info fails) now probes embedded Ogg header via
    #     sf.info(BytesIO(ogg)) and rejects BEFORE _read_stereo_audio even decodes!
    loud_called = False

    def _spy_loud(*_a: Any, **_kw: Any):
        nonlocal loud_called
        loud_called = True
        raise AssertionError("should not measure loudness past frame limit")

    monkeypatch.setattr(reference_mix_match, "_measure_loudness_with_ogg_fallback", _spy_loud)
    with pytest.raises(ValueError, match="frame limit"):
        reference_mix_match.analyze_audio_mix_profile(ogg_wav)
    assert read_called is False
    assert loud_called is False


# ---------------------------------------------------------------------------
# 3. [R8-F3 MEDIUM] Narrow .mcpb placeholder regex & fail-closed env expansion
# ---------------------------------------------------------------------------

def test_r8_f3_mcpb_placeholder_narrowing_and_fail_closed_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sep = ";" if sys.platform == "win32" else os.pathsep
    studio = tmp_path / "studio_root"
    beats = studio / "beats"
    outside = tmp_path / "outside"
    for d in (studio, beats, outside):
        d.mkdir(parents=True)

    # Blank .mcpb placeholders still return [] cleanly.
    for placeholder in ("${user_config.allowed_dirs}", "  ${user_config.allowed_dirs}  ", "${__dirname}"):
        monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, placeholder)
        assert path_guard.allowed_roots() == []

    # Mixed .mcpb placeholder + real path keeps the real path.
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, f"${{user_config.allowed_dirs}}{sep}{studio}")
    assert path_guard.allowed_roots() == [studio.resolve()]

    # Genuine ${VAR} expands and enforces sandbox containment.
    monkeypatch.setenv("FLMCP_TEST_STUDIO_VAR", str(studio))
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, "${FLMCP_TEST_STUDIO_VAR}")
    assert path_guard.allowed_roots() == [studio.resolve()]
    assert path_guard.guard_path(beats / "song.flp", mode="write") == (beats / "song.flp").resolve()
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        path_guard.guard_path(outside / "leak.flp", mode="read")

    # Genuine ${VAR}/subpath expands cleanly.
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, "${FLMCP_TEST_STUDIO_VAR}/beats")
    assert path_guard.allowed_roots() == [beats.resolve()]

    # Unset ${VAR} FAILS CLOSED instead of silently disabling the sandbox!
    monkeypatch.delenv("FLMCP_UNSET_VAR_999", raising=False)
    for bad_env in (
        "${FLMCP_UNSET_VAR_999}",
        "${FLMCP_UNSET_VAR_999}/beats",
        "${other_ns.allowed_dirs}",
        f"{studio}{sep}${{FLMCP_UNSET_VAR_999}}",
    ):
        monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, bad_env)
        with pytest.raises(ValueError, match="unexpanded environment variable"):
            path_guard.allowed_roots()

    # paths.py ignores genuine .mcpb placeholders but preserves real ${VAR} overrides for expandvars().
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", "${user_config.user_data_dir}")
    assert paths._clean_env_path("FLMCP_USER_DATA_DIR") is None
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", "${__dirname}")
    assert paths._clean_env_path("FLMCP_USER_DATA_DIR") is None
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", "${FLMCP_TEST_STUDIO_VAR}")
    assert paths._clean_env_path("FLMCP_USER_DATA_DIR") == "${FLMCP_TEST_STUDIO_VAR}"
    assert paths.user_data_dir() == studio


# ---------------------------------------------------------------------------
# 4. [R8-F4 MEDIUM] Argument-aware single-FL lock in server.py
# ---------------------------------------------------------------------------

def test_r8_f4_argument_aware_lock_for_delivery_pack_and_arrange_song(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "project_export_delivery_pack" not in OFFLINE_NON_BLOCKING_TOOLS
    assert "project_arrange_song" not in OFFLINE_NON_BLOCKING_TOOLS

    # Helper unit checks
    assert _is_non_blocking_delivery_pack(None) is True
    assert _is_non_blocking_delivery_pack({}) is True
    assert _is_non_blocking_delivery_pack({"dry_run": True, "renderer": "fl"}) is True
    assert _is_non_blocking_delivery_pack({"dry_run": False, "renderer": "preview"}) is True
    assert _is_non_blocking_delivery_pack({"dry_run": False, "renderer": " PREVIEW "}) is True
    assert _is_non_blocking_delivery_pack({"dry_run": False}) is False
    assert _is_non_blocking_delivery_pack({"dry_run": False, "renderer": "auto"}) is False
    assert _is_non_blocking_delivery_pack({"dry_run": False, "renderer": "fl"}) is False
    assert _is_non_blocking_delivery_pack({"dry_run": False, "renderer": "fl_studio"}) is False
    assert _is_non_blocking_delivery_pack({"dry_run": "false", "renderer": "fl"}) is False

    assert _is_non_blocking_arrange_song(None) is True
    assert _is_non_blocking_arrange_song({}) is True
    assert _is_non_blocking_arrange_song({"commit": False}) is True
    assert _is_non_blocking_arrange_song({"commit": True}) is False

    # Flat names
    assert _is_non_blocking_tool_call("project_export_delivery_pack", {}) is True
    assert _is_non_blocking_tool_call("project_export_delivery_pack", {"dry_run": True, "renderer": "fl"}) is True
    assert _is_non_blocking_tool_call("project_export_delivery_pack", {"dry_run": False, "renderer": "preview"}) is True
    assert _is_non_blocking_tool_call("project_export_delivery_pack", {"dry_run": False, "renderer": "auto"}) is False
    assert _is_non_blocking_tool_call("project_export_delivery_pack", {"dry_run": False, "renderer": "fl"}) is False
    assert _is_non_blocking_tool_call("project_export_delivery_pack", {"dry_run": False, "renderer": "fl_studio"}) is False

    assert _is_non_blocking_tool_call("project_arrange_song", {}) is True
    assert _is_non_blocking_tool_call("project_arrange_song", {"commit": False}) is True
    assert _is_non_blocking_tool_call("project_arrange_song", {"commit": True}) is False

    # Router candidates & delivery_pack alias on BOTH fl_flp and fl_project
    for router in ("fl_flp", "fl_project"):
        for act in ("export_delivery_pack", "delivery_pack", "project_export_delivery_pack"):
            assert _is_non_blocking_tool_call(router, {"action": act}) is True
            assert _is_non_blocking_tool_call(router, {"action": act, "args": {"dry_run": True, "renderer": "fl"}}) is True
            assert _is_non_blocking_tool_call(router, {"action": act, "args": {"dry_run": False, "renderer": "preview"}}) is True
            assert _is_non_blocking_tool_call(router, {"action": act, "args": {"dry_run": False, "renderer": "auto"}}) is False
            assert _is_non_blocking_tool_call(router, {"action": act, "args": {"dry_run": False, "renderer": "fl"}}) is False
            assert _is_non_blocking_tool_call(router, {"action": act, "args": {"dry_run": False, "renderer": "fl_studio"}}) is False
        for act in ("arrange_song", "project_arrange_song"):
            assert _is_non_blocking_tool_call(router, {"action": act}) is True
            assert _is_non_blocking_tool_call(router, {"action": act, "args": {"commit": False}}) is True
            assert _is_non_blocking_tool_call(router, {"action": act, "args": {"commit": True}}) is False

    # Live lock proof through MCP server middleware:
    # dry_run=True runs concurrently while fl_state_lock is held; dry_run=False renderer='fl' waits!
    flp_path = _build_flp(tmp_path / "lock_demo.flp")
    live_entered = threading.Event()
    release_live = threading.Event()
    fl_render_entered = threading.Event()

    class HoldingClient:
        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            assert action == "mixer.count"
            live_entered.set()
            release_live.wait(5.0)
            return {"count": 16}

    def _fake_render(*_a: Any, **_kw: Any) -> dict[str, Any]:
        fl_render_entered.set()
        return {"ok": False, "error": "mocked stop"}

    monkeypatch.setattr(mixer_tools, "get_client", HoldingClient)
    monkeypatch.setattr(fl_render, "executable", lambda: Path("/fake/FL64.exe"))
    monkeypatch.setattr(fl_render, "_check_fl_instance_count", lambda fresh=False: 0)
    monkeypatch.setattr(fl_render, "render", _fake_render)
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client, create_task_group() as tg:
            tg.start_soon(client.call_tool, "fl_mixer", {"action": "count"})
            try:
                assert await to_thread.run_sync(live_entered.wait, 2.0)

                # Non-blocking dry_run=True completes immediately while live call holds fl_state_lock.
                with fail_after(2.0):
                    dry = await client.call_tool(
                        "fl_flp",
                        {
                            "action": "delivery_pack",
                            "args": {
                                "flp_path": str(flp_path),
                                "output_dir": str(tmp_path / "dry_pack"),
                                "renderer": "fl",
                                "dry_run": True,
                            },
                        },
                    )
                assert not dry.is_error and dry.structured_content["dry_run"] is True

                # Blocking dry_run=False + renderer='fl' MUST wait for fl_state_lock!
                wet_done = threading.Event()

                async def _run_wet() -> None:
                    await client.call_tool(
                        "fl_flp",
                        {
                            "action": "delivery_pack",
                            "args": {
                                "flp_path": str(flp_path),
                                "output_dir": str(tmp_path / "wet_pack"),
                                "renderer": "fl",
                                "dry_run": False,
                            },
                        },
                    )
                    wet_done.set()

                tg.start_soon(_run_wet)
                assert not await to_thread.run_sync(fl_render_entered.wait, 0.15)
                release_live.set()
                assert await to_thread.run_sync(wet_done.wait, 3.0)
                assert fl_render_entered.is_set()
            finally:
                release_live.set()

    run(exercise)


# ---------------------------------------------------------------------------
# 5. [R8-F5 MEDIUM] Sandbox-confined temp capture & finite listen_seconds
# ---------------------------------------------------------------------------

def test_r8_f5_mixer_match_reference_sandbox_temp_and_listen_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = tmp_path / "allowed_sandbox"
    sandbox.mkdir()
    ref_wav = _write_wav(sandbox / "ref.wav", _synth_mix(duration=1.0, width=0.35))
    outside_wav = _write_wav(tmp_path / "outside.wav", _synth_mix(duration=1.0))

    capture_calls: list[tuple[float, Path]] = []

    def _fake_capture(seconds: float, output_path: str | Path | None = None, **_kw: Any) -> dict[str, Any]:
        assert output_path is not None
        out_p = Path(output_path)
        capture_calls.append((seconds, out_p))
        _write_wav(out_p, _synth_mix(duration=1.0, width=0.35))
        return {"ok": True, "path": str(out_p)}

    monkeypatch.setattr(live_audio, "capture_live", _fake_capture)

    # Build a flat registrar to test mixer_match_reference directly.
    registered: dict[str, Any] = {}

    class _Reg:
        def read(self, _title: str, **_kw: Any):
            def _dec(fn):
                registered[fn.__name__] = fn
                return fn
            return _dec

        def write(self, _title: str, **_kw: Any):
            def _dec(fn):
                registered[fn.__name__] = fn
                return fn
            return _dec

    mixer_tools.register(_Reg())
    match_fn = registered["mixer_match_reference"]

    # 5a. Confine FLMCP_ALLOWED_DIRS to sandbox (OS tempdir is outside sandbox).
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(sandbox))

    # Reject reference_path outside sandbox BEFORE live capture!
    with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
        match_fn(reference_path=str(outside_wav), listen_seconds=2.0)
    assert capture_calls == []

    # Reject missing reference_path BEFORE live capture!
    with pytest.raises(ValueError, match="not found"):
        match_fn(reference_path=str(sandbox / "missing.wav"), listen_seconds=2.0)
    assert capture_calls == []

    # Reject non-finite, bool, and out-of-range listen_seconds BEFORE live capture!
    for bad_dur in (float("nan"), float("inf"), float("-inf"), True, False, 0.5, 15.1, -2.0):
        with pytest.raises(ValueError, match="listen_seconds"):
            match_fn(reference_path=str(ref_wav), listen_seconds=bad_dur)
    assert capture_calls == []

    # Valid live capture places temp WAV inside sandbox, passes path_guard, returns valid call & cleans up!
    before_entries = set(sandbox.iterdir())
    res = match_fn(reference_path=str(ref_wav), listen_seconds=2.5)
    after_entries = set(sandbox.iterdir())

    assert res["ok"] is True
    assert res["source_mode"] == "live_capture"
    assert len(capture_calls) == 1
    captured_sec, captured_path = capture_calls[0]
    assert captured_sec == 2.5
    assert captured_path.resolve().is_relative_to(sandbox.resolve())
    assert after_entries == before_entries, f"leaked temp dir in sandbox: {after_entries - before_entries}"

    fit_call = res["master_eq_curve"]["fit_eq2_master_call"]
    assert fit_call["ready"] is False
    assert fit_call["requires_rendered_wav"] is True
    assert str(captured_path) not in json.dumps(fit_call)


# ---------------------------------------------------------------------------
# 6. [R8-F6 LOW] Fix 64-char stem collision in _package_stems_zip
# ---------------------------------------------------------------------------

def test_r8_f6_package_stems_zip_64_char_prefix_collision_no_duplicates(tmp_path: Path) -> None:
    stems_src = tmp_path / "stems_src"
    stems_src.mkdir()
    prefix64 = "a" * 64
    files = [
        stems_src / f"{prefix64}_first.wav",
        stems_src / f"{prefix64}_second.wav",
        stems_src / f"{prefix64}_third.wav",
        stems_src / f"{'a' * 62}_2.wav",  # Pre-existing name matching naive _2 truncation!
    ]
    for idx, f in enumerate(files):
        f.write_bytes(f"RIFF-STEM-{idx}".encode("ascii"))

    zip_path = tmp_path / "stems.zip"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        arcnames = delivery_pack._package_stems_zip(files, zip_path)

    dup_warns = [w for w in caught if "duplicate" in str(w.message).lower()]
    assert not dup_warns, f"unexpected duplicate zip warnings: {[str(w.message) for w in dup_warns]}"
    assert len(arcnames) == len(files)
    assert len({a.casefold() for a in arcnames}) == len(files)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_names = zf.namelist()
        assert len(zip_names) == len(files)
        assert len({n.casefold() for n in zip_names}) == len(files)
        for name in zip_names:
            assert name.startswith("stems/") and name.endswith(".wav")
            stem_only = name[len("stems/") : -len(".wav")]
            assert len(stem_only) <= 64
        contents = {zf.read(name) for name in zip_names}
        assert contents == {f"RIFF-STEM-{i}".encode("ascii") for i in range(len(files))}


# ---------------------------------------------------------------------------
# 7. [R8-F7 LOW] ffmpeg -protocol_whitelist file & pre-flight stems/midi file check
# ---------------------------------------------------------------------------

def test_r8_f7_ffmpeg_protocol_whitelist_and_preflight_dir_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 7a. _encode_mp3_ffmpeg places -protocol_whitelist file immediately before -i.
    captured_cmd: list[str] = []

    def _fake_run(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        captured_cmd.extend(cmd)
        Path(cmd[-1]).write_bytes(b"ID3-fake-mp3")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(delivery_pack.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(delivery_pack.subprocess, "run", _fake_run)

    wav = _write_wav(tmp_path / "master.wav", _synth_mix(duration=0.3))
    mp3 = tmp_path / "master.mp3"
    warns: list[str] = []
    assert delivery_pack._encode_mp3_ffmpeg(wav, mp3, warns) is True
    assert mp3.is_file()
    idx_i = captured_cmd.index("-i")
    assert idx_i >= 2
    assert captured_cmd[idx_i - 2 : idx_i] == ["-protocol_whitelist", "file"]

    # 7b. Pre-flight check rejects regular file at stems/ or midi/ BEFORE writing master WAV!
    flp_path = _build_flp(tmp_path / "preflight.flp")

    out_bad_stems = tmp_path / "pack_bad_stems"
    out_bad_stems.mkdir()
    (out_bad_stems / "stems").write_text("not a dir", encoding="utf-8")
    with pytest.raises(ValueError, match="stems output path"):
        delivery_pack.export_delivery_pack(
            flp_path,
            out_bad_stems,
            renderer="preview",
            include_stems=True,
            include_midi=False,
            max_seconds=1.0,
            dry_run=False,
        )
    assert not (out_bad_stems / "preflight_master.wav").exists()

    out_bad_midi = tmp_path / "pack_bad_midi"
    out_bad_midi.mkdir()
    (out_bad_midi / "midi").write_text("not a dir", encoding="utf-8")
    with pytest.raises(ValueError, match="MIDI output path"):
        delivery_pack.export_delivery_pack(
            flp_path,
            out_bad_midi,
            renderer="preview",
            include_stems=False,
            include_midi=True,
            max_seconds=1.0,
            dry_run=False,
        )
    assert not (out_bad_midi / "preflight_master.wav").exists()


# ---------------------------------------------------------------------------
# 8. [R8-A6 + R8-A8] GM Percussion classification & renderer='fl_studio' alias
# ---------------------------------------------------------------------------

def test_r8_a6_a8_log_drum_rimshot_and_renderer_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 8a. Regex & MIDI export classification: Log Drum -> melodic, Rimshot -> GM drum channel 9.
    assert delivery_pack._DRUM_CHANNEL_RE.search("Log Drum") is None
    assert delivery_pack._DRUM_CHANNEL_RE.search("log-drum") is None
    assert delivery_pack._DRUM_CHANNEL_RE.search("log_drum") is None
    assert delivery_pack._DRUM_CHANNEL_RE.search("Rimshot") is not None
    assert delivery_pack._DRUM_CHANNEL_RE.search("Rim") is not None
    assert delivery_pack._DRUM_CHANNEL_RE.search("Analog Drum") is not None

    flp_amapiano = _build_flp(
        tmp_path / "amapiano.flp",
        channels=[
            {"name": "Amapiano Log Drum", "kind": "generator", "plugin": "Fruity DX10", "mixer_track": 1},
            {"name": "Log_Drum Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {"name": "Rimshot", "kind": "generator", "plugin": "Sampler", "mixer_track": 3},
            {"name": "Analog Drum", "kind": "generator", "plugin": "3x Osc", "mixer_track": 4},
        ],
        notes=[
            {"channel": 0, "midi": 38, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.9},
            {"channel": 1, "midi": 43, "start_bar": 0.25, "length_bars": 0.25, "velocity": 0.9},
            {"channel": 2, "midi": 37, "start_bar": 0.5, "length_bars": 0.125, "velocity": 0.85},
            {"channel": 3, "midi": 36, "start_bar": 0.0, "length_bars": 0.125, "velocity": 0.95},
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
    )
    midi_res = delivery_pack.export_flp_midi_pack(flp_amapiano, tmp_path / "amapiano_midi")
    by_name = {c["channel_name"]: c["midi_channel"] for c in midi_res["channel_midis"]}
    assert by_name["Amapiano Log Drum"] == 0
    assert by_name["Log_Drum Bass"] == 1
    assert by_name["Rimshot"] == 9
    assert by_name["Analog Drum"] == 9

    parsed = midi_io.read_midi_multitrack(midi_res["full_midi"])
    tracks_by_name = {t["name"]: t for t in parsed["tracks"] if t["note_count"] > 0}
    assert tracks_by_name["Amapiano Log Drum"]["channels"] == [0]
    assert tracks_by_name["Rimshot"]["channels"] == [9]

    # 8b. Renderer aliases: fl_studio, fl64, osxfl normalize to 'fl'.
    monkeypatch.setattr(fl_render, "executable", lambda: Path("/fake/FL64.exe"))
    monkeypatch.setattr(fl_render, "_check_fl_instance_count", lambda fresh=False: 0)
    for alias in ("fl_studio", "FL_STUDIO", "fl64", "osxfl"):
        dry = delivery_pack.export_delivery_pack(
            flp_amapiano, tmp_path / f"dry_{alias}", renderer=alias, dry_run=True
        )
        assert dry["ok"] is True
        assert dry["renderer_requested"] == "fl"
        assert dry["renderer_selected"] == "fl"

    # Also verify MCP compact router fl_flp accepts renderer='fl_studio'.
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise_mcp() -> None:
        async with Client(build_app()) as client:
            r = await client.call_tool(
                "fl_flp",
                {
                    "action": "export_delivery_pack",
                    "args": {
                        "flp_path": str(flp_amapiano),
                        "output_dir": str(tmp_path / "mcp_fl_studio"),
                        "renderer": "fl_studio",
                        "dry_run": True,
                    },
                },
            )
            assert not r.is_error, r.content[0].text
            assert r.structured_content["renderer_requested"] == "fl"
            assert r.structured_content["renderer_selected"] == "fl"

    run(exercise_mcp)


# ---------------------------------------------------------------------------
# 9. [R8-A7 + R8-UX-1] Reference Mix Match action quality
# ---------------------------------------------------------------------------

def test_r8_a7_ux1_no_colliding_eq_valid_fit_eq2_safe_loudness_and_mono_stereo(
    tmp_path: Path,
) -> None:
    ref_wav = _write_wav(tmp_path / "ref.wav", _synth_mix(duration=2.0, width=0.42, gain_db=-1.0))

    # Mix with huge deviations in ALL 7 bands + pure mono (width=0.0) + very quiet (-10 dB).
    mono_skewed_wav = _write_wav(
        tmp_path / "mono_skewed.wav",
        _synth_mix(
            duration=2.0,
            band_gains_db={
                "sub": -9.0,
                "low_bass": -8.0,
                "upper_bass": +8.0,
                "low_mid": +10.0,
                "mid": +9.0,
                "presence": -9.0,
                "air": -10.0,
            },
            width=0.0,
            gain_db=-10.0,
        ),
    )

    cmp_res = reference_mix_match.compare_mix_to_reference(
        mono_skewed_wav, ref_wav, platform="spotify", max_eq_move_db=3.0
    )
    assert cmp_res["ok"] is True

    # 9a. ZERO colliding set_eq_band calls per (track, band); full 7-band detail preserved in parametric_eq2_7band!
    eq_slots = [
        (act["fl_mixer_call"]["args"]["track"], act["fl_mixer_call"]["args"]["band"])
        for act in cmp_res["actions"]
        if act["fl_mixer_call"]["action"] == "set_eq_band"
    ]
    assert len(eq_slots) >= 1
    assert len(eq_slots) == len(set(eq_slots)), f"colliding set_eq_band slots: {eq_slots}"
    assert len(cmp_res["master_eq_curve"]["parametric_eq2_7band"]) == 7

    # 9b. Direct executable fit_eq2_master_call preserved for real mix_path!
    fit_direct = cmp_res["master_eq_curve"]["fit_eq2_master_call"]
    assert fit_direct["tool"] == "fl_mixer"
    assert fit_direct["action"] == "fit_eq2_master"
    assert fit_direct["args"]["audio_path"] == str(mono_skewed_wav.resolve())
    assert Path(fit_direct["args"]["audio_path"]).is_file()

    # 9c. Loudness action uses converge_mix (NEVER absolute set_volume_db on Master)!
    loud_acts = [a for a in cmp_res["actions"] if a["category"] == "loudness"]
    assert loud_acts
    for act in loud_acts:
        assert act["fl_mixer_call"]["action"] != "set_volume_db"
    assert any(a["fl_mixer_call"]["action"] == "converge_mix" for a in loud_acts)

    # 9d. Pure mono mix (width < 0.01) NEVER emits set_stereo_separation; recommends apply_intent/apply_chain + note!
    assert cmp_res["mix_profile"]["overall_stereo_width"] < 0.01
    stereo_acts = [a for a in cmp_res["actions"] if a["category"] == "stereo"]
    assert stereo_acts
    for act in stereo_acts:
        assert act["fl_mixer_call"]["action"] in ("apply_intent", "apply_chain")
        assert act["fl_mixer_call"]["action"] != "set_stereo_separation"
        assert "note" in act and "mono" in act["note"].lower()

    # Narrow-but-stereo mix (width >= 0.01) still emits set_stereo_separation cleanly.
    narrow_stereo_wav = _write_wav(tmp_path / "narrow_stereo.wav", _synth_mix(duration=2.0, width=0.12, gain_db=-1.0))
    narrow_res = reference_mix_match.compare_mix_to_reference(narrow_stereo_wav, ref_wav, platform="spotify")
    assert narrow_res["mix_profile"]["overall_stereo_width"] >= 0.01
    narrow_stereo_acts = [a for a in narrow_res["actions"] if a["category"] == "stereo"]
    assert narrow_stereo_acts
    assert narrow_stereo_acts[0]["fl_mixer_call"]["action"] == "set_stereo_separation"

    # 9e. match_flp_to_reference: zero colliding (track, band) in track_recommendations & actions,
    #     AND valid non-broken fit_eq2_master_call referencing render_first + then_call!
    flp_path = _build_flp(
        tmp_path / "flp_match.flp",
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0},
            {"pattern": 1, "track": 1, "start_bar": 2.0, "length_bars": 1.0},
        ],
    )
    flp_res = reference_mix_match.match_flp_to_reference(
        flp_path, ref_wav, platform="spotify", max_seconds=3.0, max_eq_move_db=3.5
    )
    assert flp_res["ok"] is True

    tr_eq_slots = [
        (tr["fl_mixer_call"]["args"]["track"], tr["fl_mixer_call"]["args"]["band"])
        for tr in flp_res["track_recommendations"]
        if tr["fl_mixer_call"]["action"] == "set_eq_band"
    ]
    assert len(tr_eq_slots) == len(set(tr_eq_slots)), f"colliding track_recommendations slots: {tr_eq_slots}"

    all_eq_slots = [
        (act["fl_mixer_call"]["args"]["track"], act["fl_mixer_call"]["args"]["band"])
        for act in flp_res["actions"]
        if act["fl_mixer_call"]["action"] == "set_eq_band"
    ]
    assert len(all_eq_slots) == len(set(all_eq_slots)), f"colliding merged actions slots: {all_eq_slots}"

    fit_flp = flp_res["master_eq_curve"]["fit_eq2_master_call"]
    assert fit_flp["ready"] is False
    assert fit_flp["requires_rendered_wav"] is True
    assert fit_flp["render_first"]["tool"] == "fl_flp"
    assert fit_flp["render_first"]["action"] == "flp_preview"
    assert fit_flp["render_first"]["args"]["flp_path"] == str(flp_path.resolve())
    assert fit_flp["then_call"]["tool"] == "fl_mixer"
    assert fit_flp["then_call"]["action"] == "fit_eq2_master"
    assert fit_flp["then_call"]["args"]["audio_path"] == "<rendered_wav_path>"
    assert fit_flp["then_call"]["args"]["target"] == str(ref_wav.resolve())
    assert fit_flp["then_call"]["args"]["max_step_db"] == 3.5
    assert fit_flp["then_call"]["args"]["apply"] is False
    json.dumps(flp_res, allow_nan=False)


# ---------------------------------------------------------------------------
# 10. [R8-F4 + R8-F2 Follow-up] Compact apply/execute Lock & Ogg-in-WAV Pre-Decode Cap
# ---------------------------------------------------------------------------


def test_r8_f4_delivery_pack_compact_apply_and_execute_aliases_acquire_lock():
    """Compact inverted-bool aliases (`apply=True`/`execute=True`) MUST acquire fl_state_lock for FL renders."""
    for router in ("fl_flp", "fl_project"):
        for act in ("export_delivery_pack", "delivery_pack"):
            for renderer in ("fl", "fl_studio", "auto"):
                assert _is_non_blocking_tool_call(
                    router, {"action": act, "args": {"renderer": renderer, "apply": True}}
                ) is False
                assert _is_non_blocking_tool_call(
                    router, {"action": act, "args": {"renderer": renderer, "execute": True}}
                ) is False
                assert _is_non_blocking_tool_call(
                    router, {"action": act, "args": {"renderer": renderer, "apply": "true"}}
                ) is False
            # Preview renderer stays non-blocking even with apply=True
            assert _is_non_blocking_tool_call(
                router, {"action": act, "args": {"renderer": "preview", "apply": True}}
            ) is True
            # Explicit apply=False keeps dry_run=True -> non-blocking
            assert _is_non_blocking_tool_call(
                router, {"action": act, "args": {"renderer": "fl", "apply": False}}
            ) is True


def test_r8_f2_ogg_in_wav_frame_cap_rejects_before_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """FL Ogg-in-WAV files exceeding _MAX_AUDIO_FRAMES are rejected pre-decode via sf.info(BytesIO(ogg))."""
    import io
    import struct as _st

    import soundfile as sf

    from fl_studio_mcp import stem_separation

    # Synthesize a real Ogg stream wrapped in FL Ogg-in-WAV (format tag 0x674F).
    buf = io.BytesIO()
    sf.write(buf, np.zeros((4410, 2), dtype=np.float32), 44100, format="OGG", subtype="VORBIS")
    ogg_bytes = buf.getvalue()
    fmt_chunk = _st.pack("<HHIIHH", 0x674F, 2, 44100, 176400, 4, 16)
    wav_body = (
        b"WAVE"
        + b"fmt " + _st.pack("<I", len(fmt_chunk)) + fmt_chunk
        + b"data" + _st.pack("<I", len(ogg_bytes)) + ogg_bytes
    )
    ogg_wav = tmp_path / "fl_ogg_bomb.wav"
    ogg_wav.write_bytes(b"RIFF" + _st.pack("<I", len(wav_body)) + wav_body)

    monkeypatch.setattr(reference_mix_match, "_MAX_AUDIO_FRAMES", 1000)
    decode_calls = [0]

    def spy_read(_path: Path):
        decode_calls[0] += 1
        raise AssertionError("_read_stereo_audio must NOT be called when embedded Ogg exceeds _MAX_AUDIO_FRAMES")

    monkeypatch.setattr(stem_separation, "_read_stereo_audio", spy_read)
    with pytest.raises(ValueError, match="frame limit"):
        reference_mix_match.analyze_audio_mix_profile(ogg_wav)
    assert decode_calls[0] == 0
