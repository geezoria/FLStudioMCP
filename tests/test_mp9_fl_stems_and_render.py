"""Wave MP9-2 tests: Real 1:1 FL Studio Trackout Stems, Console Telemetry Hooks & macOS Substring Fix."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import threading
import zipfile
from pathlib import Path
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
    flp_preview,
    session_console,
)
from fl_studio_mcp.server import (
    _is_non_blocking_delivery_pack,
    _is_non_blocking_tool_call,
    build_app,
)
from fl_studio_mcp.tools import audio as audio_tools
from fl_studio_mcp.tools import mixer as mixer_tools
from fl_studio_mcp.tools import project as project_tools


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_stereo_wav(path: Path, stereo: np.ndarray, sr: int = 44100) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    sf.write(str(path), arr, sr, subtype="PCM_24")
    return path


def _synth_tone(
    sr: int = 44100,
    duration: float = 1.5,
    *,
    freq_hz: float = 110.0,
    gain_db: float = -12.0,
) -> np.ndarray:
    n = int(round(sr * duration))
    t = np.arange(n, dtype=np.float64) / float(sr)
    amp = 10.0 ** (gain_db / 20.0)
    env = 0.4 + 0.6 * (0.5 * (1.0 + np.sin(2.0 * math.pi * 2.0 * t))) ** 2
    left = amp * env * (
        0.55 * np.sin(2.0 * math.pi * freq_hz * t)
        + 0.25 * np.sin(2.0 * math.pi * (freq_hz * 3.0) * t)
        + 0.15 * np.sin(2.0 * math.pi * (freq_hz * 7.0) * t)
    )
    right = amp * env * (
        0.55 * np.sin(2.0 * math.pi * freq_hz * t)
        + 0.25 * np.sin(2.0 * math.pi * (freq_hz * 3.02) * t)
        + 0.15 * np.cos(2.0 * math.pi * (freq_hz * 7.05) * t)
    )
    return np.stack([left, right], axis=1).astype(np.float32)


def _valid_wav_bytes(frames: int = 128) -> bytes:
    data_size = frames * 4
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 44100, 44100 * 4, 4, 16)
    data = struct.pack("<4sI", b"data", data_size) + bytes(data_size)
    return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data), b"WAVE") + fmt + data


def _build_routed_flp(
    path: Path,
    *,
    hostile_names: bool = False,
) -> Path:
    """Build a 4-track + Drum Bus (5) + Reverb Send (6) + sidechain (1->3) .flp."""
    mt_names = (
        {
            "1": "../../../etc/passwd",
            "2": "..\\..\\Windows\\System32\\snare",
            "3": "C:\\evil_bass.wav",
            "4": "Lead:stream\\..\\bad",
            "5": "Drum Bus",
            "6": "Reverb Send",
        }
        if hostile_names
        else {
            "1": "Kick",
            "2": "Snare",
            "3": "808 Bass",
            "4": "Lead Synth",
            "5": "Drum Bus",
            "6": "Reverb Send",
        }
    )
    res = flp_builder.build_flp(
        path,
        tempo=130.0,
        title="MP9 Bus Routed Beat",
        author="Studio Bot",
        genre="Trap",
        channels=[
            {"name": "Kick", "kind": "generator", "plugin": "FPC", "mixer_track": 1},
            {"name": "Snare", "kind": "generator", "plugin": "FPC", "mixer_track": 2},
            {"name": "808 Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
            {"name": "Lead Synth", "kind": "generator", "plugin": "Sytrus", "mixer_track": 4},
        ],
        patterns=[
            {
                "index": 1,
                "name": "Main",
                "notes": [
                    {"channel": 0, "midi": 36, "start_bar": 0.0, "length_bars": 0.125, "velocity": 0.95},
                    {"channel": 1, "midi": 38, "start_bar": 0.25, "length_bars": 0.125, "velocity": 0.90},
                    {"channel": 2, "midi": 36, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.92},
                    {"channel": 3, "midi": 72, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.80},
                ],
            }
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0},
            {"pattern": 1, "track": 1, "start_bar": 2.0, "length_bars": 1.0},
        ],
        mixer_tracks=mt_names,
        mixer_routes=[
            # Kick (1) & Snare (2) feed Drum Bus (5) instead of Master (0) directly.
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 5, "enabled": True, "level": 0.8},
            {"src": 2, "dst": 0, "enabled": False},
            {"src": 2, "dst": 5, "enabled": True, "level": 0.8},
            {"src": 5, "dst": 0, "enabled": True, "level": 0.8},
            # Kick (1) also sidechains 808 Bass (3) at level 0 — MUST stay muted when soloing Kick!
            {"src": 1, "dst": 3, "sidechain": True},
            # Lead Synth (4) sends to Reverb Send (6) -> Master (0) in parallel.
            {"src": 4, "dst": 6, "enabled": True, "level": 0.45},
            {"src": 6, "dst": 0, "enabled": True, "level": 0.8},
        ],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"] is True
    return path


class _FlatRegistrar:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def read(self, _title: str, **_kw: Any):
        def _dec(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn
        return _dec

    def write(self, _title: str, **_kw: Any):
        def _dec(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn
        return _dec


# ---------------------------------------------------------------------------
# 1. Real 1:1 FL Trackout Stems (ev 236 0x08 soloing, bus chains, parity, cap)
# ---------------------------------------------------------------------------

def test_fl_trackout_stems_ev236_soloing_bus_chains_dry_run_and_no_mismatch_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    flp_path = _build_routed_flp(tmp_path / "mp9_bus_beat.flp")
    pack_dir = tmp_path / "pack_fl_stems"

    monkeypatch.setattr(fl_render, "executable", lambda: Path("/fake/FL64.exe"))
    monkeypatch.setattr(fl_render, "_check_fl_instance_count", lambda fresh=False: 0)

    # 1a. dry_run=True reports stems_renderer_selected + planned active stem tracks with ZERO disk writes.
    dry = delivery_pack.export_delivery_pack(
        flp_path,
        pack_dir,
        renderer="fl",
        stems_renderer="fl_studio",
        platform="spotify",
        include_stems=True,
        include_midi=True,
        dry_run=True,
    )
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert dry["renderer_selected"] == "fl"
    assert dry["stems_renderer_requested"] == "fl"
    assert dry["stems_renderer_selected"] == "fl"
    assert dry["stems_capped"] is False
    assert [t["track"] for t in dry["planned_stem_tracks"]] == [1, 2, 3, 4]
    by_track_plan = {t["track"]: t for t in dry["planned_stem_tracks"]}
    assert by_track_plan[1]["bus_chain"] == [5]
    assert by_track_plan[2]["bus_chain"] == [5]
    assert by_track_plan[3]["bus_chain"] == []
    assert by_track_plan[4]["bus_chain"] == [6]
    assert not pack_dir.exists(), "dry_run=True must not create output directory"

    # 1b. Mock fl_render.render to inspect every solo .flp's binary ev 236 0x08 mute flags!
    # Also simulate FL Studio's 'Leave remainder' behavior: Master & reverbed Lead last 1.5s,
    # while dry Kick/Snare/Bass stems end early at 0.8s and must be zero-padded losslessly to 1.5s!
    render_log: list[dict[str, Any]] = []
    dry_kick_samples: list[np.ndarray] = []

    def _fake_fl_render(
        src: str,
        output_path: str | None = None,
        formats: Any = None,
        timeout_sec: float = 180.0,
        **_kw: Any,
    ) -> dict[str, Any]:
        src_p = Path(src)
        assert src_p.is_file()
        graph = flp_preview.inspect_flp_render_graph(src_p)
        mt_flags = {
            int(mt["index"]): {
                "flags": mt["flags"],
                "muted": mt["muted"],
                "enable_bit_0x08": bool(mt["flags"] is not None and (mt["flags"] & 0x08)),
            }
            for mt in graph["mixer_tracks"]
            if int(mt["index"]) <= 6
        }
        is_master = src_p.resolve() == flp_path.resolve()
        render_log.append({
            "src": src_p,
            "is_master": is_master,
            "formats": tuple(formats) if formats is not None else None,
            "timeout_sec": timeout_sec,
            "mt_flags": mt_flags,
        })
        assert output_path is not None
        base = Path(output_path)
        wav_p = base.with_name(base.name + ".wav")
        freq = 110.0 + 40.0 * len(render_log)
        # Master (call 1) and reverbed Lead (call 5) last 1.5s; dry drums/bass (calls 2..4) end at 0.8s.
        dur = 1.5 if (is_master or len(render_log) == 5) else 0.8
        tone = _synth_tone(sr=44100, duration=dur, freq_hz=freq, gain_db=-10.0)
        _write_stereo_wav(wav_p, tone)
        if len(render_log) == 2:
            raw_read, _ = sf.read(str(wav_p), dtype="float64", always_2d=True)
            dry_kick_samples.append(raw_read)
        return {
            "ok": True,
            "output_path": str(wav_p),
            "outputs": {"wav": {"path": str(wav_p), "bytes": wav_p.stat().st_size}},
        }

    monkeypatch.setattr(fl_render, "render", _fake_fl_render)

    res = delivery_pack.export_delivery_pack(
        flp_path,
        pack_dir,
        renderer="fl",
        stems_renderer="fl_studio",
        platform="spotify",
        include_stems=True,
        include_midi=True,
        zip_stems=True,
        timeout_sec=45.0,
        overwrite=False,
        dry_run=False,
    )
    assert res["ok"] is True
    assert res["renderer_used"] == "fl"
    assert res["stems_renderer_used"] == "fl"

    # Exactly 5 FL renders: 1 Master + 4 active non-Master insert tracks (1..4).
    assert len(render_log) == 5
    assert render_log[0]["is_master"] is True
    stem_calls = render_log[1:]
    assert all(not c["is_master"] for c in stem_calls)
    assert all(c["formats"] == ("wav",) for c in stem_calls)
    assert all(20.0 <= c["timeout_sec"] <= 45.0 for c in stem_calls)

    # Verify exact ev 236 0x08 mute bit on every solo temp .flp (including bus-chain preservation
    # and excluding sidechain targets!).
    expected_unmuted = [
        {0, 1, 5},  # Track 1 (Kick) -> Drum Bus (5); sidechain target 3 (808 Bass) IS muted!
        {0, 2, 5},  # Track 2 (Snare) -> Drum Bus (5)
        {0, 3},     # Track 3 (808 Bass) -> Master (0)
        {0, 4, 6},  # Track 4 (Lead) -> Master (0) + Reverb Send (6)
    ]
    for call_info, keep_set in zip(stem_calls, expected_unmuted):
        mt_flags = call_info["mt_flags"]
        for t_idx in range(7):
            if t_idx in keep_set:
                assert mt_flags[t_idx]["muted"] is False, f"track {t_idx} should be unmuted in {keep_set}"
                assert mt_flags[t_idx]["enable_bit_0x08"] is True
            else:
                assert mt_flags[t_idx]["muted"] is True, f"track {t_idx} should be muted outside {keep_set}"
                assert mt_flags[t_idx]["enable_bit_0x08"] is False

    # Verify stem metadata, exact 1:1 sample-accurate duration parity with Master, ZIP packaging & ZERO mismatch warnings!
    master_sec = res["audio_metrics"]["seconds"]
    master_info = sf.info(res["master_wav"])
    assert master_sec == pytest.approx(1.5, abs=0.02)
    assert len(res["stems"]) == 4
    for st in res["stems"]:
        assert st["renderer"] == "fl"
        assert Path(st["path"]).is_file()
        assert sf.info(st["path"]).frames == master_info.frames
        assert st["duration_sec"] == pytest.approx(master_sec, abs=0.002)
        assert st["rms_dbfs"] is not None and st["rms_dbfs"] > -40.0
        assert st["true_peak_dbtp"] is not None
    # Verify dry Kick (track 1) was zero-padded losslessly (bit-exact head + pure zero tail).
    kick_st = res["stems"][0]
    assert kick_st["tail_padded_to_master"] is True
    assert kick_st["raw_duration_sec"] == pytest.approx(0.8, abs=0.01)
    padded_kick, _ = sf.read(kick_st["path"], dtype="float64", always_2d=True)
    orig_n = len(dry_kick_samples[0])
    assert np.allclose(padded_kick[:orig_n], dry_kick_samples[0], atol=1e-7)
    assert np.all(padded_kick[orig_n:] == 0.0)
    # Reverbed Lead (track 4) already matched Master (1.5s) -> not padded.
    assert "tail_padded_to_master" not in res["stems"][3]

    # No preview-mismatch warning when BOTH Master and Stems came from FL Studio!
    for w in res["warnings"]:
        assert "streaming preview" not in w.lower(), f"unexpected mismatch warning: {w!r}"
        assert "does not support split mixer tracks" not in w.lower(), f"unexpected mismatch warning: {w!r}"

    # Verify DELIVERY_REPORT.json and DELIVERY_CERTIFICATE.md clearly report stems_renderer_used='fl'.
    report_data = json.loads(Path(res["report_json"]).read_text(encoding="utf-8"))
    assert report_data["renderer_used"] == "fl"
    assert report_data["stems_renderer_used"] == "fl"
    json.dumps(report_data, allow_nan=False)

    cert_md = Path(res["certificate_md"]).read_text(encoding="utf-8")
    assert "**Stems Renderer Used** | `fl`" in cert_md

    # Verify stems ZIP and zero leaked staging files.
    with zipfile.ZipFile(res["stems_zip"], "r") as zf:
        names = zf.namelist()
        assert len(names) == 4
        assert all(n.startswith("stems/") and n.endswith(".wav") for n in names)
    assert not [p for p in pack_dir.iterdir() if p.name.startswith(".flmcp-")]


def test_fl_trackout_stems_cap_overwrite_zip_slip_and_auto_fast_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert delivery_pack._MAX_FL_STEM_TRACKS == 24
    flp_path = _build_routed_flp(tmp_path / "mp9_cap_hostile.flp", hostile_names=True)

    monkeypatch.setattr(fl_render, "executable", lambda: Path("/fake/FL64.exe"))
    monkeypatch.setattr(fl_render, "_check_fl_instance_count", lambda fresh=False: 0)

    # 1. Cap at 2 active tracks: dry_run reports cap cleanly & writes nothing.
    monkeypatch.setattr(delivery_pack, "_MAX_FL_STEM_TRACKS", 2)
    pack_cap = tmp_path / "pack_cap"
    dry_cap = delivery_pack.export_delivery_pack(
        flp_path,
        pack_cap,
        renderer="fl",
        stems_renderer="fl",
        dry_run=True,
    )
    assert dry_cap["stems_capped"] is True
    assert [t["track"] for t in dry_cap["planned_stem_tracks"]] == [1, 2]
    assert [t["track"] for t in dry_cap["skipped_stem_tracks"]] == [3, 4]
    assert not pack_cap.exists()

    # 2. Wet run with cap=2: invokes fl_render ONLY 3 times (Master + 2 stems), STILL mutes
    #    capped-out active tracks 3 & 4 during stem renders, and preserves zip-slip safety!
    calls: list[dict[str, Any]] = []

    def _fake_fl_render(src: str, output_path: str | None = None, **_kw: Any) -> dict[str, Any]:
        src_p = Path(src)
        graph = flp_preview.inspect_flp_render_graph(src_p)
        muted_set = {int(mt["index"]) for mt in graph["mixer_tracks"] if mt["muted"]}
        calls.append({"is_master": src_p.resolve() == flp_path.resolve(), "muted": muted_set})
        base = Path(str(output_path))
        wav_p = base.with_name(base.name + ".wav")
        _write_stereo_wav(wav_p, _synth_tone(duration=1.0))
        return {"ok": True, "output_path": str(wav_p), "outputs": {"wav": {"path": str(wav_p), "bytes": wav_p.stat().st_size}}}

    monkeypatch.setattr(fl_render, "render", _fake_fl_render)
    res = delivery_pack.export_delivery_pack(
        flp_path,
        pack_cap,
        renderer="fl",
        stems_renderer="fl64",
        include_stems=True,
        include_midi=False,
        zip_stems=True,
        overwrite=False,
        dry_run=False,
    )
    assert res["ok"] is True
    assert len(calls) == 3  # 1 master + 2 capped stems
    # Skipped active tracks 3 & 4 MUST still be muted in both stem renders so they don't bleed!
    assert {2, 3, 4, 6}.issubset(calls[1]["muted"])
    assert {1, 3, 4, 6}.issubset(calls[2]["muted"])
    assert any("capped at 2" in w for w in res["warnings"])

    # Zip-slip defense on hostile track names in FL trackout mode!
    stems_root = (pack_cap / "stems").resolve()
    for st in res["stems"]:
        sp = Path(st["path"]).resolve()
        assert sp.parent == stems_root
        assert ".." not in sp.name
    with zipfile.ZipFile(res["stems_zip"], "r") as zf:
        for zi in zf.infolist():
            fn = zi.filename
            assert fn.startswith("stems/") and fn.endswith(".wav")
            assert ".." not in fn and "\\" not in fn and ":" not in fn and not fn.startswith("/")

    # 3. overwrite=False refuses re-export BEFORE invoking FL again!
    calls_before = len(calls)
    with pytest.raises(FileExistsError):
        delivery_pack.export_delivery_pack(
            flp_path,
            pack_cap,
            renderer="fl",
            stems_renderer="fl",
            overwrite=False,
            dry_run=False,
        )
    assert len(calls) == calls_before

    # 4. stems_renderer="auto" with renderer="fl" keeps fast preview stems (ONLY 1 FL render!).
    calls.clear()
    pack_auto = tmp_path / "pack_auto"
    res_auto = delivery_pack.export_delivery_pack(
        flp_path,
        pack_auto,
        renderer="fl",
        stems_renderer="auto",
        include_stems=True,
        include_midi=False,
        max_seconds=2.0,
        dry_run=False,
    )
    assert res_auto["ok"] is True
    assert res_auto["renderer_used"] == "fl"
    assert res_auto["stems_renderer_used"] == "preview"
    assert len(calls) == 1  # Master only; stems stayed fast offline preview!
    assert any("stems_renderer='fl'" in w for w in res_auto["warnings"])

    # 5. Invalid stems_renderer fails cleanly before touching disk.
    bad_dir = tmp_path / "bad_stems_r"
    with pytest.raises(ValueError, match="stems_renderer"):
        delivery_pack.export_delivery_pack(flp_path, bad_dir, stems_renderer="bogus", dry_run=True)
    assert not bad_dir.exists()


def test_fl_trackout_stems_failure_cleans_staging_and_leaves_no_partial_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    flp_path = _build_routed_flp(tmp_path / "mp9_fail.flp")
    out_dir = tmp_path / "pack_fail"

    monkeypatch.setattr(fl_render, "executable", lambda: Path("/fake/FL64.exe"))
    monkeypatch.setattr(fl_render, "_check_fl_instance_count", lambda fresh=False: 0)

    call_n = [0]

    def _fail_on_second_stem(src: str, output_path: str | None = None, **_kw: Any) -> dict[str, Any]:
        call_n[0] += 1
        if call_n[0] == 3:  # Master (1) ok, Stem 1 (2) ok, Stem 2 (3) fails!
            return {"ok": False, "error": "FL crashed", "hint": "Retry."}
        base = Path(str(output_path))
        wav_p = base.with_name(base.name + ".wav")
        _write_stereo_wav(wav_p, _synth_tone(duration=1.0))
        return {"ok": True, "output_path": str(wav_p), "outputs": {"wav": {"path": str(wav_p), "bytes": wav_p.stat().st_size}}}

    monkeypatch.setattr(fl_render, "render", _fail_on_second_stem)
    with pytest.raises(RuntimeError, match="FL crashed"):
        delivery_pack.export_delivery_pack(
            flp_path,
            out_dir,
            renderer="fl",
            stems_renderer="fl",
            include_stems=True,
            include_midi=False,
            dry_run=False,
        )
    # Neither Master WAV nor partial stems nor staging dirs should remain!
    assert not (out_dir / "mp9_fail_master.wav").exists()
    assert not (out_dir / "stems").exists()
    assert not [p for p in out_dir.iterdir() if p.name.startswith(".flmcp-")]


# ---------------------------------------------------------------------------
# 2. server.py lock acquisition for stems_renderer='fl' & compact aliases
# ---------------------------------------------------------------------------

def test_server_lock_acquires_for_fl_stems_even_with_preview_renderer_and_compact_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2a. Direct helper checks
    for fl_alias in ("fl", "FL", "fl_studio", "FL_STUDIO", "fl64", "osxfl"):
        # Even with renderer='preview', non-dry-run FL stems MUST acquire fl_state_lock!
        assert _is_non_blocking_delivery_pack(
            {"dry_run": False, "renderer": "preview", "stems_renderer": fl_alias}
        ) is False
        # Compact inverted-bool aliases (`apply=True` / `execute=True`) MUST acquire lock!
        assert _is_non_blocking_delivery_pack(
            {"renderer": "preview", "stems_renderer": fl_alias, "apply": True}
        ) is False
        assert _is_non_blocking_delivery_pack(
            {"renderer": "preview", "stems_renderer": fl_alias, "execute": True}
        ) is False
        assert _is_non_blocking_delivery_pack(
            {"renderer": "preview", "stems_renderer": fl_alias, "apply": "true"}
        ) is False
        # Dry runs still stay non-blocking!
        assert _is_non_blocking_delivery_pack(
            {"dry_run": True, "renderer": "preview", "stems_renderer": fl_alias}
        ) is True
        assert _is_non_blocking_delivery_pack(
            {"renderer": "preview", "stems_renderer": fl_alias, "apply": False}
        ) is True

    # Pure preview (master + stems) stays non-blocking!
    assert _is_non_blocking_delivery_pack({"dry_run": False, "renderer": "preview", "stems_renderer": "auto"}) is True
    assert _is_non_blocking_delivery_pack({"dry_run": False, "renderer": "preview", "stems_renderer": "preview"}) is True
    assert _is_non_blocking_delivery_pack({"renderer": "preview", "stems_renderer": "preview", "apply": True}) is True

    # Router dispatch checks on both fl_flp and fl_project
    for router in ("fl_flp", "fl_project"):
        for act in ("export_delivery_pack", "delivery_pack"):
            for fl_alias in ("fl", "fl_studio", "fl64", "osxfl"):
                assert _is_non_blocking_tool_call(
                    router,
                    {"action": act, "args": {"renderer": "preview", "stems_renderer": fl_alias, "apply": True}},
                ) is False
                assert _is_non_blocking_tool_call(
                    router,
                    {"action": act, "args": {"renderer": "preview", "stems_renderer": fl_alias, "execute": True}},
                ) is False

    # 2b. Live MCP middleware proof: renderer='preview' + stems_renderer='fl' + apply=True
    #     MUST wait for fl_state_lock while a live FL call holds it!
    flp_path = _build_routed_flp(tmp_path / "lock_stems.flp")
    live_entered = threading.Event()
    release_live = threading.Event()
    fl_stem_render_entered = threading.Event()

    class HoldingClient:
        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            assert action == "mixer.count"
            live_entered.set()
            release_live.wait(5.0)
            return {"count": 16}

    def _fake_render(*_a: Any, **_kw: Any) -> dict[str, Any]:
        fl_stem_render_entered.set()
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

                # Dry run stays non-blocking even with stems_renderer='fl'
                with fail_after(2.0):
                    dry = await client.call_tool(
                        "fl_flp",
                        {
                            "action": "delivery_pack",
                            "args": {
                                "flp_path": str(flp_path),
                                "output_dir": str(tmp_path / "dry_lock"),
                                "renderer": "preview",
                                "stems_renderer": "fl",
                                "dry_run": True,
                            },
                        },
                    )
                assert not dry.is_error and dry.structured_content["stems_renderer_selected"] == "fl"

                # Wet run with renderer='preview' + stems_renderer='fl' + apply=True MUST block on fl_state_lock!
                wet_done = threading.Event()

                async def _run_wet() -> None:
                    await client.call_tool(
                        "fl_flp",
                        {
                            "action": "delivery_pack",
                            "args": {
                                "flp_path": str(flp_path),
                                "output_dir": str(tmp_path / "wet_lock"),
                                "renderer": "preview",
                                "stems_renderer": "fl",
                                "apply": True,
                                "max_seconds": 1.0,
                            },
                        },
                    )
                    wet_done.set()

                tg.start_soon(_run_wet)
                assert not await to_thread.run_sync(fl_stem_render_entered.wait, 0.25)
                release_live.set()
                assert await to_thread.run_sync(wet_done.wait, 4.0)
                assert fl_stem_render_entered.is_set()
            finally:
                release_live.set()

    run(exercise)


# ---------------------------------------------------------------------------
# 3. fl_render.py macOS OsxFL 26.2.1 parent-folder substring collision fix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("platform_name", "flag"),
    [("win32", "/"), ("darwin", "-")],
)
@pytest.mark.parametrize(
    ("parent_name", "flp_name", "expect_bare_r", "expected_staged"),
    [
        ("afrobeats", "afrobeats.flp", True, "afrobeats.wav"),
        ("sonic_afrobeats", "afrobeats.flp", True, "afrobeats.wav"),
        ("Sonic_AFROBEATS_v2", "afrobeats.flp", True, "afrobeats.wav"),
        ("out_dir", "afrobeats.flp", False, "mix.wav"),
    ],
)
def test_fl_render_project_folder_and_macos_substring_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform_name: str,
    flag: str,
    parent_name: str,
    flp_name: str,
    expect_bare_r: bool,
    expected_staged: str,
) -> None:
    proj_dir = tmp_path / parent_name
    proj_dir.mkdir(parents=True, exist_ok=True)
    flp = proj_dir / flp_name
    flp.write_bytes(b"project")
    out_wav = tmp_path / f"rendered_{parent_name}.wav"

    monkeypatch.setattr(fl_render.sys, "platform", platform_name)
    monkeypatch.setattr(fl_render, "executable", lambda: Path("OsxFL" if platform_name == "darwin" else "FL64.exe"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(fl_render, "_DARWIN_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render, "_DARWIN_STABLE_SEC", 0.02)

    seen_args: list[str] = []
    expected_switch = (flag + "R") if expect_bare_r else (flag + "Rmix")

    if platform_name == "win32":
        def _fake_run(args: list[str], **_opts: Any) -> subprocess.CompletedProcess[Any]:
            seen_args.extend(args)
            staging = Path(args[3][2:])
            (staging / expected_staged).write_bytes(_valid_wav_bytes())
            return subprocess.CompletedProcess(args, 0)

        monkeypatch.setattr(fl_render.subprocess, "run", _fake_run)
    else:
        class _FakeDarwinProc:
            def __init__(self, args: list[str], **_opts: Any) -> None:
                seen_args.extend(args)
                staging = Path(args[3][2:])
                (staging / expected_staged).write_bytes(_valid_wav_bytes())
                self._rc = 0

            def poll(self) -> int:
                return self._rc

            def wait(self, timeout: float | None = None) -> int:
                return self._rc

            def terminate(self) -> None:
                self._rc = -15

            def kill(self) -> None:
                self._rc = -9

        monkeypatch.setattr(fl_render.subprocess, "Popen", _FakeDarwinProc)

    res = fl_render.render(flp, out_wav, format="wav", timeout_sec=5)
    assert res["ok"] is True, res
    assert seen_args[1] == expected_switch, f"got switch {seen_args[1]!r}, expected {expected_switch!r}"
    assert out_wav.is_file() and out_wav.read_bytes() == _valid_wav_bytes()


def test_fl_render_darwin_raw_substring_normalization_uses_bare_r(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real OsxFL 26.2.1 rewrites non-boundary substrings (`norm` -> `mix` inside
    `test_format_normalization_sing0`) when given `-Rmix`; macOS must use bare `-R`."""
    proj_dir = tmp_path / "test_format_normalization_sing0"
    proj_dir.mkdir(parents=True, exist_ok=True)
    flp = proj_dir / "norm.flp"
    flp.write_bytes(b"project")
    out_wav = tmp_path / "norm_out.wav"

    monkeypatch.setattr(fl_render.sys, "platform", "darwin")
    monkeypatch.setattr(fl_render, "executable", lambda: Path("OsxFL"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(fl_render, "_DARWIN_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render, "_DARWIN_STABLE_SEC", 0.02)

    seen_args: list[str] = []

    class _FakeDarwinProc:
        def __init__(self, args: list[str], **_opts: Any) -> None:
            seen_args.extend(args)
            (Path(args[3][2:]) / "norm.wav").write_bytes(_valid_wav_bytes())
            self._rc = 0

        def poll(self) -> int:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:
            return self._rc

        def terminate(self) -> None:
            self._rc = -15

        def kill(self) -> None:
            self._rc = -9

    monkeypatch.setattr(fl_render.subprocess, "Popen", _FakeDarwinProc)
    res = fl_render.render(flp, out_wav, format="wav", timeout_sec=5)
    assert res["ok"] is True, res
    assert seen_args[1] == "-R"
    assert out_wav.is_file() and out_wav.read_bytes() == _valid_wav_bytes()


# ---------------------------------------------------------------------------
# 4. Studio Console telemetry hooks across mix, delivery pack & audio tools
# ---------------------------------------------------------------------------

def test_studio_console_telemetry_hooks_and_exception_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")

    flp_path = _build_routed_flp(tmp_path / "telemetry_song.flp")
    ref_wav = _write_stereo_wav(tmp_path / "ref.wav", _synth_tone(duration=1.2, freq_hz=120.0, gain_db=-10.0))
    mix_wav = _write_stereo_wav(tmp_path / "mix.wav", _synth_tone(duration=1.2, freq_hz=120.0, gain_db=-11.0))

    ref_events: list[dict[str, Any]] = []
    comp_events: list[dict[str, Any]] = []

    monkeypatch.setattr(session_console, "record_reference_match", lambda d: ref_events.append(d), raising=False)
    monkeypatch.setattr(session_console, "record_delivery_compliance", lambda d: comp_events.append(d), raising=False)

    reg = _FlatRegistrar()
    mixer_tools.register(reg)
    project_tools.register(reg)
    audio_tools.register(reg)

    # 4a. mixer_match_reference (mix_path) records BOTH reference match & delivery compliance.
    r_mix = reg.tools["mixer_match_reference"](reference_path=str(ref_wav), mix_path=str(mix_wav), platform="spotify")
    assert r_mix["ok"] is True
    assert len(ref_events) == 1 and "match_score" in ref_events[0]
    assert len(comp_events) == 1 and "platforms" in comp_events[0]
    assert comp_events[0].get("integrated_lufs") is not None

    # 4b. mixer_match_reference (flp_path) records BOTH reference match & delivery compliance.
    r_flp = reg.tools["mixer_match_reference"](
        reference_path=str(ref_wav), flp_path=str(flp_path), platform="spotify", max_seconds=2.0,
    )
    assert r_flp["ok"] is True
    assert len(ref_events) == 2
    assert len(comp_events) == 2

    # 4c. project_export_delivery_pack: dry_run=True does NOT push telemetry; dry_run=False DOES!
    pack_dir = tmp_path / "telemetry_pack"
    r_dry = reg.tools["project_export_delivery_pack"](
        flp_path=str(flp_path), output_dir=str(pack_dir), renderer="preview", dry_run=True,
    )
    assert r_dry["ok"] is True
    assert len(comp_events) == 2  # unchanged for dry_run

    r_wet = reg.tools["project_export_delivery_pack"](
        flp_path=str(flp_path),
        output_dir=str(pack_dir),
        renderer="preview",
        include_stems=False,
        include_midi=False,
        max_seconds=2.0,
        dry_run=False,
    )
    assert r_wet["ok"] is True
    assert len(comp_events) == 3
    assert "platforms" in comp_events[2]
    assert comp_events[2].get("integrated_lufs") is not None
    assert comp_events[2].get("true_peak_dbtp") is not None

    # 4d. audio_delivery_check records delivery compliance.
    r_chk = reg.tools["audio_delivery_check"](path=str(mix_wav))
    assert r_chk["ok"] is True
    assert len(comp_events) == 4
    assert comp_events[3] is r_chk

    # 4e. Hook exceptions MUST NEVER break any of the three tools!
    def _boom(_payload: Any) -> None:
        raise RuntimeError("telemetry boom")

    monkeypatch.setattr(session_console, "record_reference_match", _boom, raising=False)
    monkeypatch.setattr(session_console, "record_delivery_compliance", _boom, raising=False)

    assert reg.tools["mixer_match_reference"](reference_path=str(ref_wav), mix_path=str(mix_wav))["ok"] is True
    assert reg.tools["project_export_delivery_pack"](
        flp_path=str(flp_path),
        output_dir=str(pack_dir),
        renderer="preview",
        include_stems=False,
        include_midi=False,
        max_seconds=1.5,
        overwrite=True,
        dry_run=False,
    )["ok"] is True
    assert reg.tools["audio_delivery_check"](path=str(mix_wav))["ok"] is True
