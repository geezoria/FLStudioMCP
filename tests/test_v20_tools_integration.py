"""v2.0.0 Wave 2A integration tests: Pillars 1-4 MCP tools, compact routers (15 tools, <30k schema),
search discovery, path_guard enforcement, closed-loop rollback safety, CLI HTTP auth flags, and extras.
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import wave
from pathlib import Path
from typing import Any

import pytest
from anyio import run
from mcp.client import Client
from mcp.types import AudioContent, ResourceLink

from fl_studio_mcp import (
    cli,
    closed_loop_mix,
    closed_loop_sound,
    flp_builder,
    sample_library,
    server as server_mod,
    sound_design,
    stem_separation,
)
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import mixer as mixer_tools, plugins as plugin_tools
from fl_studio_mcp.tools._compact import COMPACT_ROUTER_NAMES


# ---------------------------------------------------------------------------
# Audio & FLP test fixture helpers (pure stdlib WAV builders)
# ---------------------------------------------------------------------------


def _write_stereo_wav(path: Path, samples_lr: list[tuple[float, float]], sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    for lv, rv in samples_lr:
        li = int(round(max(-1.0, min(1.0, lv)) * 32767.0))
        ri = int(round(max(-1.0, min(1.0, rv)) * 32767.0))
        buf.extend(struct.pack("<hh", li, ri))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    return path


def _synth_bass_glide_wav(path: Path, sr: int = 22050) -> Path:
    """Two-beat bass note C2 (65.41 Hz) gliding smoothly up to G2 (98.0 Hz) at 120 BPM."""
    dur = 1.5
    n = int(sr * dur)
    phase = 0.0
    frames: list[tuple[float, float]] = []
    for i in range(n):
        t = i / sr
        if t < 0.45:
            f = 65.41
        elif t < 0.75:
            u = (t - 0.45) / 0.30
            f = 65.41 * ((98.0 / 65.41) ** u)
        else:
            f = 98.0
        env = min(1.0, t / 0.015) * (min(1.0, (dur - t) / 0.03) if t > dur - 0.03 else 1.0)
        phase += 2.0 * math.pi * f / sr
        v = 0.75 * env * (math.sin(phase) + 0.25 * math.sin(2.0 * phase))
        frames.append((v, v))
    return _write_stereo_wav(path, frames, sr=sr)


def _synth_chord_wav(path: Path, sr: int = 22050) -> Path:
    """Two-bar progression at 120 BPM: Bar 1 = C major, Bar 2 = A minor."""
    dur = 4.0
    n = int(sr * dur)
    c_maj = (261.63, 329.63, 392.00)
    a_min = (220.00, 261.63, 329.63)
    frames: list[tuple[float, float]] = []
    for i in range(n):
        t = i / sr
        freqs = c_maj if t < 2.0 else a_min
        local_t = t if t < 2.0 else (t - 2.0)
        env = min(1.0, local_t / 0.02) * min(1.0, (2.0 - local_t) / 0.04)
        s = sum(math.sin(2.0 * math.pi * f * t) for f in freqs) / len(freqs)
        v = 0.65 * env * s
        frames.append((v, v))
    return _write_stereo_wav(path, frames, sr=sr)


def _synth_swung_drums_wav(path: Path, *, bpm: float = 120.0, swing_frac: float = 0.20, sr: int = 22050) -> Path:
    """Two-bar 16th-note percussion loop with deliberate positive swing on odd 16th steps."""
    bar_sec = 4.0 * 60.0 / bpm
    step_sec = bar_sec / 16.0
    total_sec = 2.0 * bar_sec
    n = int(sr * total_sec)
    mono = [0.0] * n
    hit_len = int(0.025 * sr)
    for step in range(32):
        t_hit = step * step_sec + (swing_frac * step_sec if step % 2 == 1 else 0.0)
        start = int(round(t_hit * sr))
        amp = 0.9 if step % 4 == 0 else 0.65
        for j in range(hit_len):
            idx = start + j
            if idx >= n:
                break
            decay = math.exp(-j / (0.004 * sr))
            sig = amp * decay * math.sin(2.0 * math.pi * (1800.0 if step % 2 else 140.0) * (j / sr))
            mono[idx] = max(-1.0, min(1.0, mono[idx] + sig))
    return _write_stereo_wav(path, [(v, v) for v in mono], sr=sr)


def _make_demo_flp(path: Path) -> Path:
    flp_builder.build_flp(
        path,
        tempo=128.0,
        title="Wave2A Demo",
        channels=[{"name": "Lead Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        patterns=[
            {
                "index": 1,
                "name": "Main",
                "notes": [
                    {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.85},
                    {"channel": 0, "midi": 64, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.85},
                    {"channel": 0, "midi": 67, "start_bar": 1.0, "length_bars": 0.5, "velocity": 0.90},
                ],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        auto_graft_factory=False,
        dry_run=False,
    )
    return path


def _sensitive_path() -> str:
    if sys.platform == "win32":
        sys_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
        return str(Path(sys_root) / "System32" / "drivers" / "etc" / "hosts")
    return "/etc/passwd"


# ---------------------------------------------------------------------------
# 1. Compact Router Budget (15 tools, <30k chars, >=93% reduction) & Search
# ---------------------------------------------------------------------------


def test_compact_15_tools_under_30k_and_search_discovers_all_new_v20_tools(monkeypatch):
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    expected_new = {
        "project_flp_preview": ("fl_flp", "flp_preview"),
        "project_flp_sketch_beat": ("fl_flp", "flp_sketch_beat"),
        "plugin_design_to_target": ("fl_plugins", "design_to_target"),
        "mixer_converge_mix": ("fl_mixer", "converge_mix"),
        "audio_delivery_check": ("fl_audio", "delivery_check"),
        "audio_transcribe_bass": ("fl_audio", "transcribe_bass"),
        "audio_transcribe_chords": ("fl_audio", "transcribe_chords"),
        "audio_extract_groove": ("fl_audio", "extract_groove"),
        "fl_script_list": ("fl_piano_roll", "script_list"),
        "fl_script_generate": ("fl_piano_roll", "script_generate"),
        "fl_script_install": ("fl_piano_roll", "script_install"),
        "mixer_match_reference": ("fl_mixer", "match_reference"),
        "project_export_delivery_pack": ("fl_flp", "export_delivery_pack"),
    }

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")
        all_tools = await build_app().list_tools()
        assert len(all_tools) == 291
        all_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in all_tools]))

        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            compact_tools = (await client.list_tools()).tools
            assert len(compact_tools) == 15
            assert len(COMPACT_ROUTER_NAMES) == 11
            compact_chars = len(
                json.dumps([t.model_dump(mode="json", exclude_none=True) for t in compact_tools])
            )
            reduction = 1.0 - (compact_chars / all_chars)
            assert compact_chars < 30_000, f"compact schema exceeded 30k budget: {compact_chars}"
            assert reduction >= 0.93, f"schema reduction dropped below 93%: {reduction:.2%}"

            by_name = {t.name: t for t in compact_tools}
            for tool_name, (router_name, action_name) in expected_new.items():
                enum_vals = by_name[router_name].input_schema["properties"]["action"]["enum"]
                assert action_name in enum_vals, f"{router_name} enum missing {action_name}"

                search_res = (
                    await client.call_tool("fl_search_tools", {"query": tool_name})
                ).structured_content
                match = next((r for r in search_res["tools"] if r["name"] == tool_name), None)
                assert match is not None, f"fl_search_tools missed {tool_name}"
                assert match["router"] == router_name
                assert match["router_action"] == action_name
                assert isinstance(match.get("args"), dict)
                assert "required" in match["args"] and "optional" in match["args"]

    run(exercise)


# ---------------------------------------------------------------------------
# 2. Pillar 1: project_flp_preview (flat + fl_flp + inline _media + path_guard)
# ---------------------------------------------------------------------------


def test_pillar1_project_flp_preview_compact_flat_media_and_guard(monkeypatch, tmp_path: Path):
    flp = _make_demo_flp(tmp_path / "PreviewBeat.flp")
    out_wav = tmp_path / "preview_out.wav"

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            res = await client.call_tool(
                "fl_flp",
                {
                    "action": "flp_preview",
                    "args": {
                        "path": str(flp),
                        "output_path": str(out_wav),
                        "max_seconds": 3.0,
                        "include_media": True,
                    },
                },
            )
            assert not res.is_error, res.content[0].text
            data = res.structured_content
            assert data["ok"] is True
            assert Path(data["output_path"]).is_file()
            assert data["audit"]["silent"] is False
            assert data["notes_rendered"] >= 3
            assert any(isinstance(b, AudioContent) for b in res.content)
            assert any(isinstance(b, ResourceLink) for b in res.content)

            # include_media=False omits inline AudioContent blocks.
            res_no_media = await client.call_tool(
                "fl_flp",
                {
                    "action": "flp_preview",
                    "args": {
                        "path": str(flp),
                        "output_path": str(tmp_path / "preview_nomedia.wav"),
                        "max_seconds": 2.0,
                        "include_media": False,
                    },
                },
            )
            assert not res_no_media.is_error
            assert not any(isinstance(b, AudioContent) for b in res_no_media.content)

            # path_guard blocks sensitive input/output/VST paths before touching disk.
            bad = _sensitive_path()
            for bad_args in (
                {"path": bad},
                {"path": str(flp), "output_path": bad},
                {"path": str(flp), "vst_plugins": [bad]},
            ):
                blocked = await client.call_tool("fl_flp", {"action": "flp_preview", "args": bad_args})
                assert blocked.is_error
                assert "sensitive" in blocked.content[0].text.lower() or "blocked" in blocked.content[0].text.lower()

    run(exercise)


# ---------------------------------------------------------------------------
# 3. Pillar 2A: plugin_design_to_target (dry_run, convergence, reference WAV, rollback)
# ---------------------------------------------------------------------------


def test_pillar2_plugin_design_to_target_converges_and_rolls_back(monkeypatch, tmp_path: Path):
    synth = closed_loop_sound.SimulatedSynthEngine(
        initial_params={
            "filter_cutoff": 0.15,
            "amp_attack": 0.55,
            "amp_sustain": 0.85,
            "sub_level": 0.55,
            "drive": 0.05,
            "stereo_width": 0.15,
        }
    )
    saved_snapshots: list[str] = []

    class _StubClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            if action == "plugins.name":
                return {"ok": True, "name": "SimulatedSynth"}
            if action == "plugins.params":
                return {"ok": True, "total": 0, "params": []}
            return {"ok": True}

    monkeypatch.setattr(plugin_tools, "get_client", lambda: _StubClient())
    monkeypatch.setattr(
        sound_design,
        "map_plugin_controls",
        lambda _c, **kw: {"ok": True, "plugin": "SimulatedSynth", "controls": synth.controls_map()},
    )
    monkeypatch.setattr(
        sound_design,
        "apply_param_changes",
        lambda _c, *, changes, **kw: (
            synth.apply(changes),
            [{"ok": True, **c} for c in changes],
        )[1],
    )
    monkeypatch.setattr(
        sound_design,
        "audition_channel_sound",
        lambda _c, **kw: synth.audition(),
    )
    monkeypatch.setattr(
        sound_design,
        "save_patch_snapshot",
        lambda _c, name, **kw: saved_snapshots.append(name) or {"ok": True, "name": name},
    )

    ref_wav = tmp_path / "ref_lead.wav"
    closed_loop_sound.SimulatedSynthEngine(
        initial_params={"filter_cutoff": 0.72, "amp_attack": 0.06, "amp_sustain": 0.25, "stereo_width": 0.65}
    ).render_wav(ref_wav)

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            # 1) dry_run=True previews Phase A changes with ZERO synth mutations.
            dry = await client.call_tool(
                "fl_plugins",
                {
                    "action": "design_to_target",
                    "args": {"channel": 0, "intent": "plucky_lead", "dry_run": True},
                },
            )
            assert not dry.is_error, dry.content[0].text
            dry_data = dry.structured_content
            assert dry_data["ok"] is True and dry_data["dry_run"] is True
            assert len(dry_data["proposed_changes"]) > 0
            assert synth.apply_count == 0
            assert saved_snapshots == []

            # 2) dry_run=False converges and reduces timbral distance significantly.
            live = await client.call_tool(
                "fl_plugins",
                {
                    "action": "design_to_target",
                    "args": {"channel": 0, "intent": "plucky_lead", "max_iterations": 6, "dry_run": False},
                },
            )
            assert not live.is_error, live.content[0].text
            live_data = live.structured_content
            assert live_data["ok"] is True and live_data["dry_run"] is False
            assert live_data["final_distance"] < live_data["baseline_distance"]
            assert live_data["reduction_pct"] > 20.0
            assert live_data["backup_snapshot"] == saved_snapshots[0]

            # 3) Reference WAV target works in dry_run & path_guard blocks sensitive paths.
            ref_res = await client.call_tool(
                "fl_plugins",
                {
                    "action": "design_to_target",
                    "args": {"channel": 0, "reference_path": str(ref_wav), "dry_run": True},
                },
            )
            assert not ref_res.is_error, ref_res.content[0].text
            assert ref_res.structured_content["target"]["mode"] == "reference"

            blocked = await client.call_tool(
                "fl_plugins",
                {
                    "action": "design_to_target",
                    "args": {"channel": 0, "reference_path": _sensitive_path(), "dry_run": True},
                },
            )
            assert blocked.is_error

            # 4) Unhandled failure mid-loop rolls back to baseline snapshot cleanly.
            before_fail = synth.snapshot()
            monkeypatch.setattr(
                closed_loop_sound,
                "converge_sound_design",
                lambda **kw: (_ for _ in ()).throw(RuntimeError("simulated bridge crash")),
            )
            failed = await client.call_tool(
                "fl_plugins",
                {
                    "action": "design_to_target",
                    "args": {"channel": 0, "intent": "bright_lead", "dry_run": False},
                },
            )
            assert not failed.is_error
            assert failed.structured_content["ok"] is False
            assert failed.structured_content["rolled_back_to_best"] is True
            assert synth.snapshot() == before_fail

    run(exercise)


# ---------------------------------------------------------------------------
# 4. Pillar 2B: mixer_converge_mix (full, kick_bass, vocal_pocket + rollback)
# ---------------------------------------------------------------------------


def test_pillar2_mixer_converge_mix_modes_and_true_peak_rollback(monkeypatch):
    eq_state: dict[tuple[int, int], float] = {}
    vol_state: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    checkpoints: dict[str, tuple[dict[tuple[int, int], float], dict[int, float]]] = {}
    restored_cps: list[str] = []

    class _StubMixerClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master", "sends": None},
                        {"index": 1, "name": "Kick", "sends": [0]},
                        {"index": 2, "name": "808 Bass", "sends": [0]},
                        {"index": 3, "name": "Lead Vocal", "sends": [0]},
                        {"index": 4, "name": "Synth Lead", "sends": [0]},
                    ]
                }
            if action == "channels.all":
                return {"channels": []}
            if action == "mixer.trackInfo":
                t = int(params["track"])
                return {"index": t, "volume_db": vol_state.get(t, 0.0), "pan": 0.0, "stereo_separation": 0.0}
            if action == "mixer.getEQ":
                t = int(params["track"])
                return {
                    "track": t,
                    "bands": [
                        {"band": b, "gain_db": eq_state.get((t, b), 0.0), "freq_hz": 60.0 if b == 0 else (2700.0 if b == 1 else 6800.0)}
                        for b in (0, 1, 2)
                    ],
                }
            if action == "mixer.setEQBand":
                eq_state[(int(params["track"]), int(params["band"]))] = float(params.get("gain_db") or 0.0)
                return {"ok": True}
            if action == "mixer.setVolumeDb":
                t = int(params["track"])
                db_v = float(params["db"])
                vol_state[t] = db_v
                return {"ok": True, "track": t, "expected_db": db_v, "volume_db": db_v, "clamped": False}
            if action == "mixer.setVolume":
                return {"ok": True}
            if action == "mixer.setPan":
                return {"ok": True}
            if action == "mixer.setStereoSeparation":
                return {"ok": True}
            return {"ok": True}

    def _fake_save(name: str, **_kw: Any) -> dict[str, Any]:
        checkpoints[name] = (dict(eq_state), dict(vol_state))
        return {"ok": True, "name": name}

    def _fake_restore(name: str, **_kw: Any) -> dict[str, Any]:
        restored_cps.append(name)
        saved_eq, saved_vol = checkpoints[name]
        eq_state.clear()
        eq_state.update(saved_eq)
        vol_state.clear()
        vol_state.update(saved_vol)
        return {"ok": True, "name": name}

    monkeypatch.setattr(mixer_tools, "get_client", lambda: _StubMixerClient())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(mixer_tools.mix_session, "save", _fake_save)
    monkeypatch.setattr(mixer_tools.mix_session, "restore", _fake_restore)
    # Use a deterministic mock for `_compare_masking_impl` responding to EQ cuts on bass (track 2) / synth (track 4).
    def _fake_masking(track_a: int, track_b: int, **_kw: Any) -> tuple[dict[str, Any], None]:
        if track_a == 1 and track_b == 2:
            bass_cut = eq_state.get((2, 0), 0.0) + vol_state.get(2, 0.0)
            return {
                "ok": True,
                "silent_a": False,
                "silent_b": False,
                "overall_overlap": 0.7,
                "rms_a_dbfs": -14.0,
                "rms_b_dbfs": -14.0 + bass_cut,
                "bands": {
                    "sub": {"a_dbfs": -16.0, "b_dbfs": -15.0 + bass_cut},
                    "bass": {"a_dbfs": -18.0, "b_dbfs": -20.0 + bass_cut},
                },
            }, None
        # Vocal (3) vs Synth Lead (4)
        inst_cut = eq_state.get((4, 1), 0.0)
        vox_boost = vol_state.get(3, 0.0)
        return {
            "ok": True,
            "silent_a": False,
            "silent_b": False,
            "overall_overlap": 0.6,
            "rms_a_dbfs": -16.0 + vox_boost,
            "rms_b_dbfs": -14.0,
            "bands": {
                "presence": {"a_dbfs": -19.0 + vox_boost, "b_dbfs": -16.0 + inst_cut},
                "air": {"a_dbfs": -34.0 + vox_boost},
            },
        }, None

    monkeypatch.setattr(mixer_tools, "_compare_masking_impl", _fake_masking)

    # Stub live capture + loudness for `mixer_listen` used in `full` mode.
    listen_tp_override: list[float | None] = [None]

    def _fake_capture(_c: Any, _sec: float, **_kw: Any) -> tuple[dict[str, Any], dict[str, Any], bool]:
        return {"ok": True, "path": "fake.wav", "temporary": False, "silent_capture": False}, {}, False

    def _fake_loudness_report(_p: str, _target: float = -14.0) -> dict[str, Any]:
        m_gain = vol_state.get(0, 0.0)
        tp = listen_tp_override[0] if listen_tp_override[0] is not None else (-0.2 + m_gain)
        return {
            "integrated_lufs": -10.5 + m_gain,
            "true_peak_dbtp": tp,
            "low_end_correlation": 0.90,
            "correlation": 0.80,
            "width_side_mid": 0.45,
            "bands": {
                "Low-Mid": {"relative_db": -12.0},
                "High-Mid": {"relative_db": -14.0},
            },
        }

    from fl_studio_mcp import loudness as loudness_mod

    monkeypatch.setattr(mixer_tools, "_capture_live_section", _fake_capture)
    monkeypatch.setattr(loudness_mod, "report", _fake_loudness_report)
    monkeypatch.setattr(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None)

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            # 1) kick_bass dry_run -> proposes EQ cut, zero state mutation
            kb_dry = await client.call_tool(
                "fl_mixer",
                {"action": "converge_mix", "args": {"mode": "kick_bass", "dry_run": True}},
            )
            assert not kb_dry.is_error, kb_dry.content[0].text
            assert kb_dry.structured_content["dry_run"] is True
            assert len(kb_dry.structured_content["proposed_eq"]) > 0
            assert not eq_state

            # 2) kick_bass live -> reduces masking and saves checkpoint
            kb_live = await client.call_tool(
                "fl_mixer",
                {"action": "converge_mix", "args": {"mode": "kick_bass", "max_iterations": 3, "dry_run": False}},
            )
            assert not kb_live.is_error, kb_live.content[0].text
            kd = kb_live.structured_content
            assert kd["ok"] is True and kd["checkpoint"]
            assert kd["final_masking_db"] < kd["baseline_masking_db"]

            # 3) vocal_pocket live -> improves intelligibility
            vp_live = await client.call_tool(
                "fl_mixer",
                {"action": "converge_mix", "args": {"mode": "vocal_pocket", "max_iterations": 3, "dry_run": False}},
            )
            assert not vp_live.is_error, vp_live.content[0].text
            vd = vp_live.structured_content
            assert vd["ok"] is True and vd["checkpoint"]
            assert vd["final_intelligibility_db"] > vd["baseline_intelligibility_db"]

            # 4) full mode with forced True-Peak breach triggers guaranteed checkpoint rollback!
            eq_state.clear()
            vol_state.update({0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0})
            restored_cps.clear()

            orig_conv = closed_loop_mix.converge_multitrack_mix

            def _forced_breach(**kw: Any) -> dict[str, Any]:
                # Simulate an edit that leaves True Peak worse than ceiling.
                vol_state[0] = +3.0
                return {
                    "ok": True,
                    "dry_run": False,
                    "converged": False,
                    "baseline_score": 78.0,
                    "final_score": 72.0,
                    "score_gain": -6.0,
                    "baseline_true_peak_dbtp": -1.2,
                    "final_true_peak_dbtp": +1.8,
                    "true_peak_violation": True,
                    "rolled_back_to_best": False,
                }

            monkeypatch.setattr(mixer_tools.closed_loop_mix, "converge_multitrack_mix", _forced_breach)
            try:
                rb_res = await client.call_tool(
                    "fl_mixer",
                    {"action": "converge_mix", "args": {"mode": "full", "ceiling_dbtp": -1.0, "dry_run": False}},
                )
                assert not rb_res.is_error, rb_res.content[0].text
                rd = rb_res.structured_content
                assert rd["rolled_back_to_best"] is True
                assert restored_cps and restored_cps[-1] == rd["checkpoint"]
                assert vol_state[0] == 0.0
            finally:
                monkeypatch.setattr(mixer_tools.closed_loop_mix, "converge_multitrack_mix", orig_conv)

    run(exercise)


# ---------------------------------------------------------------------------
# 5. Pillar 3: audio_transcribe_bass, audio_transcribe_chords, audio_extract_groove + upgrades
# ---------------------------------------------------------------------------


def test_pillar3_stem_transcription_groove_and_audio_tool_upgrades(monkeypatch, tmp_path: Path):
    bass_wav = _synth_bass_glide_wav(tmp_path / "bass.wav")
    chord_wav = _synth_chord_wav(tmp_path / "chords.wav")
    drum_wav = _synth_swung_drums_wav(tmp_path / "drums.wav", bpm=120.0, swing_frac=0.22)

    seen_calls: dict[str, dict[str, Any]] = {}
    monkeypatch.setattr(
        sample_library,
        "index_samples",
        lambda **kw: seen_calls.update(index=kw) or {"ok": True, "compute_clap": kw.get("compute_clap")},
    )
    monkeypatch.setattr(
        sample_library,
        "search_samples",
        lambda **kw: seen_calls.update(search=kw) or {"ok": True, "semantic_mode": kw.get("semantic_mode"), "results": []},
    )
    monkeypatch.setattr(
        stem_separation,
        "separate_stems",
        lambda p, **kw: seen_calls.update(stems=kw) or {"ok": True, "backend": kw.get("backend")},
    )
    monkeypatch.setattr(
        stem_separation,
        "remix_audio_to_flp",
        lambda p, out, **kw: seen_calls.update(remix=kw) or {"ok": True, "dry_run": kw.get("dry_run")},
    )

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            # 1) audio_transcribe_bass
            b_res = await client.call_tool(
                "fl_audio",
                {"action": "transcribe_bass", "args": {"audio_path": str(bass_wav), "bpm": 120.0}},
            )
            assert not b_res.is_error, b_res.content[0].text
            bd = b_res.structured_content
            assert bd["ok"] is True and bd["note_count"] >= 1
            assert bd["slide_count"] >= 1
            assert any(n.get("slide") is True for n in bd["notes"])

            # 2) audio_transcribe_chords
            c_res = await client.call_tool(
                "fl_audio",
                {"action": "transcribe_chords", "args": {"audio_path": str(chord_wav), "bpm": 120.0, "beats_per_chord": 4.0}},
            )
            assert not c_res.is_error, c_res.content[0].text
            cd = c_res.structured_content
            assert cd["ok"] is True and len(cd["chords"]) >= 2
            assert cd["chords"][0]["label"] == "C"
            assert cd["chords"][1]["label"] == "Am"
            assert len(cd["chord_notes"]) >= 6

            # 3) audio_extract_groove
            g_res = await client.call_tool(
                "fl_audio",
                {"action": "extract_groove", "args": {"audio_path": str(drum_wav), "bpm": 120.0, "grid_steps": 16}},
            )
            assert not g_res.is_error, g_res.content[0].text
            gd = g_res.structured_content
            assert gd["ok"] is True and gd["onset_count"] >= 16
            assert gd["swing_pct"] > 54.0
            assert len(gd["groove_template"]["source_notes"]) >= 8

            # 4) path_guard blocks sensitive paths on all 3 new audio tools
            bad = _sensitive_path()
            for act in ("transcribe_bass", "transcribe_chords", "extract_groove"):
                rej = await client.call_tool("fl_audio", {"action": act, "args": {"audio_path": bad}})
                assert rej.is_error

            # 5) Upgraded audio_index_samples, audio_search_samples, audio_separate_stems, audio_remix_to_flp
            idx = await client.call_tool(
                "fl_audio",
                {"action": "index_samples", "args": {"folders": [str(tmp_path)], "compute_clap": True}},
            )
            assert not idx.is_error and seen_calls["index"]["compute_clap"] is True

            srch = await client.call_tool(
                "fl_audio",
                {"action": "search_samples", "args": {"query": "dusty snare", "semantic_mode": "acoustic"}},
            )
            assert not srch.is_error and seen_calls["search"]["semantic_mode"] == "acoustic"

            sep = await client.call_tool(
                "fl_audio",
                {"action": "separate_stems", "args": {"path": str(drum_wav), "backend": "bs_roformer"}},
            )
            assert not sep.is_error and seen_calls["stems"]["backend"] == "bs_roformer"

            rem = await client.call_tool(
                "fl_audio",
                {
                    "action": "remix_to_flp",
                    "args": {
                        "audio_path": str(drum_wav),
                        "output_flp": str(tmp_path / "remix.flp"),
                        "backend": "bs_roformer",
                        "transcribe_bass": False,
                        "transcribe_chords": True,
                        "extract_groove": False,
                        "dry_run": True,
                    },
                },
            )
            assert not rem.is_error
            assert seen_calls["remix"]["backend"] == "bs_roformer"
            assert seen_calls["remix"]["transcribe_bass"] is False
            assert seen_calls["remix"]["transcribe_chords"] is True
            assert seen_calls["remix"]["extract_groove"] is False

    run(exercise)


# ---------------------------------------------------------------------------
# 6. Pillar 4: fl_script_list / generate / install + CLI HTTP auth flags
# ---------------------------------------------------------------------------


def test_pillar4_fl_script_studio_tools_via_fl_piano_roll(monkeypatch, tmp_path: Path):
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            # 1) script_list returns 18 curated templates + installed listing
            lst = await client.call_tool(
                "fl_piano_roll",
                {"action": "script_list", "args": {"target_dir": str(scripts_dir)}},
            )
            assert not lst.is_error, lst.content[0].text
            ld = lst.structured_content
            assert ld["ok"] is True and ld["template_count"] == 18
            assert ld["installed"]["count"] == 0

            # 2) script_generate validates and simulates Piano Roll template
            gen_pr = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "script_generate",
                    "args": {"template_id": "pr_euclidean_rhythm", "params": {"steps": 16, "pulses": 5, "bars": 2}},
                },
            )
            assert not gen_pr.is_error, gen_pr.content[0].text
            pd = gen_pr.structured_content
            assert pd["ok"] is True and pd["validation"]["ok"] is True
            assert pd["simulation"]["ok"] is True and pd["simulation"]["output_count"] == 10

            # 3) script_generate validates and simulates VFX template
            gen_vfx = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "script_generate",
                    "args": {"template_id": "vfx_euclidean_arp", "ticks": 24},
                },
            )
            assert not gen_vfx.is_error, gen_vfx.content[0].text
            vd = gen_vfx.structured_content
            assert vd["ok"] is True and vd["kind"] == "vfx"
            assert vd["simulation"]["ok"] is True and vd["simulation"]["emitted_count"] > 0

            # 4) Malicious code rejected by AST sandbox in both generate & install
            evil = "import os\ndef apply(form):\n    os.system('echo pwn')\n"
            gen_bad = await client.call_tool(
                "fl_piano_roll",
                {"action": "script_generate", "args": {"code": evil, "kind": "piano_roll"}},
            )
            assert not gen_bad.is_error
            assert gen_bad.structured_content["ok"] is False
            assert gen_bad.structured_content["validation"]["ok"] is False
            assert gen_bad.structured_content["simulation"] is None
            assert "code" not in gen_bad.structured_content
            assert gen_bad.structured_content["code_provided"] is True
            assert gen_bad.structured_content["code_chars"] == len(evil)

            inst_bad = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "script_install",
                    "args": {"name": "Evil", "code": evil, "target_dir": str(scripts_dir), "dry_run": False},
                },
            )
            assert not inst_bad.is_error
            assert inst_bad.structured_content["ok"] is False
            assert inst_bad.structured_content["installed"] is False
            assert not (scripts_dir / "Evil.pyscript").exists()

            # 5) script_install defaults dry_run=True (no write), then writes atomically with dry_run=False
            inst_dry = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "script_install",
                    "args": {"name": "Studio_Arp", "template_id": "vfx_euclidean_arp", "target_dir": str(scripts_dir)},
                },
            )
            assert not inst_dry.is_error, inst_dry.content[0].text
            assert inst_dry.structured_content["ok"] is True
            assert inst_dry.structured_content["dry_run"] is True
            assert inst_dry.structured_content["installed"] is False
            assert not (scripts_dir / "Studio_Arp.fst").exists()

            inst_live = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "script_install",
                    "args": {
                        "name": "Studio_Arp",
                        "template_id": "vfx_euclidean_arp",
                        "target_dir": str(scripts_dir),
                        "dry_run": False,
                    },
                },
            )
            assert not inst_live.is_error, inst_live.content[0].text
            assert inst_live.structured_content["ok"] is True
            assert inst_live.structured_content["installed"] is True
            assert (scripts_dir / "Studio_Arp.fst").is_file()

            # Protected ComposeWithLLM.pyscript overwrite is refused!
            prot = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "script_install",
                    "args": {
                        "name": "ComposeWithLLM",
                        "template_id": "pr_euclidean_rhythm",
                        "target_dir": str(scripts_dir),
                        "overwrite": True,
                        "dry_run": False,
                    },
                },
            )
            assert prot.is_error and "protected" in prot.content[0].text.lower()

            # path_guard blocks sensitive target_dir
            blocked = await client.call_tool(
                "fl_piano_roll",
                {
                    "action": "script_install",
                    "args": {
                        "name": "Blocked",
                        "template_id": "pr_euclidean_rhythm",
                        "target_dir": _sensitive_path(),
                        "dry_run": True,
                    },
                },
            )
            assert blocked.is_error

    run(exercise)


def test_pillar4_cli_http_token_and_allow_insecure_no_auth(monkeypatch, capsys):
    calls: list[dict[str, Any]] = []

    def _fake_serve(**kwargs: Any) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(server_mod, "main", _fake_serve)
    monkeypatch.delenv("FLMCP_HTTP_TOKEN", raising=False)

    # 1) stdio mode MUST NEVER print to stdout (or stderr)
    assert cli.main(["serve"]) == 0
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == ""
    assert calls[-1] == {}

    # 2) --http --token passes token cleanly and prints auth notice ONLY to stderr (never leaks raw token!)
    secret = "studio-bearer-token-2026"
    assert cli.main(["serve", "--http", "--token", secret]) == 0
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "bearer authentication enabled (--token)" in cap.err
    assert secret not in cap.err
    assert calls[-1] == {
        "transport": "streamable-http",
        "host": "127.0.0.1",
        "port": 8765,
        "allow_remote": False,
        "token": secret,
    }

    # 3) --http --allow-remote without token warns about fail-closed ephemeral token on stderr
    assert cli.main(["--http", "--host", "0.0.0.0", "--allow-remote"]) == 0
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "ephemeral bearer token" in cap.err
    assert calls[-1]["allow_remote"] is True and "token" not in calls[-1]

    # 4) --http --allow-remote --allow-insecure-no-auth passes flag and prints warning on stderr
    assert cli.main(["serve", "--http", "--host", "0.0.0.0", "--allow-remote", "--allow-insecure-no-auth"]) == 0
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "authentication disabled (--allow-insecure-no-auth)" in cap.err
    assert calls[-1] == {
        "transport": "streamable-http",
        "host": "0.0.0.0",
        "port": 8765,
        "allow_remote": True,
        "allow_insecure_no_auth": True,
    }

    # 5) --token and --allow-insecure-no-auth without --http are rejected by argparse
    for bad_argv in (["--token", secret], ["serve", "--allow-insecure-no-auth"]):
        with pytest.raises(SystemExit) as exc_info:
            cli.main(bad_argv)
        assert exc_info.value.code == 2


# ---------------------------------------------------------------------------
# 7. pyproject.toml optional extras hygiene
# ---------------------------------------------------------------------------


def test_pyproject_optional_extras_for_v20_without_bloating_base_deps():
    root = Path(__file__).resolve().parents[1]
    raw = (root / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib  # type: ignore[no-redef]
    cfg = tomllib.loads(raw)
    base_deps = " ".join(cfg["project"]["dependencies"]).lower()
    for heavy in ("pedalboard", "onnxruntime", "audio-separator", "numpy", "scipy", "torch"):
        assert heavy not in base_deps
    extras = cfg["project"]["optional-dependencies"]
    assert any("pedalboard>=0.9" in item for item in extras["vst"])
    assert any("onnxruntime>=1.16" in item for item in extras["neural"])
    assert any("audio-separator>=0.20" in item for item in extras["stems"])


def test_mp1_wired_tools_sketch_beat_delivery_check_curve_preset_and_replace_sample(
    monkeypatch, tmp_path: Path,
):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.setenv("FLMCP_ALLOWED_DIRS", str(tmp_path))
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    beat_flp = tmp_path / "dark_trap_sketch.flp"
    auto_flp = tmp_path / "dark_trap_auto.flp"
    alt_kick = tmp_path / "alt_kick.wav"
    _write_stereo_wav(
        alt_kick,
        [(0.5 * math.sin(2.0 * math.pi * 55.0 * i / 22050), 0.5 * math.sin(2.0 * math.pi * 55.0 * i / 22050)) for i in range(4410)],
        sr=22050,
    )

    async def exercise():
        async with Client(build_app()) as client:
            # 1) 1-call beat sketch + kit + headless audio preview through fl_flp
            sketch_res = await client.call_tool(
                "fl_flp",
                {
                    "action": "flp_sketch_beat",
                    "args": {
                        "output_path": str(beat_flp),
                        "style": "dark_trap",
                        "key": "F",
                        "scale": "minor",
                        "bars": 4,
                        "dry_run": False,
                        "include_preview": True,
                        "include_media": True,
                    },
                },
            )
            sketch = sketch_res.structured_content
            assert sketch["ok"] is True
            assert beat_flp.is_file()
            prev_wav = sketch["preview"]["output_path"]
            assert Path(prev_wav).is_file()

            # 2) Delivery compliance check on the rendered preview WAV through fl_audio
            deliv_res = await client.call_tool(
                "fl_audio",
                {"action": "delivery_check", "args": {"path": str(prev_wav)}},
            )
            deliv = deliv_res.structured_content
            assert deliv["ok"] is True
            assert set(deliv["platforms"]) == {
                "spotify", "apple_music", "youtube", "tidal_amazon", "club_dj", "broadcast_sync", "vinyl",
            }

            # 3) Rhythmic curve_preset on project_flp_add_automation through fl_flp
            auto_res = await client.call_tool(
                "fl_flp",
                {
                    "action": "flp_add_automation",
                    "args": {
                        "source_path": str(beat_flp),
                        "output_path": str(auto_flp),
                        "name": "Build Sweep",
                        "curve_preset": "buildup_sweep",
                        "bars": 4.0,
                        "track": 1,
                        "start_bar": 1.0,
                        "dry_run": False,
                    },
                },
            )
            auto_out = auto_res.structured_content
            assert auto_out["ok"] is True
            assert auto_out["point_count"] >= 2
            assert auto_flp.is_file()

            # 4) replace_sample op via project_tx_queue
            tx_begin = (
                await client.call_tool(
                    "fl_flp",
                    {"action": "tx_begin", "args": {"project_path": str(beat_flp), "label": "swap kick"}},
                )
            ).structured_content
            assert tx_begin["ok"] is True
            tx_id = tx_begin["tx_id"]
            try:
                queued = (
                    await client.call_tool(
                        "fl_flp",
                        {
                            "action": "tx_queue",
                            "args": {
                                "tx_id": tx_id,
                                "op": "replace_sample",
                                "payload": {"channel": 0, "sample_path": str(alt_kick)},
                            },
                        },
                    )
                ).structured_content
                assert queued["ok"] is True
                assert queued["op"] == "replace_sample"
            finally:
                await client.call_tool("fl_flp", {"action": "tx_abort", "args": {"tx_id": tx_id}})

    run(exercise)
