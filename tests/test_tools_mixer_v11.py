"""Tests for Wave 3 / v1.1 Mixer & Audio-Ears MCP tools, media, progress, elicitation, and A/B telemetry."""

from __future__ import annotations

import base64
from copy import deepcopy
import io
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import wave

import anyio
import numpy as np
import pytest
import soundfile as sf
from mcp.client import Client
from mcp.types import ElicitResult

from fl_studio_mcp import (
    ears_pro,
    live_audio,
    loudness,
    mix_balance,
    plugin_database,
    project_memory,
    session_console,
)
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import mixer as mixer_tools


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_tone(
    path: Path,
    freq_hz: float,
    *,
    amp: float = 0.25,
    sr: int = 48000,
    seconds: float = 1.2,
    subtype: str = "FLOAT",
    extra_freq_hz: float | None = None,
    extra_amp: float = 0.0,
) -> Path:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    sig = amp * np.sin(2.0 * math.pi * freq_hz * t)
    if extra_freq_hz is not None and extra_amp > 0.0:
        sig = sig + extra_amp * np.sin(2.0 * math.pi * extra_freq_hz * t)
    stereo = np.column_stack([sig, sig]).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype=subtype)
    return path


def _is_valid_pcm_wav(data: bytes) -> bool:
    with wave.open(io.BytesIO(data), "rb") as wf:
        return wf.getnframes() > 0 and wf.getframerate() > 0 and wf.getsampwidth() == 2


class _FakeMixerBridge:
    """In-memory FL Studio bridge stub supporting mixer, channels, transport, selection, and FX plugins."""

    EQ2 = "Fruity Parametric EQ 2"
    LIMITER = "Fruity Limiter"
    PITCHER = "Pitcher"
    MAXIMUS = "Maximus"

    PLUGIN_PARAMS: dict[str, list[str]] = {
        EQ2: [f"Band {b} {k}" for b in range(1, 8) for k in ("level", "freq", "width", "type", "order")],
        LIMITER: [
            "Limiter ceiling",
            "Gain",
            "Limiter gain",
            "Comp threshold",
            "Comp ratio",
            "Comp attack time",
            "Comp release time",
        ],
        PITCHER: ["Correction speed", "Key root", "Scale mode", "Mix wet", "Gender formant"],
        MAXIMUS: ["High band freq", "High band threshold"],
    }
    SHAPES = {
        round(3 / 7, 6): "High pass",
        round(5 / 7, 6): "Low shelf",
        round(6 / 7, 6): "Peaking",
        1.0: "High shelf",
    }

    def __init__(
        self,
        tracks: list[dict[str, Any]],
        channels: list[dict[str, Any]] | None = None,
        *,
        project_title: str = "DemoSong",
        flp_path: str | None = None,
        fail_load_plugins: set[str] | None = None,
    ) -> None:
        self.tracks: dict[int, dict[str, Any]] = {int(t["index"]): deepcopy(t) for t in tracks}
        self.channels = deepcopy(channels or [])
        self.project_title = project_title
        self.flp_path = flp_path
        self.fail_load_plugins = set(fail_load_plugins or ())
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.batches: list[list[tuple[str, dict[str, Any]]]] = []
        self.playing = False
        self.position_ticks = 96
        self.loop_mode = "pattern"
        self.active_solo: int | None = None
        self.selection: dict[str, Any] = {
            "active": False,
            "start_tick": 0,
            "end_tick": 0,
            "ticks_per_bar": 384,
            "can_set": True,
        }
        self.fx_slots: dict[int, list[dict[str, Any]]] = {idx: [] for idx in self.tracks}
        self.shown: dict[tuple[int, int, int], str] = {}
        self.norm: dict[tuple[int, int, int], float] = {}
        self.eq_bands: dict[int, list[dict[str, Any]]] = {
            idx: [
                {"band": 0, "gain_db": 0.0, "freq_hz": 90.0, "bandwidth": 0.5},
                {"band": 1, "gain_db": 0.0, "freq_hz": 1000.0, "bandwidth": 0.5},
                {"band": 2, "gain_db": 0.0, "freq_hz": 8000.0, "bandwidth": 0.5},
            ]
            for idx in self.tracks
        }

    def add_plugin(self, track: int, plugin_name: str) -> int:
        slots = self.fx_slots.setdefault(track, [])
        slot_idx = len(slots)
        slots.append({"slot": slot_idx, "plugin_id": slot_idx, "valid": True, "name": plugin_name, "enabled": True, "mix": 1.0})
        return slot_idx

    def call(self, action: str, **p: Any) -> dict[str, Any]:
        self.calls.append((action, dict(p)))
        if action == "project.metadata":
            out: dict[str, Any] = {"title": self.project_title, "mixer_tracks": len(self.tracks) + 1}
            if self.flp_path:
                out["flp_path"] = self.flp_path
            return out
        if action == "project.saveUndo":
            return {"ok": True}
        if action == "mixer.allTracks":
            return {
                "tracks": [deepcopy(self.tracks[i]) for i in sorted(self.tracks)],
                "routing_known": True,
                "named_colors": {
                    "orange": "#FFA500",
                    "purple": "#800080",
                    "cyan": "#00FFFF",
                    "blue": "#0000FF",
                    "yellow": "#FFFF00",
                },
            }
        if action == "channels.all":
            return {"channels": deepcopy(self.channels)}
        if action == "mixer.trackInfo":
            t = self.tracks[int(p["track"])]
            return {
                "index": t["index"],
                "name": t.get("name"),
                "volume_db": t.get("volume_db", 0.0),
                "stereo_separation": t.get("stereo_separation", 0.0),
            }
        if action == "mixer.setVolumeDb":
            tr = int(p["track"])
            db = float(p["db"])
            self.tracks[tr]["volume_db"] = db
            return {"ok": True, "track": tr, "expected_db": round(db, 2), "clamped": False}
        if action == "mixer.setStereoSep":
            tr = int(p["track"])
            self.tracks[tr]["stereo_separation"] = float(p["separation"])
            return {"ok": True}
        if action == "mixer.getEQ":
            return {"track": int(p["track"]), "bands": deepcopy(self.eq_bands[int(p["track"])])}
        if action == "mixer.setEQBand":
            tr = int(p["track"])
            band = int(p["band"])
            if p.get("gain_db") is not None:
                self.eq_bands[tr][band]["gain_db"] = float(p["gain_db"])
            if p.get("freq_hz") is not None:
                self.eq_bands[tr][band]["freq_hz"] = float(p["freq_hz"])
            return {"ok": True}
        if action == "mixer.solo":
            tr = int(p["track"])
            want = bool(p["solo"])
            self.tracks[tr]["is_solo"] = want
            if want:
                self.active_solo = tr
                for idx, t in self.tracks.items():
                    if idx not in (0, tr):
                        t["is_muted"] = True
                        t["is_solo"] = False
                self.tracks[tr]["is_muted"] = False
            else:
                self.active_solo = None
                for t in self.tracks.values():
                    t["is_muted"] = False
                    t["is_solo"] = False
            return dict(self.tracks[tr])
        if action == "mixer.mute":
            tr = int(p["track"])
            self.tracks[tr]["is_muted"] = bool(p["muted"])
            return dict(self.tracks[tr])
        if action == "mixer.setName":
            tr = int(p["track"])
            self.tracks[tr]["name"] = str(p["name"])
            return {"ok": True}
        if action == "mixer.setColor":
            tr = int(p["track"])
            self.tracks[tr]["color"] = str(p["color"])
            return {"ok": True}
        if action == "mixer.colorValue":
            return {"color": "#800080"}
        if action == "mixer.route":
            return {"ok": True, "active": bool(p.get("enabled", True))}
        if action == "channels.routeToMixer":
            for ch in self.channels:
                if ch["index"] == p["index"]:
                    ch["fx_track"] = p["mixer_track"]
            return {"ok": True}
        if action == "mixer.peaks":
            return {
                "tracks": [
                    {"track": 0, "name": "Master", "left": 0.6, "right": 0.55},
                    {"track": 1, "name": "Kick", "left": 0.4, "right": 0.4},
                ]
            }
        if action == "mixer.fxSlots":
            tr = int(p["track"])
            return {"slots": deepcopy(self.fx_slots.get(tr, []))}
        if action == "mixer.setSlot":
            tr = int(p["track"])
            sl = int(p["slot"])
            for s in self.fx_slots.get(tr, []):
                if s["slot"] == sl:
                    if p.get("enabled") is not None:
                        s["enabled"] = bool(p["enabled"])
                    if p.get("mix") is not None:
                        s["mix"] = float(p["mix"])
            return {"ok": True}
        if action == "mixer.loadEffect":
            tr = int(p["track"])
            preset_path = Path(str(p["preset"]))
            pname = preset_path.stem
            if pname in self.fail_load_plugins:
                return {"ok": False, "error": f"{pname} unavailable in test stub"}
            sl = self.add_plugin(tr, pname)
            return {"ok": True, "track": tr, "loaded": [{"slot": sl, "name": pname}]}
        if action == "plugins.params":
            tr, sl = int(p["index"]), int(p["slot"])
            names = self.PLUGIN_PARAMS[self.fx_slots[tr][sl]["name"]]
            assert p["location"] == "mixer"
            return {"total": len(names), "params": [
                {"idx": i, "name": name, "value": self.norm.get((tr, sl, i), 0.5),
                 "value_string": self.shown.get((tr, sl, i))}
                for i, name in enumerate(names[:p["limit"]])
            ]}
        if action == "plugins.findParam":
            tr, sl = int(p["index"]), int(p["slot"])
            plugin_name = self.fx_slots[tr][sl]["name"]
            names = self.PLUGIN_PARAMS.get(plugin_name, [])
            needle = str(p["name_contains"]).casefold()
            return {
                "matches": [
                    {"idx": i, "name": n, "value": self.norm.get((tr, sl, i), 0.5)}
                    for i, n in enumerate(names)
                    if needle in n.casefold()
                ]
            }
        if action == "plugins.setParamValue":
            tr, sl, pid = int(p["index"]), int(p["slot"]), int(p["param"])
            self.shown[(tr, sl, pid)] = str(p["target"])
            return {"ok": True, "value_string": str(p["target"])}
        if action == "plugins.setParam":
            tr, sl, pid = int(p["index"]), int(p["slot"]), int(p["param"])
            val = float(p["value"])
            self.norm[(tr, sl, pid)] = val
            plugin_name = self.fx_slots[tr][sl]["name"]
            pname = self.PLUGIN_PARAMS[plugin_name][pid]
            if pname.endswith("type"):
                self.shown[(tr, sl, pid)] = self.SHAPES.get(round(val, 6), f"{val:.2f}")
            elif pname.endswith("order"):
                self.shown[(tr, sl, pid)] = "4" if val >= 0.7 else "2"
            elif pname.endswith("width"):
                self.shown[(tr, sl, pid)] = f"{round(val * 100)}%"
            else:
                self.shown[(tr, sl, pid)] = f"{round(val * 100)}%"
            return {"ok": True, "value_string": self.shown[(tr, sl, pid)]}
        if action == "plugins.getParam":
            tr, sl, pid = int(p["index"]), int(p["slot"]), int(p["param"])
            shown = self.shown.get((tr, sl, pid))
            val = self.norm.get((tr, sl, pid), 0.5)
            return {
                "ok": True,
                "value": val,
                "value_string": shown,
                "verified": (p.get("target") == shown) if "target" in p else True,
            }
        if action == "transport.status":
            return {
                "is_playing": self.playing,
                "is_recording": False,
                "position_ticks": self.position_ticks,
                "loop_mode": self.loop_mode,
            }
        if action == "transport.start":
            self.playing = True
            return {"ok": True}
        if action == "transport.stop":
            self.playing = False
            return {"ok": True}
        if action == "transport.setPosition":
            self.position_ticks = int(p["position"])
            return {"ok": True}
        if action == "transport.setLoopMode":
            self.loop_mode = str(p["mode"])
            return {"ok": True}
        if action == "arrangement.selectionStatus":
            return dict(self.selection)
        if action == "arrangement.setSelection":
            self.selection["active"] = True
            if "start_tick" in p:
                self.selection["start_tick"] = int(p["start_tick"])
                self.selection["end_tick"] = int(p["end_tick"])
            return dict(self.selection)
        if action == "arrangement.clearSelection":
            self.selection["active"] = False
            return dict(self.selection)
        raise AssertionError(f"Unexpected bridge action: {action} {p}")

    def call_batch(self, edits: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        self.batches.append(list(edits))
        return [{"ok": True, "result": self.call(a, **params)} for a, params in edits]


# ---------------------------------------------------------------------------
# 1. Registration, schema quality & compact router wiring
# ---------------------------------------------------------------------------


def test_v11_mixer_tools_registered_with_clean_schemas_flat_and_compact(monkeypatch):
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")
        async with Client(build_app(), mode="legacy") as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            expected_new = {
                "mixer_balance": (False, True),
                "mixer_bounce_stems": (False, False),
                "mixer_vocal_chain": (False, True),
                "mixer_vocal_balance": (True, False),
            }
            for name, (ro, dest) in expected_new.items():
                assert name in tools, f"missing tool {name}"
                t = tools[name]
                assert t.title and t.title.strip()
                assert len(t.description or "") >= 120
                assert t.annotations.read_only_hint is ro
                assert t.annotations.destructive_hint is dest
                props = (t.input_schema or {}).get("properties") or {}
                assert "ctx" not in props
                for pname, pspec in props.items():
                    assert pspec.get("description", "").strip(), f"{name}.{pname} missing description"

            # Upgraded tools never leak `ctx` into JSON Schema and expose their new params cleanly.
            for name, required_props in (
                ("mixer_listen", {"strict_fl_only", "include_media"}),
                ("mixer_fit_eq2_master", {"apply_width", "max_iterations"}),
                ("mixer_auto_match_reference", {"strict_fl_only"}),
                ("mixer_auto_unmask", {"strict_fl_only"}),
                ("mixer_peak_watch", {"seconds", "play"}),
                ("mixer_bulk", {"action", "dry_run"}),
                ("mixer_organize", {"create_buses", "dry_run"}),
            ):
                props = (tools[name].input_schema or {}).get("properties") or {}
                assert "ctx" not in props
                assert required_props <= set(props), (name, required_props - set(props))
                for pname, pspec in props.items():
                    assert pspec.get("description", "").strip(), f"{name}.{pname} missing description"

        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool("fl_mixer", {"action": "help"})
            assert not res.is_error
            actions = {row["action"]: row for row in res.structured_content["actions"]}
            for short in ("balance", "bounce_stems", "vocal_chain", "vocal_balance"):
                assert short in actions
                assert "ctx" not in actions[short]["params"]
                assert "ctx?" not in actions[short]["params"]

    anyio.run(exercise)


# ---------------------------------------------------------------------------
# 2. mixer_balance: project memory, checkpoint, progress, A/B telemetry & _media
# ---------------------------------------------------------------------------


def test_mixer_balance_dry_run_apply_memory_roles_progress_ab_and_media(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.setattr(mix_balance, "_PLAY_SETTLE_SEC", 0.0)
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)
    session_console.clear_telemetry()

    flp = tmp_path / "TrapBeat.flp"
    flp.write_bytes(b"")
    mem = project_memory.default_memory("TrapBeat", flp)
    project_memory.update_roles(mem, {"1": {"role": "kick", "locked": True}}, kind="mixer")
    project_memory.save_memory(mem, flp_path=flp)

    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Insert 1", "volume_db": 0.0, "is_muted": False, "is_solo": False},  # resolved via memory!
        {"index": 2, "name": "808 Bass", "volume_db": 0.0, "is_muted": False, "is_solo": False},
    ]
    bridge = _FakeMixerBridge(tracks, channels=[{"index": 0, "name": "Mystery", "fx_track": 1}], flp_path=str(flp))
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)

    saved_cps: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: saved_cps.append((name, kw)) or {"ok": True})

    kick_wav = _write_tone(tmp_path / "kick.wav", 65.0, amp=0.10, seconds=1.0)
    bass_wav = _write_tone(tmp_path / "bass.wav", 70.0, amp=0.45, seconds=1.0)
    master_before = _write_tone(tmp_path / "m_before.wav", 90.0, amp=0.40, seconds=1.0)
    master_after = _write_tone(tmp_path / "m_after.wav", 90.0, amp=0.22, seconds=1.0)
    master_pass = {"n": 0}

    def fake_capture(seconds, output_path=None, strict_fl_only=False, **_kw):
        assert strict_fl_only is True
        if bridge.active_solo == 1:
            src = kick_wav
        elif bridge.active_solo == 2:
            src = bass_wav
        else:
            master_pass["n"] += 1
            src = master_before if master_pass["n"] == 1 else master_after
        dest = Path(output_path) if output_path else tmp_path / f"bal_cap_{bridge.active_solo}_{master_pass['n']}.wav"
        dest.write_bytes(src.read_bytes())
        return {
            "ok": True,
            "backend": "wasapi_process_loopback",
            "path": str(dest),
            "silent_capture": False,
            "temporary": output_path is None,
            "capture_provenance": {"backend": "wasapi_process_loopback", "isolated_to_fl": True, "fl_pid": 999},
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)
    progress_events: list[tuple[float, float | None, str | None]] = []

    async def on_progress(p: float, total: float | None, msg: str | None) -> None:
        progress_events.append((p, total, msg))

    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            # 1) dry_run=True uses project memory role for unnamed Insert 1 and skips checkpoints/edits.
            dry = await client.call_tool(
                "mixer_balance",
                {"profile": "trap", "seconds": 1.0, "dry_run": True},
                progress_callback=on_progress,
            )
            assert not dry.is_error
            d = dry.structured_content
            assert d["ok"] is True and d["dry_run"] is True and d["applied"] is False
            assert d["memory_roles_used"] is True
            assert d["roles"] == {"1": "kick", "2": "bass_808"} or d["roles"] == {1: "kick", 2: "bass_808"}
            assert not saved_cps

            # 2) dry_run=False saves scoped checkpoint, applies moves, records A/B audio and attaches _media!
            applied = await client.call_tool(
                "mixer_balance",
                {"profile": "trap", "seconds": 1.0, "dry_run": False},
                progress_callback=on_progress,
            )
            assert not applied.is_error
            sc = applied.structured_content
            assert sc["ok"] is True and sc["applied"] is True
            assert sc["checkpoint"].startswith("pre-balance-")
            assert sc["ab_audio_recorded"] is True
            assert saved_cps and saved_cps[0][1]["track_indices"] == [0, 1, 2]
            assert bridge.tracks[2]["volume_db"] < 0.0

            # Rich MCP AudioContent blocks emitted for before/after!
            audio_blocks = [b for b in applied.content if b.type == "audio"]
            assert len(audio_blocks) == 2
            assert all(_is_valid_pcm_wav(base64.b64decode(b.data)) for b in audio_blocks)

            ab = session_console.latest_telemetry().get("ab_audio")
            assert ab is not None
            assert ab["before_uri"].startswith("data:audio/wav;base64,")
            assert ab["after_uri"].startswith("data:audio/wav;base64,")
            assert ab["lufs_delta"] is not None

            # 3) Invalid track index rejected before saving a checkpoint.
            saved_cps.clear()
            bad = await client.call_tool("mixer_balance", {"tracks": [0], "dry_run": False})
            assert bad.is_error and "positive insert" in bad.content[0].text
            assert not saved_cps

    try:
        anyio.run(exercise)
    finally:
        session_console.clear_telemetry()

    assert len(progress_events) >= 3
    assert any("Measuring" in (m or "") for _, _, m in progress_events)


# ---------------------------------------------------------------------------
# 3. mixer_bounce_stems: manifest, normalization, progress & AudioContent preview
# ---------------------------------------------------------------------------


def test_mixer_bounce_stems_progress_manifest_and_audio_media(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.setattr(mix_balance, "_PLAY_SETTLE_SEC", 0.0)
    session_console.clear_telemetry()

    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 2, "name": "Lead Vox", "volume_db": 0.0, "is_muted": False, "is_solo": False},
    ]
    bridge = _FakeMixerBridge(tracks)
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)

    src_wav = _write_tone(tmp_path / "src.wav", 440.0, amp=0.20, seconds=0.8)

    def fake_capture(seconds, output_path=None, strict_fl_only=False, **_kw):
        assert strict_fl_only is True
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src_wav.read_bytes())
        return {
            "ok": True,
            "backend": "wasapi_process_loopback",
            "path": str(dest),
            "sample_rate": 48000,
            "channels": 2,
            "seconds": seconds,
            "silent_capture": False,
            "temporary": False,
            "capture_provenance": {"backend": "wasapi_process_loopback", "isolated_to_fl": True, "fl_pid": 42},
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)
    out_dir = tmp_path / "stems_out"
    progress_events: list[tuple[float, float | None, str | None]] = []

    async def on_progress(p: float, total: float | None, msg: str | None) -> None:
        progress_events.append((p, total, msg))

    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "mixer_bounce_stems",
                {"output_dir": str(out_dir), "seconds": 0.8, "normalize_db": -1.0},
                progress_callback=on_progress,
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc["ok"] is True and sc["stem_count"] == 3
            assert Path(sc["manifest_path"]).is_file()
            assert (out_dir / "0_Master.wav").is_file()
            assert (out_dir / "1_Kick.wav").is_file()
            assert (out_dir / "2_Lead_Vox.wav").is_file()
            audio_blocks = [b for b in res.content if b.type == "audio"]
            assert len(audio_blocks) == 1
            assert _is_valid_pcm_wav(base64.b64decode(audio_blocks[0].data))
            assert session_console.latest_telemetry().get("meters") is not None

    try:
        anyio.run(exercise)
    finally:
        session_console.clear_telemetry()

    assert any("Bouncing" in (m or "") for _, _, m in progress_events)


# ---------------------------------------------------------------------------
# 4. mixer_vocal_chain: sibilance measurement (file & live), apply & fallback
# ---------------------------------------------------------------------------


def test_mixer_vocal_chain_offline_sibilance_live_solo_and_apply(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)

    sr = 44100
    t = np.arange(int(sr * 1.5)) / sr
    body = 0.22 * np.sin(2 * math.pi * 240 * t) + 0.12 * np.sin(2 * math.pi * 480 * t)
    burst = np.where((t >= 0.4) & (t < 0.7), 1.0, 0.05)
    harsh_sig = (body + 0.35 * burst * np.sin(2 * math.pi * 7200 * t)).astype(np.float32)
    harsh_wav = tmp_path / "harsh_vox.wav"
    sf.write(str(harsh_wav), np.column_stack([harsh_sig, harsh_sig]), sr, subtype="PCM_16")

    # Stub plugin database resolution to local dummy .fst paths.
    def fake_resolve(name: str, kind: str = "effect"):
        p = tmp_path / f"{name}.fst"
        p.write_bytes(b"fst")
        return SimpleNamespace(name=name, path=p)

    monkeypatch.setattr(plugin_database, "resolve", fake_resolve)

    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 4, "name": "Lead Vox", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 5, "name": "Muted Ref", "volume_db": 0.0, "is_muted": True, "is_solo": False},
    ]
    # Simulate Maximus unavailable so severe sibilance falls back cleanly to EQ2!
    bridge = _FakeMixerBridge(tracks, fail_load_plugins={"Maximus"})
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)

    saved_cps: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: saved_cps.append((name, kw)) or {"ok": True})

    def fake_capture(seconds, output_path=None, strict_fl_only=False, **_kw):
        assert strict_fl_only is True
        dest = tmp_path / "live_vox.wav"
        dest.write_bytes(harsh_wav.read_bytes())
        return {
            "ok": True,
            "path": str(dest),
            "silent_capture": False,
            "temporary": True,
            "capture_provenance": {"isolated_to_fl": True, "fl_pid": 77},
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)

    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            # 1) Offline audio_path + dry_run=True calibrates from sibilance without touching FL.
            plan_res = await client.call_tool(
                "mixer_vocal_chain",
                {
                    "track": 4,
                    "style": "modern_pop",
                    "key": "F#",
                    "scale": "minor",
                    "audio_path": str(harsh_wav),
                    "dry_run": True,
                },
            )
            assert not plan_res.is_error
            pl = plan_res.structured_content
            assert pl["ok"] is True and pl["dry_run"] is True and pl["calibrated_from_measurement"] is True
            assert 7000.0 <= pl["sibilance"]["sibilance_peak_hz"] <= 7400.0
            assert not saved_cps

            # 2) Live solo measurement restores original mute/solo flags cleanly.
            live_plan = await client.call_tool(
                "mixer_vocal_chain",
                {"track": 4, "style": "rap_dry", "measure_seconds": 1.0, "dry_run": True},
            )
            assert not live_plan.is_error
            assert live_plan.structured_content["calibrated_from_measurement"] is True
            assert bridge.active_solo is None
            assert bridge.tracks[5]["is_muted"] is True

            # 3) Apply chain (dry_run=False, auto_load=True): saves scoped checkpoint, loads plugins,
            # applies Pitcher best-effort + EQ2/Limiter exact verified params (and EQ2 fallback for Maximus).
            applied = await client.call_tool(
                "mixer_vocal_chain",
                {
                    "track": 4,
                    "style": "modern_pop",
                    "key": "F#",
                    "scale": "minor",
                    "audio_path": str(harsh_wav),
                    "auto_load": True,
                    "dry_run": False,
                },
            )
            assert not applied.is_error
            ap = applied.structured_content
            assert ap["ok"] is True and ap["applied"] is True
            assert ap["checkpoint"].startswith("pre-vocal-chain-")
            assert saved_cps[0][1] == {"include_plugin_params": True, "track_indices": [4]}
            stages_by_role = {s["role"]: s for s in ap["applied_stages"]}
            assert stages_by_role["pitch_correction"]["plugin"] == "Pitcher"
            assert any(p.get("matched") for p in stages_by_role["pitch_correction"]["parameters"])
            assert stages_by_role["cleanup_eq"]["ok"] is True
            assert stages_by_role["compressor"]["ok"] is True
            assert stages_by_role["de_esser"]["ok"] is True
            if stages_by_role["de_esser"]["used_fallback"]:
                assert stages_by_role["de_esser"]["plugin"] == "Fruity Parametric EQ 2"

    anyio.run(exercise)


# ---------------------------------------------------------------------------
# 5. mixer_vocal_balance: offline files + live solo & unconditional restore
# ---------------------------------------------------------------------------


def test_mixer_vocal_balance_offline_and_live_solo_restore(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)

    beat_wav = _write_tone(tmp_path / "beat.wav", 120.0, amp=0.25, seconds=1.2, extra_freq_hz=2400.0, extra_amp=0.22)
    vox_wav = _write_tone(tmp_path / "vox.wav", 300.0, amp=0.05, seconds=1.2, extra_freq_hz=2400.0, extra_amp=0.06)

    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 2, "name": "Synth", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 3, "name": "Lead Vox", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 4, "name": "Muted Reference", "volume_db": 0.0, "is_muted": True, "is_solo": False},
    ]
    bridge = _FakeMixerBridge(tracks)
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)

    def fake_capture(seconds, output_path=None, strict_fl_only=False, **_kw):
        assert strict_fl_only is True
        src = vox_wav if bridge.active_solo == 3 else beat_wav
        dest = tmp_path / f"vbal_{bridge.active_solo}.wav"
        dest.write_bytes(src.read_bytes())
        return {
            "ok": True,
            "path": str(dest),
            "silent_capture": False,
            "temporary": True,
            "capture_provenance": {"isolated_to_fl": True, "fl_pid": 55},
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)

    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            # 1) Offline files mode
            off = await client.call_tool(
                "mixer_vocal_balance",
                {"vocal_audio_path": str(vox_wav), "beat_audio_path": str(beat_wav), "style": "modern_pop"},
            )
            assert not off.is_error
            sc = off.structured_content
            assert sc["ok"] is True and sc["mode"] == "offline_files"
            assert sc["recommended_vocal_fader_shift_db"] > 3.0
            assert 2000.0 <= sc["pocket_carve_hz"] <= 2800.0

            # 2) Live solo mode with explicit beat_tracks
            live = await client.call_tool(
                "mixer_vocal_balance",
                {"vocal_track": 3, "beat_tracks": [1, 2], "style": "modern_pop", "seconds": 1.0},
            )
            assert not live.is_error
            lsc = live.structured_content
            assert lsc["ok"] is True and lsc["mode"] == "live_capture"
            assert lsc["vocal_track"] == 3 and lsc["beat_tracks"] == [1, 2]
            assert any(a.get("track") == 3 for a in lsc["recommended_actions"])
            assert bridge.active_solo is None
            assert bridge.tracks[4]["is_muted"] is True and bridge.tracks[3]["is_muted"] is False

            # 3) Live capture failure on pass 2 MUST still restore original mute/solo!
            calls_seen = {"n": 0}

            def fail_second(*a, **kw):
                calls_seen["n"] += 1
                if calls_seen["n"] == 2:
                    raise RuntimeError("audio device reset")
                return fake_capture(*a, **kw)

            monkeypatch.setattr(live_audio, "capture_live", fail_second)
            err = await client.call_tool("mixer_vocal_balance", {"vocal_track": 3, "seconds": 1.0})
            assert err.is_error and "audio device reset" in err.content[0].text
            assert bridge.active_solo is None
            assert bridge.tracks[3]["is_muted"] is False
            assert bridge.tracks[4]["is_muted"] is True

    anyio.run(exercise)


# ---------------------------------------------------------------------------
# 6. mixer_listen: strict_fl_only, provenance, retained AudioContent media
# ---------------------------------------------------------------------------


def test_mixer_listen_strict_fl_only_provenance_and_retained_audio_media(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)

    bridge = _FakeMixerBridge([{"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False}])
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)

    seen_kwargs: list[dict[str, Any]] = []
    created_paths: list[Path] = []

    def fake_capture(seconds, output_path=None, **kw):
        seen_kwargs.append(dict(kw))
        p = Path(output_path) if output_path else tmp_path / f"temp_listen_{len(seen_kwargs)}.wav"
        # Write IEEE float32 WAV just like real WASAPI / CoreAudio capture!
        _write_tone(p, 440.0, amp=0.25, seconds=0.6, subtype="FLOAT")
        created_paths.append(p)
        return {
            "ok": True,
            "backend": "wasapi_process_loopback",
            "path": str(p),
            "sample_rate": 48000,
            "channels": 2,
            "seconds": 0.6,
            "silent_capture": False,
            "temporary": output_path is None,
            "capture_provenance": {"backend": "wasapi_process_loopback", "isolated_to_fl": True, "fl_pid": 1234},
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)

    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            # 1) Temporary float32 capture with include_media=True: raw temp deleted, yet inline AudioContent works!
            res = await client.call_tool(
                "mixer_listen",
                {"seconds": 0.6, "strict_fl_only": True, "include_media": True},
            )
            assert not res.is_error
            assert seen_kwargs[0]["strict_fl_only"] is True
            sc = res.structured_content
            assert sc["ok"] is True
            assert sc["capture"]["path"] is None
            assert not created_paths[0].exists()
            assert sc["capture_provenance"]["isolated_to_fl"] is True
            assert sc["capture_provenance"]["fl_pid"] == 1234
            types_ = [b.type for b in res.content]
            assert types_ == ["text", "audio", "resource_link"]
            assert _is_valid_pcm_wav(base64.b64decode(res.content[1].data))
            assert sc["media_attachments"][0]["delivered"] == "inline+link"

            # 2) include_media=False emits plain JSON only
            plain = await client.call_tool("mixer_listen", {"seconds": 0.6, "include_media": False})
            assert not plain.is_error
            assert [b.type for b in plain.content] == ["text"]

            # 3) strict_fl_only=True rejects unisolated provenance
            monkeypatch.setattr(
                live_audio,
                "capture_live",
                lambda *a, **kw: {
                    "ok": True,
                    "path": str(_write_tone(tmp_path / "leak.wav", 440.0, seconds=0.5)),
                    "temporary": True,
                    "silent_capture": False,
                    "capture_provenance": {"backend": "wasapi_loopback", "isolated_to_fl": False},
                },
            )
            rejected = await client.call_tool("mixer_listen", {"seconds": 0.6, "strict_fl_only": True})
            assert rejected.is_error and "not isolated to FL Studio" in rejected.content[0].text
            assert not (tmp_path / "leak.wav").exists()

    anyio.run(exercise)


# ---------------------------------------------------------------------------
# 7. mixer_analyze_sections: inline ImageContent via _media (flat & compact)
# ---------------------------------------------------------------------------


def test_mixer_analyze_sections_emits_inline_image_content(tmp_path, monkeypatch):
    wav = _write_tone(tmp_path / "song.wav", 220.0, amp=0.2, seconds=4.0)
    spec_png = tmp_path / "spec.png"
    cmp_png = tmp_path / "cmp.png"

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "mixer_analyze_sections",
                {
                    "audio_path": str(wav),
                    "bpm": 120.0,
                    "bars_per_section": 1,
                    "spectrogram_png": str(spec_png),
                    "comparison_png": str(cmp_png),
                },
            )
            assert not res.is_error
            assert [b.type for b in res.content] == ["text", "image", "image"]
            for img in res.content[1:]:
                assert img.mime_type == "image/png"
                assert base64.b64decode(img.data).startswith(b"\x89PNG\r\n\x1a\n")
            att = res.structured_content["media_attachments"]
            assert [a["delivered"] for a in att] == ["inline", "inline"]

        # Also works through the compact `fl_mixer` router!
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        spec_png2 = tmp_path / "spec2.png"
        async with Client(build_app(), mode="legacy") as client:
            res2 = await client.call_tool(
                "fl_mixer",
                {
                    "action": "analyze_sections",
                    "args": {"audio_path": str(wav), "bpm": 120.0, "bars_per_section": 1, "spectrogram_png": str(spec_png2)},
                },
            )
            assert not res2.is_error
            assert [b.type for b in res2.content] == ["text", "image"]
            assert base64.b64decode(res2.content[1].data).startswith(b"\x89PNG\r\n\x1a\n")

    anyio.run(exercise)


# ---------------------------------------------------------------------------
# 8. mixer_fit_eq2_master: apply_width + multi-iteration convergence & A/B audio
# ---------------------------------------------------------------------------


def test_mixer_fit_eq2_master_apply_width_and_multi_iteration_ab_audio(tmp_path, monkeypatch):
    from scipy import signal

    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)
    session_console.clear_telemetry()

    sr = 48000
    rng = np.random.default_rng(17)
    ref = (rng.standard_normal((sr * 2, 2)) * 0.06).astype(np.float32)
    b_hi, a_hi = signal.butter(2, 2500.0, "high", fs=sr)
    hi = signal.lfilter(b_hi, a_hi, ref, axis=0).astype(np.float32)

    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), ref, sr, subtype="FLOAT")

    def write_mix(name: str, boost_db: float) -> Path:
        p = tmp_path / name
        mix = ref + hi * (10 ** (boost_db / 20.0) - 1.0)
        sf.write(str(p), mix.astype(np.float32), sr, subtype="FLOAT")
        return p

    wav0 = write_mix("mix0.wav", 6.0)
    wav1 = write_mix("mix1.wav", 0.5)
    wav2 = write_mix("mix2.wav", 0.1)

    bridge = _FakeMixerBridge([{"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False}])
    bridge.add_plugin(0, bridge.EQ2)
    bridge.add_plugin(0, bridge.LIMITER)
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda name, **kw: {"ok": True})

    # Part 1: single-step apply_width=True writes calibrated Band N width!
    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            single = await client.call_tool(
                "mixer_fit_eq2_master",
                {
                    "audio_path": str(wav0),
                    "target": str(ref_wav),
                    "apply": True,
                    "apply_width": True,
                    "max_iterations": 1,
                },
            )
            assert not single.is_error
            sc = single.structured_content
            assert sc["ok"] is True and sc["applied"] is True and sc["width_applied"] is True
            width_rows = [r for r in sc["applied_edits"] if r["param"].endswith("width")]
            assert len(width_rows) == len(sc["eq"]["edits"])
            assert all(r["verified"] for r in width_rows)
            for r in width_rows:
                assert ears_pro.EQ2_WIDTH_SAFE_RANGE[0] <= r["value"] <= ears_pro.EQ2_WIDTH_SAFE_RANGE[1]

            # Part 2: max_iterations=3 runs multi-step convergence, forwards progress & records A/B audio!
            live_steps = iter([wav1, wav2])

            def fake_capture(seconds, output_path=None, **_kw):
                src = next(live_steps)
                dest = tmp_path / f"eq2_live_{src.name}"
                dest.write_bytes(src.read_bytes())
                return {"ok": True, "path": str(dest), "temporary": True, "silent_capture": False}

            monkeypatch.setattr(live_audio, "capture_live", fake_capture)
            progress_events: list[str] = []

            async def on_progress(_p, _t, msg):
                if msg:
                    progress_events.append(msg)

            conv = await client.call_tool(
                "mixer_fit_eq2_master",
                {
                    "audio_path": str(wav0),
                    "target": str(ref_wav),
                    "apply": True,
                    "apply_width": True,
                    "max_iterations": 3,
                    "seconds": 1.0,
                },
                progress_callback=on_progress,
            )
            assert not conv.is_error
            assert any([action for action, _ in batch] == ["plugins.params", "plugins.params"]
                       for batch in bridge.batches)
            csc = conv.structured_content
            assert csc["ok"] is True and csc["converged"] is True
            assert csc["final_rms_error_db"] < csc["baseline_rms_error_db"]
            assert csc["ab_audio_recorded"] is True
            audio_blocks = [b for b in conv.content if b.type == "audio"]
            assert len(audio_blocks) == 2
            ab = session_console.latest_telemetry().get("ab_audio")
            assert ab is not None and ab["before_uri"].startswith("data:audio/wav;base64,")
            assert ab["after_uri"].startswith("data:audio/wav;base64,")
            assert progress_events

    try:
        anyio.run(exercise)
    finally:
        session_console.clear_telemetry()


# ---------------------------------------------------------------------------
# 9. mixer_auto_match_reference & mixer_auto_unmask: strict_fl_only, progress, A/B & _media
# ---------------------------------------------------------------------------


def test_mixer_auto_match_reference_and_auto_unmask_strict_progress_ab_media(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)
    session_console.clear_telemetry()

    bridge = _FakeMixerBridge([
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False, "stereo_separation": 0.0},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 2, "name": "808", "volume_db": 0.0, "is_muted": False, "is_solo": False},
    ])
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: {"ok": True})
    monkeypatch.setattr(mixer_tools.mix_session, "restore", lambda name, **kw: {"ok": True})

    wav_a = _write_tone(tmp_path / "before.wav", 85.0, amp=0.30, seconds=0.7)
    wav_b = _write_tone(tmp_path / "after.wav", 85.0, amp=0.22, seconds=0.7)

    strict_seen: list[bool] = []
    cap_counter = {"n": 0}

    def fake_capture(seconds, output_path=None, strict_fl_only=False, **_kw):
        strict_seen.append(bool(strict_fl_only))
        cap_counter["n"] += 1
        src = wav_a if cap_counter["n"] % 2 == 1 else wav_b
        dest = tmp_path / f"cap_conv_{cap_counter['n']}.wav"
        dest.write_bytes(src.read_bytes())
        return {
            "ok": True,
            "path": str(dest),
            "temporary": True,
            "silent_capture": False,
            "capture_provenance": {"isolated_to_fl": True, "fl_pid": 321},
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)

    def _fake_loud(lufs: float, tp: float, hi: float, air: float) -> dict[str, Any]:
        return {
            "integrated_lufs": lufs,
            "true_peak_dbtp": tp,
            "width_side_mid": 0.48,
            "low_end_correlation": 0.85,
            "bands": {
                "Sub": {"hz": [20, 60], "rms_dbfs": lufs - 4.0, "relative_db": -4.0},
                "Bass": {"hz": [60, 250], "rms_dbfs": lufs - 3.0, "relative_db": -3.0},
                "Low-Mid": {"hz": [250, 500], "rms_dbfs": lufs - 10.5, "relative_db": -10.5},
                "Mid": {"hz": [500, 2000], "rms_dbfs": lufs - 10.0, "relative_db": -10.0},
                "High-Mid": {"hz": [2000, 6000], "rms_dbfs": lufs + hi, "relative_db": hi},
                "Air": {"hz": [6000, 20000], "rms_dbfs": lufs + air, "relative_db": air},
            },
        }

    loud_seq = iter([
        _fake_loud(-13.0, -4.5, -16.0, -18.0),
        _fake_loud(-8.6, -1.3, -11.2, -13.1),
    ])
    monkeypatch.setattr(loudness, "report", lambda wav, tgt: next(loud_seq))

    mask_seq = iter([
        {
            "ok": True,
            "overall_overlap": 0.82,
            "clashes": [{"band": "Low Bass", "hz": [60, 120], "center_hz": 85, "severity": "high", "overlap": 0.82}],
        },
        {"ok": True, "overall_overlap": 0.24, "clashes": []},
    ])
    monkeypatch.setattr(live_audio, "analyze_masking", lambda *a, **kw: next(mask_seq))

    progress_match: list[str] = []
    progress_unmask: list[str] = []

    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            # 1) mixer_auto_match_reference
            res_m = await client.call_tool(
                "mixer_auto_match_reference",
                {"profile": "modern_trap", "max_iterations": 1, "strict_fl_only": True, "dry_run": False},
                progress_callback=lambda _p, _t, m: _append_async(progress_match, m),
            )
            assert not res_m.is_error
            msc = res_m.structured_content
            assert msc["ok"] is True and msc["ab_audio_recorded"] is True
            assert len([b for b in res_m.content if b.type == "audio"]) == 2
            ab_m = session_console.latest_telemetry().get("ab_audio")
            assert ab_m is not None and "Auto-Match" in ab_m["label"]
            assert ab_m["before_uri"].startswith("data:audio/wav;base64,")
            assert ab_m["after_uri"].startswith("data:audio/wav;base64,")

            # 2) mixer_auto_unmask
            res_u = await client.call_tool(
                "mixer_auto_unmask",
                {"primary_track": 1, "secondary_track": 2, "verify": True, "strict_fl_only": True, "dry_run": False},
                progress_callback=lambda _p, _t, m: _append_async(progress_unmask, m),
            )
            assert not res_u.is_error
            usc = res_u.structured_content
            assert usc["ok"] is True and usc["overlap_reduction"] == pytest.approx(0.58)
            assert usc["ab_audio_recorded"] is True
            assert len([b for b in res_u.content if b.type == "audio"]) == 2
            ab_u = session_console.latest_telemetry().get("ab_audio")
            assert ab_u is not None and "Auto-Unmask" in ab_u["label"]
            assert ab_u["before_uri"].startswith("data:audio/wav;base64,")
            assert ab_u["after_uri"].startswith("data:audio/wav;base64,")

    async def _append_async(target: list[str], msg: str | None) -> None:
        if msg:
            target.append(msg)

    try:
        anyio.run(exercise)
    finally:
        session_console.clear_telemetry()

    assert strict_seen and all(strict_seen)
    assert len(progress_match) >= 3
    assert len(progress_unmask) >= 3


# ---------------------------------------------------------------------------
# 10. mixer_peak_watch: progress forwarding via report_progress_sync
# ---------------------------------------------------------------------------


def test_mixer_peak_watch_forwards_progress_notifications(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    bridge = _FakeMixerBridge([
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False},
    ])
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
    monkeypatch.setattr(mixer_tools, "METER_SETTLE", 0.0)
    monkeypatch.setattr(mixer_tools, "PEAK_SAMPLE_INTERVAL", 0.0)

    clock = iter([0.0, 0.0, 0.3, 0.6, 0.9, 1.1])
    monkeypatch.setattr(
        mixer_tools,
        "time",
        SimpleNamespace(monotonic=lambda: next(clock, 1.1), sleep=lambda _: None),
    )

    progress_events: list[tuple[float, float | None, str | None]] = []

    async def on_progress(p: float, total: float | None, msg: str | None) -> None:
        progress_events.append((p, total, msg))

    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "mixer_peak_watch",
                {"seconds": 1.0, "play": True},
                progress_callback=on_progress,
            )
            assert not res.is_error
            assert res.structured_content["samples"] > 0

    anyio.run(exercise)
    assert len(progress_events) >= 2
    assert progress_events[-1][0] == pytest.approx(1.0)
    assert any("Watching mixer peaks" in (m or "") for _, _, m in progress_events)


# ---------------------------------------------------------------------------
# 11. mixer_bulk & mixer_organize: elicitation accept/decline/unconfirmed & fallback
# ---------------------------------------------------------------------------


def test_mixer_bulk_and_mixer_organize_elicitation_accept_decline_and_fallback(monkeypatch):
    def make_bridge() -> _FakeMixerBridge:
        return _FakeMixerBridge(
            tracks=[
                {"index": 0, "name": "Master", "color": "#636C71", "sends": None, "is_muted": False, "is_solo": False},
                {"index": 1, "name": "Kick", "color": "#636C71", "sends": [0], "master_send_level": 0.8, "is_muted": False, "is_solo": False},
                {"index": 2, "name": "Insert 2", "color": "#636C71", "sends": [0], "master_send_level": 0.8, "is_muted": False, "is_solo": False},
            ],
            channels=[{"index": 0, "name": "Lead Vox", "type": 2, "fx_track": 0}],
        )

    saved_cps: list[str] = []
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: saved_cps.append(name) or {"ok": True})

    answers: list[ElicitResult] = []
    seen_messages: list[str] = []

    async def on_elicit(_ctx: Any, params: Any) -> ElicitResult:
        seen_messages.append(params.message)
        return answers.pop(0)

    async def exercise():
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")

        # --- Eliciting client ---
        async with Client(build_app(), mode="legacy", elicitation_callback=on_elicit) as client:
            # 1. Decline mixer_bulk -> cancelled, zero edits!
            bridge = make_bridge()
            monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
            answers.append(ElicitResult(action="decline"))
            res_dec = await client.call_tool("mixer_bulk", {"action": "mute", "name_pattern": "kick", "dry_run": False})
            assert not res_dec.is_error
            sc = res_dec.structured_content
            assert sc["ok"] is False and sc["cancelled"] is True and sc["elicitation"]["mode"] == "decline"
            assert bridge.batches == [] and bridge.tracks[1]["is_muted"] is False

            # 2. Accept with confirmed=False -> unconfirmed, zero edits!
            answers.append(ElicitResult(action="accept", content={"confirmed": False}))
            res_unc = await client.call_tool("mixer_bulk", {"action": "mute", "name_pattern": "kick", "dry_run": False})
            assert not res_unc.is_error
            assert res_unc.structured_content["elicitation"]["mode"] == "unconfirmed"
            assert bridge.batches == []

            # 3. Accept with confirmed=True -> applies edit!
            answers.append(ElicitResult(action="accept", content={"confirmed": True}))
            res_ok = await client.call_tool("mixer_bulk", {"action": "mute", "name_pattern": "kick", "dry_run": False})
            assert not res_ok.is_error
            assert res_ok.structured_content["ok"] is True and bridge.tracks[1]["is_muted"] is True

            # 4. Decline mixer_organize -> cancelled, no checkpoint saved and zero edits!
            saved_cps.clear()
            bridge2 = make_bridge()
            monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge2)
            answers.append(ElicitResult(action="decline"))
            org_dec = await client.call_tool("mixer_organize", {"dry_run": False})
            assert not org_dec.is_error
            osc = org_dec.structured_content
            assert osc["ok"] is False and osc["cancelled"] is True and osc["elicitation"]["mode"] == "decline"
            assert not saved_cps and bridge2.batches == []

            # 5. Accept mixer_organize -> saves checkpoint and applies!
            answers.append(ElicitResult(action="accept", content={"confirmed": True}))
            org_ok = await client.call_tool("mixer_organize", {"dry_run": False})
            assert not org_ok.is_error
            assert org_ok.structured_content["ok"] is True and saved_cps
            assert bridge2.channels[0]["fx_track"] == 2

        # --- Non-eliciting client (fallback_approve=True preserves backwards compatibility!) ---
        async with Client(build_app(), mode="legacy") as client:
            bridge3 = make_bridge()
            monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge3)
            r_bulk = await client.call_tool("mixer_bulk", {"action": "mute", "name_pattern": "kick", "dry_run": False})
            assert not r_bulk.is_error and r_bulk.structured_content["ok"] is True
            assert bridge3.tracks[1]["is_muted"] is True

            r_org = await client.call_tool("mixer_organize", {"dry_run": False})
            assert not r_org.is_error and r_org.structured_content["ok"] is True
            assert bridge3.channels[0]["fx_track"] == 2

        # --- Compact `fl_mixer` router elicitation works identically! ---
        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app(), mode="legacy", elicitation_callback=on_elicit) as client:
            bridge4 = make_bridge()
            monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge4)
            answers.append(ElicitResult(action="cancel"))
            r_cmp = await client.call_tool(
                "fl_mixer",
                {"action": "bulk", "args": {"action": "mute", "name_pattern": "kick", "dry_run": False}},
            )
            assert not r_cmp.is_error
            assert r_cmp.structured_content["cancelled"] is True
            assert r_cmp.structured_content["elicitation"]["mode"] == "cancel"
            assert bridge4.batches == []

    anyio.run(exercise)
    assert len(seen_messages) == 6


def test_mixer_set_eq_band_refreshes_lagged_fl262_readback(monkeypatch):
    """FL 26.2 lags EQ getters within a callback; mixer_set_eq_band follows up with mixer.getEQ."""
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    calls: list[tuple[str, dict[str, Any]]] = []
    stale = {"band": 0, "gain": 0.5, "gain_db": 0.0, "freq_hz": 90.28, "frequency": 0.088, "bandwidth": 0.267}
    updated = {"band": 0, "gain": 0.4306, "gain_db": -2.5, "freq_hz": 880.0, "frequency": 0.391, "bandwidth": 0.62}

    class LaggingEqBridge:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            calls.append((action, dict(params)))
            if action == "mixer.setEQBand":
                return {"bands": [dict(stale)], "band_count": 3}
            if action == "mixer.getEQ":
                return {"bands": [dict(updated)], "band_count": 3}
            raise AssertionError(f"unexpected action: {action}")

    monkeypatch.setattr(mixer_tools, "get_client", lambda: LaggingEqBridge())

    async def exercise():
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "mixer_set_eq_band",
                {"track": 1, "band": 0, "gain_db": -2.5, "freq_hz": 880.0, "bandwidth": 0.62},
            )
            assert not res.is_error
            band0 = res.structured_content["bands"][0]
            assert band0["gain_db"] == pytest.approx(-2.5)
            assert band0["freq_hz"] == pytest.approx(880.0)
            assert band0["bandwidth"] == pytest.approx(0.62)

    anyio.run(exercise)
    assert [a for a, _ in calls] == ["mixer.setEQBand", "mixer.getEQ"]
