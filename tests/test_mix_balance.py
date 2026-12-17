"""Tests for role-based multi-track mix balancing and live solo multi-stem bounce."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from fl_studio_mcp import mix_balance as mb


def _write_tone(path: Path, freq_hz: float, amp: float = 0.25, sr: int = 48000, seconds: float = 1.5) -> Path:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    wave = (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    stereo = np.column_stack([wave, wave])
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), stereo, sr, subtype="FLOAT")
    return path


class _FakeMixerBridge:
    """In-memory FL Studio bridge stub tracking solo/mute/volume/transport/selection state."""

    def __init__(self, tracks: list[dict[str, Any]], channels: list[dict[str, Any]] | None = None):
        self.tracks = {int(t["index"]): dict(t) for t in tracks}
        self.channels = list(channels or [])
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.playing = False
        self.position_ticks = 96
        self.loop_mode = "pattern"
        self.selection: dict[str, Any] = {
            "active": False,
            "start_tick": 0,
            "end_tick": 0,
            "ticks_per_bar": 384,
            "can_set": True,
        }
        self.active_solo: int | None = None

    def call(self, action: str, **params: Any) -> dict[str, Any]:
        self.calls.append((action, dict(params)))
        if action == "mixer.allTracks":
            return {"tracks": [dict(self.tracks[i]) for i in sorted(self.tracks)]}
        if action == "channels.all":
            return {"channels": list(self.channels)}
        if action == "mixer.solo":
            tr = int(params["track"])
            want = bool(params["solo"])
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
            tr = int(params["track"])
            self.tracks[tr]["is_muted"] = bool(params["muted"])
            return dict(self.tracks[tr])
        if action == "mixer.setVolumeDb":
            tr = int(params["track"])
            db = float(params["db"])
            self.tracks[tr]["volume_db"] = db
            return {"track": tr, "expected_db": round(db, 2)}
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
            self.position_ticks = int(params["position"])
            return {"ok": True}
        if action == "transport.setLoopMode":
            self.loop_mode = str(params["mode"])
            return {"ok": True}
        if action == "arrangement.selectionStatus":
            return dict(self.selection)
        if action == "arrangement.setSelection":
            if "start_tick" in params:
                self.selection["start_tick"] = int(params["start_tick"])
                self.selection["end_tick"] = int(params["end_tick"])
            else:
                tpb = self.selection["ticks_per_bar"]
                self.selection["start_tick"] = round((float(params["start_bar"]) - 1.0) * tpb)
                self.selection["end_tick"] = round((float(params["end_bar"]) - 1.0) * tpb)
            self.selection["active"] = True
            return dict(self.selection)
        if action == "arrangement.clearSelection":
            self.selection["active"] = False
            return dict(self.selection)
        if action == "project.saveUndo":
            return {"ok": True}
        raise AssertionError(f"Unexpected bridge action: {action} {params}")

    def call_batch(self, edits: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        return [{"ok": True, "result": self.call(a, **p)} for a, p in edits]


# ---------------------------------------------------------------------------
# 1. Profiles & role inference
# ---------------------------------------------------------------------------


def test_role_balance_profiles_cover_expected_genres_and_canonical_roles():
    expected_genres = {"trap", "house", "dnb", "pop", "hiphop", "rock", "electronic"}
    assert expected_genres <= set(mb.ROLE_BALANCE_PROFILES)
    for name, prof in mb.ROLE_BALANCE_PROFILES.items():
        assert prof["anchor"] in ("kick", "vocal")
        offsets = prof["role_offsets_db"]
        assert set(offsets) == set(mb.CANONICAL_ROLES), name
        assert offsets[prof["anchor"]] == 0.0


def test_infer_mixer_roles_prefers_memory_and_falls_back_to_heuristics():
    tracks = [
        {"index": 0, "name": "Master", "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Insert 1", "is_muted": False, "is_solo": False},
        {"index": 2, "name": "808 Glide", "is_muted": False, "is_solo": False},
        {"index": 3, "name": "Synth Pad", "is_muted": False, "is_solo": False},
        {"index": 4, "name": "Lead Synth", "is_muted": False, "is_solo": False},
        {"index": 5, "name": "Insert 5", "is_muted": False, "is_solo": False},
        {"index": 6, "name": "Riser FX", "is_muted": False, "is_solo": False},
        {"index": 7, "name": "Insert 7", "is_muted": False, "is_solo": False},  # inactive empty insert
        {"index": 8, "name": "Bass Drum", "is_muted": False, "is_solo": False},
        {"index": 9, "name": "Clap & Hats", "is_muted": False, "is_solo": False},
    ]
    channels = [
        {"index": 0, "name": "Mystery Loop", "fx_track": 1},
        {"index": 1, "name": "Lead Vox", "fx_track": 5},
        {"index": 2, "name": "Volume Auto", "fx_track": 7, "type": 5},  # automation clip ignored
    ]
    memory = {
        "mixer_roles": {"1": {"role": "kick", "locked": True}},
        "channel_roles": {"1": {"role": "vocal", "mixer_track": 5, "locked": True}},
    }
    roles = mb.infer_mixer_roles(tracks, channels, memory_roles=memory)
    assert roles == {
        1: "kick",
        2: "bass_808",
        3: "chords_pad",  # "Synth Pad" must resolve to chords_pad, not lead!
        4: "lead",
        5: "vocal",
        6: "fx_perc",
        8: "kick",        # "Bass Drum" -> kick, not bass_808!
        9: "drums",
    }
    assert 0 not in roles and 7 not in roles

    # Direct mixer-role dict also works and overrides track name heuristic.
    direct = mb.infer_mixer_roles(tracks, channels, memory_roles={4: "vocal"})
    assert direct[4] == "vocal"


# ---------------------------------------------------------------------------
# 2. Plan role balance (bounds, Master anti-clipping, reference, unmasking)
# ---------------------------------------------------------------------------


def test_plan_role_balance_bounds_steps_prevents_master_clipping_and_flags_clash():
    # Kick at -12 LUFS (anchor in trap), 808 way too loud (-6 LUFS -> target -13 LUFS -> needs -7 dB, clamped to -6 dB),
    # Pad too quiet (-24 LUFS -> target -18.5 LUFS -> needs +5.5 dB).
    measurements = {
        "kick": {
            "track": 1, "name": "Kick", "short_term_lufs": -12.0, "volume_db": 0.0, "peak_dbfs": -6.0,
            "bands": {"Sub": {"rms_dbfs": -14.0}, "Bass": {"rms_dbfs": -12.5}, "Mid": {"rms_dbfs": -35.0}},
        },
        "bass_808": {
            "track": 2, "name": "808", "short_term_lufs": -6.0, "volume_db": 0.0, "peak_dbfs": -4.0,
            "bands": {"Sub": {"rms_dbfs": -13.0}, "Bass": {"rms_dbfs": -12.0}, "Mid": {"rms_dbfs": -42.0}},
        },
        "chords_pad": {
            "track": 3, "name": "Pad", "short_term_lufs": -24.0, "volume_db": -2.0, "peak_dbfs": -18.0,
            "bands": {"Sub": {"rms_dbfs": -60.0}, "Bass": {"rms_dbfs": -40.0}, "Mid": {"rms_dbfs": -24.0}},
        },
    }
    plan = mb.plan_role_balance(measurements, profile="trap", max_step_db=6.0)
    assert plan["ok"] is True
    assert plan["anchor_role"] == "kick"
    by_role = {a["role"]: a for a in plan["adjustments"]}
    assert by_role["bass_808"]["delta_db"] == pytest.approx(-6.0, abs=0.05)
    assert by_role["bass_808"]["clamped"] is True
    assert by_role["chords_pad"]["delta_db"] == pytest.approx(5.5, abs=0.05)

    # Worst overlap detects Kick vs 808 in low end and recommends auto_unmask + sidechain!
    clash = plan["worst_overlap"]
    assert clash is not None
    assert clash["primary_role"] == "kick" and clash["secondary_role"] == "bass_808"
    assert clash["recommend_auto_unmask"] is True and clash["recommend_sidechain"] is True
    assert clash["recommended_action"] == "auto_unmask_and_sidechain"

    # Master anti-clipping: hot peaks across tracks trigger uniform downward trim preserving ratios!
    hot = {
        "kick": {"track": 1, "name": "Kick", "short_term_lufs": -8.0, "volume_db": 0.0, "peak_dbfs": -2.0},
        "bass_808": {"track": 2, "name": "808", "short_term_lufs": -9.0, "volume_db": 0.0, "peak_dbfs": -2.0},
        "drums": {"track": 3, "name": "Drums", "short_term_lufs": -10.5, "volume_db": 0.0, "peak_dbfs": -2.0},
        "vocal": {"track": 4, "name": "Vocal", "short_term_lufs": -7.0, "volume_db": 0.0, "peak_dbfs": -2.0},
    }
    hot_plan = mb.plan_role_balance(hot, profile="trap", max_step_db=6.0)
    assert hot_plan["master_headroom_trim_db"] < 0.0
    assert hot_plan["predicted_master_peak_dbfs"] <= -1.0 + 0.05
    # Every track shifted uniformly down by the same headroom trim, preserving exact relative balance.
    deltas = {row["role"]: row["delta_db"] for row in hot_plan["adjustments"]}
    assert len(set(deltas.values())) == 1


def test_plan_role_balance_vocal_vs_lead_overlap_and_reference_override():
    measurements = {
        "vocal": {
            "track": 4, "name": "Main Vocal", "short_term_lufs": -14.0, "volume_db": 0.0, "peak_dbfs": -9.0,
            "bands": {"Mid": {"rms_dbfs": -15.0}, "High-Mid": {"rms_dbfs": -16.0}},
        },
        "lead": {
            "track": 5, "name": "Lead Synth", "short_term_lufs": -14.0, "volume_db": 0.0, "peak_dbfs": -9.0,
            "bands": {"Mid": {"rms_dbfs": -15.5}, "High-Mid": {"rms_dbfs": -16.5}},
        },
    }
    plan = mb.plan_role_balance(
        measurements,
        profile="streaming_pop",  # alias -> pop (vocal anchor)
        reference_role_levels={"vocal": -10.0, "lead": -15.0},  # reference says lead is -5 dB below vocal
    )
    assert plan["profile"] == "pop" and plan["anchor_role"] == "vocal" and plan["reference_used"] is True
    by_role = {a["role"]: a for a in plan["adjustments"]}
    assert by_role["lead"]["delta_db"] == pytest.approx(-5.0, abs=0.05)

    clash = plan["worst_overlap"]
    assert clash is not None
    assert clash["primary_role"] == "vocal" and clash["secondary_role"] == "lead"
    assert clash["recommend_auto_unmask"] is True and clash["recommend_sidechain"] is False
    assert clash["recommended_action"] == "auto_unmask"


# ---------------------------------------------------------------------------
# 3. balance_mix_live (dry_run, apply, rollback/restore on error, reference stems)
# ---------------------------------------------------------------------------


def test_balance_mix_live_dry_run_apply_and_reference_stems(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)
    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 2, "name": "808 Bass", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 3, "name": "Muted Scratch", "volume_db": 0.0, "is_muted": True, "is_solo": False},
    ]
    bridge = _FakeMixerBridge(tracks)

    # Create real audio WAVs per soloed track: Kick quiet (amp 0.1), 808 loud (amp 0.45).
    kick_wav = _write_tone(tmp_path / "kick_src.wav", 65.0, amp=0.10, seconds=1.2)
    bass_wav = _write_tone(tmp_path / "bass_src.wav", 70.0, amp=0.45, seconds=1.2)

    events: list[dict[str, Any]] = []

    def fake_capture(seconds, output_path=None, strict_fl_only=True):
        assert strict_fl_only is True
        src = kick_wav if bridge.active_solo == 1 else bass_wav
        dest = Path(output_path) if output_path else tmp_path / f"cap_{bridge.active_solo}.wav"
        dest.write_bytes(src.read_bytes())
        return {
            "ok": True,
            "backend": "wasapi_process_loopback",
            "path": str(dest),
            "silent_capture": False,
            "temporary": output_path is None,
            "capture_provenance": {"backend": "wasapi_process_loopback", "isolated_to_fl": True, "fl_pid": 4321},
        }

    # 1. dry_run=True measures, plans, restores original mute/solo, and never edits faders.
    dry = mb.balance_mix_live(
        bridge,
        fake_capture,
        profile="trap",
        seconds=1.2,
        start_bar=5.0,
        end_bar=9.0,
        dry_run=True,
        progress_cb=events.append,
    )
    assert dry["ok"] is True and dry["dry_run"] is True and dry["applied"] is False
    assert dry["roles"] == {1: "kick", 2: "bass_808"}
    assert dry["plan"]["adjustments"]
    assert any(a["role"] == "bass_808" and a["delta_db"] < 0 for a in dry["plan"]["adjustments"])
    assert not any(a == "mixer.setVolumeDb" for a, _ in bridge.calls)
    # Original mute/solo + transport/selection restored cleanly!
    assert bridge.tracks[1]["is_solo"] is False and bridge.tracks[2]["is_solo"] is False
    assert bridge.tracks[3]["is_muted"] is True
    assert bridge.position_ticks == 96 and bridge.loop_mode == "pattern" and bridge.selection["active"] is False
    assert len(events) == 2

    # 2. dry_run=False applies bounded mixer.setVolumeDb and returns delta summary.
    applied = mb.balance_mix_live(
        bridge.call,  # also verify plain callable `call_bridge` works!
        fake_capture,
        profile="trap",
        seconds=1.2,
        dry_run=False,
    )
    assert applied["ok"] is True and applied["applied"] is True and applied["deltas"]
    bass_delta = next(d for d in applied["deltas"] if d["track"] == 2)
    assert bass_delta["delta_db"] < 0 and bridge.tracks[2]["volume_db"] == pytest.approx(bass_delta["after_db"])

    # 3. Pre-split reference stems directory automatically derives reference role levels.
    ref_dir = tmp_path / "ref_stems"
    _write_tone(ref_dir / "kick.wav", 65.0, amp=0.20, seconds=1.2)
    _write_tone(ref_dir / "bass_808.wav", 55.0, amp=0.10, seconds=1.2)
    with_ref = mb.balance_mix_live(
        bridge,
        fake_capture,
        profile="trap",
        reference_path=str(ref_dir),
        seconds=1.2,
        dry_run=True,
    )
    assert with_ref["ok"] is True
    assert with_ref["reference"]["ok"] is True and with_ref["reference"]["source"] == "presplit_dir"
    assert with_ref["plan"]["reference_used"] is True


def test_balance_mix_live_restores_solo_and_rejects_unisolated_capture(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)
    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 2, "name": "808", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 3, "name": "Muted Pad", "volume_db": 0.0, "is_muted": True, "is_solo": False},
    ]
    bridge = _FakeMixerBridge(tracks)
    kick_wav = _write_tone(tmp_path / "k.wav", 70.0, amp=0.2, seconds=1.0)
    calls = {"n": 0}

    def failing_on_second(seconds, output_path=None, strict_fl_only=True):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("WASAPI capture interrupted")
        return {
            "ok": True,
            "path": str(kick_wav),
            "silent_capture": False,
            "temporary": False,
            "capture_provenance": {"isolated_to_fl": True},
        }

    with pytest.raises(RuntimeError, match="WASAPI capture interrupted"):
        mb.balance_mix_live(bridge, failing_on_second, seconds=1.0, start_bar=1.0, end_bar=5.0)

    # Unconditional cleanup restored mute/solo and transport!
    assert bridge.active_solo is None
    assert bridge.tracks[1]["is_muted"] is False and bridge.tracks[2]["is_muted"] is False
    assert bridge.tracks[3]["is_muted"] is True
    assert bridge.playing is False and bridge.position_ticks == 96

    # Unisolated capture provenance rejected when strict_fl_only=True.
    def unisolated_capture(seconds, output_path=None, strict_fl_only=True):
        return {
            "ok": True,
            "path": str(kick_wav),
            "silent_capture": False,
            "temporary": False,
            "capture_provenance": {"backend": "wasapi_loopback", "isolated_to_fl": False},
        }

    with pytest.raises(RuntimeError, match="not isolated to FL Studio"):
        mb.balance_mix_live(bridge, unisolated_capture, seconds=1.0, strict_fl_only=True)
    assert bridge.tracks[3]["is_muted"] is True


# ---------------------------------------------------------------------------
# 4. bounce_live_stems (sanitized filenames, manifest, normalization, restore)
# ---------------------------------------------------------------------------


def test_bounce_live_stems_writes_sanitized_wavs_normalizes_and_writes_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)
    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 2, "name": "Lead / Vox?:*", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 3, "name": "Muted Track", "volume_db": 0.0, "is_muted": True, "is_solo": False},
        {"index": 4, "name": "Insert 4", "volume_db": 0.0, "is_muted": False, "is_solo": False},
    ]
    bridge = _FakeMixerBridge(tracks)
    out_dir = tmp_path / "stems_out"
    progress: list[dict[str, Any]] = []

    def fake_capture(seconds, output_path=None, strict_fl_only=True):
        assert output_path is not None and strict_fl_only is True
        # Master: 0.25 amp, Kick: 0.15 amp, Lead/Vox: digital silence (tests normalization doesn't amplify silence).
        if bridge.active_solo is None:
            _write_tone(Path(output_path), 440.0, amp=0.25, seconds=1.0)
            silent = False
        elif bridge.active_solo == 1:
            _write_tone(Path(output_path), 80.0, amp=0.15, seconds=1.0)
            silent = False
        else:
            _write_tone(Path(output_path), 440.0, amp=0.0, seconds=1.0)
            silent = True
        return {
            "ok": True,
            "backend": "wasapi_process_loopback",
            "path": str(output_path),
            "sample_rate": 48000,
            "channels": 2,
            "seconds": 1.0,
            "silent_capture": silent,
            "capture_provenance": {"backend": "wasapi_process_loopback", "isolated_to_fl": True, "fl_pid": 99},
        }

    res = mb.bounce_live_stems(
        bridge,
        fake_capture,
        output_dir=out_dir,
        include_master=True,
        seconds=1.0,
        start_bar=1.0,
        end_bar=5.0,
        strict_fl_only=True,
        normalize_db=-3.0,
        progress_cb=progress.append,
    )
    assert res["ok"] is True and res["stem_count"] == 3
    names = [s["filename"] for s in res["stems"]]
    assert names == ["0_Master.wav", "1_Kick.wav", "2_Lead_Vox.wav"]
    for fn in names:
        assert (out_dir / fn).is_file()

    # Master and Kick normalized to -3.0 dBFS peak; silent stem left at 0.0 dB gain.
    by_track = {s["track"]: s for s in res["stems"]}
    assert by_track[0]["loudness"]["sample_peak_dbfs"] == pytest.approx(-3.0, abs=0.1)
    assert by_track[1]["loudness"]["sample_peak_dbfs"] == pytest.approx(-3.0, abs=0.1)
    assert by_track[1]["normalized_gain_db"] > 0
    assert by_track[2]["silent"] is True and by_track[2]["normalized_gain_db"] == 0.0

    # Manifest written cleanly on disk and matches return payload.
    manifest_path = Path(res["manifest_path"])
    assert manifest_path == out_dir / "stems_manifest.json" and manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1 and manifest["stem_count"] == 3
    assert [s["filename"] for s in manifest["stems"]] == names

    # Original mute/solo + transport restored cleanly!
    assert bridge.active_solo is None
    assert bridge.tracks[3]["is_muted"] is True
    assert bridge.playing is False and bridge.position_ticks == 96 and bridge.selection["active"] is False
    assert len(progress) == 3


def test_bounce_live_stems_restores_state_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)
    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 2, "name": "Muted Vox", "volume_db": 0.0, "is_muted": True, "is_solo": False},
    ]
    bridge = _FakeMixerBridge(tracks)

    def boom(seconds, output_path=None, strict_fl_only=True):
        raise RuntimeError("FL audio stopped")

    with pytest.raises(RuntimeError, match="FL audio stopped"):
        mb.bounce_live_stems(bridge, boom, output_dir=tmp_path / "fail_stems", include_master=False, seconds=1.0)

    assert bridge.active_solo is None
    assert bridge.tracks[1]["is_muted"] is False and bridge.tracks[2]["is_muted"] is True
    assert bridge.playing is False


def test_derive_reference_role_levels_from_single_wav_via_dsp_separation(tmp_path):
    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    # Mix bass sine (65 Hz) + midrange tone (1200 Hz) + short percussive clicks.
    sig = 0.25 * np.sin(2.0 * math.pi * 65.0 * t) + 0.15 * np.sin(2.0 * math.pi * 1200.0 * t)
    for beat in range(4):
        idx = int(beat * 0.5 * sr)
        sig[idx:idx + 400] += 0.35 * np.exp(-np.arange(400) / 80.0)
    wav = tmp_path / "reference_mix.wav"
    sf.write(str(wav), np.column_stack([sig, sig]).astype(np.float32), sr, subtype="FLOAT")

    res = mb.derive_reference_role_levels(wav)
    assert res["ok"] is True
    assert res["source"].startswith("stem_separation:")
    assert {"bass_808", "drums", "kick"} & set(res["role_levels"])


def test_mix_balance_imports_lazily_without_heavy_audio_deps():
    code = (
        "import sys; import fl_studio_mcp.mix_balance; "
        "bad = [m for m in ('numpy', 'scipy', 'soundfile', 'librosa', 'torch', 'demucs') if m in sys.modules]; "
        "assert not bad, bad"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# 5. Topology-aware bus / sidechain / send soloing
# ---------------------------------------------------------------------------


def test_analyze_solo_topology_transitive_buses_sidechain_shared_bus_and_cycles():
    tracks = [
        {"index": 0, "name": "Master", "is_muted": False, "is_solo": False},
        {
            "index": 1,
            "name": "Kick",
            "is_muted": False,
            "sends": [10, 3],
            "send_levels": {10: 0.8, 3: 0.0},  # 0% sidechain into 808 Bass (track 3)
        },
        {"index": 2, "name": "Snare", "is_muted": False, "sends": [10]},
        {"index": 3, "name": "808 Bass", "is_muted": False, "sends": [0]},
        {
            "index": 10,
            "name": "Drum Bus",
            "is_muted": False,
            "sends": [20],
            "slots": [{"slot": 0, "name": "Fruity Limiter", "enabled": True}],
        },
        {
            "index": 20,
            "name": "Mix Bus",
            "is_muted": False,
            "sends": [0],
            "fx_plugins": ["Maximus"],
        },
    ]

    topo_kick = mb.analyze_solo_topology(tracks, 1)
    assert topo_kick["downstream_buses"] == [10, 20]
    assert topo_kick["keep_unmuted_tracks"] == [1, 10, 20]
    assert 0 not in topo_kick["keep_unmuted_tracks"]
    assert topo_kick["routes_directly_to_master"] is False
    assert topo_kick["requires_topology_solo"] is True
    assert topo_kick["has_cycle"] is False
    assert topo_kick["sidechain_triggers"] == []
    assert topo_kick["shared_bus_warnings"]
    assert any("Drum Bus" in w and "Fruity Limiter" in w for w in topo_kick["shared_bus_warnings"])

    topo_bass = mb.analyze_solo_topology(tracks, 3)
    assert topo_bass["downstream_buses"] == []
    assert topo_bass["upstream_feeders"] == []
    assert topo_bass["keep_unmuted_tracks"] == [3]
    # Receives 0% sidechain from Kick (1), so explicit-mute isolation is required to avoid FL mode=3 leak.
    assert topo_bass["requires_topology_solo"] is True
    assert topo_bass["sidechain_triggers"] == [1]
    assert topo_bass["sidechain_warnings"]
    assert any("sidechain" in w.lower() and "Kick" in w for w in topo_bass["warnings"])

    # Pure leaf track routing directly to Master with no buses/feeders/sidechains uses fast native solo.
    leaf_tracks = [
        {"index": 0, "name": "Master", "is_muted": False},
        {"index": 1, "name": "Lead", "is_muted": False, "sends": [0], "master_send_level": 0.8},
    ]
    topo_leaf = mb.analyze_solo_topology(leaf_tracks, 1)
    assert topo_leaf["requires_topology_solo"] is False
    assert topo_leaf["routes_directly_to_master"] is True
    assert topo_leaf["upstream_feeders"] == []

    # Diamond DAG (parallel bus routing) is NOT misclassified as a cycle.
    diamond = [
        {"index": 0, "name": "Master"},
        {"index": 1, "name": "Kick", "routes": [{"dest": 10, "level": 0.8}, {"dest": 11, "level": 0.5}]},
        {"index": 10, "name": "Dry Bus", "sends": [20]},
        {"index": 11, "name": "Parallel Bus", "sends": [20], "plugins": ["SSL Comp"]},
        {"index": 20, "name": "Mix Bus", "sends": [0]},
    ]
    topo_diamond = mb.analyze_solo_topology(diamond, 1)
    assert set(topo_diamond["downstream_buses"]) == {10, 11, 20}
    assert len(topo_diamond["downstream_buses"]) == 3
    assert topo_diamond["has_cycle"] is False

    # Routing cycles terminate safely via cycle-safe BFS, set has_cycle=True, and emit a cycle warning.
    cyclic = [
        {"index": 0, "name": "Master"},
        {"index": 1, "name": "Synth", "sends": [10]},
        {"index": 10, "name": "Delay Bus", "sends": [11]},
        {"index": 11, "name": "Reverb Bus", "sends": [10, 1]},
    ]
    topo_cyc = mb.analyze_solo_topology(cyclic, 1)
    assert topo_cyc["downstream_buses"] == [10, 11]
    assert topo_cyc["keep_unmuted_tracks"] == [1, 10, 11]
    assert topo_cyc["has_cycle"] is True
    assert any("cycle" in w.lower() for w in topo_cyc["warnings"])


def test_balance_mix_live_preserves_downstream_bus_and_restores_on_error(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)
    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {
            "index": 1,
            "name": "Kick",
            "volume_db": 0.0,
            "is_muted": False,
            "is_solo": False,
            "sends": [10, 4, 2],
            "send_levels": {10: 0.8, 4: 0.4, 2: 0.0},  # 10=Drum Bus, 4=Muted FX, 2=0% sidechain
        },
        {"index": 2, "name": "808 Bass", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [0]},
        {"index": 3, "name": "Snare", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [10]},
        {"index": 4, "name": "Muted Reverb", "volume_db": 0.0, "is_muted": True, "is_solo": False, "sends": [0]},
        {"index": 5, "name": "Muted Scratch", "volume_db": 0.0, "is_muted": True, "is_solo": False, "sends": [0]},
        {
            "index": 10,
            "name": "Drum Bus",
            "volume_db": 0.0,
            "is_muted": False,
            "is_solo": False,
            "sends": [0],
            "slots": [{"slot": 0, "name": "Fruity Limiter", "enabled": True}],
        },
    ]
    bridge = _FakeMixerBridge(tracks)
    kick_wav = _write_tone(tmp_path / "k.wav", 65.0, amp=0.14, seconds=1.0)
    bass_wav = _write_tone(tmp_path / "b.wav", 55.0, amp=0.35, seconds=1.0)
    snare_wav = _write_tone(tmp_path / "s.wav", 210.0, amp=0.18, seconds=1.0)
    snapshots: list[dict[int, tuple[bool, bool]]] = []

    def fake_capture(seconds, output_path=None, strict_fl_only=True):
        snap = {i: (bool(t["is_muted"]), bool(t["is_solo"])) for i, t in bridge.tracks.items()}
        snapshots.append(snap)
        if not bridge.tracks[1]["is_muted"]:
            src = kick_wav
        elif not bridge.tracks[2]["is_muted"]:
            src = bass_wav
        else:
            src = snare_wav
        dest = Path(output_path) if output_path else tmp_path / f"topo_cap_{len(snapshots)}.wav"
        dest.write_bytes(src.read_bytes())
        return {
            "ok": True,
            "path": str(dest),
            "silent_capture": False,
            "temporary": output_path is None,
            "capture_provenance": {"isolated_to_fl": True},
        }

    res = mb.balance_mix_live(
        bridge,
        fake_capture,
        tracks=[1, 2, 3],
        profile="trap",
        seconds=1.0,
        preserve_routing=True,
        dry_run=True,
    )
    assert res["ok"] is True
    assert len(snapshots) == 3

    # Pass 1 (Kick -> Drum Bus 10): Kick (1) & Drum Bus (10) unmuted; others & originally muted Reverb (4) muted!
    snap_kick = snapshots[0]
    assert snap_kick[1] == (False, False)
    assert snap_kick[10] == (False, False)
    assert snap_kick[2][0] is True and snap_kick[3][0] is True
    assert snap_kick[4][0] is True and snap_kick[5][0] is True

    # Pass 2 (808 Bass -> Master directly, but receives 0% sidechain from Kick): uses explicit-mute isolation
    # instead of FL's native mixer.solo(mode=3) so Kick cannot leak into 808 Bass!
    snap_bass = snapshots[1]
    assert snap_bass[2] == (False, False)
    assert snap_bass[1][0] is True and snap_bass[10][0] is True

    # Pass 3 (Snare -> Drum Bus 10): kept Snare (3) & Drum Bus (10) unmuted!
    snap_snare = snapshots[2]
    assert snap_snare[3] == (False, False)
    assert snap_snare[10] == (False, False)
    assert snap_snare[1][0] is True and snap_snare[2][0] is True

    # Topology & warnings surfaced cleanly with normalized string keys matching stems_manifest.json.
    assert "routing_topology" in res and "1" in res["routing_topology"] and "2" in res["routing_topology"]
    assert "routing_warnings" in res
    assert any("sidechain" in w.lower() for w in res["routing_warnings"])
    assert any("Drum Bus" in w and "Fruity Limiter" in w for w in res["routing_warnings"])

    # Exact original mute/solo restored!
    assert bridge.active_solo is None
    assert bridge.tracks[1]["is_muted"] is False and bridge.tracks[10]["is_muted"] is False
    assert bridge.tracks[2]["is_muted"] is False and bridge.tracks[3]["is_muted"] is False
    assert bridge.tracks[4]["is_muted"] is True and bridge.tracks[5]["is_muted"] is True

    # Failure mid-way during bus-preserving capture STILL restores exact original mute/solo in finally!
    def boom_on_kick(seconds, output_path=None, strict_fl_only=True):
        # Verify bus 10 is unmuted right before failure
        assert bridge.tracks[1]["is_muted"] is False and bridge.tracks[10]["is_muted"] is False
        assert bridge.tracks[2]["is_muted"] is True
        raise RuntimeError("capture crashed mid-solo")

    with pytest.raises(RuntimeError, match="capture crashed mid-solo"):
        mb.balance_mix_live(bridge, boom_on_kick, tracks=[1, 2], seconds=1.0, preserve_routing=True)

    assert bridge.tracks[1]["is_muted"] is False and bridge.tracks[2]["is_muted"] is False
    assert bridge.tracks[3]["is_muted"] is False and bridge.tracks[10]["is_muted"] is False
    assert bridge.tracks[4]["is_muted"] is True and bridge.tracks[5]["is_muted"] is True


def test_bounce_live_stems_preserves_downstream_bus_routing_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)
    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [10]},
        {"index": 2, "name": "Snare", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [10]},
        {"index": 3, "name": "Muted Ref", "volume_db": 0.0, "is_muted": True, "is_solo": False, "sends": [0]},
        {
            "index": 10,
            "name": "Drum Bus",
            "volume_db": 0.0,
            "is_muted": False,
            "is_solo": False,
            "sends": [0],
            "slot_names": ["Fruity Compressor"],
        },
    ]
    bridge = _FakeMixerBridge(tracks)
    out_dir = tmp_path / "bus_stems"
    seen_unmuted: list[set[int]] = []

    def fake_capture(seconds, output_path=None, strict_fl_only=True):
        unmuted = {i for i, t in bridge.tracks.items() if i > 0 and not t["is_muted"]}
        seen_unmuted.append(unmuted)
        _write_tone(Path(output_path), 120.0, amp=0.20, seconds=0.8)
        return {
            "ok": True,
            "path": str(output_path),
            "sample_rate": 48000,
            "channels": 2,
            "seconds": 0.8,
            "silent_capture": False,
            "capture_provenance": {"isolated_to_fl": True},
        }

    res = mb.bounce_live_stems(
        bridge,
        fake_capture,
        output_dir=out_dir,
        tracks=[1, 2],
        include_master=True,
        seconds=0.8,
        preserve_routing=True,
    )
    assert res["ok"] is True and res["stem_count"] == 3
    # Pass 0 (Master): all originally active tracks unmuted; Pass 1 (Kick): {1, 10}; Pass 2 (Snare): {2, 10}
    assert seen_unmuted == [{1, 2, 10}, {1, 10}, {2, 10}]
    assert "routing_topology" in res and "routing_warnings" in res
    manifest = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["preserve_routing"] is True
    assert "routing_topology" in manifest and "routing_warnings" in manifest

    # Original mute/solo restored cleanly!
    assert bridge.tracks[1]["is_muted"] is False and bridge.tracks[2]["is_muted"] is False
    assert bridge.tracks[10]["is_muted"] is False and bridge.tracks[3]["is_muted"] is True
    # routing_topology keys are normalized strings identically in Python return and stems_manifest.json.
    assert set(res["routing_topology"]) == {"1", "2"}
    assert set(manifest["routing_topology"]) == {"1", "2"}


# ---------------------------------------------------------------------------
# 6. Review Fix Wave WF-3 regressions (WR2-C1/C2/H1/H3/M3/M4/L3)
# ---------------------------------------------------------------------------


def test_extract_routes_master_send_level_and_merge_precedence_wr2_c1_m3():
    """[WR2-C1, WR2-M3] master_send_level=0.0 clears direct-to-master; merge never clobbers known levels."""
    tracks = [
        {"index": 0, "name": "Master", "is_muted": False},
        {
            "index": 1,
            "name": "Kick",
            "is_muted": False,
            "sends": [0, 10, 3],
            "master_send_level": 0.0,
            "send_levels": {10: 0.8, 3: 0.0},
            # Dict `routes` entry with no numeric level must NOT overwrite `send_levels` 0.0 with None!
            "routes": {3: {"active": True}, 10: {"active": True}},
        },
        {
            "index": 2,
            "name": "Snare",
            "is_muted": False,
            "sends": [0, 10, 4],
            "master_send_level": 0.8,
            # Explicit `sidechain_to` overrides level-less `sends` entry for track 4.
            "sidechain_to": [4],
        },
        {"index": 3, "name": "808 Bass", "is_muted": False, "sends": [0], "master_send_level": 0.8},
        {"index": 4, "name": "Pad", "is_muted": False, "sends": [0], "master_send_level": 0.8},
        {"index": 10, "name": "Drum Bus", "is_muted": False, "sends": [0], "master_send_level": 0.8},
    ]

    topo_kick = mb.analyze_solo_topology(tracks, 1)
    assert topo_kick["routes_directly_to_master"] is False
    assert topo_kick["downstream_buses"] == [10]

    topo_snare = mb.analyze_solo_topology(tracks, 2)
    assert topo_snare["routes_directly_to_master"] is True
    assert topo_snare["downstream_buses"] == [10]

    topo_bass = mb.analyze_solo_topology(tracks, 3)
    assert topo_bass["sidechain_triggers"] == [1]

    topo_pad = mb.analyze_solo_topology(tracks, 4)
    assert topo_pad["sidechain_triggers"] == [2]


def test_intermediate_bus_keeps_upstream_feeders_unmuted_wr2_c2(tmp_path, monkeypatch):
    """[WR2-C2] Isolating Drum Bus (10) in Kick,Snare -> Drum Bus -> Mix Bus keeps 1,2,10,20 unmuted."""
    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)
    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [10]},
        {"index": 2, "name": "Snare", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [10]},
        {"index": 3, "name": "808 Bass", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [20]},
        {"index": 4, "name": "Muted Hat", "volume_db": 0.0, "is_muted": True, "is_solo": False, "sends": [10]},
        {"index": 10, "name": "Drum Bus", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [20]},
        {
            "index": 20,
            "name": "Mix Bus",
            "volume_db": 0.0,
            "is_muted": False,
            "is_solo": False,
            "sends": [0],
            "slots": [{"slot": 0, "name": "Maximus", "enabled": True}],
        },
    ]

    topo_bus = mb.analyze_solo_topology(tracks, 10)
    assert topo_bus["upstream_feeders"] == [1, 2]
    assert topo_bus["downstream_buses"] == [20]
    assert topo_bus["keep_unmuted_tracks"] == [1, 2, 10, 20]
    assert 4 not in topo_bus["upstream_feeders"] and 4 not in topo_bus["keep_unmuted_tracks"]
    assert topo_bus["requires_topology_solo"] is True

    bridge = _FakeMixerBridge(tracks)
    seen_unmuted: list[set[int]] = []

    def fake_capture(seconds, output_path=None, strict_fl_only=True):
        seen_unmuted.append({i for i, t in bridge.tracks.items() if i > 0 and not t["is_muted"]})
        _write_tone(Path(output_path), 110.0, amp=0.22, seconds=0.6)
        return {
            "ok": True,
            "path": str(output_path),
            "sample_rate": 48000,
            "channels": 2,
            "seconds": 0.6,
            "silent_capture": False,
            "capture_provenance": {"isolated_to_fl": True},
        }

    res = mb.bounce_live_stems(
        bridge,
        fake_capture,
        output_dir=tmp_path / "bus_upstream",
        tracks=[10],
        include_master=False,
        seconds=0.6,
        preserve_routing=True,
    )
    assert res["ok"] is True
    # Drum Bus capture kept Kick (1), Snare (2), Drum Bus (10), and Mix Bus (20) unmuted; muted 808 (3) and Muted Hat (4)!
    assert seen_unmuted == [{1, 2, 10, 20}]
    assert res["routing_topology"]["10"]["upstream_feeders"] == [1, 2]
    assert bridge.tracks[3]["is_muted"] is False and bridge.tracks[4]["is_muted"] is True


def test_muted_bus_stops_bfs_and_downstream_sidechain_warns_wr2_m3():
    """[WR2-M3] Muted buses halt downstream BFS; sidechains on active downstream buses emit warnings."""
    tracks = [
        {"index": 0, "name": "Master", "is_muted": False},
        {"index": 1, "name": "Kick", "is_muted": False, "sends": [0, 11], "send_levels": {0: 0.8, 11: 0.0}},
        {"index": 2, "name": "Pad", "is_muted": False, "sends": [11, 12]},
        {"index": 3, "name": "Other Synth", "is_muted": False, "sends": [13]},
        {"index": 11, "name": "Pad Bus", "is_muted": False, "sends": [0]},
        {"index": 12, "name": "Muted FX Bus", "is_muted": True, "sends": [13]},
        {
            "index": 13,
            "name": "Aux Master",
            "is_muted": False,
            "sends": [0],
            "slots": [{"slot": 0, "name": "Fruity Limiter", "enabled": True}],
        },
    ]

    topo_pad = mb.analyze_solo_topology(tracks, 2)
    # BFS stops at Muted FX Bus (12), so neither 12 nor Aux Master (13) appears in downstream/keep/shared warnings!
    assert topo_pad["downstream_buses"] == [11]
    assert topo_pad["keep_unmuted_tracks"] == [2, 11]
    assert topo_pad["shared_buses"] == []
    assert topo_pad["shared_bus_warnings"] == []
    # Sidechain Kick (1) -> 0% -> downstream Pad Bus (11) IS detected and warned!
    assert topo_pad["sidechain_triggers"] == [1]
    assert any("Pad Bus" in w and "Kick" in w for w in topo_pad["sidechain_warnings"])


def test_preexisting_solo_cleared_rediscovered_and_restored_wr2_h1(tmp_path, monkeypatch):
    """[WR2-H1] Pre-existing solo is cleared inside try:, true mute states are re-read, and orig solo is restored."""
    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)

    class _PreSoloBridge(_FakeMixerBridge):
        """Models real FL Studio where clearing solo reveals true pre-solo mute states."""

        def __init__(self, tracks_list: list[dict[str, Any]], true_muted: set[int]):
            super().__init__(tracks_list)
            self.true_muted = set(true_muted)
            self.active_solo = next((i for i, t in self.tracks.items() if t.get("is_solo")), None)

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            if action == "mixer.solo" and not bool(params["solo"]):
                self.calls.append((action, dict(params)))
                self.active_solo = None
                for idx, t in self.tracks.items():
                    t["is_solo"] = False
                    t["is_muted"] = idx in self.true_muted
                return dict(self.tracks[int(params["track"])])
            return super().call(action, **params)

    # Kick (1) starts soloed; 808 Bass (2) and Drum Bus (10) are truly active (shown muted ONLY because of solo);
    # Muted Scratch (3) is truly muted even after unsoloing!
    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": True, "sends": [10]},
        {"index": 2, "name": "808 Bass", "volume_db": 0.0, "is_muted": True, "is_solo": False, "sends": [0]},
        {"index": 3, "name": "Muted Scratch", "volume_db": 0.0, "is_muted": True, "is_solo": False, "sends": [0]},
        {"index": 10, "name": "Drum Bus", "volume_db": 0.0, "is_muted": True, "is_solo": False, "sends": [0]},
    ]
    kick_wav = _write_tone(tmp_path / "k_h1.wav", 65.0, amp=0.12, seconds=0.8)
    bass_wav = _write_tone(tmp_path / "b_h1.wav", 55.0, amp=0.35, seconds=0.8)

    bridge = _PreSoloBridge(tracks, true_muted={3})
    captured_states: list[dict[int, bool]] = []

    def fake_capture(seconds, output_path=None, strict_fl_only=True):
        captured_states.append({i: bool(t["is_muted"]) for i, t in bridge.tracks.items() if i > 0})
        src = kick_wav if not bridge.tracks[1]["is_muted"] else bass_wav
        dest = Path(output_path) if output_path else tmp_path / f"h1_{len(captured_states)}.wav"
        dest.write_bytes(src.read_bytes())
        return {
            "ok": True,
            "path": str(dest),
            "sample_rate": 48000,
            "channels": 2,
            "seconds": 0.8,
            "silent_capture": False,
            "temporary": output_path is None,
            "capture_provenance": {"isolated_to_fl": True},
        }

    # 1. balance_mix_live discovers BOTH Kick (1) and 808 Bass (2) (ignoring truly muted 3) and keeps Drum Bus (10) unmuted!
    bal = mb.balance_mix_live(bridge, fake_capture, seconds=0.8, dry_run=True)
    assert bal["ok"] is True
    assert set(bal["roles"]) == {1, 2, 10}
    # Kick pass kept Drum Bus (10) unmuted even though 10 looked muted before clearing pre-existing solo!
    assert captured_states[0][1] is False and captured_states[0][10] is False and captured_states[0][3] is True
    # Original pre-existing solo on Kick (1) restored unconditionally!
    assert bridge.tracks[1]["is_solo"] is True and bridge.tracks[1]["is_muted"] is False
    assert bridge.tracks[2]["is_muted"] is True and bridge.tracks[3]["is_muted"] is True

    # 2. bounce_live_stems also discovers true active tracks (Master + 1, 2, 10) and restores pre-existing solo!
    captured_states.clear()
    bnc = mb.bounce_live_stems(bridge, fake_capture, output_dir=tmp_path / "h1_stems", seconds=0.8)
    assert bnc["ok"] is True
    assert [s["track"] for s in bnc["stems"]] == [0, 1, 2, 10]
    # Pass 0 (Master) ran with Kick, 808, and Drum Bus unmuted (truly muted 3 stayed muted)!
    assert captured_states[0] == {1: False, 2: False, 3: True, 10: False}
    assert bridge.tracks[1]["is_solo"] is True and bridge.tracks[3]["is_muted"] is True


def test_isolation_error_safety_ok_false_and_sidechain_no_leak_wr2_h3(tmp_path, monkeypatch):
    """[WR2-H3] Mid-pass solo failure unsolos prior tracks, ok:False raises, and sidechain leaf avoids mode=3."""
    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)
    tone = _write_tone(tmp_path / "t_h3.wav", 80.0, amp=0.25, seconds=0.8)

    def ok_capture(seconds, output_path=None, strict_fl_only=True):
        dest = Path(output_path) if output_path else tmp_path / "cap_h3.wav"
        dest.write_bytes(tone.read_bytes())
        return {
            "ok": True,
            "path": str(dest),
            "silent_capture": False,
            "temporary": output_path is None,
            "capture_provenance": {"isolated_to_fl": True},
        }

    # 1. Failure on track 2 solo STILL unsolos track 1 in finally!
    class _FailSecondSolo(_FakeMixerBridge):
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            if action == "mixer.solo" and params.get("solo") is True and params.get("track") == 2:
                self.calls.append((action, dict(params)))
                return {"ok": False, "error": "track 2 locked"}
            return super().call(action, **params)

    leaf_pair = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [0]},
        {"index": 2, "name": "808 Bass", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [0]},
    ]
    b_fail = _FailSecondSolo(leaf_pair)
    with pytest.raises(RuntimeError, match="track 2 locked"):
        mb.balance_mix_live(b_fail, ok_capture, tracks=[1, 2], seconds=0.8)
    unsolo_calls = [p["track"] for a, p in b_fail.calls if a == "mixer.solo" and p.get("solo") is False]
    assert 1 in unsolo_calls and 2 in unsolo_calls
    assert b_fail.active_solo is None and b_fail.tracks[1]["is_solo"] is False

    # 2. mixer.mute returning {"ok": False} raises RuntimeError instead of capturing unisolated audio!
    class _FailMute(_FakeMixerBridge):
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            if action == "mixer.mute":
                self.calls.append((action, dict(params)))
                return {"ok": False, "error": "mute rejected"}
            return super().call(action, **params)

    sc_tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {
            "index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False,
            "sends": [0, 2], "send_levels": {0: 0.8, 2: 0.0},
        },
        {"index": 2, "name": "808 Bass", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [0]},
    ]
    with pytest.raises(RuntimeError, match="mute rejected"):
        mb.balance_mix_live(_FailMute(sc_tracks), ok_capture, tracks=[2], seconds=0.8)

    # 3. Leaf 808 Bass receiving 0% sidechain from Kick MUST use explicit mute (never native mixer.solo(mode=3))!
    b_sc = _FakeMixerBridge(sc_tracks)
    bass_pass_mutes: list[dict[int, bool]] = []

    def track_sc_capture(seconds, output_path=None, strict_fl_only=True):
        bass_pass_mutes.append({i: bool(t["is_muted"]) for i, t in b_sc.tracks.items() if i > 0})
        return ok_capture(seconds, output_path=output_path, strict_fl_only=strict_fl_only)

    res_sc = mb.balance_mix_live(b_sc, track_sc_capture, tracks=[2], seconds=0.8, preserve_routing=True)
    assert res_sc["ok"] is True
    assert not any(a == "mixer.solo" and p.get("solo") is True for a, p in b_sc.calls)
    assert bass_pass_mutes == [{1: True, 2: False}]


def test_mixer_balance_tool_passes_layout_true_for_checkpoint_wr2_m4(tmp_path, monkeypatch):
    """[WR2-M4] tools/mixer/_ai_mix.py passes layout=True on mixer.allTracks for pre-balance checkpoints."""
    from fl_studio_mcp import live_audio
    from fl_studio_mcp.tools import mixer as mixer_tools

    monkeypatch.setattr(mb, "_PLAY_SETTLE_SEC", 0.0)
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)

    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [0]},
        {"index": 2, "name": "808 Bass", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [0]},
    ]
    bridge = _FakeMixerBridge(tracks)
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda _c: None)
    monkeypatch.setattr(mixer_tools, "_capture_live_section", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("skip")))
    saved_cps: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: saved_cps.append((name, kw)) or {"ok": True})

    tone_k = _write_tone(tmp_path / "k_m4.wav", 65.0, amp=0.10, seconds=0.8)
    tone_b = _write_tone(tmp_path / "b_m4.wav", 55.0, amp=0.40, seconds=0.8)

    def fake_capture(seconds, output_path=None, strict_fl_only=True, **_kw):
        src = tone_k if bridge.active_solo == 1 else tone_b
        dest = Path(output_path) if output_path else tmp_path / f"m4_{bridge.active_solo}.wav"
        dest.write_bytes(src.read_bytes())
        return {
            "ok": True,
            "path": str(dest),
            "silent_capture": False,
            "temporary": output_path is None,
            "capture_provenance": {"isolated_to_fl": True},
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)

    class _Reg:
        def __init__(self) -> None:
            self.tools: dict[str, Any] = {}

        def _dec(self, *_a: Any, **_kw: Any):
            def wrap(fn: Any) -> Any:
                self.tools[fn.__name__] = fn
                return fn

            return wrap

        read = write = _dec

    reg = _Reg()
    mixer_tools.register(reg)
    res = reg.tools["mixer_balance"](profile="trap", seconds=0.8, dry_run=False)
    assert res["ok"] is True
    assert saved_cps and saved_cps[0][1]["track_indices"] == [0, 1, 2]
    all_tracks_calls = [p for a, p in bridge.calls if a == "mixer.allTracks"]
    assert all_tracks_calls and all(p.get("layout") is True for p in all_tracks_calls)
