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
    assert topo_bass["keep_unmuted_tracks"] == [3]
    assert topo_bass["requires_topology_solo"] is False
    assert topo_bass["sidechain_triggers"] == [1]
    assert topo_bass["sidechain_warnings"]
    assert any("sidechain" in w.lower() and "Kick" in w for w in topo_bass["warnings"])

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

    # Routing cycles terminate safely via cycle-safe BFS and set has_cycle=True.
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

    # Pass 2 (808 Bass -> Master directly): uses fast native solo path!
    snap_bass = snapshots[1]
    assert snap_bass[2] == (False, True)
    assert snap_bass[10][0] is True

    # Pass 3 (Snare -> Drum Bus 10): unsoloed track 2 first, then kept Snare (3) & Drum Bus (10) unmuted!
    snap_snare = snapshots[2]
    assert snap_snare[3] == (False, False)
    assert snap_snare[10] == (False, False)
    assert snap_snare[1][0] is True and snap_snare[2][0] is True

    # Topology & warnings surfaced cleanly.
    assert "routing_topology" in res and 1 in res["routing_topology"] and 2 in res["routing_topology"]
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
