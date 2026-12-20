"""Producer Masterpiece Upgrade Wave MP1-3 verification suite.

Covers:
1. Rhythmic automation curve generator (5 studio presets, bar/time_bars parity, builder & tx wiring).
2. .flp compiler, audit & transaction seams (8/16-bar _expand_sections, cut_self/vol/pan/root_note,
   mixer volume_db/pan, replace_sample op, audit_flp automation_clip exclusion, sketch_beat_flp).
3. Tuned risers/downlifters/clap/crash one-shots & clean kit_builder (< 4 KB JSON, 0 droop 808, tx_id).
4. Studio-calibrated flp_preview DSP (Crate Digger & FL Browser roots, blocked_by_sandbox vs
   missing_samples, sketched-channel synth fallback, cut_self choking, HPF sweeps > 2000 Hz,
   sidechain ducking emulation, Supersaw > 2500 Hz cutoff shift & < 0.75 stereo correlation,
   Reese mono <120 Hz sub, studio drum/pad mix balance, < 500 ms 8-bar render).
"""

from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    audio_synth,
    flp_automation,
    flp_builder,
    flp_parser,
    flp_preview,
    flp_transaction,
    flp_writer,
    kit_builder,
    paths,
)

HAS_DSP = all(importlib.util.find_spec(m) is not None for m in ("numpy", "scipy", "soundfile"))
needs_dsp = pytest.mark.skipif(not HAS_DSP, reason="needs numpy, scipy, and soundfile")

if HAS_DSP:
    import numpy as np
    import soundfile as sf


def _spectral_centroid_hz(audio: Any, sr: int) -> float:
    mono = 0.5 * (audio[:, 0] + audio[:, 1]) if audio.ndim == 2 else audio
    mono = mono.astype(np.float64) - float(np.mean(mono))
    win = np.hanning(len(mono))
    mag = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
    denom = float(np.sum(mag))
    return float(np.sum(freqs * mag) / denom) if denom > 1e-12 else 0.0


def _stereo_corr(audio: Any) -> float:
    l = audio[:, 0].astype(np.float64)
    r = audio[:, 1].astype(np.float64)
    denom = math.sqrt(float(np.dot(l, l) * np.dot(r, r)))
    return float(np.dot(l, r) / denom) if denom > 1e-12 else 1.0


def _fundamental_hz(mono: Any, sr: int, lo: float, hi: float) -> float:
    seg = mono.astype(np.float64) * np.hanning(len(mono))
    nfft = 1 << 19
    spec = np.abs(np.fft.rfft(seg, nfft))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    band = (freqs >= lo) & (freqs <= hi)
    return float(freqs[band][int(np.argmax(spec[band]))])


# ===========================================================================
# 1. Rhythmic Automation Curve Presets & bar/time_bars Parity
# ===========================================================================


def test_encode_automation_envelope_accepts_bar_and_time_bars_identically():
    pts_bar = [
        {"bar": 0.0, "value": 0.1},
        {"bar": 1.5, "value": 0.9, "tension": 0.25},
        {"bar": 4.0, "value": 0.0},
    ]
    pts_time_bars = [
        {"time_bars": 0.0, "value": 0.1},
        {"time_bars": 1.5, "value": 0.9, "tension": 0.25},
        {"time_bars": 4.0, "value": 0.0},
    ]
    raw_a = flp_automation.encode_automation_envelope(pts_bar, beats_per_bar=4.0)
    raw_b = flp_automation.encode_automation_envelope(pts_time_bars, beats_per_bar=4.0)
    assert raw_a == raw_b

    dec = flp_automation.decode_automation_envelope(raw_b)
    assert dec["point_count"] == 3
    assert dec["length_beats"] == pytest.approx(16.0, abs=1e-6)


@pytest.mark.parametrize("pattern", ["4x4", "dnb_2step", "half_time", "custom_beats"])
def test_generate_curve_sidechain_duck_patterns(pattern):
    kw: dict[str, Any] = {"pattern": pattern, "depth": 0.85, "attack_bars": 0.015, "release_bars": 0.18, "tension": -0.35}
    if pattern == "custom_beats":
        kw["beats"] = [0.0, 1.5, 3.0]
    pts = flp_automation.generate_automation_curve("sidechain_duck", bars=2.0, **kw)
    assert len(pts) >= 8
    assert pts[0]["bar"] == 0.0
    assert pts[-1]["bar"] == pytest.approx(2.0, abs=1e-6)
    vals = [p["value"] for p in pts]
    assert min(vals) <= 0.20  # deep duck floor
    assert max(vals) >= 0.95  # recovers to ceiling
    # Strict monotonic non-decreasing time and valid ev 234 encode round-trip.
    bars = [p["bar"] for p in pts]
    assert bars == sorted(bars)
    env = flp_automation.encode_automation_envelope(pts)
    assert flp_automation.decode_automation_envelope(env)["point_count"] == len(pts)


def test_generate_curve_trance_gate():
    pts = flp_automation.generate_automation_curve(
        "trance_gate",
        bars=1.0,
        step_pattern="1011011010110101",
        step_bars=0.0625,
        depth=0.9,
        smooth=0.08,
    )
    assert len(pts) >= 16
    assert pts[-1]["bar"] == pytest.approx(1.0, abs=1e-6)
    vals = [p["value"] for p in pts]
    assert min(vals) <= 0.15
    assert max(vals) >= 0.95
    dec = flp_automation.decode_automation_envelope(flp_automation.encode_automation_envelope(pts))
    assert dec["point_count"] == len(pts)


@pytest.mark.parametrize("shape", ["sine", "saw_up", "saw_down", "triangle", "square"])
def test_generate_curve_lfo_pump_shapes_and_accelerating_wobble(shape):
    pts = flp_automation.generate_automation_curve(
        "lfo_pump",
        bars=2.0,
        shape=shape,
        rate_bars=0.25,
        depth=0.8,
        center=0.5,
        phase=0.0,
    )
    assert len(pts) >= 16
    vals = [p["value"] for p in pts]
    assert min(vals) <= 0.2
    assert max(vals) >= 0.8

    # Accelerating wobble (rate_bars=0.5 -> rate_end_bars=0.125): more zero-crossings in 2nd half!
    wobble = flp_automation.generate_automation_curve(
        "lfo_pump",
        bars=4.0,
        shape="sine",
        rate_bars=0.5,
        rate_end_bars=0.125,
        depth=0.8,
        center=0.5,
    )
    first_half = [p for p in wobble if p["bar"] <= 2.0]
    second_half = [p for p in wobble if p["bar"] >= 2.0]
    def _crossings(seq):
        return sum(
            1 for a, b in zip(seq, seq[1:])
            if (a["value"] - 0.5) * (b["value"] - 0.5) < 0.0
        )
    assert _crossings(second_half) > _crossings(first_half) * 1.5


def test_generate_curve_buildup_sweep_and_vocal_throw():
    build = flp_automation.generate_automation_curve(
        "buildup_sweep",
        bars=4.0,
        cutout_beats=1.0,
        start_val=0.1,
        peak_val=0.95,
        drop_val=0.1,
        tension=0.35,
    )
    assert build[0]["value"] == pytest.approx(0.1, abs=1e-4)
    assert max(p["value"] for p in build) == pytest.approx(0.95, abs=1e-4)
    assert build[-1]["bar"] == pytest.approx(4.0, abs=1e-6)
    assert build[-1]["value"] == pytest.approx(0.1, abs=1e-4)
    # Cutout region right before bar 4 (bars 3.75..4.0) snaps down to drop_val.
    cut_pts = [p for p in build if 3.74 <= p["bar"] <= 3.99]
    assert any(p["value"] <= 0.12 for p in cut_pts)

    throw = flp_automation.generate_automation_curve(
        "vocal_throw",
        bars=4.0,
        phrases=[(0.0, 1.0), (2.0, 3.0)],
    )
    # During phrase 1 body (0.0..0.8), dry (0.0); right after phrase 1 end (1.05..1.6), throw opens;
    # snaps back to 0.0 right before phrase 2 starts at bar 2.0!
    assert throw[0]["value"] == pytest.approx(0.0, abs=1e-4)
    mid_throw = [p["value"] for p in throw if 1.0 <= p["bar"] <= 1.85]
    assert max(mid_throw) >= 0.75
    pre_p2 = [p["value"] for p in throw if 1.90 <= p["bar"] <= 2.02]
    assert min(pre_p2) <= 0.02

    with pytest.raises(ValueError, match="Unknown automation curve preset"):
        flp_automation.generate_automation_curve("nonexistent_preset", bars=4.0)


def test_curve_preset_works_in_build_flp_and_transaction(tmp_path):
    flp_out = tmp_path / "preset_auto.flp"
    res = flp_builder.build_flp(
        flp_out,
        tempo=128.0,
        channels=[
            {"name": "Supersaw Pad", "kind": "generator", "plugin": "FLEX", "mixer_track": 1},
            {
                "name": "4x4 Sidechain",
                "kind": "automation_clip",
                "curve_preset": "sidechain_duck",
                "curve_params": {"pattern": "4x4", "bars": 4.0, "depth": 0.85},
                "target": {"kind": "mixer_volume", "track": 1},
            },
        ],
        placements=[{"channel": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"] and res["verified"]["channel_count"] == 2
    links = flp_automation.decode_automation_links(flp_out.read_bytes())
    assert len(links) == 1 and links[0]["kind"] == "mixer_volume" and links[0]["track"] == 1

    # Also test curve_preset inside flp_transaction add_automation_clip!
    mgr = flp_transaction.FlpTransactionManager()
    tx = mgr.begin(flp_out, label="add-gate")
    tx_id = tx["tx_id"]
    q = mgr.queue(
        tx_id,
        "add_automation_clip",
        name="Trance Gate",
        curve_preset="trance_gate",
        curve_params={"bars": 2.0, "depth": 0.9},
        target={"kind": "channel_volume", "channel": 0},
        track=2,
        start_bar=1.0,
        length_bars=2.0,
    )
    assert q["ok"]
    prev = mgr.preview(tx_id)
    assert prev["ok"] and prev["verified"]["channel_count"] == 3
    mgr.abort(tx_id)


# ===========================================================================
# 2. .flp Compiler, Audit & Transaction Seams
# ===========================================================================


def test_expand_sections_preserves_8bar_and_16bar_patterns_without_chopping(tmp_path):
    flp_out = tmp_path / "sections_8bar.flp"
    notes_8 = [
        {"channel": 0, "midi": 60, "start_bar": float(b), "length_bars": 0.5}
        for b in range(8)
    ]
    notes_16 = [
        {"channel": 0, "midi": 64, "start_bar": float(b), "length_bars": 0.5}
        for b in range(16)
    ]
    res = flp_builder.build_flp(
        flp_out,
        tempo=140.0,
        channels=[{"name": "Lead", "kind": "generator", "plugin": "Sytrus", "mixer_track": 1}],
        patterns=[
            {"index": 1, "name": "Verse 8B", "notes": notes_8},
            {"index": 2, "name": "Drop 16B", "notes": notes_16},
        ],
        sections=[
            {"name": "Verse", "bars": 8, "patterns": [1]},
            {"name": "Drop", "bars": 16, "patterns": [2]},
        ],
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"]
    info = flp_parser.inspect_flp(flp_out)
    clips = info["arrangements"][0]["clips"]
    # 1 single 8-bar clip for Verse + 1 single 16-bar clip for Drop (NOT chopped into 4-bar slices!)
    ticks_per_bar = info["ppq"] * 4
    assert len(clips) == 2
    assert clips[0]["length_ticks"] == 8 * ticks_per_bar
    assert clips[1]["length_ticks"] == 16 * ticks_per_bar
    assert clips[1]["position_ticks"] == 8 * ticks_per_bar


@needs_dsp
def test_channel_beatmaker_fields_and_mixer_volume_pan_roundtrip(tmp_path):
    wav = tmp_path / "808_f1.wav"
    audio_synth.synthesize_one_shot("808", wav, root_note="F1", glide_semitones=0.0, overwrite=True)

    flp_out = tmp_path / "beatmaker_fields.flp"
    res = flp_builder.build_flp(
        flp_out,
        tempo=140.0,
        channels=[
            {
                "name": "808 Sub",
                "kind": "sampler",
                "sample_path": str(wav),
                "mixer_track": 1,
                "cut_self": True,
                "volume": 0.85,
                "pan": -0.25,
                "root_note": "F1",
            },
            {
                "name": "Pad Quiet",
                "kind": "generator",
                "plugin": "FLEX",
                "mixer_track": 2,
                "volume_db": -3.0,
                "pan": 0.4,
                "root_note": "C5",
            },
            {
                "name": "Pad Unity",
                "kind": "generator",
                "plugin": "FLEX",
                "mixer_track": 3,
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Test",
            "notes": [
                {"channel": 0, "midi": 41, "start_bar": 0.0, "length_bars": 1.0},
                {"channel": 1, "midi": 60, "start_bar": 0.0, "length_bars": 2.0, "velocity": 0.8},
                {"channel": 2, "midi": 60, "start_bar": 0.0, "length_bars": 2.0, "velocity": 0.8},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        mixer_tracks={
            "1": {"name": "808", "volume_db": 0.0},
            "2": {"name": "Pad Quiet", "volume_db": -6.0, "pan": -0.8},
            "3": {"name": "Pad Unity", "volume_db": 0.0, "pan": 0.0},
        },
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"]
    info = flp_parser.inspect_flp(flp_out)
    ch0 = info["channels"][0]
    assert ch0["cut_group"] == 1 and ch0["cut_by"] == 1
    assert ch0["root_note"] == 29  # F1 (43.65 Hz) == MIDI 29
    assert info["channels"][1]["root_note"] == 72  # C5 == MIDI 72

    graph = flp_preview.inspect_flp_render_graph(flp_out)
    assert graph["channels"][0]["cut_group"] == 1 and graph["channels"][0]["cut_by"] == 1
    assert graph["channels"][0]["root_note"] == 29
    assert graph["channels"][1]["root_note"] == 72
    assert graph["channels"][0]["pan"] == pytest.approx(-0.25, abs=0.02)
    mt_by_idx = {m["index"]: m for m in graph["mixer_tracks"]}
    assert mt_by_idx[2]["pan"] == pytest.approx(-0.8, abs=0.02)
    assert mt_by_idx[2]["volume"] < mt_by_idx[3]["volume"]

    # Verify rendered track RMS reflects channel + mixer volume_db reduction (~9 dB lower on track 2 vs 3).
    pv = flp_preview.render_flp_preview(flp_out, output_path=tmp_path / "out.wav", overwrite=True)
    tr = pv["audit"]["track_rms_dbfs"]
    assert tr["3"] - tr["2"] >= 7.0


@needs_dsp
def test_replace_sample_transaction_op_and_security(tmp_path):
    wav_a = tmp_path / "kick_a.wav"
    wav_b = tmp_path / "kick_b.wav"
    audio_synth.synthesize_one_shot("kick", wav_a, style="trap", overwrite=True)
    audio_synth.synthesize_one_shot("kick", wav_b, style="house", overwrite=True)

    flp_path = tmp_path / "swap.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=130.0,
        channels=[
            {"name": "Kick", "kind": "sampler", "sample_path": str(wav_a), "mixer_track": 1},
            {"name": "Empty Sampler", "kind": "sampler", "mixer_track": 2},
            {"name": "Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
            {
                "name": "Auto",
                "kind": "automation_clip",
                "points": [{"bar": 0.0, "value": 0.0}, {"bar": 2.0, "value": 1.0}],
            },
        ],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        overwrite=True,
        dry_run=False,
    )

    mgr = flp_transaction.FlpTransactionManager()
    tx = mgr.begin(flp_path, label="swap-kick")
    tx_id = tx["tx_id"]

    # Reject bad/traversal path via path_guard.
    with pytest.raises(ValueError):
        mgr.queue(tx_id, "replace_sample", channel=0, sample_path=str(tmp_path / "nonexistent_evil.wav"))

    # Swap existing sample on ch 0 and insert sample on empty sampler ch 1.
    assert mgr.queue(tx_id, "replace_sample", channel=0, sample_path=str(wav_b))["ok"]
    assert mgr.queue(tx_id, "replace_sample", channel=1, sample_path=str(wav_a))["ok"]
    prev = mgr.preview(tx_id)
    assert prev["ok"]
    res = mgr.commit(tx_id, check_changed_fn=lambda: False)
    assert res["ok"]

    info = flp_parser.inspect_flp(flp_path)
    assert info["channels"][0]["sample_path"] == str(wav_b.resolve())
    assert info["channels"][1]["sample_path"] == str(wav_a.resolve())
    assert info["patterns"][0]["note_count"] == 1  # untouched

    # Reject swapping automation clip or bare generator at preview/compile time.
    tx2 = mgr.begin(flp_path, label="bad-target")
    mgr.queue(tx2["tx_id"], "replace_sample", channel=3, sample_path=str(wav_b))
    with pytest.raises(ValueError, match="automation_clip"):
        mgr.preview(tx2["tx_id"])
    mgr.abort(tx2["tx_id"])


def test_audit_flp_excludes_automation_clips_from_unrouted_channels(tmp_path):
    flp_path = tmp_path / "audit_auto.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=128.0,
        channels=[
            {"name": "Routed Synth", "kind": "generator", "plugin": "FLEX", "mixer_track": 1},
            {"name": "Unrouted Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 0},
            {
                "name": "Filter Sweep",
                "kind": "automation_clip",
                "curve_preset": "buildup_sweep",
                "curve_params": {"bars": 4.0},
                "target": {"kind": "channel_cutoff", "channel": 0},
            },
        ],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 1.0}]}],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0},
            {"channel": 2, "track": 2, "start_bar": 1.0, "length_bars": 4.0},
        ],
        overwrite=True,
        dry_run=False,
    )
    audit = flp_writer.audit_flp(flp_path)
    assert audit["ok"]
    unrouted_names = [c["name"] for c in audit["unrouted_channels"]]
    assert "Filter Sweep" not in unrouted_names
    assert "Unrouted Synth" in unrouted_names


@needs_dsp
@pytest.mark.parametrize("style", ["dark_trap", "uk_drill", "house", "dnb"])
def test_sketch_beat_flp_end_to_end_and_dry_run(tmp_path, style):
    flp_dry = tmp_path / f"{style}_dry.flp"
    dry = flp_builder.sketch_beat_flp(flp_dry, style=style, key="F", scale="minor", bars=8, dry_run=True)
    assert dry["ok"] and dry["dry_run"] is True
    assert not flp_dry.exists()
    assert dry["preview"] is None

    flp_real = tmp_path / f"{style}.flp"
    res = flp_builder.sketch_beat_flp(
        flp_real,
        style=style,
        key="F",
        scale="minor",
        bars=8,
        include_preview=True,
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"] and flp_real.is_file()
    assert res["elapsed_ms"] < 6000.0
    pv = res["preview"]
    assert pv is not None and pv["ok"]
    assert Path(pv["output_path"]).is_file()
    assert pv["audit"]["silent"] is False
    assert pv["audit"]["raw_peak_dbfs"] <= 0.5
    assert pv["render_ms"] < 3000.0

    # Verify cut_self on 808 and Kick->808 sidechain route exist in compiled FLP!
    graph = flp_preview.inspect_flp_render_graph(flp_real)
    ch_808 = next(c for c in graph["channels"] if "808" in c["name"])
    assert ch_808["cut_group"] > 0 and ch_808["cut_group"] == ch_808["cut_by"]
    kick_routes = graph["mixer_routing"]["by_track"].get(1, [])
    assert any(r["dst"] == 6 and r["sidechain"] for r in kick_routes)


# ===========================================================================
# 3. Tuned One-Shot Risers/Impacts & Clean Kit Builder
# ===========================================================================


@needs_dsp
@pytest.mark.parametrize(
    ("style", "root_note", "expected_ratio"),
    [
        ("pitch_up", "F2", 4.0),
        ("pitch_up", "C3", 4.0),
        ("sub_swell", "F1", 2.0),
    ],
)
def test_synthesize_riser_honors_root_note_within_1hz(tmp_path, style, root_note, expected_ratio):
    out = tmp_path / f"riser_{style}_{root_note}.wav"
    res = audio_synth.synthesize_riser(out, duration_bars=2.0, bpm=128.0, style=style, root_note=root_note, overwrite=True)
    assert res["ok"]
    target_hz = audio_synth.note_to_hz(root_note)
    assert res["start_hz"] == pytest.approx(target_hz, abs=0.05)
    assert res["end_hz"] == pytest.approx(target_hz * expected_ratio, rel=0.05)

    data, sr = sf.read(str(out), dtype="float64")
    mono = data.mean(axis=1)
    opening = mono[int(0.01 * sr) : int(0.11 * len(mono))]
    measured_start = _fundamental_hz(opening, sr, lo=max(20.0, target_hz * 0.6), hi=target_hz * 1.6)
    assert abs(measured_start - target_hz) <= 1.0

    # Verify pitch sweeps clearly upward by the final 15% of the riser.
    tail = mono[int(0.82 * len(mono)) : int(0.97 * len(mono))]
    tail_c = _spectral_centroid_hz(tail, sr)
    open_c = _spectral_centroid_hz(opening, sr)
    assert tail_c > open_c * 1.5


@needs_dsp
def test_new_oneshot_kinds_clap_crash_and_downlifter(tmp_path):
    for kind, kw in [
        ("clap", {"spread_ms": 11.0, "brightness": 0.75}),
        ("crash", {"duration_sec": 1.6, "shimmer": 0.65}),
        ("downlifter", {"duration_bars": 2.0, "bpm": 128.0, "style": "noise_sweep"}),
        ("downlifter", {"duration_bars": 2.0, "bpm": 128.0, "style": "pitch_down", "root_note": "F2"}),
        ("downlifter", {"duration_bars": 2.0, "bpm": 128.0, "style": "sub_drop", "root_note": "F1"}),
    ]:
        out = tmp_path / f"{kind}_{kw.get('style', 'def')}.wav"
        res = audio_synth.synthesize_one_shot(kind, out, overwrite=True, **kw)
        assert res["ok"] and out.is_file()
        assert res["channels"] == 2 and -1.2 <= res["peak_dbfs"] <= -0.5


@needs_dsp
def test_kit_builder_dark_trap_zero_droop_tx_id_and_compact_payload(tmp_path):
    assert kit_builder.KIT_STYLES["dark_trap"]["synth"]["808"]["glide_semitones"] == 0.0

    proj = tmp_path / "song.flp"
    flp_builder.build_flp(
        proj,
        tempo=140.0,
        channels=[{"name": "Init", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        overwrite=True,
        dry_run=False,
    )
    mgr = flp_transaction.FlpTransactionManager()
    res = kit_builder.build_kit(
        style="dark_trap",
        key="F",
        scale="minor",
        project_path=proj,
        output_dir=tmp_path / "kit",
        db_path=tmp_path / "none.db",
        patch_db_path=tmp_path / "none_p.db",
        preview_wav=False,
        commit=False,
        tx_manager=mgr,
    )
    assert res["ok"]
    assert res.get("tx_id") == res["transaction"]["tx_id"]
    payload_bytes = len(json.dumps(res).encode("utf-8"))
    assert payload_bytes < 4096, f"build_kit return payload too large: {payload_bytes} bytes"
    mgr.abort(res["tx_id"])


# ===========================================================================
# 4. Studio-Grade flp_preview DSP Polish
# ===========================================================================


@needs_dsp
def test_preview_crate_digger_and_browser_roots_and_sandbox_audit(tmp_path, monkeypatch):
    # Create an isolated "external" drum folder NOT inside flp_path.parent or temp trusted roots.
    crate_dir = tmp_path / "external_crate"
    crate_dir.mkdir()
    kick_wav = crate_dir / "crate_kick.wav"
    audio_synth.synthesize_one_shot("kick", kick_wav, style="trap", overwrite=True)

    # Create a temporary Crate Digger SQLite index pointing to crate_dir.
    db_file = tmp_path / "sample_index.sqlite"
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE samples (id INTEGER PRIMARY KEY, path TEXT, folder TEXT)")
    conn.execute("INSERT INTO samples (path, folder) VALUES (?, ?)", (str(kick_wav), str(crate_dir)))
    conn.commit()
    conn.close()

    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    flp_path = proj_dir / "crate_test.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=130.0,
        channels=[{"name": "Kick", "kind": "sampler", "sample_path": str(kick_wav), "mixer_track": 1}],
        patterns=[{"index": 1, "name": "K", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        overwrite=True,
        dry_run=False,
    )

    # Narrow trusted roots to ONLY proj_dir + Crate Digger DB (so crate_dir is trusted ONLY via Crate Digger!).
    monkeypatch.setattr(flp_preview, "_CRATE_ROOTS_CACHE", None)
    monkeypatch.setattr(paths, "sample_index_db_path", lambda: db_file)
    monkeypatch.setattr(flp_preview, "_fl_browser_search_roots", lambda: [])
    orig_trusted = flp_preview._trusted_sample_roots

    def _only_proj_and_crate(p_dir: Path) -> list[Path]:
        return [p_dir.resolve(), *flp_preview._crate_digger_sample_roots()]

    monkeypatch.setattr(flp_preview, "_trusted_sample_roots", _only_proj_and_crate)
    res_crate = flp_preview.render_flp_preview(flp_path, output_path=proj_dir / "ok_crate.wav", overwrite=True)
    assert res_crate["audit"]["silent"] is False
    assert res_crate["audit"]["blocked_by_sandbox"] == []
    assert res_crate["audit"]["missing_samples"] == []

    # Now remove crate_dir from trusted roots -> must report blocked_by_sandbox with actionable hint!
    monkeypatch.setattr(flp_preview, "_trusted_sample_roots", lambda p_dir: [p_dir.resolve()])
    res_blk = flp_preview.render_flp_preview(flp_path, output_path=proj_dir / "blocked.wav", overwrite=True)
    assert res_blk["audit"]["silent"] is True
    assert len(res_blk["audit"]["blocked_by_sandbox"]) == 1
    assert "hint" in res_blk["audit"]["blocked_by_sandbox"][0]
    assert "Crate Digger" in res_blk["audit"]["blocked_by_sandbox"][0]["hint"]

    # Contrast: genuinely missing file inside trusted proj_dir -> missing_samples only, blocked_by_sandbox == [].
    flp_miss = proj_dir / "missing_test.flp"
    flp_builder.build_flp(
        flp_miss,
        tempo=130.0,
        channels=[{"name": "Kick", "kind": "sampler", "sample_path": str(proj_dir / "gone.wav"), "mixer_track": 1}],
        patterns=[{"index": 1, "name": "K", "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        overwrite=True,
        dry_run=False,
    )
    res_miss = flp_preview.render_flp_preview(flp_miss, output_path=proj_dir / "miss.wav", overwrite=True)
    assert len(res_miss["audit"]["missing_samples"]) == 1
    assert res_miss["audit"]["blocked_by_sandbox"] == []
    monkeypatch.setattr(flp_preview, "_trusted_sample_roots", orig_trusted)


@needs_dsp
def test_preview_sketched_sampler_without_sample_path_renders_placeholder_audio(tmp_path):
    flp_path = tmp_path / "sketched_sampler.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=135.0,
        channels=[
            {"name": "808 Bass Sketch", "kind": "sampler", "mixer_track": 1},
            {"name": "Lead Sketch", "kind": "sampler", "mixer_track": 2},
        ],
        patterns=[{
            "index": 1,
            "name": "Ideas",
            "notes": [
                {"channel": 0, "midi": 41, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.85},
                {"channel": 1, "midi": 65, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.85},
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        overwrite=True,
        dry_run=False,
    )
    res = flp_preview.render_flp_preview(flp_path, output_path=tmp_path / "sketch_ph.wav", overwrite=True)
    assert res["audit"]["silent"] is False
    assert res["audit"]["track_rms_dbfs"]["1"] > -50.0
    assert res["audit"]["track_rms_dbfs"]["2"] > -50.0
    assert any("placeholder" in w.lower() for w in res["audit"]["warnings"])


@needs_dsp
def test_preview_cut_self_chokes_overlapping_808_voices(tmp_path):
    wav_808 = tmp_path / "long_808.wav"
    audio_synth.synthesize_one_shot("808", wav_808, root_note="F1", duration_sec=2.0, decay_ms=1600.0, overwrite=True)

    def _render_with_cut(cut_self: bool) -> tuple[float, float, float]:
        flp = tmp_path / f"cut_{int(cut_self)}.flp"
        flp_builder.build_flp(
            flp,
            tempo=120.0,
            channels=[{
                "name": "808 Sub",
                "kind": "sampler",
                "sample_path": str(wav_808),
                "mixer_track": 1,
                "cut_self": cut_self,
                "root_note": "F1",
            }],
            patterns=[{
                "index": 1,
                "name": "Overlap",
                "notes": [
                    # Note 1: F1 (43.65 Hz) held 1 bar; Note 2: F3 (174.6 Hz) triggers 0.25s later!
                    {"channel": 0, "midi": 29, "start_bar": 0.0, "length_bars": 1.0, "velocity": 0.9},
                    {"channel": 0, "midi": 53, "start_bar": 0.125, "length_bars": 1.0, "velocity": 0.9},
                ],
            }],
            placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
            overwrite=True,
            dry_run=False,
        )
        out = tmp_path / f"cut_{int(cut_self)}.wav"
        res = flp_preview.render_flp_preview(flp, output_path=out, end_bar=2.5, sample_rate=22050, overwrite=True)
        y, sr = sf.read(str(out), dtype="float64")
        # Analyze t = 0.30..0.90 s (strictly after Note 2 triggered at 0.25 s + 4 ms choke fade).
        seg = 0.5 * (y[int(0.30 * sr) : int(0.90 * sr), 0] + y[int(0.30 * sr) : int(0.90 * sr), 1])
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
        sub_band = float(np.sqrt(np.mean(spec[(freqs >= 30.0) & (freqs <= 75.0)] ** 2)))
        sub_db = 20.0 * math.log10(max(sub_band, 1e-12))
        peak = float(np.max(np.abs(y)))
        return float(res["audit"]["track_rms_dbfs"]["1"]), peak, sub_db

    rms_uncut, pk_uncut, sub_uncut = _render_with_cut(False)
    rms_cut, pk_cut, sub_cut = _render_with_cut(True)
    # With cut_self=True, Note 1's 43.65 Hz sub tail is choked cleanly (> 20 dB drop) & peaks never stack!
    assert sub_uncut - sub_cut >= 20.0, f"sub_uncut={sub_uncut:.1f} vs sub_cut={sub_cut:.1f}"
    assert pk_uncut > pk_cut * 1.25
    assert rms_uncut > rms_cut


@needs_dsp
@pytest.mark.parametrize(
    ("kind", "target"),
    [
        ("channel_hpf", {"kind": "channel_hpf", "channel": 0}),
        ("mixer_hpf", {"kind": "mixer_hpf", "track": 1}),
        ("filter_hpf", {"kind": "filter_hpf", "channel": 0}),
    ],
)
def test_preview_highpass_sweep_shifts_centroid_above_2000hz(tmp_path, kind, target):
    flp = tmp_path / f"hpf_{kind}.flp"
    flp_builder.build_flp(
        flp,
        tempo=128.0,
        channels=[
            {"name": "Supersaw Pad", "kind": "generator", "plugin": "FLEX", "mixer_track": 1},
            {
                "name": "EDM Build Sweep",
                "kind": "automation_clip",
                "target": target,
                "curve_preset": "buildup_sweep",
                "curve_params": {"bars": 4.0, "start_val": 0.02, "peak_val": 0.85, "cutout_beats": 0.0},
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Chord",
            "notes": [
                {"channel": 0, "midi": m, "start_bar": 0.0, "length_bars": 4.0, "velocity": 0.85}
                for m in (48, 55, 60, 64, 67)
            ],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 4.0},
        ],
        overwrite=True,
        dry_run=False,
    )
    out = tmp_path / f"hpf_{kind}.wav"
    flp_preview.render_flp_preview(flp, output_path=out, end_bar=5.0, sample_rate=44100, overwrite=True)
    y, sr = sf.read(str(out), dtype="float32")
    assert np.all(np.isfinite(y))
    q = len(y) // 4
    c_early = _spectral_centroid_hz(y[int(0.1 * sr) : q], sr)
    c_late = _spectral_centroid_hz(y[3 * q : len(y) - int(0.1 * sr)], sr)
    assert c_late - c_early >= 2000.0, f"{kind}: early={c_early:.1f} -> late={c_late:.1f}"


@needs_dsp
def test_preview_emulate_sidechain_ducks_target_track(tmp_path):
    kit = tmp_path / "sc_kit"
    kit.mkdir()
    kick = kit / "kick.wav"
    sub = kit / "808.wav"
    audio_synth.synthesize_one_shot("kick", kick, style="house", overwrite=True)
    audio_synth.synthesize_one_shot("808", sub, root_note="F1", duration_sec=1.5, decay_ms=1200.0, overwrite=True)

    flp = tmp_path / "sc.flp"
    flp_builder.build_flp(
        flp,
        tempo=128.0,
        channels=[
            {"name": "Kick", "kind": "sampler", "sample_path": str(kick), "mixer_track": 1},
            {"name": "808 Sub", "kind": "sampler", "sample_path": str(sub), "mixer_track": 2, "cut_self": True},
        ],
        patterns=[{
            "index": 1,
            "name": "Pump",
            "notes": [
                {"channel": 0, "midi": 60, "start_bar": b * 0.25, "length_bars": 0.125, "velocity": 1.0}
                for b in range(8)
            ] + [
                {"channel": 1, "midi": 60, "start_bar": b * 0.25, "length_bars": 0.25, "velocity": 0.9}
                for b in range(8)
            ],
        }],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        mixer_routes=[{"src": 1, "dst": 2, "sidechain": True}],
        overwrite=True,
        dry_run=False,
    )
    res_on = flp_preview.render_flp_preview(flp, output_path=tmp_path / "sc_on.wav", emulate_sidechain=True, overwrite=True)
    res_off = flp_preview.render_flp_preview(flp, output_path=tmp_path / "sc_off.wav", emulate_sidechain=False, overwrite=True)
    assert res_off["audit"]["track_rms_dbfs"]["2"] - res_on["audit"]["track_rms_dbfs"]["2"] >= 2.0


@needs_dsp
def test_preview_supersaw_role_cutoff_shift_and_stereo_width_plus_reese_mono_sub(tmp_path):
    # 1. "Supersaw Pad" must route to 'supersaw' (not 'pad'), shift > 2500 Hz on 0.05->1.0 cutoff, and corr < 0.75!
    flp_ss = tmp_path / "supersaw.flp"
    flp_builder.build_flp(
        flp_ss,
        tempo=128.0,
        channels=[
            {"name": "Supersaw Pad", "kind": "generator", "plugin": "FLEX", "mixer_track": 1},
            {
                "name": "Cutoff Sweep",
                "kind": "automation_clip",
                "target": {"kind": "channel_cutoff", "channel": 0},
                "points": [
                    {"bar": 0.0, "value": 0.05},
                    {"bar": 2.0, "value": 0.05},
                    {"bar": 2.01, "value": 1.0},
                    {"bar": 4.0, "value": 1.0},
                ],
            },
        ],
        patterns=[{
            "index": 1,
            "name": "Chords",
            "notes": [
                {"channel": 0, "midi": m, "start_bar": 0.0, "length_bars": 4.0, "velocity": 0.85}
                for m in (53, 56, 60, 65, 68)
            ],
        }],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0},
            {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 4.0},
        ],
        overwrite=True,
        dry_run=False,
    )
    graph_ss = flp_preview.inspect_flp_render_graph(flp_ss)
    assert graph_ss["channels"][0]["role"] == "supersaw"

    out_ss = tmp_path / "supersaw.wav"
    flp_preview.render_flp_preview(flp_ss, output_path=out_ss, end_bar=5.0, sample_rate=44100, overwrite=True)
    y, sr = sf.read(str(out_ss), dtype="float32")
    mid = len(y) // 2
    c_lo = _spectral_centroid_hz(y[int(0.2 * sr) : mid - int(0.1 * sr)], sr)
    c_hi = _spectral_centroid_hz(y[mid + int(0.2 * sr) : -int(0.1 * sr)], sr)
    corr_open = _stereo_corr(y[mid + int(0.2 * sr) : -int(0.1 * sr)])
    assert c_hi - c_lo > 2500.0, f"Supersaw cutoff shift too small: {c_lo:.1f} -> {c_hi:.1f}"
    assert corr_open < 0.75, f"Supersaw too mono: stereo_corr={corr_open:.3f}"

    # 2. Reese Bass: rock-solid mono <120 Hz sub + stereo mid movement!
    flp_reese = tmp_path / "reese.flp"
    flp_builder.build_flp(
        flp_reese,
        tempo=140.0,
        channels=[{"name": "Reese Bass", "kind": "generator", "plugin": "Sytrus", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "R", "notes": [{"channel": 0, "midi": 41, "start_bar": 0.0, "length_bars": 2.0, "velocity": 0.9}]}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        overwrite=True,
        dry_run=False,
    )
    res_reese = flp_preview.render_flp_preview(flp_reese, output_path=tmp_path / "reese.wav", sample_rate=44100, overwrite=True)
    assert res_reese["audit"]["low_end_correlation"] >= 0.95
    assert res_reese["audit"]["stereo_correlation"] < 0.98


@needs_dsp
def test_preview_studio_drum_mix_balance_and_8bar_speed(tmp_path):
    kit = tmp_path / "kit"
    kit.mkdir()
    audio_synth.synthesize_one_shot("kick", kit / "kick.wav", style="trap", overwrite=True)
    audio_synth.synthesize_one_shot("snare", kit / "snare.wav", style="trap", overwrite=True)
    audio_synth.synthesize_one_shot("hihat", kit / "hat.wav", overwrite=True)
    audio_synth.synthesize_one_shot("808", kit / "808.wav", root_note="F1", glide_semitones=0.0, overwrite=True)

    notes: list[dict[str, Any]] = []
    for bar in range(8):
        b = float(bar)
        for p in (0.0, 0.625):
            notes.append({"channel": 0, "midi": 60, "start_bar": b + p, "length_bars": 0.125, "velocity": 0.90})
            notes.append({"channel": 3, "midi": 60, "start_bar": b + p, "length_bars": 0.375, "velocity": 0.86})
        for p in (0.25, 0.75):
            notes.append({"channel": 1, "midi": 60, "start_bar": b + p, "length_bars": 0.125, "velocity": 0.90})
        for s in range(8):
            notes.append({"channel": 2, "midi": 60, "start_bar": b + s * 0.125, "length_bars": 0.0625, "velocity": 0.72})
        for m in (53, 56, 60, 65):
            notes.append({"channel": 4, "midi": m, "start_bar": b, "length_bars": 1.0, "velocity": 0.72})

    flp_mix = tmp_path / "studio_mix_8bar.flp"
    flp_builder.build_flp(
        flp_mix,
        tempo=138.0,
        channels=[
            {"name": "Kick", "sample_path": str(kit / "kick.wav"), "mixer_track": 1},
            {"name": "Snare", "sample_path": str(kit / "snare.wav"), "mixer_track": 2},
            {"name": "Closed Hat", "sample_path": str(kit / "hat.wav"), "mixer_track": 3},
            {"name": "808 Sub", "sample_path": str(kit / "808.wav"), "mixer_track": 4, "cut_self": True},
            {"name": "Warm Pad", "kind": "generator", "plugin": "FLEX", "mixer_track": 5},
        ],
        patterns=[{"index": 1, "name": "Beat 8B", "notes": notes}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 8.0}],
        mixer_tracks={"1": "Kick", "2": "Snare", "3": "Hat", "4": "808", "5": "Pad"},
        mixer_routes=[{"src": 1, "dst": 4, "sidechain": True}],
        overwrite=True,
        dry_run=False,
    )
    res = flp_preview.render_flp_preview(flp_mix, output_path=tmp_path / "studio_mix_8bar.wav", overwrite=True)
    aud = res["audit"]
    tr = aud["track_rms_dbfs"]
    kick_db, snare_db, hat_db, pad_db = tr["1"], tr["2"], tr["3"], tr["5"]

    assert abs(snare_db - kick_db) <= 6.0, f"Snare-Kick={snare_db - kick_db:+.2f} dB"
    assert abs(hat_db - kick_db) <= 14.0, f"Hat-Kick={hat_db - kick_db:+.2f} dB"
    assert -8.5 <= (pad_db - kick_db) <= -3.5, f"Pad-Kick={pad_db - kick_db:+.2f} dB"
    assert aud["raw_peak_dbfs"] <= 0.5, f"Master clipped: {aud['raw_peak_dbfs']:+.2f} dBFS"
    assert res["render_ms"] < 500.0, f"8-bar render too slow: {res['render_ms']:.1f} ms"
