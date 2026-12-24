"""Wave MP4-4 regression & scale tests:

1. Streaming 120-bar `flp_preview` (<200 MB RAM, 0 track folding, LUFS parity,
   non-`/4` FL binary clock scaling `ev 18 / 4`, `ev 227` tempo automation map,
   and safe `.wv` WavPack decoding fallback).
2. 20,000-sample `sample_library` scale speedup (lazy `feature_vec_v2_blob`
   migration + backfill, batch `M @ q` float32 dot product, subnormal flushing,
   pure-Python `struct.unpack` fallback, SQL `WHERE` pushdown + indexes, and
   zero-dict semantic search parity).
3. Console 3.0 lightweight 5 Hz delta SSE (`event: meters`, zero `.flp` re-hash,
   zero 467 KB `ab_audio` re-transmission, single reusable probe thread,
   `(mtime_ns, size)` fingerprint cache, benign disconnect suppression, dead SSE
   queue sweep before `503`), `project_sync` `diverged` two-way conflict detection,
   and zero-leak `action_journal` lock targeting outside `state_dir()`.
"""

from __future__ import annotations

import base64
import builtins
import io
import json
import logging
import shutil
import socket
import struct
import subprocess
import threading
import time
import tracemalloc
import urllib.error
import urllib.request
import warnings
import wave
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    action_journal,
    bridge_client,
    console_server,
    flp_builder,
    flp_preview,
    loudness,
    project_sync,
    sample_library,
    session_console,
    state_store,
)


def _has_numpy() -> bool:
    try:
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


needs_numpy = pytest.mark.skipif(not _has_numpy(), reason="numpy not installed")


def _write_pcm_wav(path: Path, freq: float = 220.0, dur_sec: float = 0.25, sr: int = 22050) -> Path:
    import numpy as np

    n = max(16, int(round(dur_sec * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    sig = (np.sin(2.0 * np.pi * freq * t) * 0.6 * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())
    return path


def _make_wav_bytes(sr: int = 22050, dur_sec: float = 0.05) -> bytes:
    buf = io.BytesIO()
    n = max(16, int(round(dur_sec * sr)))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x20" * n)
    return buf.getvalue()


def _pack_flp_event(ev_id: int, value: int | bytes) -> bytes:
    """Encode a single FLP binary event (byte <64, word <128, dword <192, data >=192)."""
    if ev_id < 64:
        return bytes([ev_id, int(value) & 0xFF])
    if ev_id < 128:
        return bytes([ev_id]) + struct.pack("<H", int(value) & 0xFFFF)
    if ev_id < 192:
        return bytes([ev_id]) + struct.pack("<I", int(value) & 0xFFFFFFFF)
    assert isinstance(value, (bytes, bytearray))
    raw = bytes(value)
    length = len(raw)
    varint = bytearray()
    while True:
        chunk = length & 0x7F
        length >>= 7
        if length:
            varint.append(chunk | 0x80)
        else:
            varint.append(chunk)
            break
    return bytes([ev_id]) + bytes(varint) + raw


def _patch_flp_header_events(flp_bytes: bytes, extra_events: bytes) -> bytes:
    """Insert raw FLP header events right after the FLhd/FLdt framing."""
    assert flp_bytes[:4] == b"FLhd"
    hd_len = struct.unpack_from("<I", flp_bytes, 4)[0]
    dt_pos = 8 + hd_len
    assert flp_bytes[dt_pos : dt_pos + 4] == b"FLdt"
    dt_len = struct.unpack_from("<I", flp_bytes, dt_pos + 4)[0]
    payload = flp_bytes[dt_pos + 8 : dt_pos + 8 + dt_len]
    new_payload = extra_events + payload
    return flp_bytes[: dt_pos + 4] + struct.pack("<I", len(new_payload)) + new_payload


def _build_120bar_16ch_19track_flp(out_path: Path, *, bars: int = 120) -> Path:
    """Build a 16-channel, 19-track (16 inserts -> 2 buses -> Master) FLP song."""
    ppq = 96
    bar_ticks = ppq * 4
    channels = [
        {"name": f"Ch{i:02d}", "kind": "generator", "mixer_track": i + 1, "volume": 0.72}
        for i in range(16)
    ]
    # 16 inserts: 1..8 -> Bus 17 -> Master (0); 9..16 -> Bus 18 -> Master (0)
    mixer_tracks: dict[int, dict[str, Any]] = {
        0: {"name": "Master", "volume": 0.8},
        17: {"name": "DrumBus", "volume": 0.8},
        18: {"name": "MusicBus", "volume": 0.8},
    }
    mixer_routes: list[dict[str, Any]] = []
    for i in range(1, 17):
        bus = 17 if i <= 8 else 18
        mixer_tracks[i] = {"name": f"Ins{i:02d}", "volume": 0.72}
        mixer_routes.append({"src": i, "dst": 0, "enabled": False})
        mixer_routes.append({"src": i, "dst": bus, "level": 0.8})
    notes = [
        {
            "channel": i,
            "midi": 48 + (i % 12),
            "position_ticks": (i % 4) * ppq,
            "length_ticks": ppq // 2,
            "velocity": 0.75,
        }
        for i in range(16)
    ]
    placements = [
        {"pattern": 1, "position_ticks": b * bar_ticks, "length_ticks": bar_ticks, "track": 1}
        for b in range(bars)
    ]
    flp_builder.build_flp(
        output_path=out_path,
        tempo=120.0,
        ppq=ppq,
        channels=channels,
        mixer_tracks=mixer_tracks,
        mixer_routes=mixer_routes,
        patterns=[{"index": 1, "name": "Main", "notes": notes}],
        placements=placements,
        dry_run=False,
        overwrite=True,
    )
    return out_path


# ---------------------------------------------------------------------------
# 1. `flp_preview.py`: Streaming 120-Bar Render, Clock Law, Tempo Map, `.wv`
# ---------------------------------------------------------------------------


@needs_numpy
def test_mp4_120bar_16ch_19track_streaming_zero_folding_and_low_memory(tmp_path: Path) -> None:
    flp = _build_120bar_16ch_19track_flp(tmp_path / "song_120bar.flp", bars=120)
    out_wav = tmp_path / "song_120bar.wav"

    tracemalloc.start()
    try:
        res = flp_preview.render_flp_preview(
            flp,
            output_path=out_wav,
            sample_rate=44100,
            max_seconds=300.0,
            overwrite=True,
        )
        _cur_b, peak_b = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    peak_mb = peak_b / (1024 * 1024)
    assert res["ok"] is True
    assert out_wav.is_file()
    assert res["duration_sec"] == pytest.approx(240.25, abs=0.5)
    # ZERO mixer tracks folded raw into Master!
    assert not any("fold" in str(w).lower() or "memory limit" in str(w).lower() for w in res.get("warnings", []))
    track_rms = res["audit"]["track_rms_dbfs"]
    assert len(track_rms) == 19, f"Expected all 19 active tracks (0..18), got {sorted(track_rms.keys())}"
    for trk in range(19):
        k = str(trk)
        assert k in track_rms and track_rms[k] > -80.0
    # Streaming peak Python/NumPy heap well under 200 MB!
    assert peak_mb < 200.0, f"Streaming 120-bar peak allocation {peak_mb:.1f} MB exceeded 200 MB!"


@needs_numpy
def test_mp4_streaming_chunked_vs_single_chunk_lufs_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    flp = _build_120bar_16ch_19track_flp(tmp_path / "parity_8bar.flp", bars=8)
    wav_full = tmp_path / "full_chunk.wav"
    wav_stream = tmp_path / "multi_chunk.wav"

    monkeypatch.setattr(flp_preview, "_STREAM_CHUNK_SECONDS", 30.0)
    res_full = flp_preview.render_flp_preview(
        flp, output_path=wav_full, sample_rate=22050, max_seconds=30.0, overwrite=True,
    )

    monkeypatch.setattr(flp_preview, "_STREAM_CHUNK_SECONDS", 1.5)
    res_stream = flp_preview.render_flp_preview(
        flp, output_path=wav_stream, sample_rate=22050, max_seconds=30.0, overwrite=True,
    )

    assert res_full["ok"] is True and res_stream["ok"] is True
    m_full = loudness.measure(str(wav_full))
    m_stream = loudness.measure(str(wav_stream))
    assert abs(float(m_full["integrated_lufs"]) - float(m_stream["integrated_lufs"])) <= 0.1
    rms_full = res_full["audit"]["track_rms_dbfs"]
    rms_stream = res_stream["audit"]["track_rms_dbfs"]
    assert set(rms_full.keys()) == set(rms_stream.keys())
    for trk, rms_f in rms_full.items():
        assert abs(rms_f - rms_stream[trk]) <= 0.1


@needs_numpy
def test_mp4_non_quarter_binary_clock_scaling_ev35_ev18(tmp_path: Path) -> None:
    # Base 4-bar 4/4 FLP at 120 BPM, ppq=96.
    base_flp = tmp_path / "base.flp"
    flp_builder.build_flp(
        output_path=base_flp,
        tempo=120.0,
        ppq=96,
        channels=[{"name": "Lead", "kind": "generator", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "P1", "notes": [{"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 96}]}],
        placements=[{"pattern": 1, "position_ticks": 0, "length_ticks": 96 * 16, "track": 1}],
        dry_run=False,
        overwrite=True,
    )
    raw = base_flp.read_bytes()

    # Case A: Header ev 35 == 1 (ts_mode=1) and ev 18 == 8 (ts_den=8, e.g. 6/8) ->
    # 1 quarter note = ppq * (8/4) = 192 ticks! So 96*16 = 1536 ticks = 8 quarter notes = 4.0 s at 120 BPM!
    flp_eighth = tmp_path / "clock_ev18_8.flp"
    extra_ev = _pack_flp_event(35, 1) + _pack_flp_event(17, 6) + _pack_flp_event(18, 8)
    flp_eighth.write_bytes(_patch_flp_header_events(raw, extra_ev))

    g_eighth = flp_preview.inspect_flp_render_graph(flp_eighth)
    assert g_eighth["header_ts_mode"] == 1
    assert g_eighth["header_ts_den"] == 8
    assert g_eighth["ticks_per_quarter"] == pytest.approx(192.0)
    assert g_eighth["song_duration_sec"] == pytest.approx(4.0, abs=0.05)

    res_eighth = flp_preview.render_flp_preview(
        flp_eighth, output_path=tmp_path / "clock_ev18_8.wav", sample_rate=22050, overwrite=True,
    )
    assert res_eighth["ok"] is True
    assert res_eighth["duration_sec"] == pytest.approx(4.25, abs=0.05)

    # Case B: Header ev 35 == 1 and ev 18 == 4 keeps 1 quarter note = ppq = 96 ticks -> 1536 ticks = 8.0 s!
    flp_quarter = tmp_path / "clock_ev18_4.flp"
    extra_ev4 = _pack_flp_event(35, 1) + _pack_flp_event(17, 4) + _pack_flp_event(18, 4)
    flp_quarter.write_bytes(_patch_flp_header_events(raw, extra_ev4))

    g_quarter = flp_preview.inspect_flp_render_graph(flp_quarter)
    assert g_quarter["ticks_per_quarter"] == pytest.approx(96.0)
    assert g_quarter["song_duration_sec"] == pytest.approx(8.0, abs=0.05)


@needs_numpy
def test_mp4_ev227_tempo_automation_map_step_and_ramp_duration(tmp_path: Path) -> None:
    # Build a 4-bar 4/4 song at base 120 BPM with linked ev 227 tempo automation:
    # bars 0..2 at 120 BPM (4.0 s) -> jump at bar 2 to 240 BPM (bars 2..4 = 2.0 s) => exact 6.0 s!
    ppq = 96
    bar_ticks = ppq * 4
    v120 = (120.0 - 10.0) / 512.0
    v240 = (240.0 - 10.0) / 512.0

    flp_tempo = tmp_path / "tempo_map.flp"
    flp_builder.build_flp(
        output_path=flp_tempo,
        tempo=120.0,
        ppq=ppq,
        channels=[
            {"name": "Synth", "kind": "generator", "mixer_track": 1},
            {
                "name": "TempoAuto",
                "kind": "automation_clip",
                "target": {"kind": "tempo"},
                "points": [
                    {"position_beats": 0.0, "value": v120, "mode": "hold"},
                    {"position_beats": 8.0, "value": v240, "mode": "hold"},
                    {"position_beats": 16.0, "value": v240, "mode": "hold"},
                ],
            },
        ],
        patterns=[{
            "index": 1,
            "name": "P1",
            "notes": [{"channel": 0, "midi": 64, "position_ticks": 0, "length_ticks": bar_ticks * 4}],
        }],
        placements=[
            {"pattern": 1, "position_ticks": 0, "length_ticks": bar_ticks * 4, "track": 1},
            {"channel": 1, "position_ticks": 0, "length_ticks": bar_ticks * 4, "track": 2},
        ],
        dry_run=False,
        overwrite=True,
    )

    graph = flp_preview.inspect_flp_render_graph(flp_tempo)
    assert graph["has_tempo_automation"] is True
    assert graph["song_duration_sec"] == pytest.approx(6.0, abs=0.05)

    res = flp_preview.render_flp_preview(
        flp_tempo, output_path=tmp_path / "tempo_map.wav", sample_rate=22050, overwrite=True,
    )
    assert res["ok"] is True
    assert res["duration_sec"] == pytest.approx(6.25, abs=0.05)

    # Also verify smooth linear tempo ramp (120 -> 240 BPM across bars 0..2, then 240 BPM bars 2..4)
    # Integral of 60 / (120 + 15*q) dq over q=0..8 = 4 * ln(2) ≈ 2.7726 s; + 2.0 s = 4.7726 s!
    flp_ramp = tmp_path / "tempo_ramp.flp"
    flp_builder.build_flp(
        output_path=flp_ramp,
        tempo=120.0,
        ppq=ppq,
        channels=[
            {"name": "Synth", "kind": "generator", "mixer_track": 1},
            {
                "name": "TempoRamp",
                "kind": "automation_clip",
                "target": {"kind": "tempo"},
                "points": [
                    {"position_beats": 0.0, "value": v120, "mode": "single_curve"},
                    {"position_beats": 8.0, "value": v240, "mode": "single_curve"},
                    {"position_beats": 16.0, "value": v240, "mode": "hold"},
                ],
            },
        ],
        patterns=[{
            "index": 1,
            "name": "P1",
            "notes": [{"channel": 0, "midi": 64, "position_ticks": 0, "length_ticks": bar_ticks * 4}],
        }],
        placements=[
            {"pattern": 1, "position_ticks": 0, "length_ticks": bar_ticks * 4, "track": 1},
            {"channel": 1, "position_ticks": 0, "length_ticks": bar_ticks * 4, "track": 2},
        ],
        dry_run=False,
        overwrite=True,
    )
    g_ramp = flp_preview.inspect_flp_render_graph(flp_ramp)
    assert g_ramp["has_tempo_automation"] is True
    expected_ramp_sec = 4.0 * 0.69314718056 + 2.0
    assert g_ramp["song_duration_sec"] == pytest.approx(expected_ramp_sec, abs=0.05)

    tmap = flp_preview._build_tempo_map(
        base_tempo=120.0,
        ticks_per_quarter=96.0,
        ticks_per_bar=384.0,
        channels=g_ramp["channels"],
        placements=g_ramp["placements"],
        automation_links=g_ramp.get("automation_links") or [],
        max_tick=int(g_ramp["song_length_ticks"]),
    )
    assert tmap.is_dynamic is True
    assert tmap.sec_to_tick(tmap.tick_to_sec(768.0)) == pytest.approx(768.0, abs=0.5)
    assert tmap.sec_to_tick(tmap.tick_to_sec(1152.0)) == pytest.approx(1152.0, abs=0.5)


@needs_numpy
def test_mp4_wavpack_wv_decoding_fallback_and_single_hint_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    wv_file = tmp_path / "drum_hit.wv"
    wv_file.write_bytes(b"wvpk" + b"\x00" * 64)
    pcm_wav_bytes = _make_wav_bytes(sr=22050, dur_sec=0.08)

    # 1) ffmpeg fallback uses static argv, shell=False, short timeout, and decodes cleanly.
    seen_calls: list[dict[str, Any]] = []

    def fake_which_ffmpeg(cmd: str) -> str | None:
        return "/usr/bin/ffmpeg" if cmd == "ffmpeg" else None

    def fake_run_ffmpeg(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen_calls.append({"argv": list(argv), "kwargs": dict(kwargs)})
        Path(argv[-1]).write_bytes(pcm_wav_bytes)
        return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(shutil, "which", fake_which_ffmpeg)
    monkeypatch.setattr(subprocess, "run", fake_run_ffmpeg)

    data, sr = flp_preview._decode_wavpack_fallback(wv_file, 10.0)
    assert sr == 22050
    assert data.shape[0] > 100 and data.shape[1] in (1, 2)
    assert len(seen_calls) == 1
    assert seen_calls[0]["argv"][0] == "/usr/bin/ffmpeg"
    assert seen_calls[0]["kwargs"].get("shell") is False
    assert 0.0 < float(seen_calls[0]["kwargs"].get("timeout", 0.0)) <= 10.0

    # 2) wvunpack fallback when ffmpeg is unavailable.
    seen_calls.clear()

    def fake_which_wvunpack(cmd: str) -> str | None:
        return "/usr/bin/wvunpack" if cmd == "wvunpack" else None

    def fake_run_wvunpack(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        seen_calls.append({"argv": list(argv), "kwargs": dict(kwargs)})
        out_path = Path(argv[argv.index("-o") + 1])
        out_path.write_bytes(pcm_wav_bytes)
        return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(shutil, "which", fake_which_wvunpack)
    monkeypatch.setattr(subprocess, "run", fake_run_wvunpack)

    data2, sr2 = flp_preview._decode_wavpack_fallback(wv_file, 10.0)
    assert sr2 == 22050 and data2.shape[0] > 100
    assert seen_calls[0]["argv"][0] == "/usr/bin/wvunpack"
    assert seen_calls[0]["kwargs"].get("shell") is False

    # 3) Missing both tools -> renders gracefully and emits ONE clear hint warning even on multiple notes!
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    flp_wv = tmp_path / "uses_wv.flp"
    flp_builder.build_flp(
        output_path=flp_wv,
        tempo=120.0,
        ppq=96,
        channels=[{"name": "WVHit", "kind": "sampler", "sample_path": str(wv_file), "mixer_track": 1}],
        patterns=[{
            "index": 1,
            "name": "P1",
            "notes": [
                {"channel": 0, "midi": 60, "position_ticks": 0, "length_ticks": 48},
                {"channel": 0, "midi": 60, "position_ticks": 96, "length_ticks": 48},
            ],
        }],
        placements=[{"pattern": 1, "position_ticks": 0, "length_ticks": 384, "track": 1}],
        dry_run=False,
        overwrite=True,
    )
    res_wv = flp_preview.render_flp_preview(
        flp_wv, output_path=tmp_path / "uses_wv.wav", sample_rate=22050, overwrite=True,
    )
    assert res_wv["ok"] is True
    wv_warnings = [w for w in res_wv["warnings"] if "wavpack" in w.lower() or ".wv" in w.lower()]
    assert len(wv_warnings) == 1, f"Expected exactly 1 deduplicated .wv hint warning, got: {wv_warnings}"
    assert "ffmpeg" in wv_warnings[0].lower() and "wvunpack" in wv_warnings[0].lower()


# ---------------------------------------------------------------------------
# 2. `sample_library.py`: 20k-Sample Scale Speedup, BLOBs, Indexes & Fallbacks
# ---------------------------------------------------------------------------


@needs_numpy
@pytest.mark.timing
def test_mp4_sample_library_20k_blob_migration_speed_and_indexes(tmp_path: Path) -> None:
    import numpy as np

    db = tmp_path / "scale20k.sqlite"
    anchor = _write_pcm_wav(tmp_path / "anchor.wav", freq=220.0, dur_sec=0.25)

    conn = sample_library._open_db(db)
    rng = np.random.default_rng(7)
    cats = ["kick", "snare", "808", "hat", "pad", "synth", "loop", "clap"]
    notes = ["C", "D", "E", "F", "F#", "G", "A", "A#"]
    rows = []
    for i in range(20000):
        v8 = rng.normal(size=8).astype(np.float32)
        v8 /= max(1e-8, float(np.linalg.norm(v8)))
        v40 = rng.normal(size=40).astype(np.float32)
        v40 /= max(1e-8, float(np.linalg.norm(v40)))
        if i % 100 == 0:
            v40[0] = np.float32(1e-40)  # subnormal value to verify zero BLAS/Accelerate warnings
        rows.append((
            f"C:/packs/S{i:05d}.wav", 1, 1000, f"S{i:05d}.wav", "PackA",
            cats[i % len(cats)], 0.2 + (i % 40) * 0.1, 22050, 1, -12.0, -1.0, 10.0 + (i % 8),
            200.0 + (i % 50) * 100.0, 0.2, 0.2, 0.3, 0.3, 5.0 + (i % 40), 0.5,
            notes[i % len(notes)], 60, "minor", 80.0 + (i % 80),
            json.dumps(v8.tolist()), json.dumps(v40.tolist()), 2000.0, 0.2, 0.05, 300.0,
        ))
    st_a = anchor.stat()
    af = sample_library._extract_features(anchor)
    rows.append((
        str(anchor.resolve()), st_a.st_mtime_ns, st_a.st_size, anchor.name, anchor.parent.name,
        af["category"], af["duration_sec"], af["sample_rate"], af["channels"], af["rms_dbfs"],
        af["peak_dbfs"], af["crest_db"], af["centroid_hz"], af["sub_ratio"], af["low_mid_ratio"],
        af["mid_ratio"], af["high_ratio"], af["attack_ms"], af["tonality"], af["root_note"],
        af["root_midi"], af["key_scale"], af["bpm"], json.dumps(af["feature_vec"]),
        json.dumps(af["feature_vec_v2"]), af["rolloff_hz"], af["flatness"], af["zcr"], af["decay_ms"],
    ))
    conn.executemany("INSERT INTO samples VALUES (" + ",".join("?" * 29) + ")", rows)
    conn.commit()

    # Verify SQLite indexes exist and are chosen by EXPLAIN QUERY PLAN.
    plan_bpm = " ".join(
        r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN SELECT path FROM samples WHERE bpm >= 120 AND bpm <= 130")
    )
    plan_dur = " ".join(
        r["detail"]
        for r in conn.execute("EXPLAIN QUERY PLAN SELECT path FROM samples WHERE duration_sec >= 0.5 AND duration_sec <= 1.0")
    )
    plan_cr = " ".join(
        r["detail"]
        for r in conn.execute("EXPLAIN QUERY PLAN SELECT path FROM samples WHERE category = '808' AND root_note = 'F#'")
    )
    assert "idx_samples_bpm" in plan_bpm
    assert "idx_samples_duration" in plan_dur
    assert "idx_samples_cat_root" in plan_cr
    conn.close()

    # Baseline legacy JSON decode + dot product on 20k rows.
    ro = sample_library._open_db(db, read_only=True)
    raw_v40 = [r[0] for r in ro.execute("SELECT feature_vec_v2 FROM samples").fetchall()]
    ro.close()
    q40 = af["feature_vec_v2"]
    t0 = time.perf_counter()
    _ = [sum(x * y for x, y in zip(q40, json.loads(s))) for s in raw_v40]
    json_ms = (time.perf_counter() - t0) * 1000.0

    # First `similar_to` triggers lazy ALTER TABLE + BLOB backfill on read!
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res1 = sample_library.search_samples(similar_to=str(anchor), limit=10, db_path=db)
        assert res1["ok"] is True and len(res1["results"]) == 10

        # Confirm column migrated and backfilled.
        ro = sample_library._open_db(db, read_only=True)
        cols = {r["name"] for r in ro.execute("PRAGMA table_info(samples)").fetchall()}
        assert "feature_vec_v2_blob" in cols and "feature_vec_blob" in cols
        null_blobs = ro.execute("SELECT COUNT(*) FROM samples WHERE feature_vec_v2_blob IS NULL").fetchone()[0]
        assert null_blobs == 0
        blobs = [r[0] for r in ro.execute("SELECT feature_vec_v2_blob FROM samples").fetchall()]
        ro.close()

        # Measure batch BLOB M @ q speedup (>= 5x faster than JSON decode, < 40 ms).
        t0 = time.perf_counter()
        dots = sample_library._batch_dot_float32_blobs(blobs, q40, sample_library.FEATURE_VEC_V2_DIM)
        blob_ms = (time.perf_counter() - t0) * 1000.0
        assert len(dots) == len(blobs)
        assert blob_ms < 40.0, f"20k float32 BLOB M@q took {blob_ms:.2f} ms (expected < 40 ms)"
        assert json_ms / max(blob_ms, 0.01) >= 5.0, (
            f"Expected >= 5x speedup over JSON ({json_ms:.1f} ms vs {blob_ms:.1f} ms)"
        )

        # Steady-state SQL-filtered bpm_min/bpm_max + duration_min/duration_max pushdown.
        res_filt = sample_library.search_samples(
            bpm_min=120.0, bpm_max=130.0, duration_min=0.5, duration_max=1.2, limit=20, db_path=db,
        )
        assert res_filt["ok"] is True and res_filt["returned"] == 20
        assert all(120.0 <= r["bpm"] <= 130.0 and 0.5 <= r["duration_sec"] <= 1.2 for r in res_filt["results"])

    assert len(caught) == 0, f"Expected 0 NumPy/Accelerate warnings, got: {[str(w.message) for w in caught]}"


@needs_numpy
def test_mp4_sample_library_struct_unpack_fallback_parity_without_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    rng = np.random.default_rng(123)
    dim = 40
    vecs = [rng.normal(size=dim).astype(np.float32) for _ in range(32)]
    blobs = [sample_library._encode_vec_blob(v.tolist()) for v in vecs]
    query = rng.normal(size=dim).astype(np.float32).tolist()

    np_dots = sample_library._batch_dot_float32_blobs(blobs, query, dim)

    real_import = builtins.__import__

    def _block_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("numpy intentionally blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_numpy)
    py_dots = sample_library._batch_dot_float32_blobs(blobs, query, dim)

    assert len(py_dots) == len(np_dots) == 32
    for a, b in zip(np_dots, py_dots):
        assert abs(a - b) < 1e-5


@needs_numpy
def test_mp4_sample_library_semantic_zero_dict_parity(tmp_path: Path) -> None:
    db = tmp_path / "sem_parity.sqlite"
    conn = sample_library._open_db(db)
    v8 = json.dumps([0.35] * 8)
    v40 = json.dumps([0.158] * 40)
    rows = []
    for i in range(80):
        is_snare = (i % 4 == 0)
        rows.append((
            f"C:/packs/P{i:03d}.wav", 1, 1000, f"P{i:03d}.wav", "Crate",
            "snare" if is_snare else "808",
            0.22 if is_snare else 1.5,
            22050, 1, -12.0, -1.0, 14.0 if is_snare else 6.0,
            1500.0 if is_snare else 65.0,
            0.05 if is_snare else 0.88,
            0.25 if is_snare else 0.08,
            0.55 if is_snare else 0.02,
            0.15 if is_snare else 0.02,
            4.0, 0.25 if is_snare else 0.92, None, None, None, None,
            v8, v40,
            2700.0 if is_snare else 120.0,
            0.50 if is_snare else 0.02,
            0.07 if is_snare else 0.003,
            130.0 if is_snare else 1100.0,
        ))
    conn.executemany("INSERT INTO samples VALUES (" + ",".join("?" * 29) + ")", rows)
    conn.commit()
    db_rows = conn.execute("SELECT * FROM samples").fetchall()
    conn.close()

    # Compare scalar dict reference vs tuple + batch NumPy vectorized scores.
    tokens = ["dusty", "vintage", "snare"]
    compiled = sample_library._compile_semantic_weights(tokens)
    compiled_idx = sample_library._compile_semantic_weights_indexed(tokens)
    ref_scores = [sample_library._semantic_query_score(r, tokens, compiled=compiled, has_v2=True) for r in db_rows]

    raw_rows = [
        (
            (
                r["path"], r["filename"], r["folder"], r["category"], r["duration_sec"],
                r["root_note"], r["key_scale"], r["bpm"], r["centroid_hz"], r["crest_db"],
                r["sub_ratio"], r["low_mid_ratio"], r["mid_ratio"], r["high_ratio"],
                r["attack_ms"], r["tonality"], r["rms_dbfs"], r["rolloff_hz"], r["flatness"], r["decay_ms"],
            ),
            0.0,
            "",
            "",
        )
        for r in db_rows
    ]
    vec_scores, _ = sample_library._batch_perceptual_scores_np(raw_rows, compiled_idx, (), True)
    assert vec_scores is not None and len(vec_scores) == len(ref_scores)
    for ref_s, vec_s in zip(ref_scores, vec_scores):
        assert abs(ref_s - vec_s) < 1e-9


# ---------------------------------------------------------------------------
# 3. `console_server.py`, `project_sync.py`, `action_journal.py`
# ---------------------------------------------------------------------------


def test_mp4_console_delta_sse_meters_zero_rehash_zero_ab_reserialization_and_single_probe_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "delta_sse_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    monkeypatch.setattr(console_server, "SSE_WATCH_POLL_SEC", 0.06)
    monkeypatch.setattr(console_server, "SSE_WATCH_PLAYING_POLL_SEC", 0.05)
    monkeypatch.setattr(console_server, "SSE_WATCH_IDLE_POLL_SEC", 0.06)
    console_server._invalidate_flp_fingerprint_cache()
    session_console.clear_telemetry()

    flp = tmp_path / "LiveBeat.flp"
    flp.write_bytes(b"FLhd" + b"\x00" * 4096)

    # Seed huge (~467 KB) base64 ab_audio into telemetry so we verify `event: meters` NEVER re-sends it!
    big_b64 = base64.b64encode(b"\x11" * 350_000).decode("ascii")
    big_uri = f"data:audio/wav;base64,{big_b64}"
    with session_console._TELEMETRY_LOCK:
        session_console._TELEMETRY["ab_audio"] = {
            "label": "Big AB",
            "before_uri": big_uri,
            "after_uri": big_uri,
        }
        session_console._TELEMETRY_TS["ab_audio"] = time.time()

    # Spy on project_sync.file_fingerprint (SHA-256) to verify caching + zero re-hashing during 5 Hz playback!
    fp_calls: list[str] = []
    real_fp = project_sync.file_fingerprint

    def spy_fp(p: str | Path) -> dict[str, Any]:
        fp_calls.append(str(p))
        return real_fp(p)

    monkeypatch.setattr(project_sync, "file_fingerprint", spy_fp)

    # Verify _cached_file_fingerprint caches by (mtime_ns, size).
    fp1 = console_server._cached_file_fingerprint(flp)
    fp2 = console_server._cached_file_fingerprint(flp)
    assert fp1["sha256"] == fp2["sha256"]
    assert len(fp_calls) == 1, "Expected second _cached_file_fingerprint call to hit (mtime_ns, size) cache"

    # Mock a BridgeClient subclass to exercise _ReusableBridgeProber (single reusable worker thread!).
    live_meta: dict[str, Any] = {
        "title": "LiveBeat.flp",
        "tempo": 140.0,
        "is_playing": False,
        "is_recording": False,
        "bar": 1,
        "peak_l": 0.0,
        "peak_r": 0.0,
        "has_unsaved_changes": False,
    }

    class _FakeBridgeClient(bridge_client.BridgeClient):
        def __init__(self) -> None:
            pass

        def is_connected(self) -> bool:
            return True

        def call(self, cmd: str, params: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
            assert cmd == "project.metadata"
            return dict(live_meta)

    fake_client = _FakeBridgeClient()
    monkeypatch.setattr(bridge_client, "get_client", lambda: fake_client)

    # Exercise _ReusableBridgeProber 15 times and assert only 1 probe thread exists!
    prober = console_server._ReusableBridgeProber()
    for _ in range(15):
        reply = prober.probe(fake_client, 0.3)
        assert reply is not None and reply["tempo"] == 140.0
    first_thread = prober._thread
    assert first_thread is not None and first_thread.is_alive()
    for _ in range(10):
        prober.probe(fake_client, 0.3)
    assert prober._thread is first_thread, "Bridge prober must reuse ONE worker thread (no thread-per-tick!)"

    received_events: list[tuple[str, dict[str, Any], int]] = []
    got_init = threading.Event()
    got_meters = threading.Event()
    got_state_update = threading.Event()

    with console_server.ConsoleServer(port=0, project_path=str(flp), sse_heartbeat_sec=5.0) as srv:
        def _reader() -> None:
            req = urllib.request.Request(
                f"{srv.url}api/events",
                headers={console_server.TOKEN_HEADER: srv.token, "Accept": "text/event-stream"},
            )
            cur_event = "message"
            try:
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if line.startswith("event:"):
                            cur_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            raw_json = line.split(":", 1)[1].strip()
                            data = json.loads(raw_json)
                            received_events.append((cur_event, data, len(raw_json)))
                            if len(received_events) == 1:
                                got_init.set()
                            elif cur_event == "meters" and data.get("transport", {}).get("bar") == 7:
                                got_meters.set()
                            elif cur_event == "state" and data.get("meters", {}).get("lufs_integrated") == -9.2:
                                got_state_update.set()
                                break
            except Exception:  # noqa: BLE001
                got_init.set()
                got_meters.set()
                got_state_update.set()

        th = threading.Thread(target=_reader, daemon=True)
        th.start()
        assert got_init.wait(timeout=3.0)
        assert received_events[0][0] == "state"
        fp_calls_after_init = len(fp_calls)

        # Playback ticks change ONLY transport + peaks -> MUST emit lightweight `event: meters`!
        live_meta.update({"is_playing": True, "bar": 4, "peak_l": 0.5, "peak_r": 0.25})
        # Keep moving between two bars: a change that lands before the first poll goes out with the full state.
        deadline = time.monotonic() + 10.0
        while not got_meters.wait(timeout=0.12) and time.monotonic() < deadline:
            live_meta.update({"bar": 11 - live_meta["bar"], "peak_l": 0.7079, "peak_r": 0.5})
        assert got_meters.is_set(), f"Expected lightweight event: meters frame; got={[(e, sz) for e, _, sz in received_events]}"

        meters_frames = [(d, sz) for ev, d, sz in received_events if ev == "meters"]
        assert meters_frames, "Expected at least one event: meters frame"
        last_m, last_sz = meters_frames[-1]
        assert set(last_m.keys()) == {"transport", "meters"}
        assert "ab_audio" not in last_m
        assert last_sz < 512, f"event: meters frame must be lightweight (<512 B), got {last_sz} B"
        assert last_m["transport"]["playing"] is True
        assert last_m["transport"]["bar"] == 7
        assert last_m["meters"]["peak_l"] == pytest.approx(-3.0, abs=0.1)
        assert last_m["meters"]["peak_r"] == pytest.approx(-6.02, abs=0.1)
        # ZERO additional `.flp` SHA-256 hashes occurred during live playback ticks!
        assert len(fp_calls) == fp_calls_after_init

        # Disk state write -> MUST emit full `event: state`!
        state_store.save_state(
            session_console.TELEMETRY_STATE_NAMESPACE,
            {
                "meters": {"lufs_integrated": -9.2, "true_peak_db": -0.6, "correlation": 0.88},
                "updated_at": time.time() + 1.0,
                "field_updated_at": {"meters": time.time() + 1.0},
            },
            base_dir=state_dir,
        )
        assert got_state_update.wait(timeout=3.0), "Expected full event: state frame after disk telemetry change"
        th.join(timeout=2.0)

    session_console.clear_telemetry()
    console_server._invalidate_flp_fingerprint_cache()


def test_mp4_console_sse_close_flag_benign_disconnect_and_dead_queue_sweep(
    capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture,
) -> None:
    # 1) _LoopbackHTTPServer.handle_error suppresses benign client disconnects at DEBUG (zero stderr tracebacks).
    srv = console_server.ConsoleServer(
        port=0,
        max_sse_subscribers=1,
        sse_heartbeat_sec=15.0,
        state_provider=lambda _pp: {"ok": True, "resource_uri": session_console.CONSOLE_RESOURCE_URI},
    )
    with srv:
        assert srv._httpd is not None
        with caplog.at_level(logging.DEBUG, logger="fl_studio_mcp.console_server"):
            for exc_cls in (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                try:
                    raise exc_cls("peer reset")
                except exc_cls:
                    srv._httpd.handle_error(None, ("127.0.0.1", 54321))
        captured = capsys.readouterr()
        assert captured.err == "", f"Benign disconnect printed stderr traceback: {captured.err!r}"
        assert any("benign client disconnect" in rec.message for rec in caplog.records)

        # 2) Proactive dead-socket sweep in _subscribe_sse BEFORE rejecting with 503!
        s1 = socket.create_connection((srv.host, srv.port), timeout=3.0)
        s1.sendall(
            f"GET /api/events HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{srv.port}\r\n"
            f"{console_server.TOKEN_HEADER}: {srv.token}\r\n"
            f"Accept: text/event-stream\r\n\r\n".encode("ascii")
        )
        # Wait until initial SSE headers + frame arrive and subscriber_count == 1.
        initial = b""
        while b"event: state" not in initial:
            chunk = s1.recv(4096)
            assert chunk, f"Unexpected EOF reading initial SSE frame; got={initial!r}"
            initial += chunk
        assert b"200 OK" in initial and b"event: state" in initial
        assert srv.subscriber_count == 1

        # Abruptly close s1 and IMMEDIATELY open s2 (well before the 0.5 s EOF poll!) ->
        # _subscribe_sse sweeps the dead s1 socket so s2 gets 200 OK instead of 503!
        s1.close()
        time.sleep(0.03)  # let local loopback FIN land in kernel recv buffer
        s2 = socket.create_connection((srv.host, srv.port), timeout=3.0)
        try:
            s2.sendall(
                f"GET /api/events HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{srv.port}\r\n"
                f"{console_server.TOKEN_HEADER}: {srv.token}\r\n"
                f"Accept: text/event-stream\r\n\r\n".encode("ascii")
            )
            resp2 = b""
            while b"event: state" not in resp2:
                chunk2 = s2.recv(4096)
                assert chunk2, f"Dead SSE subscriber was not swept before 503! Got: {resp2!r}"
                resp2 += chunk2
                if b"503 " in resp2:
                    break
            assert b"200 OK" in resp2, f"Dead SSE subscriber was not swept before 503! Got: {resp2!r}"
            assert b"event: state" in resp2
        finally:
            s2.close()


def test_mp4_project_sync_diverged_two_way_conflict(tmp_path: Path) -> None:
    tracker = project_sync.ProjectSyncTracker(persist=False)
    flp = tmp_path / "TwoWay.flp"
    flp.write_bytes(b"v1-baseline")

    tracker.record_live_baseline(flp, version_id="v0001", fl_title="TwoWay.flp - FL Studio 2026")
    flp.write_bytes(b"v2-offline-edit")
    tracker.record_disk_commit(flp, version_id="v0002", summary="added drums")

    # Clean FL title -> plain disk_ahead (backward-compatible) with status + flags populated.
    clean_ahead = tracker.get_sync_status(flp, fl_running=True, fl_title="TwoWay.flp - FL Studio 2026")
    assert clean_ahead["state"] == "disk_ahead"
    assert clean_ahead["status"] == "disk_ahead"
    assert clean_ahead["disk_ahead"] is True
    assert clean_ahead["fl_dirty"] is False

    # Dirty FL title (*) while disk is ALSO ahead -> explicit `diverged` conflict!
    div_title = tracker.get_sync_status(flp, fl_running=True, fl_title="TwoWay.flp* - FL Studio 2026")
    assert div_title["status"] == "diverged"
    assert div_title["state"] == "diverged"
    assert div_title["fl_dirty"] is True
    assert div_title["disk_ahead"] is True
    assert div_title["needs_reload"] is True
    assert div_title["safe_to_edit_offline"] is False
    assert div_title["safe_to_render_cli"] is False
    assert div_title["recommended_action"] == "resolve_conflict"
    assert div_title["commit_summary"] == "added drums"
    assert "diverged" in div_title["hint"].lower()

    # Dirty via bridge flag `has_unsaved_edits=True` while disk is ahead -> ALSO `diverged`!
    div_flag = tracker.get_sync_status(
        flp, fl_running=True, fl_title="TwoWay.flp - FL Studio 2026", has_unsaved_edits=True,
    )
    assert div_flag["status"] == "diverged"
    assert div_flag["fl_dirty"] is True
    assert div_flag["disk_ahead"] is True

    # prepare_save_handoff refuses overwriting a diverged disk project before invoking save_fn!
    save_refused = tracker.prepare_save_handoff(
        flp,
        save_fn=lambda: {"ok": True},
        wait_sec=0.0,
        fl_running=True,
        fl_title="TwoWay.flp* - FL Studio 2026",
    )
    assert save_refused["ok"] is False
    assert save_refused["error"] == "sync_conflict"
    assert save_refused["sync"]["status"] == "diverged"


def test_mp4_action_journal_lock_target_outside_state_dir_no_home_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure FLMCP_STATE_DIR is unset so state_store.state_dir() points to default ~/.flmcp/state.
    monkeypatch.delenv(state_store.STATE_DIR_ENV, raising=False)
    home_state = state_store.state_dir()
    before_files = (
        {str(p) for p in home_state.rglob("*")} if home_state.exists() else set()
    )

    isolated_dir = tmp_path / "isolated_journal"
    jpath = isolated_dir / "journal.json"
    ns, lock_dir = action_journal._journal_lock_target(jpath)
    assert ns.startswith("journal_")
    assert lock_dir == isolated_dir / ".locks"
    assert lock_dir.is_dir()

    journal = action_journal.ActionJournal(persist_path=jpath)
    entry = journal.record("pattern_rename", {"index": 1}, result={"ok": True})
    assert entry is not None and entry.id == 1
    assert list((isolated_dir / ".locks").glob(".journal_*.lock")), "Expected lock file under path.parent/.locks"

    after_files = (
        {str(p) for p in home_state.rglob("*")} if home_state.exists() else set()
    )
    assert after_files == before_files, (
        f"Leaked files into {home_state}: {sorted(after_files - before_files)}"
    )
