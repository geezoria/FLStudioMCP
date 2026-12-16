"""Permanent real FL64.exe / OsxFL behavioral end-to-end smoke suite.

Exercises fLMCP's offline `.flp` compilers, binary automation links (ev 227/230),
offline mixer routing (ev 235/225), odd-meter multi-format/ZIP rendering with
BS.1770 loudness, surgical FLP transactions, multitrack MIDI-to-FLP compilation,
song arranger audio-clip preservation, and kit builder synthesis against a real
FL Studio executable (`FL64.exe` on Windows or `OsxFL` on macOS).

Usage:
    python scripts/fl_smoke_e2e.py
    python scripts/fl_smoke_e2e.py --json
    python scripts/fl_smoke_e2e.py --only ev227_ev230_automation --keep-temp
    python scripts/fl_smoke_e2e.py --only ev235_ev225_routing,kit_builder_render

Exit codes:
    0  Every selected proof passed against real FL Studio.
    1  One or more proofs failed (or invalid CLI filter).
    2  FL Studio is not installed or an interactive FL Studio instance is running.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import logging
import math
import os
import shutil
import struct
import sys
import tempfile
import time
import traceback
import wave
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fl_studio_mcp import (  # noqa: E402
    cli,
    factory_patches,
    fl_render,
    flp_builder,
    flp_parser,
    flp_transaction,
    kit_builder,
    midi_io,
    midi_to_flp,
    patch_mine,
    paths,
    song_arranger,
)

DEFAULT_RENDER_TIMEOUT_SEC = 120.0
SILENCE_FLOOR_DBFS = -120.0
_SUBTYPE_PCM = UUID("00000001-0000-0010-8000-00AA00389B71")
_SUBTYPE_IEEE_FLOAT = UUID("00000003-0000-0010-8000-00AA00389B71")


# ---------------------------------------------------------------------------
# Pure-stdlib audio synthesis, WAV inspection, and SMF writer helpers
# ---------------------------------------------------------------------------

def _write_tone_wav(
    path: Path,
    *,
    freq_hz: float = 440.0,
    duration_sec: float = 2.0,
    amplitude: float = 0.7,
    sample_rate: int = 44100,
    decay_tau: float | None = None,
) -> Path:
    """Write a deterministic 16-bit stereo PCM WAV using only the standard library."""
    n_frames = max(1, int(round(duration_sec * sample_rate)))
    fade = min(int(0.005 * sample_rate), max(1, n_frames // 20))
    samples = bytearray()
    two_pi_f = 2.0 * math.pi * freq_hz / float(sample_rate)
    for i in range(n_frames):
        env = 1.0
        if i < fade:
            env *= i / float(fade)
        if i >= n_frames - fade:
            env *= max(0.0, (n_frames - 1 - i) / float(fade))
        if decay_tau is not None and decay_tau > 0.0:
            env *= math.exp(-(i / float(sample_rate)) / decay_tau)
        val = amplitude * env * math.sin(two_pi_f * i)
        pcm = max(-32767, min(32767, int(round(val * 32767.0))))
        samples.extend(struct.pack("<hh", pcm, pcm))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))
    return path


def _write_kick_wav(path: Path, *, duration_sec: float = 0.20, sample_rate: int = 44100) -> Path:
    """Write a punchy short pitch-swept kick WAV using only the standard library."""
    n_frames = max(1, int(round(duration_sec * sample_rate)))
    samples = bytearray()
    phase = 0.0
    for i in range(n_frames):
        t = i / float(sample_rate)
        freq = 55.0 + 145.0 * math.exp(-t / 0.025)
        phase += 2.0 * math.pi * freq / float(sample_rate)
        env = math.exp(-t / 0.075)
        if i < 64:
            env *= i / 64.0
        val = 0.88 * env * math.sin(phase)
        pcm = max(-32767, min(32767, int(round(val * 32767.0))))
        samples.extend(struct.pack("<hh", pcm, pcm))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))
    return path


def _measure_wav(path: Path) -> dict[str, Any]:
    """Decode any PCM (16/24/32-bit) or IEEE float (32/64-bit) RIFF WAV in pure stdlib."""
    raw = path.read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF WAVE file: {path}")

    fmt_tag: int | None = None
    channels = 0
    sample_rate = 0
    bits = 0
    data_bytes: bytes | None = None
    pos = 12
    total = len(raw)
    while pos + 8 <= total:
        chunk_id = raw[pos:pos + 4]
        (chunk_size,) = struct.unpack_from("<I", raw, pos + 4)
        body_start = pos + 8
        body_end = min(total, body_start + chunk_size)
        if chunk_id == b"fmt " and body_end - body_start >= 16:
            w_tag, n_ch, sr, _avg, _align, bps = struct.unpack_from("<HHIIHH", raw, body_start)
            if w_tag == 0xFFFE and body_end - body_start >= 40:
                sub = UUID(bytes_le=raw[body_start + 24:body_start + 40])
                if sub == _SUBTYPE_IEEE_FLOAT:
                    w_tag = 3
                elif sub == _SUBTYPE_PCM:
                    w_tag = 1
            fmt_tag, channels, sample_rate, bits = w_tag, n_ch, sr, bps
        elif chunk_id == b"data":
            data_bytes = raw[body_start:body_end]
        pos = body_start + chunk_size + (chunk_size & 1)

    if fmt_tag not in (1, 3) or channels <= 0 or sample_rate <= 0 or bits not in (16, 24, 32, 64) or data_bytes is None:
        raise ValueError(
            f"Unsupported WAV format in {path.name}: tag={fmt_tag}, ch={channels}, sr={sample_rate}, bits={bits}"
        )

    sample_bytes = bits // 8
    frame_bytes = channels * sample_bytes
    n_frames = len(data_bytes) // frame_bytes
    if n_frames <= 0:
        return {
            "path": str(path),
            "bytes": len(raw),
            "sample_rate": sample_rate,
            "channels": channels,
            "bits_per_sample": bits,
            "frames": 0,
            "duration_sec": 0.0,
            "rms_dbfs": SILENCE_FLOOR_DBFS,
            "peak_dbfs": SILENCE_FLOOR_DBFS,
        }

    trimmed = data_bytes[:n_frames * frame_bytes]
    try:
        import numpy as np

        if fmt_tag == 3 and bits == 32:
            arr = np.frombuffer(trimmed, dtype="<f4").astype(np.float64)
        elif fmt_tag == 3 and bits == 64:
            arr = np.frombuffer(trimmed, dtype="<f8")
        elif fmt_tag == 1 and bits == 16:
            arr = np.frombuffer(trimmed, dtype="<i2").astype(np.float64) / 32768.0
        elif fmt_tag == 1 and bits == 32:
            arr = np.frombuffer(trimmed, dtype="<i4").astype(np.float64) / 2147483648.0
        else:  # 24-bit signed PCM
            u8 = np.frombuffer(trimmed, dtype=np.uint8).reshape(n_frames * channels, 3)
            padded = np.zeros((len(u8), 4), dtype=np.uint8)
            padded[:, 1:4] = u8
            arr = padded.view("<i4").ravel().astype(np.float64) / 2147483648.0
        clean = np.where(np.isfinite(arr), arr, 0.0)
        rms = float(np.sqrt(np.mean(clean * clean)))
        peak = float(np.max(np.abs(clean)))
    except ImportError:
        import array

        vals: list[float] | array.array[Any]
        if fmt_tag == 3 and bits == 32:
            arr_f = array.array("f")
            arr_f.frombytes(trimmed)
            if sys.byteorder != "little":
                arr_f.byteswap()
            vals = arr_f
        elif fmt_tag == 3 and bits == 64:
            arr_d = array.array("d")
            arr_d.frombytes(trimmed)
            if sys.byteorder != "little":
                arr_d.byteswap()
            vals = arr_d
        elif fmt_tag == 1 and bits == 16:
            arr_h = array.array("h")
            arr_h.frombytes(trimmed)
            if sys.byteorder != "little":
                arr_h.byteswap()
            vals = [v / 32768.0 for v in arr_h]
        elif fmt_tag == 1 and bits == 32:
            arr_i = array.array("i")
            arr_i.frombytes(trimmed)
            if sys.byteorder != "little":
                arr_i.byteswap()
            vals = [v / 2147483648.0 for v in arr_i]
        else:
            vals = [
                int.from_bytes(trimmed[i:i + 3], "little", signed=True) / 8388608.0
                for i in range(0, len(trimmed), 3)
            ]
        sq_sum = 0.0
        peak = 0.0
        count = 0
        for v in vals:
            fv = float(v)
            if not math.isfinite(fv):
                continue
            av = abs(fv)
            sq_sum += fv * fv
            if av > peak:
                peak = av
            count += 1
        rms = math.sqrt(sq_sum / max(1, count))

    rms_dbfs = round(20.0 * math.log10(rms), 2) if rms > 1e-6 else SILENCE_FLOOR_DBFS
    peak_dbfs = round(20.0 * math.log10(peak), 2) if peak > 1e-6 else SILENCE_FLOOR_DBFS
    return {
        "path": str(path),
        "bytes": len(raw),
        "sample_rate": sample_rate,
        "channels": channels,
        "bits_per_sample": bits,
        "frames": n_frames,
        "duration_sec": round(n_frames / float(sample_rate), 4),
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
    }


def _smf_chunk(name: bytes, data: bytes) -> bytes:
    return struct.pack(">4sI", name, len(data)) + data


def _write_multitrack_midi(path: Path) -> Path:
    """Write a deterministic 2-bar Type 1 multitrack SMF (120 BPM, 4/4, Synth Lead + Synth Chords)."""
    ppq = 480
    vlq = midi_io._vlq
    eot = b"\x00\xff\x2f\x00"

    def tname(text: str) -> bytes:
        raw = text.encode("utf-8")
        return vlq(0) + b"\xff\x03" + vlq(len(raw)) + raw

    def tempo(bpm: float) -> bytes:
        us = round(60_000_000 / bpm)
        return vlq(0) + b"\xff\x51\x03" + us.to_bytes(3, "big")

    def meter(num: int, den: int) -> bytes:
        return vlq(0) + bytes((0xFF, 0x58, 4, num, den.bit_length() - 1, 24, 8))

    def prog(ch: int, number: int) -> bytes:
        return vlq(0) + bytes((0xC0 | ch, number))

    def note_ev(delta: int, ch: int, pitch: int, vel: int, *, on: bool) -> bytes:
        return vlq(delta) + bytes(((0x90 if on else 0x80) | ch, pitch, vel))

    conductor = tname("Conductor") + tempo(120.0) + meter(4, 4) + eot

    lead_parts = [tname("Lead Synth"), prog(0, 81)]
    for pitch in (69, 72, 76, 79, 76, 72, 74, 69):
        lead_parts.append(note_ev(0, 0, pitch, 112, on=True))
        lead_parts.append(note_ev(ppq, 0, pitch, 0, on=False))
    lead_parts.append(eot)

    chords_parts = [tname("Synth Pad"), prog(1, 96)]
    for chord in ((57, 60, 64), (53, 57, 60)):
        for p in chord:
            chords_parts.append(note_ev(0, 1, p, 98, on=True))
        for idx, p in enumerate(chord):
            chords_parts.append(note_ev(4 * ppq if idx == 0 else 0, 1, p, 0, on=False))
    chords_parts.append(eot)

    tracks = (conductor, b"".join(lead_parts), b"".join(chords_parts))
    header = struct.pack(">HHH", 1, len(tracks), ppq)
    smf = _smf_chunk(b"MThd", header) + b"".join(_smf_chunk(b"MTrk", t) for t in tracks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(smf)
    return path


def _find_factory_3xosc_fst() -> Path | None:
    """Locate FL Studio's factory `3x Osc` generator preset if present."""
    resolved = factory_patches.resolve_factory_generator_fst("3x Osc")
    if resolved is not None and resolved.is_file():
        return resolved
    fl_dir = paths.fl_install_dir()
    if fl_dir is None:
        return None
    preferred = (
        fl_dir / "Data" / "Patches" / "Plugin database" / "Generators" / "Synth classic" / "3x Osc.fst",
        fl_dir / "Data" / "System" / "Plugin databases" / "Plugin database (full)" / "Generators" / "Synths" / "3x Osc.fst",
        fl_dir / "Data" / "System" / "Plugin databases" / "Plugin database (simple)" / "Generators" / "Synth classic" / "3x Osc.fst",
        fl_dir / "Data" / "System" / "Plugin databases" / "Plugin database (alphabetical)" / "Generators" / "3x Osc.fst",
    )
    for cand in preferred:
        if cand.is_file():
            return cand
    data_dir = fl_dir / "Data"
    if data_dir.is_dir():
        for cand in sorted(data_dir.rglob("3x Osc.fst")):
            if cand.is_file():
                return cand
    return None


@contextlib.contextmanager
def _temp_env(**values: str | None):
    saved = {k: os.environ.get(k) for k in values}
    try:
        for key, val in values.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        yield
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def _render_wav(flp_path: Path, wav_path: Path, *, timeout_sec: float) -> tuple[dict[str, Any], dict[str, Any]]:
    res = fl_render.render(str(flp_path), str(wav_path), format="wav", timeout_sec=timeout_sec)
    if not res.get("ok"):
        raise AssertionError(f"FL render failed for {flp_path.name}: {res.get('error')} ({res.get('hint', '')})")
    if not wav_path.is_file() or wav_path.stat().st_size <= 44:
        raise AssertionError(f"Rendered WAV missing or empty: {wav_path}")
    return res, _measure_wav(wav_path)


def _has_audio_extra() -> bool:
    return all(importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "scipy", "soundfile"))


# ---------------------------------------------------------------------------
# The 7 behavioral proofs against real FL64.exe / OsxFL
# ---------------------------------------------------------------------------

def proof_ev227_ev230_automation(work_dir: Path, timeout_sec: float) -> dict[str, Any]:
    """Verify ev 227 automation link (0.8 loud vs 0.0 silent) and ev 230 formula '1-Input' inversion."""
    sub = work_dir / "ev227_ev230_automation"
    sub.mkdir(parents=True, exist_ok=True)
    tone = _write_tone_wav(sub / "tone.wav", freq_hz=440.0, duration_sec=2.0, amplitude=0.7)

    variants: tuple[tuple[str, float, str | None, str], ...] = (
        ("loud_0p8", 0.8, None, "loud"),
        ("silent_0p0", 0.0, None, "silent"),
        ("inverted_1_minus_input", 1.0, "1-Input", "silent"),
    )
    measurements: dict[str, Any] = {}
    for label, value, formula, expectation in variants:
        auto_ch: dict[str, Any] = {
            "name": f"Vol Auto ({label})",
            "kind": "automation_clip",
            "points": [
                {"bar": 0.0, "value": value, "mode": "hold"},
                {"bar": 1.0, "value": value, "mode": "hold"},
            ],
            "target": {"kind": "mixer_volume", "track": 1},
        }
        if formula is not None:
            auto_ch["formula"] = formula

        flp = sub / f"{label}.flp"
        built = flp_builder.build_flp(
            flp,
            tempo=120.0,
            ppq=96,
            title=f"E2E Automation {label}",
            channels=[
                {"name": "Tone", "kind": "audio_clip", "sample_path": str(tone), "mixer_track": 1},
                auto_ch,
            ],
            placements=[
                {"channel": 0, "track": 1, "start_bar": 1.0, "length_bars": 1.0},
                {"channel": 1, "track": 2, "start_bar": 1.0, "length_bars": 1.0},
            ],
            overwrite=True,
            dry_run=False,
        )
        if built["verified"]["automation_link_count"] != 1:
            raise AssertionError(
                f"{label}: expected automation_link_count=1, got {built['verified']['automation_link_count']}"
            )
        _r, metrics = _render_wav(flp, sub / f"{label}.wav", timeout_sec=timeout_sec)
        measurements[label] = {
            "rms_dbfs": metrics["rms_dbfs"],
            "peak_dbfs": metrics["peak_dbfs"],
            "duration_sec": metrics["duration_sec"],
            "expectation": expectation,
        }

    loud_rms = measurements["loud_0p8"]["rms_dbfs"]
    silent_rms = measurements["silent_0p0"]["rms_dbfs"]
    inv_rms = measurements["inverted_1_minus_input"]["rms_dbfs"]

    if not (loud_rms > -25.0):
        raise AssertionError(f"Expected loud_0p8 RMS > -25 dBFS, got {loud_rms} dBFS")
    if not (silent_rms < -60.0):
        raise AssertionError(f"Expected silent_0p0 RMS < -60 dBFS, got {silent_rms} dBFS")
    if not (inv_rms < -60.0):
        raise AssertionError(f"Expected inverted_1_minus_input RMS < -60 dBFS, got {inv_rms} dBFS")
    return {"variants": measurements}


def proof_ev235_ev225_routing(work_dir: Path, timeout_sec: float) -> dict[str, Any]:
    """Verify ev 235/225 mixer routing: 1 -> Bus 5 (0.8) -> Master loud vs sidechain 1 -> Bus 5 (0.0) silent."""
    sub = work_dir / "ev235_ev225_routing"
    sub.mkdir(parents=True, exist_ok=True)
    tone = _write_tone_wav(sub / "tone.wav", freq_hz=330.0, duration_sec=2.0, amplitude=0.7)

    cases: tuple[tuple[str, list[dict[str, Any]], str], ...] = (
        (
            "bus_loud",
            [
                {"src": 1, "dst": 0, "enabled": False},
                {"src": 1, "dst": 5, "enabled": True, "level": 0.8},
                {"src": 5, "dst": 0, "enabled": True, "level": 0.8},
            ],
            "loud",
        ),
        (
            "sidechain_silent",
            [
                {"src": 1, "dst": 0, "enabled": False},
                {"src": 1, "dst": 5, "sidechain": True},
                {"src": 5, "dst": 0, "enabled": True, "level": 0.8},
            ],
            "silent",
        ),
    )
    measurements: dict[str, Any] = {}
    for label, routes, expectation in cases:
        flp = sub / f"{label}.flp"
        flp_builder.build_flp(
            flp,
            tempo=120.0,
            ppq=96,
            title=f"E2E Routing {label}",
            channels=[{"name": "Tone", "kind": "audio_clip", "sample_path": str(tone), "mixer_track": 1}],
            placements=[{"channel": 0, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
            mixer_tracks={"0": "Master", "1": "Source", "5": "Bus 5"},
            mixer_routes=routes,
            overwrite=True,
            dry_run=False,
        )
        _r, metrics = _render_wav(flp, sub / f"{label}.wav", timeout_sec=timeout_sec)
        measurements[label] = {
            "rms_dbfs": metrics["rms_dbfs"],
            "peak_dbfs": metrics["peak_dbfs"],
            "duration_sec": metrics["duration_sec"],
            "expectation": expectation,
        }

    loud_rms = measurements["bus_loud"]["rms_dbfs"]
    sc_rms = measurements["sidechain_silent"]["rms_dbfs"]
    if not (loud_rms > -25.0):
        raise AssertionError(f"Expected bus_loud (1 -> Bus 5 (0.8) -> Master) RMS > -25 dBFS, got {loud_rms} dBFS")
    if not (sc_rms < -60.0):
        raise AssertionError(f"Expected sidechain_silent (1 -> Bus 5 (0.0)) RMS < -60 dBFS, got {sc_rms} dBFS")
    return {"variants": measurements}


def proof_odd_meter_multiformat_zip_loudness(work_dir: Path, timeout_sec: float) -> dict[str, Any]:
    """Verify 2 bars of 7/8 @ 128 BPM (~3.28 s), full 24-byte notes, WAV+MP3+ZIP render, and finite BS.1770 LUFS."""
    if not _has_audio_extra():
        raise AssertionError('odd_meter_multiformat_zip_loudness requires the [audio] extra (numpy, scipy, soundfile)')

    sub = work_dir / "odd_meter_multiformat_zip_loudness"
    sub.mkdir(parents=True, exist_ok=True)
    # Short 0.14 s decaying tone so the tail doesn't extend much beyond the 2-bar 7/8 boundary (~3.281 s).
    hit = _write_tone_wav(sub / "pluck.wav", freq_hz=440.0, duration_sec=0.14, amplitude=0.85, decay_tau=0.05)

    # 2 bars of 7/8 = 7.0 quarter notes = 14 eighth notes = 672 ticks at PPQ 96.
    notes: list[dict[str, Any]] = []
    for step in range(14):
        notes.append({
            "channel": 0,
            "midi": 60 + (step % 7),
            "position_ticks": step * 48,
            "length_ticks": 36,
            "velocity": 0.9 if step % 7 == 0 else 0.72,
            "pan": -0.25 if step % 2 == 0 else 0.25,
            "color": step % 4,
            "fine_pitch": 125 if step % 2 == 0 else 115,
            "release": 80,
            "mod_x": 180,
            "mod_y": 96,
            "group": 1 + (step // 7),
        })

    flp = sub / "odd_7_8.flp"
    flp_builder.build_flp(
        flp,
        tempo=128.0,
        ppq=96,
        title="E2E 7/8 Multiformat",
        channels=[{"name": "Pluck", "kind": "sampler", "sample_path": str(hit), "mixer_track": 1}],
        patterns=[{"index": 1, "name": "SevenEight", "notes": notes}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        beats_per_bar=None,
        time_sig_num=7,
        time_sig_den=8,
        overwrite=True,
        dry_run=False,
    )

    # Verify the raw 24-byte ev 224 note record bytes carry fine_pitch/release/mod_x/mod_y/group.
    raw_flp = flp.read_bytes()
    ev224_payload = next(
        (bytes(pay) for key, pay, _ in flp_parser._iter_raw_events(memoryview(raw_flp)[22:]) if key == 224),
        b"",
    )
    if len(ev224_payload) != len(notes) * 24:
        raise AssertionError(f"Expected {len(notes) * 24} bytes in ev 224, got {len(ev224_payload)}")
    _tick, _flags, _ch, _length, _key, grp, fine, _u1, rel, _mch, _pan, _vel, modx, mody = struct.unpack_from(
        "<IHHIHHBBBBBBBB", ev224_payload, 0
    )
    for field, got, want in (
        ("fine_pitch", fine, 125),
        ("release", rel, 80),
        ("mod_x", modx, 180),
        ("mod_y", mody, 96),
        ("group", grp, 1),
    ):
        if got != want:
            raise AssertionError(f"24-byte note field {field} mismatch in ev 224: expected {want}, got {got}")
    inspected = flp_parser.inspect_flp(flp)
    pat_notes = inspected["patterns"][0]["notes"]

    out_base = sub / "render_7_8"
    res = fl_render.render(
        str(flp),
        output_path=str(out_base),
        formats=["wav", "mp3"],
        export_zip=True,
        analyze_loudness=True,
        timeout_sec=timeout_sec,
    )
    if not res.get("ok"):
        raise AssertionError(f"Multi-format + ZIP render failed: {res.get('error')} ({res.get('hint', '')})")

    wav_info = res["outputs"]["wav"]
    mp3_info = res["outputs"]["mp3"]
    wav_file = Path(wav_info["path"] if isinstance(wav_info, dict) else wav_info)
    mp3_file = Path(mp3_info["path"] if isinstance(mp3_info, dict) else mp3_info)
    zip_file = Path(res["zip_path"])
    for label, p in (("WAV", wav_file), ("MP3", mp3_file), ("ZIP", zip_file)):
        if not p.is_file() or p.stat().st_size == 0:
            raise AssertionError(f"Expected {label} output file missing or empty: {p}")
    if not zipfile.is_zipfile(zip_file):
        raise AssertionError(f"Exported ZIP is not a valid archive: {zip_file}")

    metrics = _measure_wav(wav_file)
    dur = metrics["duration_sec"]
    if not (3.0 <= dur <= 3.6):
        raise AssertionError(f"Expected 2 bars of 7/8 @ 128 BPM duration in 3.0..3.6 s, got {dur:.3f} s")

    loud = res.get("loudness") or {}
    if not loud.get("ok"):
        raise AssertionError(f"Loudness analysis failed: {loud.get('error')}")
    lufs = loud.get("integrated_lufs")
    if lufs is None or not math.isfinite(float(lufs)):
        raise AssertionError(f"Expected finite BS.1770 integrated_lufs, got {lufs!r}")

    return {
        "duration_sec": dur,
        "integrated_lufs": round(float(lufs), 2),
        "true_peak_dbtp": loud.get("true_peak_dbtp"),
        "wav_bytes": wav_file.stat().st_size,
        "mp3_bytes": mp3_file.stat().st_size,
        "zip_bytes": zip_file.stat().st_size,
        "note_count": len(pat_notes),
    }


def proof_surgical_duplicate_section(work_dir: Path, timeout_sec: float) -> dict[str, Any]:
    """Duplicate a 1-bar kick pattern to 2 bars via FlpTransactionManager and verify rendered duration doubles."""
    sub = work_dir / "surgical_duplicate_section"
    sub.mkdir(parents=True, exist_ok=True)
    kick = _write_kick_wav(sub / "kick.wav", duration_sec=0.18)

    kick_notes = [
        {"channel": 0, "midi": 60, "start_bar": step * 0.25, "length_bars": 0.125, "velocity": 0.95}
        for step in range(4)
    ]
    flp = sub / "kick_1bar.flp"
    flp_builder.build_flp(
        flp,
        tempo=120.0,
        ppq=96,
        title="E2E Surgical Duplicate",
        channels=[{"name": "Kick", "kind": "sampler", "sample_path": str(kick), "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Kick 1-Bar", "notes": kick_notes}],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 1.0}],
        overwrite=True,
        dry_run=False,
    )

    _, before_metrics = _render_wav(flp, sub / "before.wav", timeout_sec=timeout_sec)

    mgr = flp_transaction.FlpTransactionManager()
    tx = mgr.begin(flp, label="duplicate bar 1 to bar 2", beats_per_bar=4.0)
    mgr.queue(tx["tx_id"], "duplicate_section", start_bar=1.0, end_bar=2.0, dest_bar=2.0, repeats=1)
    preview = mgr.preview(tx["tx_id"])
    if not preview.get("ok"):
        raise AssertionError(f"Transaction preview failed: {preview}")
    commit = mgr.commit(tx["tx_id"], check_changed_fn=lambda: False)
    if not commit.get("ok"):
        raise AssertionError(f"Transaction commit failed: {commit}")

    _, after_metrics = _render_wav(flp, sub / "after.wav", timeout_sec=timeout_sec)
    before_dur = before_metrics["duration_sec"]
    after_dur = after_metrics["duration_sec"]

    if after_dur < 3.8:
        raise AssertionError(f"Expected duplicated 2-bar render >= 3.8 s at 120 BPM, got {after_dur:.3f} s")
    if after_dur < before_dur * 1.6:
        raise AssertionError(
            f"Expected rendered duration to roughly double: before={before_dur:.3f} s, after={after_dur:.3f} s"
        )
    if after_metrics["rms_dbfs"] <= -40.0:
        raise AssertionError(f"Expected audible duplicated render, got {after_metrics['rms_dbfs']} dBFS")

    return {
        "before_duration_sec": before_dur,
        "after_duration_sec": after_dur,
        "before_rms_dbfs": before_metrics["rms_dbfs"],
        "after_rms_dbfs": after_metrics["rms_dbfs"],
        "version_id": commit.get("version_id"),
    }


def proof_midi_to_flp_render(work_dir: Path, timeout_sec: float) -> dict[str, Any]:
    """Generate a Type 1 multitrack MIDI, compile via compile_midi_to_flp, and verify audible FL render."""
    sub = work_dir / "midi_to_flp_render"
    sub.mkdir(parents=True, exist_ok=True)
    mid_path = _write_multitrack_midi(sub / "multitrack.mid")
    flp_path = sub / "from_midi.flp"

    fst_src = _find_factory_3xosc_fst()
    used_patch_mine = False
    if fst_src is not None:
        preset_dir = sub / "presets" / "Generators" / "Synth classic"
        preset_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(fst_src, preset_dir / fst_src.name)
        db_path = sub / "patch_mine.sqlite3"
        idx_res = patch_mine.index_patches(roots=[sub / "presets"], db_path=db_path)
        if idx_res.get("indexed", 0) > 0:
            used_patch_mine = True

    env_patch: dict[str, str | None] = (
        {"FLMCP_PATCH_MINE_DB": str(sub / "patch_mine.sqlite3")} if used_patch_mine else {}
    )
    with _temp_env(**env_patch):
        compiled = midi_to_flp.compile_midi_to_flp(
            mid_path,
            flp_path,
            patch_mine_match=used_patch_mine,
            overwrite=True,
            dry_run=False,
        )
    if not compiled.get("ok"):
        raise AssertionError(f"compile_midi_to_flp failed: {compiled}")

    _, metrics = _render_wav(flp_path, sub / "from_midi.wav", timeout_sec=timeout_sec)
    if metrics["rms_dbfs"] <= -40.0:
        raise AssertionError(
            f"Expected audible MIDI-to-FLP render (> -40 dBFS), got {metrics['rms_dbfs']} dBFS "
            f"(used_patch_mine={used_patch_mine}, fst_found={fst_src is not None})"
        )
    return {
        "used_patch_mine": used_patch_mine,
        "factory_fst": str(fst_src) if fst_src else None,
        "channel_count": len(compiled["channels"]),
        "rms_dbfs": metrics["rms_dbfs"],
        "peak_dbfs": metrics["peak_dbfs"],
        "duration_sec": metrics["duration_sec"],
    }


def proof_song_arranger_preserves_audio(work_dir: Path, timeout_sec: float) -> dict[str, Any]:
    """Arrange a sketch FLP with a pattern + Lead Vox audio clip on track 5 and verify preservation + audible render."""
    sub = work_dir / "song_arranger_preserves_audio"
    sub.mkdir(parents=True, exist_ok=True)
    kick = _write_kick_wav(sub / "kick.wav", duration_sec=0.18)
    vox = _write_tone_wav(sub / "lead_vox.wav", freq_hz=523.25, duration_sec=4.0, amplitude=0.65)

    kick_notes = [
        {"channel": 0, "midi": 60, "start_bar": bar + step * 0.25, "length_bars": 0.125, "velocity": 0.92}
        for bar in range(2)
        for step in range(4)
    ]
    flp = sub / "sketch.flp"
    flp_builder.build_flp(
        flp,
        tempo=120.0,
        ppq=96,
        title="E2E Arranger Sketch",
        channels=[
            {"name": "Kick", "kind": "sampler", "sample_path": str(kick), "mixer_track": 1, "color": "orange"},
            {"name": "Lead Vox", "kind": "audio_clip", "sample_path": str(vox), "mixer_track": 2, "color": "pink"},
        ],
        patterns=[{"index": 1, "name": "Sketch Beat", "notes": kick_notes}],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0},
            {"channel": 1, "track": 5, "start_bar": 1.0, "length_bars": 2.0},
        ],
        track_names={"1": "Sketch Beat", "5": "Lead Vox"},
        overwrite=True,
        dry_run=False,
    )

    blueprint = {
        "source": "e2e_compact",
        "sections": [
            {
                "name": "Intro",
                "bars": 2,
                "density": 0.65,
                "energy_target": 0.55,
                "active_roles": ["kick", "vocal"],
                "transition_in": None,
                "filter_sweep": False,
            },
            {
                "name": "Drop",
                "bars": 2,
                "density": 1.0,
                "energy_target": 1.0,
                "active_roles": ["kick", "drums", "vocal"],
                "transition_in": "fill",
                "filter_sweep": False,
            },
        ],
    }
    arranged = song_arranger.arrange_song_from_blueprint(
        flp,
        blueprint=blueprint,
        include_fills=True,
        include_transitions=False,
        include_automation=True,
        assets_dir=sub / "assets",
        commit=True,
    )
    if not arranged.get("ok") or not arranged.get("committed"):
        raise AssertionError(f"arrange_song_from_blueprint did not commit cleanly: {arranged}")

    inspected = flp_parser.inspect_flp(flp)
    clips = inspected["arrangements"][0]["clips"]
    vox_clips = [c for c in clips if c.get("kind") == "channel" and c.get("channel") == 1 and c.get("track") == 5]
    if not vox_clips:
        raise AssertionError(f"Lead Vox audio clip did not survive on track 5 with kind=='channel': {clips}")

    arranged_pattern_clips = [c for c in clips if c.get("kind") == "pattern"]
    if not arranged_pattern_clips:
        raise AssertionError("Expected arranged pattern clips in committed FLP")
    min_arranged_track = min(int(c["track"]) for c in arranged_pattern_clips)
    if min_arranged_track <= 5:
        raise AssertionError(
            f"Expected arranged pattern lanes to offset past track 5, got min track {min_arranged_track}"
        )

    _, metrics = _render_wav(flp, sub / "arranged.wav", timeout_sec=timeout_sec)
    if metrics["rms_dbfs"] <= -35.0:
        raise AssertionError(f"Expected audible arranged FLP render (> -35 dBFS), got {metrics['rms_dbfs']} dBFS")
    return {
        "vox_clips_on_track_5": len(vox_clips),
        "arranged_pattern_clips": len(arranged_pattern_clips),
        "min_arranged_track": min_arranged_track,
        "rms_dbfs": metrics["rms_dbfs"],
        "peak_dbfs": metrics["peak_dbfs"],
        "duration_sec": metrics["duration_sec"],
    }


def proof_kit_builder_render(work_dir: Path, timeout_sec: float) -> dict[str, Any]:
    """Build a synthesized trap kit with commit=True and verify audible preview WAV and FL render."""
    if not _has_audio_extra():
        raise AssertionError('kit_builder_render requires the [audio] extra (numpy, scipy, soundfile)')

    sub = work_dir / "kit_builder_render"
    sub.mkdir(parents=True, exist_ok=True)
    flp = sub / "trap_kit.flp"
    # Fresh project with no playlist placements starts in Pattern mode with Pattern 1 active.
    flp_builder.build_flp(flp, tempo=140.0, ppq=96, title="E2E Trap Kit", overwrite=True, dry_run=False)

    res = kit_builder.build_kit(
        style="trap",
        key="F minor",
        bpm=140.0,
        project_path=flp,
        output_dir=sub / "kit_wavs",
        prefer_local_samples=False,
        synthesize_missing=True,
        use_patch_mine=False,
        preview_wav=True,
        commit=True,
        tx_manager=flp_transaction.FlpTransactionManager(),
        check_changed_fn=lambda: False,
    )
    if not res.get("ok"):
        raise AssertionError(f"kit_builder.build_kit failed: {res}")
    tx = res.get("transaction") or {}
    if not tx.get("committed"):
        raise AssertionError(f"kit_builder transaction did not commit: {tx}")

    prev = res.get("preview") or {}
    prev_path = Path(str(prev.get("path") or ""))
    if not prev_path.is_file() or prev_path.stat().st_size <= 44:
        raise AssertionError(f"Kit preview WAV missing or empty: {prev_path}")
    prev_metrics = _measure_wav(prev_path)
    if prev_metrics["rms_dbfs"] <= -40.0:
        raise AssertionError(f"Expected audible kit preview WAV (> -40 dBFS), got {prev_metrics['rms_dbfs']} dBFS")

    _, fl_metrics = _render_wav(flp, sub / "trap_kit_render.wav", timeout_sec=timeout_sec)
    if fl_metrics["rms_dbfs"] <= -35.0:
        raise AssertionError(f"Expected audible committed kit FL render (> -35 dBFS), got {fl_metrics['rms_dbfs']} dBFS")

    return {
        "filled_slots": res.get("filled"),
        "preview_rms_dbfs": prev_metrics["rms_dbfs"],
        "preview_duration_sec": prev_metrics["duration_sec"],
        "render_rms_dbfs": fl_metrics["rms_dbfs"],
        "render_peak_dbfs": fl_metrics["peak_dbfs"],
        "render_duration_sec": fl_metrics["duration_sec"],
    }


# ---------------------------------------------------------------------------
# Proof registry & runner
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SmokeProof:
    name: str
    description: str
    fn: Callable[[Path, float], dict[str, Any]]


PROOFS: tuple[SmokeProof, ...] = (
    SmokeProof(
        "ev227_ev230_automation",
        "ev 227 mixer volume automation link (0.8 loud, 0.0 silent) and ev 230 '1-Input' inversion",
        proof_ev227_ev230_automation,
    ),
    SmokeProof(
        "ev235_ev225_routing",
        "ev 235/225 mixer bus routing (1 -> Bus 5 (0.8) -> Master) vs silent sidechain (0.0)",
        proof_ev235_ev225_routing,
    ),
    SmokeProof(
        "odd_meter_multiformat_zip_loudness",
        "2 bars of 7/8 @ 128 BPM, 24-byte note fields, WAV+MP3+ZIP export and finite BS.1770 LUFS",
        proof_odd_meter_multiformat_zip_loudness,
    ),
    SmokeProof(
        "surgical_duplicate_section",
        "FlpTransactionManager surgical duplicate_section doubles rendered duration (>= 3.8 s @ 120 BPM)",
        proof_surgical_duplicate_section,
    ),
    SmokeProof(
        "midi_to_flp_render",
        "Type 1 multitrack SMF -> compile_midi_to_flp -> audible FL Studio render",
        proof_midi_to_flp_render,
    ),
    SmokeProof(
        "song_arranger_preserves_audio",
        "arrange_song_from_blueprint preserves Lead Vox audio clip on track 5, offsets lanes, renders audibly",
        proof_song_arranger_preserves_audio,
    ),
    SmokeProof(
        "kit_builder_render",
        "kit_builder trap kit preview WAV (> -40 dBFS) and committed .flp FL render (> -35 dBFS)",
        proof_kit_builder_render,
    ),
)

PROOF_BY_NAME: dict[str, SmokeProof] = {p.name: p for p in PROOFS}


def _select_proofs(only_args: list[str] | None) -> list[SmokeProof]:
    if not only_args:
        return list(PROOFS)
    requested: list[str] = []
    for raw in only_args:
        for item in raw.split(","):
            name = item.strip()
            if name and name not in requested:
                requested.append(name)
    unknown = [name for name in requested if name not in PROOF_BY_NAME]
    if unknown:
        valid = ", ".join(p.name for p in PROOFS)
        raise ValueError(f"Unknown proof(s): {', '.join(unknown)}. Valid proofs: {valid}")
    return [PROOF_BY_NAME[name] for name in requested]


def _check_fl_ready() -> tuple[Path | None, str | None]:
    binary = fl_render.executable()
    if binary is None:
        return None, (
            "FL Studio executable not found (FL64.exe on Windows or OsxFL on macOS). "
            "Set FLMCP_FL_BINARY to point at FL Studio."
        )
    running = cli.fl_instance_count()
    if running > 0:
        return binary, (
            f"Interactive FL Studio is currently running ({running} instance(s)). "
            "Close FL Studio before running the CLI behavioral E2E suite."
        )
    return binary, None


def run_suite(
    *,
    only: list[str] | None = None,
    keep_temp: bool = False,
    json_output: bool = False,
    timeout_sec: float = DEFAULT_RENDER_TIMEOUT_SEC,
) -> tuple[int, dict[str, Any]]:
    selected = _select_proofs(only)
    binary, blocker = _check_fl_ready()
    if blocker is not None:
        report: dict[str, Any] = {
            "ok": False,
            "skipped": True,
            "exit_code": 2,
            "fl_binary": str(binary) if binary else None,
            "error": blocker,
            "results": [],
        }
        return 2, report

    started = time.monotonic()
    temp_ctx: contextlib.AbstractContextManager[str]
    kept_path: str | None = None
    if keep_temp:
        kept_path = tempfile.mkdtemp(prefix="flmcp-smoke-e2e-")
        temp_ctx = contextlib.nullcontext(kept_path)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="flmcp-smoke-e2e-")

    results: list[dict[str, Any]] = []
    passed = 0
    failed = 0
    with temp_ctx as tmp_dir_str:
        work_dir = Path(tmp_dir_str)
        if not json_output:
            print(f"FL Studio E2E behavioral suite ({binary})", flush=True)
            if keep_temp:
                print(f"Working directory (kept): {work_dir}", flush=True)
        for proof in selected:
            t0 = time.monotonic()
            try:
                details = proof.fn(work_dir, timeout_sec)
                elapsed = round(time.monotonic() - t0, 2)
                results.append({
                    "name": proof.name,
                    "ok": True,
                    "elapsed_sec": elapsed,
                    "details": details,
                })
                passed += 1
                if not json_output:
                    print(f"PASS  {proof.name:36} ({elapsed:5.2f} s)", flush=True)
            except Exception as exc:  # noqa: BLE001
                elapsed = round(time.monotonic() - t0, 2)
                err_msg = f"{type(exc).__name__}: {exc}"
                results.append({
                    "name": proof.name,
                    "ok": False,
                    "elapsed_sec": elapsed,
                    "error": err_msg,
                    "traceback": traceback.format_exc(),
                })
                failed += 1
                if not json_output:
                    print(f"FAIL  {proof.name:36} ({elapsed:5.2f} s)  {err_msg}", flush=True)

    total_sec = round(time.monotonic() - started, 2)
    exit_code = 1 if failed else 0
    report = {
        "ok": failed == 0,
        "exit_code": exit_code,
        "fl_binary": str(binary),
        "platform": sys.platform,
        "total": len(selected),
        "passed": passed,
        "failed": failed,
        "elapsed_sec": total_sec,
        "temp_dir": kept_path,
        "results": results,
    }
    if not json_output:
        print(f"\n{passed}/{len(selected)} passed, {failed} failed in {total_sec:.1f} s", flush=True)
        if kept_path:
            print(f"Artifacts kept at: {kept_path}", flush=True)
    return exit_code, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON summary on stdout.")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary .flp/.wav artifacts on disk.")
    parser.add_argument(
        "--only",
        action="append",
        metavar="PROOF",
        help="Run only the named proof(s) (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_RENDER_TIMEOUT_SEC,
        help=f"Per-render timeout in seconds (default {DEFAULT_RENDER_TIMEOUT_SEC:g}).",
    )
    parser.add_argument("--list", action="store_true", help="List available proofs and exit 0.")
    args = parser.parse_args(argv)

    if args.list:
        if args.json:
            print(json.dumps([{"name": p.name, "description": p.description} for p in PROOFS], indent=2))
        else:
            for p in PROOFS:
                print(f"  {p.name:36} {p.description}")
        return 0

    logging.disable(logging.WARNING)
    try:
        code, report = run_suite(
            only=args.only,
            keep_temp=args.keep_temp,
            json_output=args.json,
            timeout_sec=args.timeout,
        )
    except ValueError as exc:
        if args.json:
            print(json.dumps({"ok": False, "exit_code": 1, "error": str(exc)}, indent=2))
        else:
            print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    elif code == 2:
        print(f"SKIP: {report['error']}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
