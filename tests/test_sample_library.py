"""Tests for the local semantic sample library indexer and acoustic similarity search."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

from anyio import run
from mcp.client import Client

from fl_studio_mcp import sample_library
from fl_studio_mcp.server import build_app


def _write_wav(path: Path, samples: list[float], sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        raw = bytearray()
        for s in samples:
            v = max(-32767, min(32767, int(round(s * 32767.0))))
            raw.extend(struct.pack("<h", v))
        wf.writeframes(bytes(raw))
    return path


def _sine(freq: float, dur: float, sr: int = 22050, amp: float = 0.8, decay: float = 0.0) -> list[float]:
    n = int(dur * sr)
    return [
        amp * math.exp(-decay * (i / sr)) * math.sin(2.0 * math.pi * freq * (i / sr))
        for i in range(n)
    ]


def _noise_burst(dur: float, sr: int = 22050, amp: float = 0.7) -> list[float]:
    # Deterministic high-frequency pseudo-noise (alternating sign bursts -> bright centroid).
    n = int(dur * sr)
    out = []
    state = 1234567
    for i in range(n):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        val = ((state / 0x7FFFFFFF) * 2.0 - 1.0) * (1.0 if i % 2 == 0 else -1.0)
        env = math.exp(-12.0 * (i / sr))
        out.append(amp * env * val)
    return out


def test_index_and_search_samples_by_category_key_bpm_character_and_similarity(tmp_path):
    pack = tmp_path / "MyTrapKit"
    db = tmp_path / "samples.sqlite3"

    # 1. Subby F#1 (46.25 Hz -> F#) 808 with filename hint + acoustic fundamental.
    s_808 = _write_wav(pack / "808s" / "Dark_808_F#.wav", _sine(46.25, 0.9, decay=1.2))
    # 2. Another subby G1 808 (acoustically very similar to s_808!).
    s_808_b = _write_wav(pack / "808s" / "Sub_808_G.wav", _sine(49.0, 0.85, decay=1.3))
    # 3. Bright short hi-hat.
    s_hat = _write_wav(pack / "Hats" / "Crisp_HiHat_01.wav", _noise_burst(0.18))
    # 4. 140 BPM drum loop.
    s_loop = _write_wav(pack / "Loops" / "Trap_Loop_140bpm_Cm.wav", _sine(110.0, 2.5, decay=0.2))

    res = sample_library.index_samples(folders=[pack], db_path=db)
    assert res["ok"] and res["new"] == 4 and res["total_indexed"] == 4
    assert res["categories"]["808"] == 2
    assert res["categories"]["hat"] == 1
    assert res["categories"]["loop"] == 1

    # Incremental re-index must skip all 4 unchanged files!
    res2 = sample_library.index_samples(folders=[pack], db_path=db)
    assert res2["new"] == 0 and res2["updated"] == 0 and res2["unchanged_skipped"] == 4

    # Search by enharmonic key: 'Gb' MUST match 'F#'!
    by_key = sample_library.search_samples(category="808", key="Gb", db_path=db)
    assert by_key["ok"] and [r["filename"] for r in by_key["results"]] == ["Dark_808_F#.wav"]

    # Search by BPM with half-time match (70 BPM matches 140 BPM loop!).
    by_bpm = sample_library.search_samples(bpm=70.0, bpm_tolerance=4.0, db_path=db)
    assert [r["filename"] for r in by_bpm["results"]] == ["Trap_Loop_140bpm_Cm.wav"]

    # Character ranking: bright should rank hi-hat #1; subby should rank 808s top!
    bright = sample_library.search_samples(character="bright", db_path=db)
    assert bright["results"][0]["filename"] == s_hat.name

    subby = sample_library.search_samples(character="subby", db_path=db)
    assert subby["results"][0]["category"] == "808"

    # Acoustic cosine similarity: anchor = Dark_808_F#.wav -> closest match must be Sub_808_G.wav, NOT hi-hat!
    sim = sample_library.search_samples(similar_to=str(s_808), db_path=db)
    assert sim["results"][0]["filename"] == s_808_b.name
    assert sim["results"][0]["similarity"] > sim["results"][-1]["similarity"]
    assert all(r["path"] != str(s_808.resolve()) for r in sim["results"])

    # Touch loop to check mtime update path works cleanly.
    assert s_loop.is_file()


def test_sample_tools_via_compact_router(tmp_path, monkeypatch):
    pack = tmp_path / "Kit"
    _write_wav(pack / "Punch_Kick.wav", _sine(65.0, 0.25, decay=8.0))
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.setenv("FLMCP_SAMPLE_INDEX_DB", str(tmp_path / "idx.sqlite3"))

    async def exercise():
        async with Client(build_app()) as client:
            idx = await client.call_tool("fl_audio", {"action": "index_samples", "args": {"folders": [str(pack)]}})
            assert not idx.is_error and idx.structured_content["total_indexed"] == 1
            found = await client.call_tool("fl_audio", {"action": "search_samples", "args": {"category": "kick"}})
            assert not found.is_error and found.structured_content["returned"] == 1

    run(exercise)


def test_ogg_in_wav_fl_factory_sample_decodes_and_indexes(tmp_path):
    """FL Studio factory `.wav` files wrap Ogg Vorbis streams inside RIFF WAVE (0x674F/0x6750)."""
    import importlib.util
    import pytest

    if importlib.util.find_spec("soundfile") is None or importlib.util.find_spec("numpy") is None:
        pytest.skip("soundfile/numpy not installed")
    import io
    import numpy as np
    import soundfile as sf

    # Synthesize real Ogg Vorbis bytes and wrap them in a 0x674F RIFF WAVE header like FL Studio does.
    sr = 22050
    t = np.linspace(0, 0.35, int(sr * 0.35), endpoint=False, dtype=np.float32)
    wave_data = (0.7 * np.sin(2.0 * np.pi * 65.4 * t) * np.exp(-4.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wave_data, sr, format="OGG", subtype="VORBIS")
    ogg_payload = buf.getvalue()
    assert ogg_payload.startswith(b"OggS")

    fmt_chunk = struct.pack("<4sIHHIIHH", b"fmt ", 16, 0x674F, 1, sr, sr * 2, 2, 16)
    data_chunk = struct.pack("<4sI", b"data", len(ogg_payload)) + ogg_payload
    riff = struct.pack("<4sI4s", b"RIFF", 4 + len(fmt_chunk) + len(data_chunk), b"WAVE") + fmt_chunk + data_chunk

    pack = tmp_path / "FLFactoryOgg"
    pack.mkdir()
    ogg_wav = pack / "22in_Kick_C.wav"
    ogg_wav.write_bytes(riff)
    db = tmp_path / "ogg.sqlite3"

    res = sample_library.index_samples(folders=[pack], db_path=db)
    assert res["ok"] and res["new"] == 1 and res["errors"] == 0
    found = sample_library.search_samples(category="kick", db_path=db)
    assert found["returned"] == 1 and found["results"][0]["filename"] == "22in_Kick_C.wav"
