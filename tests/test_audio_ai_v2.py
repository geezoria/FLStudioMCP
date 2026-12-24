"""Tests for Neural Audio Intelligence 2.0 (v2.0.0 Pillar 3):
- AI Crate Digger 2.0 (40-D fingerprint, v1->v2 SQLite migration, acoustic-semantic ontology, CLAP hooks)
- Stem Transcription Engine (bass YIN + slides, stereo-safe harmonic chords + melody, micro-timing groove)
- Stem Separation BS-Roformer backend & full multi-stem Audio->MIDI->FLP remix pipeline
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import compose_context, flp_parser, sample_library, stem_separation, stem_transcription

HAS_AUDIO_DSP = all(importlib.util.find_spec(p) is not None for p in ("numpy", "scipy", "soundfile"))
needs_dsp = pytest.mark.skipif(not HAS_AUDIO_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")


def _write_mono_wav(path: Path, samples: Any, sr: int = 22050) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytearray()
    for s in samples:
        v = max(-32767, min(32767, int(round(float(s) * 32767.0))))
        raw.extend(struct.pack("<h", v))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(raw))
    return path


def _write_stereo_wav(path: Path, left: Any, right: Any, sr: int = 22050) -> Path:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    stereo = np.clip(np.stack([left, right], axis=1), -1.0, 1.0)
    interleaved = np.round(stereo * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(interleaved.tobytes())
    return path


# ---------------------------------------------------------------------------
# 1. Lazy Import Discipline
# ---------------------------------------------------------------------------


def test_v2_audio_modules_import_lazily():
    code = (
        "import sys; "
        "import fl_studio_mcp.sample_library as sl; "
        "import fl_studio_mcp.stem_transcription; "
        "import fl_studio_mcp.stem_separation as ss; "
        "sl.detect_clap_capabilities(); "
        "heavy = [m for m in ('numpy','scipy','soundfile','librosa','onnxruntime',"
        "'torch','transformers','audio_separator','demucs','basic_pitch') if m in sys.modules]; "
        "assert not heavy, f'eager heavy imports: {heavy}'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


# ---------------------------------------------------------------------------
# 2. Crate Digger 2.0 (40-D Fingerprint, Migration, Semantic Search, CLAP)
# ---------------------------------------------------------------------------


def test_detect_clap_capabilities_shape():
    caps = sample_library.detect_clap_capabilities()
    assert isinstance(caps["onnxruntime_available"], bool)
    assert isinstance(caps["transformers_available"], bool)
    assert isinstance(caps["torch_available"], bool)
    assert caps["recommended_backend"] in {"onnx", "transformers", "acoustic_40d"}


def test_40d_fingerprint_both_numpy_and_pure_stdlib(tmp_path, monkeypatch):
    sr = 22050
    n = int(sr * 0.5)
    sig = [0.75 * math.exp(-3.0 * i / sr) * math.sin(2.0 * math.pi * 55.0 * i / sr) for i in range(n)]
    wav = _write_mono_wav(tmp_path / "S001.wav", sig, sr=sr)

    feat_auto = sample_library._extract_features(wav)
    assert len(feat_auto["feature_vec"]) == 8
    assert len(feat_auto["feature_vec_v2"]) == sample_library.FEATURE_VEC_V2_DIM == 40
    norm_v2 = math.sqrt(sum(v * v for v in feat_auto["feature_vec_v2"]))
    assert abs(norm_v2 - 1.0) < 1e-3
    assert feat_auto["rolloff_hz"] > 0.0
    assert 0.0 <= feat_auto["flatness"] <= 1.0
    assert 0.0 <= feat_auto["zcr"] <= 1.0
    assert feat_auto["decay_ms"] > 0.0

    # Force pure-stdlib WAV decoder path and verify identical contract without numpy/soundfile.
    orig_read = sample_library._read_wav_mono_stdlib
    monkeypatch.setattr(
        sample_library,
        "_load_audio_mono",
        lambda p, max_seconds=12.0: (*orig_read(p, max_seconds=max_seconds), False),
    )
    feat_std = sample_library._extract_features(wav)
    assert len(feat_std["feature_vec_v2"]) == 40
    assert abs(math.sqrt(sum(v * v for v in feat_std["feature_vec_v2"])) - 1.0) < 1e-3
    assert feat_std["rolloff_hz"] > 0.0
    assert feat_std["decay_ms"] > 0.0


def test_v1_sqlite_schema_migrates_safely_and_reads_unmigrated(tmp_path):
    pack = tmp_path / "LegacyPack"
    sr = 22050
    s1 = _write_mono_wav(
        pack / "S001.wav",
        [0.8 * math.exp(-1.5 * i / sr) * math.sin(2 * math.pi * 49.0 * i / sr) for i in range(int(sr * 1.1))],
        sr=sr,
    )
    s2 = _write_mono_wav(
        pack / "S002.wav",
        [0.7 * math.exp(-14.0 * i / sr) * (1.0 if i % 2 == 0 else -1.0) for i in range(int(sr * 0.15))],
        sr=sr,
    )

    # Manually create a legacy v1 SQLite database WITHOUT v2 columns or clap_embeddings table.
    db = tmp_path / "v1_legacy.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE samples (
            path TEXT PRIMARY KEY,
            mtime_ns INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL,
            filename TEXT NOT NULL,
            folder TEXT NOT NULL,
            category TEXT NOT NULL,
            duration_sec REAL NOT NULL,
            sample_rate INTEGER NOT NULL,
            channels INTEGER NOT NULL,
            rms_dbfs REAL NOT NULL,
            peak_dbfs REAL NOT NULL,
            crest_db REAL NOT NULL,
            centroid_hz REAL NOT NULL,
            sub_ratio REAL NOT NULL,
            low_mid_ratio REAL NOT NULL,
            mid_ratio REAL NOT NULL,
            high_ratio REAL NOT NULL,
            attack_ms REAL NOT NULL,
            tonality REAL NOT NULL,
            root_note TEXT,
            root_midi INTEGER,
            key_scale TEXT,
            bpm REAL,
            feature_vec TEXT NOT NULL
        )
        """
    )
    for p, cat, dur, cent, sub, hi, ton in (
        (s1, "808", 1.1, 55.0, 0.95, 0.01, 0.95),
        (s2, "hat", 0.15, 7800.0, 0.01, 0.96, 0.10),
    ):
        st = p.stat()
        conn.execute(
            """
            INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                str(p.resolve()), st.st_mtime_ns, st.st_size, p.name, p.parent.name, cat,
                dur, sr, 1, -12.0, -2.0, 10.0, cent, sub, 0.02, 0.02, hi, 5.0, ton,
                "G" if cat == "808" else None, 43 if cat == "808" else None, None, None,
                json.dumps([0.35] * 8),
            ),
        )
    conn.commit()
    conn.close()

    # 1. Read-only search against unmigrated v1 DB must work seamlessly!
    ro_res = sample_library.search_samples(query="deep subby 808", limit=2, db_path=db)
    assert ro_res["ok"] is True
    assert ro_res["results"][0]["filename"] == "S001.wav"

    ro_sim = sample_library.search_samples(similar_to=str(s1), limit=2, db_path=db)
    assert ro_sim["ok"] is True and ro_sim["returned"] == 1

    # 2. Opening via index_samples safely migrates v1 -> v2 and backfills 40-D feature_vec_v2!
    mig = sample_library.index_samples(folders=[pack], db_path=db)
    assert mig["ok"] is True and mig["updated"] == 2 and mig["total_indexed"] == 2

    conn2 = sqlite3.connect(str(db))
    cols = {r[1] for r in conn2.execute("PRAGMA table_info(samples)")}
    tables = {r[0] for r in conn2.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    v2_rows = [json.loads(r[0]) for r in conn2.execute("SELECT feature_vec_v2 FROM samples")]
    conn2.close()
    assert {"feature_vec_v2", "rolloff_hz", "flatness", "zcr", "decay_ms"} <= cols
    assert "clap_embeddings" in tables
    assert all(len(v) == 40 for v in v2_rows)

    # 3. Subsequent re-index skips all unchanged migrated rows.
    mig2 = sample_library.index_samples(folders=[pack], db_path=db)
    assert mig2["new"] == 0 and mig2["updated"] == 0 and mig2["unchanged_skipped"] == 2


@needs_dsp
@pytest.mark.timing
def test_opaque_semantic_search_accuracy_and_literal_priority(tmp_path):
    from fl_studio_mcp import bench_suite

    pack = tmp_path / "OpaquePack"
    pack.mkdir()
    records = bench_suite._build_opaque_sample_corpus(pack, sr=22050)
    label_by_name = {r["filename"]: r["label"] for r in records}
    db = tmp_path / "opaque.sqlite"
    idx = sample_library.index_samples(folders=[pack], db_path=db)
    assert idx["ok"] is True and idx["total_indexed"] == 36

    # Literal mode on opaque names returns 0 matches; auto/acoustic returns >= 0.85 Recall@5 & >= 0.90 MRR.
    lit_res = sample_library.search_samples(query="dusty vintage snare", semantic_mode="literal", db_path=db)
    assert lit_res["returned"] == 0

    queries = [
        ("deep subby 808", "deep_808"),
        ("punchy dry kick", "punchy_kick"),
        ("bright crispy hihat", "crispy_hihat"),
        ("dusty vintage snare", "dusty_snare"),
        ("dark lush ambient pad", "dark_pad"),
        ("bright tonal synth lead", "bright_lead"),
    ]
    recalls = []
    mrrs = []
    for q_text, expected in queries:
        t0 = time.perf_counter()
        res = sample_library.search_samples(query=q_text, limit=5, db_path=db)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 25.0
        hits = res["results"]
        rels = [1 if label_by_name[h["filename"]] == expected else 0 for h in hits]
        recalls.append(sum(rels) / 5.0)
        mrrs.append(next((1.0 / r for r, rel in enumerate(rels, 1) if rel), 0.0))
    assert sum(recalls) / len(recalls) >= 0.85
    assert sum(mrrs) / len(mrrs) >= 0.90

    # Named pack literal priority: searching "roland kick" prioritizes Roland_Kick over opaque files.
    sr = 22050
    _write_mono_wav(
        pack / "Roland_TR909_Kick.wav",
        [0.85 * math.exp(-15 * i / sr) * math.sin(2 * math.pi * (52 + 120 * math.exp(-40 * i / sr)) * i / sr) for i in range(int(sr * 0.3))],
        sr=sr,
    )
    sample_library.index_samples(folders=[pack], db_path=db)
    pack_res = sample_library.search_samples(query="roland kick", limit=3, db_path=db)
    assert pack_res["results"][0]["filename"] == "Roland_TR909_Kick.wav"


def test_clap_provider_hook_indexing_and_search(tmp_path):
    pack = tmp_path / "ClapPack"
    sr = 22050
    p_a = _write_mono_wav(pack / "S001.wav", [0.6 * math.sin(2 * math.pi * 55 * i / sr) for i in range(4410)], sr=sr)
    p_b = _write_mono_wav(pack / "S002.wav", [0.6 * math.sin(2 * math.pi * 440 * i / sr) for i in range(4410)], sr=sr)
    db = tmp_path / "clap.sqlite"

    class FakeClapProvider:
        model_name = "mock-clap-v1"
        backend_name = "mock_clap"

        def embed_audio(self, path: Path) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0] if path.name == "S001.wav" else [0.0, 1.0, 0.0, 0.0]

        def embed_text(self, text: str) -> list[float]:
            return [0.0, 1.0, 0.0, 0.0] if "dreamy" in text.lower() else [1.0, 0.0, 0.0, 0.0]

    provider = FakeClapProvider()
    idx = sample_library.index_samples(folders=[pack], db_path=db, compute_clap=True, clap_provider=provider)
    assert idx["ok"] is True and idx["clap_indexed"] == 2 and idx["clap_backend"] == "mock_clap"

    # CLAP text embedding should rank S002.wav #1 for "dreamy" even though S002 has no literal match.
    res = sample_library.search_samples(
        query="dreamy celestial shimmer",
        semantic_mode="clap",
        clap_provider=provider,
        db_path=db,
    )
    assert res["ok"] is True
    assert res["search_mode"] == "clap"
    assert res["results"][0]["filename"] == "S002.wav"
    assert res["results"][0]["clap_similarity"] > 0.99

    # Graceful fallback when compute_clap=True with no runtime installed.
    db2 = tmp_path / "fallback.sqlite"
    fb = sample_library.index_samples(folders=[pack], db_path=db2, compute_clap=True, clap_backend="none")
    assert fb["ok"] is True and fb["clap_indexed"] == 0 and fb["clap_backend"] == "acoustic_40d"
    assert p_a.is_file() and p_b.is_file()


# ---------------------------------------------------------------------------
# 3. Stem Transcription Engine (Bass + Slides, Chords + Melody, Groove)
# ---------------------------------------------------------------------------


@needs_dsp
def test_transcribe_bass_stem_notes_and_808_pitch_glide_slides(tmp_path):
    import numpy as np

    sr = 22050
    # 1. Clean 4-note bassline (C2=36, G2=43, F2=41, D#2=39) at 120 BPM (1 bar = 2 s).
    dur = 8.0
    n = int(sr * dur)
    sig = np.zeros(n, dtype=np.float64)
    gt = [(0.0, 36), (2.0, 43), (4.0, 41), (6.0, 39)]
    for t0, m in gt:
        i0, i1 = int(t0 * sr), min(n, int((t0 + 1.8) * sr))
        t = np.arange(i1 - i0) / sr
        f0 = 440.0 * 2.0 ** ((m - 69) / 12.0)
        env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (t[-1] - t + 1e-4) / 0.06)
        sig[i0:i1] += 0.7 * (np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(4 * np.pi * f0 * t)) * env

    bass_wav = _write_mono_wav(tmp_path / "bass.wav", sig, sr=sr)
    tx = stem_transcription.transcribe_bass_stem(bass_wav, bpm=120.0, include_slides=True)
    assert tx["ok"] is True
    assert tx["note_count"] == 4
    assert tx["slide_count"] == 0
    assert [n_item["midi"] for n_item in tx["notes"]] == [36, 43, 41, 39]
    assert tx["key_hint"] is not None

    # 2. Gliding 808: holds C2 (36) for 0.65 s, glides smoothly up +7 st to G2 (43) over 0.25 s, holds 0.55 s.
    dur_g = 1.6
    ng = int(sr * dur_g)
    tg = np.arange(ng) / sr
    midi_curve = np.where(
        tg < 0.65,
        36.0,
        np.where(tg < 0.90, 36.0 + 7.0 * ((tg - 0.65) / 0.25), 43.0),
    )
    freq_curve = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr
    env_g = np.minimum(1.0, tg / 0.015) * np.minimum(1.0, (dur_g - tg) / 0.08)
    glide_sig = 0.75 * (np.sin(phase) + 0.2 * np.sin(2.0 * phase)) * env_g
    glide_wav = _write_mono_wav(tmp_path / "glide_808.wav", glide_sig, sr=sr)

    tx_slide = stem_transcription.transcribe_bass_stem(glide_wav, bpm=120.0, include_slides=True)
    assert tx_slide["ok"] is True
    carriers = [x for x in tx_slide["notes"] if not x.get("slide")]
    slides = [x for x in tx_slide["notes"] if x.get("slide")]
    assert len(carriers) >= 1 and abs(carriers[0]["midi"] - 36) <= 1
    assert len(slides) >= 1 and abs(slides[0]["midi"] - 43) <= 1
    assert slides[0]["time_bars"] > carriers[0]["time_bars"]

    # include_slides=False suppresses slide notes cleanly.
    tx_noslide = stem_transcription.transcribe_bass_stem(glide_wav, bpm=120.0, include_slides=False)
    assert tx_noslide["slide_count"] == 0
    assert all(not x.get("slide") for x in tx_noslide["notes"])

    # 3. Silent clip returns empty notes cleanly without crashing.
    silent_wav = _write_mono_wav(tmp_path / "silent.wav", np.zeros(sr), sr=sr)
    tx_sil = stem_transcription.transcribe_bass_stem(silent_wav, bpm=120.0)
    assert tx_sil["ok"] is True and tx_sil["notes"] == [] and tx_sil["note_count"] == 0


@needs_dsp
def test_transcribe_harmonic_stem_stereo_chords_melody_and_mono_rejection(tmp_path):
    import numpy as np

    sr = 22050
    dur = 8.0  # 4 bars @ 120 BPM
    n = int(sr * dur)
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # Bar 1-2: C minor (C4, Eb4, G4) phase-inverted stereo pad; Bar 3-4: G major (G4, B4, D5)
    prog = [
        (0.0, 4.0, (60, 63, 67)),
        (4.0, 8.0, (67, 71, 74)),
    ]
    for t0, t1, midis in prog:
        i0, i1 = int(t0 * sr), int(t1 * sr)
        t = np.arange(i1 - i0) / sr
        for m in midis:
            f0 = 440.0 * 2.0 ** ((m - 69) / 12.0)
            tone = 0.20 * np.sin(2 * np.pi * f0 * t)
            left[i0:i1] += tone
            right[i0:i1] -= tone  # 180-deg out of phase across L/R (mono sum = 0!)

    chords_wav = _write_stereo_wav(tmp_path / "wide_chords.wav", left, right, sr=sr)
    htx = stem_transcription.transcribe_harmonic_stem(chords_wav, bpm=120.0, extract_melody=True)
    assert htx["ok"] is True
    assert len(htx["chords"]) == 2
    assert htx["chords"][0]["root"] == "C" and htx["chords"][0]["quality"] == "minor"
    assert htx["chords"][0]["start_bar"] == 0.0 and htx["chords"][0]["end_bar"] == 2.0
    assert htx["chords"][1]["root"] == "G" and htx["chords"][1]["quality"] == "major"
    assert htx["chords"][1]["start_bar"] == 2.0 and htx["chords"][1]["end_bar"] == 4.0
    assert htx["progression_summary"] == "Cm | G"
    assert len(htx["chord_notes"]) == 6
    assert len(htx["melody_notes"]) >= 2

    # Monophonic single sine tone must NOT hallucinate chords.
    t_mono = np.arange(sr * 2) / sr
    mono_tone = _write_mono_wav(tmp_path / "single_sine.wav", 0.5 * np.sin(2 * np.pi * 330.0 * t_mono), sr=sr)
    htx_mono = stem_transcription.transcribe_harmonic_stem(mono_tone, bpm=120.0, extract_melody=False)
    assert htx_mono["ok"] is True
    assert htx_mono["chords"] == []
    assert htx_mono["melody_notes"] == []


@needs_dsp
def test_extract_audio_groove_swing_and_transfer_groove_compatibility(tmp_path):
    import numpy as np

    sr = 22050
    bpm = 120.0
    step_sec = (4.0 * 60.0 / bpm) / 16.0  # 0.125 s per 16th

    def _make_drum_loop(swing_frac: float, bars: int = 2) -> Path:
        n = int(sr * bars * 4.0 * 60.0 / bpm)
        sig = np.zeros(n, dtype=np.float64)
        rng = np.random.default_rng(11)
        hit_len = int(0.025 * sr)
        t_h = np.arange(hit_len) / sr
        burst = np.exp(-t_h * 110.0) * rng.normal(0.0, 1.0, hit_len)
        burst /= float(np.max(np.abs(burst))) + 1e-9
        for b in range(bars):
            for step in range(16):
                # Emphasize even steps louder than odd steps, delay odd steps by `swing_frac` of a 16th.
                t_hit = (b * 16 + step + (swing_frac if step % 2 == 1 else 0.0)) * step_sec
                amp = 0.88 if step % 2 == 0 else 0.55
                i0 = int(round(t_hit * sr))
                ln = min(hit_len, n - i0)
                if ln > 0:
                    sig[i0 : i0 + ln] += amp * burst[:ln]
        return _write_mono_wav(tmp_path / f"groove_{int(swing_frac * 100)}.wav", sig, sr=sr)

    straight_wav = _make_drum_loop(0.0)
    swung_wav = _make_drum_loop(1.0 / 3.0)  # classic 66.7% triplet swing

    g_straight = stem_transcription.extract_audio_groove(straight_wav, bpm=bpm)
    assert g_straight["ok"] is True
    assert 48.0 <= g_straight["swing_pct"] <= 52.0
    assert g_straight["onset_count"] >= 28

    g_swung = stem_transcription.extract_audio_groove(swung_wav, bpm=bpm)
    assert g_swung["ok"] is True
    assert 62.0 <= g_swung["swing_pct"] <= 71.0
    odd_ms = [s["offset_ms"] for s in g_swung["steps"] if s["step"] % 2 == 1 and s["hit_count"] > 0]
    assert len(odd_ms) >= 6
    assert sum(odd_ms) / len(odd_ms) > 25.0  # ~41.7 ms triplet swing at 120 BPM

    # Verify direct plug-in compatibility with `compose_context.transfer_groove`!
    target_straight = [
        {"midi": 60, "time_bars": step / 16.0, "duration_bars": 0.0625, "velocity": 0.8}
        for step in range(16)
    ]
    transferred = compose_context.transfer_groove(
        g_swung["groove_template"]["source_notes"],
        target_straight,
        timing_strength=1.0,
        velocity_strength=0.8,
    )
    assert transferred["ok"] is True
    assert transferred["modified_count"] >= 8
    # Odd 16th steps must be shifted forward in time relative to their straight grid slots.
    odd_shifted = [
        transferred["notes"][i]["time_bars"] - (i / 16.0)
        for i in range(1, 16, 2)
    ]
    assert sum(odd_shifted) / len(odd_shifted) > 0.012


# ---------------------------------------------------------------------------
# 4. BS-Roformer Backend & Multi-Stem Audio->MIDI->FLP Remix Pipeline
# ---------------------------------------------------------------------------


@needs_dsp
def test_bs_roformer_capabilities_and_mocked_separation(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    # Capability check prefers bs_roformer when audio_separator + onnxruntime exist.
    orig_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *a: Any, **k: Any):
        if name in ("audio_separator", "onnxruntime"):
            return object()
        return orig_find_spec(name, *a, **k)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    caps = stem_separation.detect_stem_capabilities()
    assert caps["bs_roformer_available"] is True
    assert caps["recommended_backend"] == "bs_roformer"

    sr = 22050
    t = np.arange(sr) / sr
    mix = _write_stereo_wav(
        tmp_path / "in.wav",
        0.4 * np.sin(2 * np.pi * 80 * t) + 0.3 * np.sin(2 * np.pi * 660 * t),
        0.4 * np.sin(2 * np.pi * 80 * t) + 0.3 * np.sin(2 * np.pi * 660 * t),
        sr=sr,
    )

    # Inject a fake `audio_separator.separator.Separator` returning 2-stem (Vocals + Instrumental)
    # and verify `_separate_bs_roformer` produces ALL 4 canonical stems!
    loaded_models: list[str] = []

    class FakeSeparator:
        def __init__(self, output_dir: str, output_format: str = "WAV") -> None:
            self.out_dir = Path(output_dir)
            self.output_format = output_format

        def load_model(self, model_filename: str) -> None:
            loaded_models.append(model_filename)

        def separate(self, input_path: str) -> list[str]:
            vox = np.stack([0.3 * np.sin(2 * np.pi * 660 * t)] * 2, axis=1).astype(np.float32)
            inst = np.stack([0.4 * np.sin(2 * np.pi * 80 * t)] * 2, axis=1).astype(np.float32)
            p_vox = self.out_dir / "in_(Vocals)_bs_roformer.wav"
            p_inst = self.out_dir / "in_(Instrumental)_bs_roformer.wav"
            sf.write(str(p_vox), vox, sr, subtype="PCM_24")
            sf.write(str(p_inst), inst, sr, subtype="PCM_24")
            return [p_vox.name, p_inst.name]

    fake_pkg = types.ModuleType("audio_separator")
    fake_sub = types.ModuleType("audio_separator.separator")
    fake_sub.Separator = FakeSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sub)

    out_dir = tmp_path / "roformer_stems"
    res = stem_separation.separate_stems(mix, output_dir=out_dir, backend="bs_roformer")
    assert res["ok"] is True
    assert res["backend"] == "bs_roformer"
    assert loaded_models == [stem_separation.DEFAULT_BS_ROFORMER_MODEL]
    assert set(res["stems"].keys()) == {"vocals", "drums", "bass", "other"}
    for name in stem_separation.STEM_NAMES:
        assert (out_dir / f"{name}.wav").is_file()


@needs_dsp
def test_remix_audio_to_flp_multi_stem_bass_chords_and_groove(tmp_path):
    import numpy as np

    sr = 22050
    dur = 8.0  # 4 bars @ 120 BPM
    n = int(sr * dur)

    # 1. Distinct 4-bar bassline with a real pitch glide in bar 4.
    bass = np.zeros(n, dtype=np.float64)
    for t0, m in ((0.0, 36), (2.0, 43), (4.0, 41)):
        i0, i1 = int(t0 * sr), int((t0 + 1.8) * sr)
        tt = np.arange(i1 - i0) / sr
        f0 = 440.0 * 2.0 ** ((m - 69) / 12.0)
        env = np.minimum(1.0, tt / 0.015) * np.minimum(1.0, (tt[-1] - tt + 1e-4) / 0.06)
        bass[i0:i1] += 0.48 * np.sin(2 * np.pi * f0 * tt) * env
    # Bar 4: C2 -> G2 glide
    i0, i1 = int(6.0 * sr), int(7.85 * sr)
    tt = np.arange(i1 - i0) / sr
    m_curve = np.where(tt < 0.7, 36.0, np.where(tt < 1.0, 36.0 + 7.0 * ((tt - 0.7) / 0.3), 43.0))
    phase = 2 * np.pi * np.cumsum(440.0 * 2.0 ** ((m_curve - 69.0) / 12.0)) / sr
    bass[i0:i1] += 0.48 * np.sin(phase) * np.minimum(1.0, tt / 0.015) * np.minimum(1.0, (tt[-1] - tt + 1e-4) / 0.06)

    # 2. Wide stereo harmonic chord pad (Bar 1-2 Cm, Bar 3-4 Fm) living in stereo side.
    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    for t0, t1, midis in ((0.0, 4.0, (60, 63, 67)), (4.0, 8.0, (65, 68, 72))):
        i0, i1 = int(t0 * sr), int(t1 * sr)
        tt = np.arange(i1 - i0) / sr
        for m in midis:
            f0 = 440.0 * 2.0 ** ((m - 69) / 12.0)
            tone = 0.14 * np.sin(2 * np.pi * f0 * tt)
            pad_l[i0:i1] += tone
            pad_r[i0:i1] -= tone

    # 3. Crisp quarter-note kicks so drum transcription + groove extraction both trigger.
    drums = np.zeros(n, dtype=np.float64)
    for beat_i in range(16):
        bi0 = int(beat_i * 0.5 * sr)
        ln = min(int(0.14 * sr), n - bi0)
        tt = np.arange(ln) / sr
        ph = 2 * np.pi * np.cumsum(52.0 + 130.0 * np.exp(-tt * 42.0)) / sr
        drums[bi0 : bi0 + ln] += 0.45 * np.sin(ph) * np.exp(-tt * 20.0)

    left = bass + pad_l + drums
    right = bass + pad_r + drums
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    mix_wav = _write_stereo_wav(tmp_path / "full_song.wav", left * (0.85 / peak), right * (0.85 / peak), sr=sr)

    out_flp = tmp_path / "full_remix.flp"
    res = stem_separation.remix_audio_to_flp(
        mix_wav,
        out_flp,
        stems_dir=tmp_path / "full_stems",
        style="trap",
        target_bpm=120.0,
        backend="dsp",
        bars=4,
        dry_run=False,
        transcribe_bass=True,
        transcribe_chords=True,
        extract_groove=True,
    )
    assert res["ok"] is True
    assert res["stem_transcription"]["bass"]["source"] == "transcribed"
    assert res["stem_transcription"]["bass"]["used"] is True
    assert res["stem_transcription"]["bass"]["carrier_count"] >= 3
    assert res["stem_transcription"]["chords"]["source"] == "transcribed"
    assert res["stem_transcription"]["chords"]["used"] is True
    assert res["stem_transcription"]["chords"]["chord_count"] >= 2
    assert res["groove_template"] is not None
    assert "source_notes" in res["groove_template"]

    parsed = flp_parser.inspect_flp(out_flp)
    assert parsed["warnings"] == []
    ch_names = [c["name"] for c in parsed["channels"]]
    assert "Remix 808" in ch_names
    assert "Remix Chords" in ch_names
    pat_names = [p["name"] for p in parsed["patterns"]]
    assert "Remix 808" in pat_names
    assert "Remix Chords" in pat_names
    # Ensure distinct mixer inserts across all generated channels (no accidental collisions).
    ch_inserts = [c["mixer_track"] for c in parsed["channels"]]
    assert len(ch_inserts) == len(set(ch_inserts))

    # Opt-out flags cleanly disable transcription & groove extraction.
    res_off = stem_separation.remix_audio_to_flp(
        mix_wav,
        tmp_path / "no_tx.flp",
        style="trap",
        target_bpm=120.0,
        backend="dsp",
        bars=4,
        dry_run=True,
        transcribe_bass=False,
        transcribe_chords=False,
        extract_groove=False,
    )
    assert res_off["ok"] is True
    assert res_off["stem_transcription"]["bass"]["source"] == "compose_companion"
    assert res_off["stem_transcription"]["chords"]["used"] is False
    assert res_off["groove_template"] is None


@needs_dsp
def test_transcribe_bass_legato_step_vs_glide_and_extended_chords(tmp_path):
    import numpy as np

    sr = 22050
    # Legato bassline: instant pitch jumps C2 -> F2 -> G2 with NO silence gaps.
    n = int(sr * 3.0)
    sig = np.zeros(n, dtype=np.float64)
    for idx_n, m in enumerate((36, 41, 43)):
        i0, i1 = idx_n * sr, (idx_n + 1) * sr
        t = np.arange(i1 - i0) / sr
        f0 = 440.0 * 2.0 ** ((m - 69) / 12.0)
        sig[i0:i1] = 0.7 * np.sin(2 * np.pi * f0 * t)
    legato_wav = _write_mono_wav(tmp_path / "legato_bass.wav", sig, sr=sr)
    btx = stem_transcription.transcribe_bass_stem(legato_wav, bpm=120.0, include_slides=True)
    assert btx["ok"] is True
    carriers = [x for x in btx["notes"] if not x.get("slide")]
    assert [x["midi"] for x in carriers] == [36, 41, 43]
    assert btx["slide_count"] == 0

    # Extended 7th / sus4 chord templates: Bar 1 Cmaj7, Bar 2 Am7, Bar 3 Gsus4, Bar 4 Bdim.
    dur_c = 8.0
    nc = int(sr * dur_c)
    ch_sig = np.zeros(nc, dtype=np.float64)
    specs = [
        (0.0, 2.0, (60, 64, 67, 71), "C", "maj7"),
        (2.0, 4.0, (57, 60, 64, 67), "A", "min7"),
        (4.0, 6.0, (55, 60, 62), "G", "sus4"),
        (6.0, 8.0, (59, 62, 65), "B", "dim"),
    ]
    for s0, s1, midis, _r, _q in specs:
        i0, i1 = int(s0 * sr), int(s1 * sr)
        tt = np.arange(i1 - i0) / sr
        for m in midis:
            f0 = 440.0 * 2.0 ** ((m - 69) / 12.0)
            ch_sig[i0:i1] += 0.18 * np.sin(2 * np.pi * f0 * tt)
    ext_wav = _write_mono_wav(tmp_path / "ext_chords.wav", ch_sig, sr=sr)
    htx = stem_transcription.transcribe_harmonic_stem(ext_wav, bpm=120.0, beats_per_chord=4.0, extract_melody=False)
    assert htx["ok"] is True
    assert [(c["root"], c["quality"]) for c in htx["chords"]] == [
        ("C", "maj7"), ("A", "min7"), ("G", "sus4"), ("B", "dim"),
    ]


@needs_dsp
def test_bs_roformer_4stem_direct_and_unavailable_error(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    sr = 22050
    t = np.arange(sr // 2) / sr
    mix = _write_stereo_wav(tmp_path / "mix4.wav", 0.3 * np.sin(2 * np.pi * 110 * t), 0.3 * np.sin(2 * np.pi * 110 * t), sr=sr)

    # Without audio_separator installed, explicit backend='bs_roformer' raises clear RuntimeError.
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: None if name == "audio_separator" else orig_find_spec(name, *a, **k),
    )
    with pytest.raises(RuntimeError, match="audio-separator"):
        stem_separation.separate_stems(mix, output_dir=tmp_path / "err_out", backend="bs_roformer")

    # Mock 4-stem BS-Roformer returning vocals/drums/bass/other directly.
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name in ("audio_separator", "onnxruntime") else orig_find_spec(name, *a, **k),
    )

    class Fake4StemSeparator:
        def __init__(self, output_dir: str, output_format: str = "WAV") -> None:
            self.out_dir = Path(output_dir)

        def load_model(self, model_filename: str) -> None:
            self.model = model_filename

        def separate(self, input_path: str) -> list[str]:
            outs = []
            for label in ("Vocals", "Drums", "Bass", "Other"):
                p = self.out_dir / f"mix4_({label})_roformer.wav"
                arr = np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32)
                sf.write(str(p), arr, sr, subtype="PCM_24")
                outs.append(str(p))
            return outs

    fake_pkg = types.ModuleType("audio_separator")
    fake_sub = types.ModuleType("audio_separator.separator")
    fake_sub.Separator = Fake4StemSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sub)

    out_dir = tmp_path / "roformer4"
    res = stem_separation.separate_stems(mix, output_dir=out_dir, backend="bs_roformer", model="custom_4stem.ckpt")
    assert res["ok"] is True
    assert res["backend"] == "bs_roformer"
    assert res["model"] == "custom_4stem.ckpt"
    assert set(res["stems"].keys()) == set(stem_separation.STEM_NAMES)


@pytest.mark.timing
def test_semantic_query_latency_stays_fast_at_1000_samples(tmp_path):
    db = tmp_path / "scale1000.sqlite"
    conn = sample_library._open_db(db)
    rows = []
    vec8 = json.dumps([0.35] * 8)
    vec40 = json.dumps([0.158] * 40)
    for i in range(1000):
        is_snare = (i % 10 == 0)
        rows.append((
            f"C:/packs/S{i:04d}.wav", 1, 1000, f"S{i:04d}.wav", "Opaque",
            "snare" if is_snare else "808",
            0.25 if is_snare else 1.4,
            22050, 1, -12.0, -1.0, 14.0 if is_snare else 6.0,
            1400.0 if is_snare else 60.0,
            0.04 if is_snare else 0.90,
            0.25 if is_snare else 0.08,
            0.55 if is_snare else 0.01,
            0.16 if is_snare else 0.01,
            4.0, 0.25 if is_snare else 0.95, None, None, None, None,
            vec8, vec40,
            2600.0 if is_snare else 110.0,
            0.52 if is_snare else 0.02,
            0.08 if is_snare else 0.003,
            140.0 if is_snare else 1200.0,
        ))
    conn.executemany(
        """
        INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """,
        rows,
    )
    conn.commit()
    conn.close()

    # Warm filesystem cache once, then measure mean over 5 queries.
    sample_library.search_samples(query="dusty vintage snare", limit=5, db_path=db)
    t0 = time.perf_counter()
    for _ in range(5):
        res = sample_library.search_samples(query="dusty vintage snare", limit=5, db_path=db)
    mean_ms = ((time.perf_counter() - t0) / 5.0) * 1000.0
    assert res["ok"] is True
    assert all(r["category"] == "snare" for r in res["results"])
    assert mean_ms < 25.0, f"1000-sample semantic query too slow: {mean_ms:.2f} ms"


# ---------------------------------------------------------------------------
# 5. Wave 1 Audit Fix Regression Tests (WF-P3: DSP-C5 .. DSP-L21)
# ---------------------------------------------------------------------------


@needs_dsp
def test_dsp_c5_classify_roformer_stem_parenthesized_and_word_boundary(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    # Input filenames containing stem words must never override parenthesized output stem labels.
    assert (
        stem_separation._classify_roformer_stem(
            Path("My_Vocals_Demo_(Instrumental)_model_bs_roformer.wav")
        )
        == "instrumental"
    )
    assert (
        stem_separation._classify_roformer_stem(
            Path("My_Vocals_Demo_(Vocals)_model_bs_roformer.wav")
        )
        == "vocals"
    )
    assert (
        stem_separation._classify_roformer_stem(
            Path("Song_(Vocals)_Demo_(Instrumental)_model_bs_roformer.wav")
        )
        == "instrumental"
    )
    for variant in (
        "My_Bass_Track_(No Vocals)_bs.wav",
        "My_Bass_Track_(no_vocals)_bs.wav",
        "My_Bass_Track_(no-vocals)_bs.wav",
        "track_no_vocals.wav",
        "track_no-vocals.wav",
        "track_no vocals.wav",
    ):
        assert stem_separation._classify_roformer_stem(Path(variant)) == "instrumental", variant

    for label, expected in (
        ("Vocals_Mix_(Drums)_model.wav", "drums"),
        ("Drums_Mix_(Bass)_model.wav", "bass"),
        ("Bass_Mix_(Other)_model.wav", "other"),
    ):
        assert stem_separation._classify_roformer_stem(Path(label)) == expected

    # Strict word-boundary fallback rejects accidental substring matches ("other" in "another", "bass" in "embassy").
    assert stem_separation._classify_roformer_stem(Path("another_embassy_vocalsong_bassline.wav")) is None
    assert (
        stem_separation._classify_roformer_stem(
            Path("My_Vocals_Demo_track.wav"), source_stem="My_Vocals_Demo"
        )
        is None
    )
    assert (
        stem_separation._classify_roformer_stem(
            Path("My_Vocals_Demo_instrumental.wav"), source_stem="My_Vocals_Demo"
        )
        == "instrumental"
    )

    # End-to-end BS-Roformer separation on an input file containing "Vocals" in its name.
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name in ("audio_separator", "onnxruntime") else orig_find_spec(name, *a, **k),
    )

    sr = 22050
    t = np.arange(sr) / sr
    mix = _write_stereo_wav(
        tmp_path / "My_Vocals_Demo.wav",
        0.4 * np.sin(2 * np.pi * 80 * t) + 0.3 * np.sin(2 * np.pi * 880 * t),
        0.4 * np.sin(2 * np.pi * 80 * t) + 0.3 * np.sin(2 * np.pi * 880 * t),
        sr=sr,
    )

    class FakeVocalsNamedSeparator:
        def __init__(self, output_dir: str, output_format: str = "WAV") -> None:
            self.out_dir = Path(output_dir)

        def load_model(self, model_filename: str) -> None:
            pass

        def separate(self, input_path: str) -> list[str]:
            # Emit Instrumental FIRST so any misclassification of Instrumental -> vocals would hijack vocals!
            p_inst = self.out_dir / "My_Vocals_Demo_(Instrumental)_model_bs_roformer.wav"
            p_vox = self.out_dir / "My_Vocals_Demo_(Vocals)_model_bs_roformer.wav"
            inst = np.stack([0.5 * np.sin(2 * np.pi * 80 * t)] * 2, axis=1).astype(np.float32)
            vox = np.stack([0.5 * np.sin(2 * np.pi * 880 * t)] * 2, axis=1).astype(np.float32)
            sf.write(str(p_inst), inst, sr, subtype="PCM_24")
            sf.write(str(p_vox), vox, sr, subtype="PCM_24")
            return [p_inst.name, p_vox.name]

    fake_pkg = types.ModuleType("audio_separator")
    fake_sub = types.ModuleType("audio_separator.separator")
    fake_sub.Separator = FakeVocalsNamedSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sub)

    res = stem_separation.separate_stems(mix, output_dir=tmp_path / "out_c5", backend="bs_roformer")
    assert res["ok"] is True
    assert set(res["stems"].keys()) == {"vocals", "drums", "bass", "other"}
    # Verify vocals received the 880 Hz signal and bass received the 80 Hz instrumental signal.
    vox_arr, _ = sf.read(res["stems"]["vocals"]["path"], dtype="float32", always_2d=True)
    bass_arr, _ = sf.read(res["stems"]["bass"]["path"], dtype="float32", always_2d=True)
    freqs = np.fft.rfftfreq(vox_arr.shape[0], d=1.0 / sr)
    vox_spec = np.abs(np.fft.rfft(vox_arr.mean(axis=1)))
    bass_spec = np.abs(np.fft.rfft(bass_arr.mean(axis=1)))
    assert abs(float(freqs[int(np.argmax(vox_spec))]) - 880.0) < 10.0
    assert abs(float(freqs[int(np.argmax(bass_spec))]) - 80.0) < 10.0


@needs_dsp
def test_dsp_h8_median_smooth_preserves_1_octave_808_glide_and_fixes_spikes(tmp_path):
    import numpy as np

    # 1. Direct unit test: 1-frame and 2-frame octave spikes (interior & edge) are fixed.
    voiced = np.ones(10, dtype=bool)
    spiked_interior = np.array([36.0, 36.0, 48.0, 48.0, 36.0, 36.0, 24.0, 36.0, 36.0, 36.0])
    fixed_int = stem_transcription._median_smooth_voiced(spiked_interior, voiced, radius=2)
    assert np.allclose(fixed_int, 36.0, atol=0.1)

    spiked_edge = np.array([48.0, 48.0, 36.0, 36.0, 36.0, 36.0, 36.0, 36.0, 24.0, 24.0])
    fixed_edge = stem_transcription._median_smooth_voiced(spiked_edge, voiced, radius=2)
    assert np.allclose(fixed_edge, 36.0, atol=0.1)

    # 2. Sustained 1-octave glide contour (E1=28 -> E2=40) must NOT be folded back down!
    contour = np.concatenate([np.full(50, 28.0), np.linspace(28.0, 40.0, 10), np.full(23, 40.0)])
    smoothed = stem_transcription._median_smooth_voiced(contour, np.ones(len(contour), dtype=bool), radius=2)
    assert abs(float(np.median(smoothed[:45])) - 28.0) < 0.2
    assert abs(float(np.median(smoothed[-18:])) - 40.0) < 0.2

    # 3. End-to-end E1 (0.75s) -> glide (0.15s) -> E2 (0.35s) 808 audio produces upward slide to E2 (MIDI 40).
    sr = 22050
    dur = 1.25
    t = np.arange(int(sr * dur)) / sr
    midi_curve = np.where(
        t < 0.75,
        28.0,
        np.where(t < 0.90, 28.0 + 12.0 * ((t - 0.75) / 0.15), 40.0),
    )
    freq_curve = 440.0 * (2.0 ** ((midi_curve - 69.0) / 12.0))
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr
    env = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (dur - t) / 0.06)
    sig = 0.75 * (np.sin(phase) + 0.2 * np.sin(2.0 * phase)) * env
    wav = _write_mono_wav(tmp_path / "e1_to_e2_808.wav", sig, sr=sr)

    tx = stem_transcription.transcribe_bass_stem(wav, bpm=120.0, include_slides=True)
    assert tx["ok"] is True
    carriers = [n for n in tx["notes"] if not n.get("slide")]
    slides = [n for n in tx["notes"] if n.get("slide")]
    assert len(carriers) == 1 and carriers[0]["midi"] == 28
    assert len(slides) == 1 and slides[0]["midi"] == 40
    assert slides[0]["midi"] > carriers[0]["midi"]


@needs_dsp
def test_dsp_h9_unicode_tokenization_and_nonexistent_pack_rejection(tmp_path):
    from fl_studio_mcp import bench_suite

    # 1. Unicode tokens are preserved, not stripped.
    raw_w, sem_t, lit_t = sample_library._tokenize_query("日本語 カフェ český punchy kick")
    assert raw_w == ["日本語", "カフェ", "český", "punchy", "kick"]
    assert sem_t == ["punchy", "kick"]
    assert lit_t == ["日本語", "カフェ", "český"]

    # 2. Index opaque corpus + verify pure semantic queries still achieve 1.0 Recall@5.
    pack = tmp_path / "OpaquePack"
    pack.mkdir()
    records = bench_suite._build_opaque_sample_corpus(pack, sr=22050)
    label_by_name = {r["filename"]: r["label"] for r in records}
    db = tmp_path / "h9.sqlite"
    sample_library.index_samples(folders=[pack], db_path=db)

    for q_text, expected in (("dusty vintage snare", "dusty_snare"), ("deep subby 808", "deep_808")):
        res = sample_library.search_samples(query=q_text, limit=5, db_path=db)
        assert res["ok"] is True and res["returned"] == 5
        recall = sum(1 for h in res["results"] if label_by_name[h["filename"]] == expected) / 5.0
        assert recall == 1.0

    # 3. Nonexistent literal pack names & non-matching Unicode queries return 0 matches in auto mode!
    for bogus_q in ("nonexistent_xyz_pack", "nonexistent_xyz_pack punchy kick", "日本語", "カフェ", "český"):
        res = sample_library.search_samples(query=bogus_q, semantic_mode="auto", db_path=db)
        assert res["ok"] is True
        assert res["total_matches"] == 0 and res["results"] == [], bogus_q

    # 4. Explicit semantic_mode='acoustic' still ranks acoustically despite unknown literal tokens.
    ac_res = sample_library.search_samples(
        query="nonexistent_xyz_pack punchy kick", semantic_mode="acoustic", limit=5, db_path=db
    )
    assert ac_res["ok"] is True and ac_res["returned"] == 5
    assert label_by_name[ac_res["results"][0]["filename"]] == "punchy_kick"

    # 5. Matching Unicode filenames ARE found in auto mode!
    sr = 22050
    sig = [0.6 * math.sin(2 * math.pi * 110 * i / sr) for i in range(4410)]
    _write_mono_wav(pack / "日本語_Kick.wav", sig, sr=sr)
    _write_mono_wav(pack / "カフェ_Pad.wav", sig, sr=sr)
    _write_mono_wav(pack / "Český_Snare.wav", sig, sr=sr)
    sample_library.index_samples(folders=[pack], db_path=db)

    for q_uni, expected_fn in (
        ("日本語", "日本語_Kick.wav"),
        ("カフェ", "カフェ_Pad.wav"),
        ("český", "Český_Snare.wav"),
    ):
        u_res = sample_library.search_samples(query=q_uni, semantic_mode="auto", db_path=db)
        assert u_res["ok"] is True
        assert [r["filename"] for r in u_res["results"]] == [expected_fn]


def test_dsp_m14_concurrent_v1_migration_and_empty_0byte_db(tmp_path):
    # 1. Empty 0-byte DB must return clean ok=False instead of raising OperationalError.
    empty_db = tmp_path / "empty_zero.sqlite"
    empty_db.write_bytes(b"")
    res_empty = sample_library.search_samples(query="kick", db_path=empty_db)
    assert res_empty["ok"] is False
    assert "samples" in res_empty["error"].lower() or "empty" in res_empty["error"].lower()

    # 2. Concurrent v1 -> v2 migration across 8 synchronized threads must never race/fail.
    db = tmp_path / "concurrent_v1.sqlite"
    conn = sqlite3.connect(str(db))
    conn.execute(
        """
        CREATE TABLE samples (
            path TEXT PRIMARY KEY,
            mtime_ns INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL,
            filename TEXT NOT NULL,
            folder TEXT NOT NULL,
            category TEXT NOT NULL,
            duration_sec REAL NOT NULL,
            sample_rate INTEGER NOT NULL,
            channels INTEGER NOT NULL,
            rms_dbfs REAL NOT NULL,
            peak_dbfs REAL NOT NULL,
            crest_db REAL NOT NULL,
            centroid_hz REAL NOT NULL,
            sub_ratio REAL NOT NULL,
            low_mid_ratio REAL NOT NULL,
            mid_ratio REAL NOT NULL,
            high_ratio REAL NOT NULL,
            attack_ms REAL NOT NULL,
            tonality REAL NOT NULL,
            root_note TEXT,
            root_midi INTEGER,
            key_scale TEXT,
            bpm REAL,
            feature_vec TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            "C:/x/k.wav", 1, 100, "k.wav", "x", "kick", 0.3, 22050, 1, -10.0, -1.0,
            9.0, 120.0, 0.7, 0.2, 0.05, 0.05, 2.0, 0.4, None, None, None, None, json.dumps([0.35] * 8),
        ),
    )
    conn.commit()
    conn.close()

    n_threads = 8
    barrier = threading.Barrier(n_threads)
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            barrier.wait()
            c = sample_library._open_db(db)
            try:
                # Re-running _migrate_db directly must also be safe and idempotent.
                sample_library._migrate_db(c)
            finally:
                c.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert errors == [], f"concurrent v1->v2 migration failed: {errors!r}"
    verify = sqlite3.connect(str(db))
    cols = {r[1] for r in verify.execute("PRAGMA table_info(samples)")}
    row_cnt = verify.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    verify.close()
    assert {"feature_vec_v2", "rolloff_hz", "flatness", "zcr", "decay_ms"} <= cols
    assert row_cnt == 1


@needs_dsp
def test_dsp_m15_tempo_range_and_odd_meter_grid_steps(tmp_path):
    import numpy as np

    sr = 22050
    sig = 0.6 * np.sin(2 * np.pi * 65.41 * np.arange(sr) / sr)
    wav = _write_mono_wav(tmp_path / "tone.wav", sig, sr=sr)

    # Tempo range 10.0 .. 522.0 accepted across all stem_transcription entrypoints.
    for valid_bpm in (10.0, 522.0):
        btx = stem_transcription.transcribe_bass_stem(wav, bpm=valid_bpm)
        assert btx["ok"] is True and btx["bpm"] == valid_bpm
        htx = stem_transcription.transcribe_harmonic_stem(wav, bpm=valid_bpm, extract_melody=False)
        assert htx["ok"] is True and htx["bpm"] == valid_bpm
        gtx = stem_transcription.extract_audio_groove(wav, bpm=valid_bpm)
        assert gtx["ok"] is True and gtx["bpm"] == valid_bpm

    for bad_bpm in (9.9, 522.1):
        with pytest.raises(ValueError, match="bpm"):
            stem_transcription.transcribe_bass_stem(wav, bpm=bad_bpm)

    # Odd meters: 5/4 (20 steps, beats_per_bar=5.0) and 7/8 (14 steps, beats_per_bar=3.5).
    def _odd_meter_drums(grid_steps: int, bpb: float, bpm: float = 120.0) -> Path:
        step_sec = (bpb * 60.0 / bpm) / grid_steps
        n = int(sr * 2 * bpb * 60.0 / bpm)
        arr = np.zeros(n, dtype=np.float64)
        rng = np.random.default_rng(19)
        hit_len = int(0.02 * sr)
        burst = np.exp(-np.arange(hit_len) / sr * 120.0) * rng.normal(0.0, 1.0, hit_len)
        burst /= float(np.max(np.abs(burst))) + 1e-9
        for bar in range(2):
            for st in range(0, grid_steps, 2):
                i0 = int(round((bar * grid_steps + st) * step_sec * sr))
                ln = min(hit_len, n - i0)
                if ln > 0:
                    arr[i0 : i0 + ln] += 0.8 * burst[:ln]
        return _write_mono_wav(tmp_path / f"odd_{grid_steps}.wav", arr, sr=sr)

    g_5_4 = stem_transcription.extract_audio_groove(_odd_meter_drums(20, 5.0), bpm=120.0, grid_steps=20, beats_per_bar=5.0)
    assert g_5_4["ok"] is True and g_5_4["grid_steps"] == 20 and len(g_5_4["steps"]) == 20
    assert g_5_4["onset_count"] >= 16

    g_7_8 = stem_transcription.extract_audio_groove(_odd_meter_drums(14, 3.5), bpm=120.0, grid_steps=14, beats_per_bar=3.5)
    assert g_7_8["ok"] is True and g_7_8["grid_steps"] == 14 and len(g_7_8["steps"]) == 14
    assert g_7_8["onset_count"] >= 12

    for edge_grid in (4, 64):
        ge = stem_transcription.extract_audio_groove(wav, bpm=120.0, grid_steps=edge_grid)
        assert ge["ok"] is True and ge["grid_steps"] == edge_grid and len(ge["steps"]) == edge_grid

    for bad_grid in (3, 65, 16.5, True):
        with pytest.raises(ValueError, match="grid_steps"):
            stem_transcription.extract_audio_groove(wav, bpm=120.0, grid_steps=bad_grid)  # type: ignore[arg-type]


@needs_dsp
def test_dsp_m16_subnormal_flushing_and_float32_rms_overflow(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    sr = 22050

    # 1. Subnormal values entering _yin_frame_f0 and stem_transcription pipelines must be flushed before BLAS.
    subnormal_frame = np.full(512, 1e-320, dtype=np.float64)
    subnormal_frame[::2] = -1e-320
    orig_dot = np.dot
    seen_subnormal = False

    def _checked_dot(a: Any, b: Any):
        nonlocal seen_subnormal
        for arr in (a, b):
            arr_np = np.asarray(arr)
            if np.any((arr_np != 0.0) & (np.abs(arr_np) < 1e-30)):
                seen_subnormal = True
        return orig_dot(a, b)

    monkeypatch.setattr(np, "dot", _checked_dot)
    f0, conf = stem_transcription._yin_frame_f0(subnormal_frame, float(sr), 16, 150)
    assert f0 is None and conf == 0.0
    assert seen_subnormal is False

    # Subnormal float32 WAV through bass/harmonic/groove pipelines produces clean finite outputs.
    sub_wav = tmp_path / "subnormals.wav"
    sub_data = np.full((sr, 2), 1e-40, dtype=np.float32)
    sf.write(str(sub_wav), sub_data, sr, subtype="FLOAT")
    assert stem_transcription.transcribe_bass_stem(sub_wav, bpm=120.0)["ok"] is True
    assert stem_transcription.transcribe_harmonic_stem(sub_wav, bpm=120.0)["ok"] is True
    assert stem_transcription.extract_audio_groove(sub_wav, bpm=120.0)["onset_count"] == 0

    # 2. Large finite float32 WAV (1e20) must NOT overflow RMS to inf in numpy OR stdlib paths.
    huge_wav = tmp_path / "huge_f32.wav"
    t = np.arange(4410) / sr
    huge_sig = (1e20 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(huge_wav), huge_sig, sr, subtype="FLOAT")

    feat_np = sample_library._extract_features(huge_wav)
    assert math.isfinite(feat_np["rms_dbfs"])
    assert math.isfinite(feat_np["peak_dbfs"])
    assert math.isfinite(feat_np["crest_db"])
    assert all(math.isfinite(v) for v in feat_np["feature_vec"])
    assert all(math.isfinite(v) for v in feat_np["feature_vec_v2"])
    json.dumps(feat_np, allow_nan=False)

    orig_read = sample_library._read_wav_mono_stdlib
    monkeypatch.setattr(
        sample_library,
        "_load_audio_mono",
        lambda p, max_seconds=12.0: (*orig_read(p, max_seconds=max_seconds), False),
    )
    feat_std = sample_library._extract_features(huge_wav)
    assert math.isfinite(feat_std["rms_dbfs"])
    assert math.isfinite(feat_std["peak_dbfs"])
    assert all(math.isfinite(v) for v in feat_std["feature_vec_v2"])
    json.dumps(feat_std, allow_nan=False)


@needs_dsp
def test_dsp_l19_bs_roformer_device_handling_and_float_bars_validation(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    sr = 22050
    t = np.arange(sr // 2) / sr
    mix = _write_stereo_wav(
        tmp_path / "l19.wav",
        0.3 * np.sin(2 * np.pi * 110 * t),
        0.3 * np.sin(2 * np.pi * 110 * t),
        sr=sr,
    )

    # 1. Float and bool `bars` must raise ValueError cleanly before touching pipeline.
    for bad_bars in (4.5, 8.0, True, False):
        with pytest.raises(ValueError, match="bars"):
            stem_separation.remix_audio_to_flp(
                mix, tmp_path / "bad.flp", backend="dsp", bars=bad_bars, dry_run=True  # type: ignore[arg-type]
            )

    # 2. Separator accepting explicit `device` & `use_autocast` kwargs receives them directly.
    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name in ("audio_separator", "onnxruntime") else orig_find_spec(name, *a, **k),
    )

    seen_kwargs: dict[str, Any] = {}

    class KwargDeviceSeparator:
        def __init__(
            self,
            output_dir: str,
            output_format: str = "WAV",
            device: str = "auto",
            use_autocast: bool = False,
        ) -> None:
            seen_kwargs["device"] = device
            seen_kwargs["use_autocast"] = use_autocast
            self.out_dir = Path(output_dir)
            self.torch_device = device

        def load_model(self, model_filename: str) -> None:
            pass

        def separate(self, input_path: str) -> list[str]:
            outs = []
            for lbl in ("Vocals", "Drums", "Bass", "Other"):
                p = self.out_dir / f"l19_({lbl})_roformer.wav"
                sf.write(str(p), np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32), sr)
                outs.append(str(p))
            return outs

    fake_pkg = types.ModuleType("audio_separator")
    fake_sub = types.ModuleType("audio_separator.separator")
    fake_sub.Separator = KwargDeviceSeparator  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sub)

    res_kw = stem_separation.separate_stems(mix, output_dir=tmp_path / "dev_kw", backend="bs_roformer", device="cpu")
    assert res_kw["ok"] is True
    assert seen_kwargs == {"device": "cpu", "use_autocast": False}
    assert res_kw["device"] == "cpu"

    # 3. Separator WITHOUT `device` kwarg (upstream audio-separator style): applies CPU env guard,
    #    restores CUDA_VISIBLE_DEVICES afterward, and reports actual runtime device from separator!
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    observed_env: list[str | None] = []
    observed_autocast: list[bool] = []

    class EnvGuardedSeparator:
        def __init__(self, output_dir: str, output_format: str = "WAV", use_autocast: bool = False) -> None:
            observed_env.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
            observed_autocast.append(use_autocast)
            self.out_dir = Path(output_dir)
            self.torch_device_cpu = types.SimpleNamespace(type="cpu")
            self.torch_device = types.SimpleNamespace(type="cuda")
            self.onnx_execution_provider = ["CUDAExecutionProvider"]

        def load_model(self, model_filename: str) -> None:
            observed_env.append(os.environ.get("CUDA_VISIBLE_DEVICES"))

        def separate(self, input_path: str) -> list[str]:
            outs = []
            for lbl in ("Vocals", "Drums", "Bass", "Other"):
                p = self.out_dir / f"l19_({lbl})_roformer.wav"
                sf.write(str(p), np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32), sr)
                outs.append(str(p))
            return outs

    fake_sub.Separator = EnvGuardedSeparator  # type: ignore[attr-defined]
    res_env = stem_separation.separate_stems(mix, output_dir=tmp_path / "dev_env", backend="bs_roformer", device="cpu")
    assert res_env["ok"] is True
    assert observed_env == ["", ""]
    assert observed_autocast == [False]
    assert res_env["device"] == "cpu"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"


@needs_dsp
def test_dsp_l20_dc_phantom_onset_and_melody_octave_suppression(tmp_path):
    import numpy as np
    import soundfile as sf

    sr = 22050

    # 1. Pure DC offset signal must yield 0 onsets in extract_audio_groove!
    dc_wav = tmp_path / "pure_dc.wav"
    sf.write(str(dc_wav), np.full(sr * 2, 0.5, dtype=np.float32), sr, subtype="FLOAT")
    g_dc = stem_transcription.extract_audio_groove(dc_wav, bpm=120.0)
    assert g_dc["ok"] is True
    assert g_dc["onset_count"] == 0
    assert g_dc["swing_pct"] == 50.0

    # 2. Bright harmonic melody with strong 2nd harmonic must NOT jump +1 octave!
    sig = np.zeros(sr * 2, dtype=np.float64)
    expected_midis = [64, 67, 69, 72]
    for idx, m in enumerate(expected_midis):
        i0, i1 = idx * (sr // 2), (idx + 1) * (sr // 2)
        tt = np.arange(i1 - i0) / sr
        f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
        sig[i0:i1] = 0.35 * (
            np.sin(2.0 * np.pi * f0 * tt)
            + 0.95 * np.sin(4.0 * np.pi * f0 * tt)
            + 0.50 * np.sin(6.0 * np.pi * f0 * tt)
            + 0.40 * np.sin(8.0 * np.pi * f0 * tt)
        )
    mel_wav = _write_stereo_wav(tmp_path / "bright_melody.wav", sig, sig, sr=sr)
    htx = stem_transcription.transcribe_harmonic_stem(mel_wav, bpm=120.0, extract_melody=True)
    assert htx["ok"] is True
    assert [n["midi"] for n in htx["melody_notes"]] == expected_midis


@needs_dsp
def test_dsp_l21_rolloff_hz_zero_on_silent_and_one_sample_wavs(tmp_path, monkeypatch):
    import numpy as np

    sr = 22050
    silent_wav = _write_mono_wav(tmp_path / "silent.wav", np.zeros(4410), sr=sr)
    one_silent_wav = _write_mono_wav(tmp_path / "one_silent.wav", [0.0], sr=sr)
    one_sample_wav = _write_mono_wav(tmp_path / "one_sample.wav", [0.5], sr=sr)

    # Numpy path
    for p in (silent_wav, one_silent_wav, one_sample_wav):
        feat = sample_library._extract_features(p)
        assert feat["rolloff_hz"] == 0.0, p.name

    # Pure-stdlib path
    orig_read = sample_library._read_wav_mono_stdlib
    monkeypatch.setattr(
        sample_library,
        "_load_audio_mono",
        lambda p, max_seconds=12.0: (*orig_read(p, max_seconds=max_seconds), False),
    )
    for p in (silent_wav, one_silent_wav):
        feat_std = sample_library._extract_features(p)
        assert feat_std["rolloff_hz"] == 0.0, p.name


