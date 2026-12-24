"""Wave MP5-2 verification tests: Security (SEC-F2/SEC-F8), Voice-to-MIDI,
Remix DSP residual gate & Drop phase alignment, song_to_dnb_flip exact BPM,
quiet librosa silent analysis, Patch Mine handoff clarity, and 20k Crate Digger
`similar_to + query` optimization.
"""

from __future__ import annotations

import builtins
import importlib.util
import json
import math
import os
import sqlite3
import struct
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    audio_analysis,
    flp_parser,
    kit_builder,
    patch_mine,
    sample_library,
    stem_separation,
    voice_to_midi as v2m,
)
from fl_studio_mcp.tools import audio as audio_tools, plugins as plugin_tools

HAS_AUDIO = all(importlib.util.find_spec(p) is not None for p in ("numpy", "scipy", "soundfile", "librosa"))
HAS_DSP = all(importlib.util.find_spec(p) is not None for p in ("numpy", "scipy", "soundfile"))
needs_audio = pytest.mark.skipif(not HAS_AUDIO, reason="requires [audio] deps (numpy, scipy, soundfile, librosa)")
needs_dsp = pytest.mark.skipif(not HAS_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")


class _ToolRegistrar:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def read(self, _title: str, **_kw: Any):
        def deco(fn):
            self.tools[fn.__name__] = fn
            return fn
        return deco

    def write(self, _title: str, **_kw: Any):
        def deco(fn):
            self.tools[fn.__name__] = fn
            return fn
        return deco


def _note_f1(pred: list[tuple[int, float]], gt: list[tuple[int, float]], onset_tol: float = 0.08) -> float:
    used: set[int] = set()
    tp = 0
    for pm, pt in pred:
        for gi, (gm, gt_t) in enumerate(gt):
            if gi not in used and pm == gm and abs(pt - gt_t) <= onset_tol:
                tp += 1
                used.add(gi)
                break
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gt) if gt else 0.0
    return (2.0 * p * r / (p + r)) if (p + r) else 0.0


# ---------------------------------------------------------------------------
# 1. [SEC-F2 HIGH] Pre-guard os.path.exists() SMB/UNC coercion in audio_build_kit
# ---------------------------------------------------------------------------


def test_sec_f2_audio_build_kit_rejects_unc_before_os_path_exists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = _ToolRegistrar()
    audio_tools.register(reg)
    build_kit_tool = reg.tools["audio_build_kit"]

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("FLMCP_ALLOWED_DIRS", raising=False)

    unc_target = r"\\attacker-smb.invalid\share\leak.flp"
    exists_calls: list[str] = []
    real_exists = os.path.exists

    def spy_exists(p: Any) -> bool:
        exists_calls.append(os.fspath(p))
        return real_exists(p)

    monkeypatch.setattr(os.path, "exists", spy_exists)
    monkeypatch.setattr(
        kit_builder,
        "build_kit",
        lambda *_a, **_k: pytest.fail("kit_builder.build_kit must never execute on rejected UNC path"),
    )

    for commit_flag in (False, True):
        exists_calls.clear()
        with pytest.raises(ValueError, match="UNC|network|Refusing"):
            build_kit_tool(style="trap", project_path=unc_target, commit=commit_flag)
        assert not any("attacker-smb" in c for c in exists_calls), (
            f"os.path.exists was called on UNC path before path_guard! calls={exists_calls}"
        )

    # Valid non-existent local project_path (commit=False) guards with read then re-guards with write.
    guard_modes: list[tuple[str, str]] = []
    real_guard = audio_tools.path_guard.guard_path

    def spy_guard(raw: Any, *, mode: str = "read", purpose: str = "file", allow_missing: bool = True) -> Path:
        guard_modes.append((mode, purpose))
        return real_guard(raw, mode=mode, purpose=purpose, allow_missing=allow_missing)

    seen_project: list[str | None] = []
    monkeypatch.setattr(audio_tools.path_guard, "guard_path", spy_guard)
    monkeypatch.setattr(
        kit_builder,
        "build_kit",
        lambda **kw: seen_project.append(kw.get("project_path")) or {"ok": True, "style": "trap", "slots": []},
    )
    new_flp = tmp_path / "brand_new_starter.flp"
    res = build_kit_tool(style="trap", project_path=str(new_flp), commit=False)
    assert res["ok"] is True
    assert ("read", "project") in guard_modes and ("write", "project") in guard_modes
    assert seen_project == [str(new_flp.resolve())]


# ---------------------------------------------------------------------------
# 2. [SEC-F8 LOW] Non-finite float32 BLOB sanitization + [R6-6 P2 #3] 20k speedup
# ---------------------------------------------------------------------------


@needs_dsp
def test_sec_f8_batch_dot_float32_blobs_sanitizes_non_finite_and_checks_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    import soundfile as sf

    dim = 8
    good = sample_library._encode_vec_blob([0.5] * dim)
    nan_blob = struct.pack(f"<{dim}f", float("nan"), 0.5, float("inf"), float("-inf"), 0.0, 0.0, 0.0, 0.0)
    overflow_blob = struct.pack(f"<{dim}f", *([3.0e38] * dim))
    subnormal_blob = struct.pack(f"<{dim}f", *([1e-40] * dim))
    q = [0.5] * dim

    # 1. NumPy path: zero warnings, all finite, JSON allow_nan=False clean.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dots_np = sample_library._batch_dot_float32_blobs([good, nan_blob, overflow_blob, subnormal_blob], q, dim)
        dots_overflow_q = sample_library._batch_dot_float32_blobs([overflow_blob], [3.0e38] * dim, dim)
    assert all(math.isfinite(x) for x in dots_np), dots_np
    assert all(math.isfinite(x) for x in dots_overflow_q), dots_overflow_q
    assert dots_np[0] == pytest.approx(2.0, abs=1e-5)
    assert dots_np[1] == pytest.approx(0.25, abs=1e-5)
    assert dots_np[3] == 0.0
    json.dumps({"dots": dots_np, "ov": dots_overflow_q}, allow_nan=False)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []

    # Length mismatch raises ValueError cleanly.
    with pytest.raises(ValueError, match="length"):
        sample_library._batch_dot_float32_blobs([good, b"\x00" * 12], q, dim)

    # 2. Pure-stdlib struct.unpack fallback parity + non-finite sanitization + length check.
    real_import = builtins.__import__

    def _block_numpy(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "numpy" or name.startswith("numpy."):
            raise ImportError("numpy intentionally blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_numpy)
    dots_py = sample_library._batch_dot_float32_blobs([good, nan_blob, overflow_blob, subnormal_blob], q, dim)
    dots_ov_py = sample_library._batch_dot_float32_blobs([overflow_blob], [3.0e38] * dim, dim)
    assert all(math.isfinite(x) for x in dots_py), dots_py
    assert all(math.isfinite(x) for x in dots_ov_py), dots_ov_py
    assert dots_py[0] == pytest.approx(2.0, abs=1e-5)
    assert dots_py[1] == pytest.approx(0.25, abs=1e-5)
    json.dumps({"dots": dots_py, "ov": dots_ov_py}, allow_nan=False)
    with pytest.raises(ValueError, match="length"):
        sample_library._batch_dot_float32_blobs([good, b"\x00" * 12], q, dim)
    monkeypatch.undo()

    # 3. End-to-end search_samples on a DB containing NaN/Inf BLOBs never emits NaN scores!
    anchor_wav = tmp_path / "anchor.wav"
    sf.write(str(anchor_wav), np.sin(2.0 * math.pi * 60.0 * np.arange(4410) / 22050.0).astype(np.float32), 22050)
    cand_wav = tmp_path / "corrupted_cand.wav"
    sf.write(str(cand_wav), np.sin(2.0 * math.pi * 80.0 * np.arange(4410) / 22050.0).astype(np.float32), 22050)
    db = tmp_path / "nan_db.sqlite"
    sample_library.index_samples(folders=[tmp_path], db_path=db)

    conn = sample_library._open_db(db)
    try:
        sample_library._ensure_vec_blob_columns(conn)
        bad_v40 = struct.pack("<40f", *([float("nan")] * 20 + [float("inf")] * 10 + [float("-inf")] * 10))
        bad_v8 = struct.pack("<8f", *([float("nan")] * 4 + [float("inf")] * 4))
        conn.execute(
            "UPDATE samples SET feature_vec_v2_blob = ?, feature_vec_blob = ? WHERE filename = ?",
            (bad_v40, bad_v8, cand_wav.name),
        )
        conn.commit()
    finally:
        conn.close()

    res_sim = sample_library.search_samples(similar_to=str(anchor_wav), limit=10, db_path=db)
    res_comb = sample_library.search_samples(query="punchy kick", similar_to=str(anchor_wav), limit=10, db_path=db)
    for payload in (res_sim, res_comb):
        assert payload["ok"] is True
        json.dumps(payload, allow_nan=False)
        for row in payload["results"]:
            assert math.isfinite(row["score"])
            assert math.isfinite(row["similarity"])


@needs_dsp
@pytest.mark.timing
def test_r6_6_similar_to_plus_query_20k_under_70ms_and_omits_json_cols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    import soundfile as sf

    anchor_wav = tmp_path / "S00000.wav"
    sf.write(str(anchor_wav), np.sin(2.0 * math.pi * 60.0 * np.arange(4410) / 22050.0).astype(np.float32), 22050)
    anchor = str(anchor_wav.resolve())
    st = anchor_wav.stat()

    n = 20_000
    rng = np.random.default_rng(17)
    v8 = rng.normal(size=(n, 8)).astype(np.float32)
    v8 /= np.linalg.norm(v8, axis=1, keepdims=True) + 1e-9
    v40 = rng.normal(size=(n, 40)).astype(np.float32)
    v40 /= np.linalg.norm(v40, axis=1, keepdims=True) + 1e-9

    rows = []
    for i in range(n):
        cat = ("kick", "snare", "hat", "808")[i % 4]
        p = anchor if i == 0 else f"C:/packs/S{i:05d}.wav"
        mt = st.st_mtime_ns if i == 0 else 1
        sz = st.st_size if i == 0 else 1000
        v8l = v8[i].tolist()
        v40l = v40[i].tolist()
        rows.append((
            p, mt, sz, f"S{i:05d}.wav", "Pack", cat, 0.35, 22050, 1,
            -12.0, -1.0, 14.0, 1200.0 if cat == "snare" else 90.0,
            0.1 if cat == "snare" else 0.85, 0.25, 0.45, 0.2, 4.0, 0.3,
            None, None, None, 128.0,
            json.dumps(v8l), json.dumps(v40l),
            2400.0, 0.4, 0.05, 160.0,
            sample_library._encode_vec_blob(v40l),
            sample_library._encode_vec_blob(v8l),
        ))

    db = tmp_path / "crate20k.sqlite"
    conn = sample_library._open_db(db)
    try:
        sample_library._ensure_vec_blob_columns(conn)
        conn.executemany(
            "INSERT INTO samples (path, mtime_ns, size_bytes, filename, folder, category, duration_sec, "
            "sample_rate, channels, rms_dbfs, peak_dbfs, crest_db, centroid_hz, sub_ratio, low_mid_ratio, "
            "mid_ratio, high_ratio, attack_ms, tonality, root_note, root_midi, key_scale, bpm, "
            "feature_vec, feature_vec_v2, rolloff_hz, flatness, zcr, decay_ms, feature_vec_v2_blob, feature_vec_blob) "
            "VALUES (" + ",".join("?" * 31) + ")",
            rows,
        )
        conn.commit()
    finally:
        conn.close()

    # Warm page cache, then measure median latency across 5 calls (< 70 ms target).
    sample_library.search_samples(query="punchy kick", similar_to=anchor, limit=10, db_path=db)
    times_ms: list[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        res = sample_library.search_samples(query="punchy kick", similar_to=anchor, limit=10, db_path=db)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = sorted(times_ms)[2]
    assert res["ok"] is True and res["returned"] == 10
    budget_ms = 250.0 if os.environ.get("CI") else 70.0
    assert median_ms < budget_ms, f"20k similar_to + query median {median_ms:.1f} ms exceeded {budget_ms:.0f} ms ({times_ms})"

    # Verify the general path (with literal token) also omits TEXT JSON columns when zero NULL BLOBs exist.
    traced_sql: list[str] = []
    orig_open = sample_library._open_db

    def _tracing_open(db_p: Path, *, read_only: bool = False) -> sqlite3.Connection:
        c = orig_open(db_p, read_only=read_only)
        c.set_trace_callback(traced_sql.append)
        return c

    monkeypatch.setattr(sample_library, "_open_db", _tracing_open)
    res_lit = sample_library.search_samples(query="Pack punchy kick", similar_to=anchor, limit=10, db_path=db)
    monkeypatch.undo()
    assert res_lit["ok"] is True and res_lit["returned"] == 10
    main_selects = [s for s in traced_sql if "FROM samples" in s and "feature_vec_v2_blob" in s and "SELECT 1" not in s and "mtime_ns" not in s]
    assert main_selects, traced_sql
    for sel in main_selects:
        select_head = sel.split("FROM samples", 1)[0]
        assert ", feature_vec," not in select_head and not select_head.rstrip().endswith(", feature_vec"), sel
        assert ", feature_vec_v2," not in select_head and not select_head.rstrip().endswith(", feature_vec_v2"), sel

    # Exact parity against JSON-only legacy DB on 250-row subset.
    db_fast = tmp_path / "p_fast.sqlite"
    db_json = tmp_path / "p_json.sqlite"
    c1 = sample_library._open_db(db_fast)
    c2 = sample_library._open_db(db_json)
    try:
        sample_library._ensure_vec_blob_columns(c1)
        c1.executemany(
            "INSERT INTO samples (path, mtime_ns, size_bytes, filename, folder, category, duration_sec, "
            "sample_rate, channels, rms_dbfs, peak_dbfs, crest_db, centroid_hz, sub_ratio, low_mid_ratio, "
            "mid_ratio, high_ratio, attack_ms, tonality, root_note, root_midi, key_scale, bpm, "
            "feature_vec, feature_vec_v2, rolloff_hz, flatness, zcr, decay_ms, feature_vec_v2_blob, feature_vec_blob) "
            "VALUES (" + ",".join("?" * 31) + ")",
            rows[:250],
        )
        c1.commit()
        c2.executemany("INSERT INTO samples VALUES (" + ",".join("?" * 29) + ")", [r[:29] for r in rows[:250]])
        c2.commit()
    finally:
        c1.close()
        c2.close()

    r_fast = sample_library.search_samples(query="punchy kick", similar_to=anchor, limit=15, db_path=db_fast)
    monkeypatch.setattr(sample_library, "_backfill_vec_blobs_best_effort", lambda *_a, **_k: False)
    r_json = sample_library.search_samples(query="punchy kick", similar_to=anchor, limit=15, db_path=db_json)
    assert [(x["filename"], x["score"], x["similarity"]) for x in r_fast["results"]] == [
        (x["filename"], x["score"], x["similarity"]) for x in r_json["results"]
    ]


# ---------------------------------------------------------------------------
# 3. [R6-2 P1 #1] Voice-to-MIDI dynamic contrast & shallow legato dips
# ---------------------------------------------------------------------------


@needs_audio
def test_r6_2_voice_to_midi_dynamic_contrast_shallow_dips_and_vibrato(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    sr = 22050

    def _synth_events(
        events: list[tuple[float, float, float, float]],
        *,
        vib_cents: float = 0.0,
        vib_hz: float = 5.5,
        am_depth: float = 0.0,
    ) -> Any:
        dur = max(t + d for _, t, d, _ in events) + 0.2
        y = np.zeros(int(sr * dur), dtype=np.float32)
        for midi, t0, d, amp in events:
            i0, i1 = int(t0 * sr), int((t0 + d) * sr)
            tt = np.arange(i1 - i0) / sr
            m_curve = midi + (vib_cents / 100.0) * np.sin(2.0 * math.pi * vib_hz * tt)
            freq = 440.0 * (2.0 ** ((m_curve - 69.0) / 12.0))
            ph = 2.0 * math.pi * np.cumsum(freq) / sr
            env = np.minimum(1.0, tt / 0.015) * np.minimum(1.0, (d - tt) / 0.025)
            if am_depth > 0.0:
                env = env * (1.0 - am_depth * 0.5 * (1.0 - np.cos(2.0 * math.pi * vib_hz * tt)))
            sig = (0.65 * np.sin(ph) + 0.25 * np.sin(2.0 * ph) + 0.10 * np.sin(3.0 * ph)) * env * amp
            y[i0:i1] += sig.astype(np.float32)
        return y

    # 1. Dynamic-contrast melody with -12 dB soft passages (450 ms and 120 ms) -> F1 == 1.000!
    dc_events = [
        (69, 0.00, 0.45, 1.00),
        (72, 0.45, 0.45, 0.25),
        (71, 0.90, 0.45, 0.25),
        (69, 1.35, 0.45, 1.00),
        (67, 1.80, 0.45, 0.25),
        (69, 2.25, 0.45, 1.00),
    ]
    dc_wav = tmp_path / "dynamic_contrast.wav"
    sf.write(str(dc_wav), _synth_events(dc_events), sr)
    dc_notes = v2m.transcribe_monophonic(dc_wav)
    dc_f1 = _note_f1([(n.midi, n.start_sec) for n in dc_notes], [(int(m), t) for m, t, _, _ in dc_events])
    assert dc_f1 == 1.0, f"expected dynamic-contrast F1 == 1.0, got {dc_f1:.3f}: {dc_notes}"

    dc_short = [(69, 0.00, 0.40, 1.00), (72, 0.40, 0.12, 0.25), (69, 0.52, 0.40, 1.00)]
    dcs_wav = tmp_path / "dynamic_contrast_short.wav"
    sf.write(str(dcs_wav), _synth_events(dc_short), sr)
    dcs_notes = v2m.transcribe_monophonic(dcs_wav)
    dcs_f1 = _note_f1([(n.midi, n.start_sec) for n in dcs_notes], [(int(m), t) for m, t, _, _ in dc_short])
    assert dcs_f1 == 1.0, f"expected short soft-note F1 == 1.0, got {dcs_f1:.3f}: {dcs_notes}"

    # Direct unit test of _detect_reattack_splits valley duration cap (<= 140 ms).
    rms_plateau = np.ones(120, dtype=np.float64)
    rms_plateau[30:55] = 0.25  # 25 frames ~= 290 ms > 140 ms -> must NOT emit breath split!
    splits_plateau = v2m._detect_reattack_splits(
        rms_plateau, np.zeros(120), sr=22050, hop_length=256, min_note_sec=0.08
    )
    assert splits_plateau == {}, f"sustained 290 ms soft passage should not emit breath split: {splits_plateau}"

    # 2. Shallow legato repeated-note dips (-4.0 dB to -5.7 dB) -> F1 == 1.000!
    gt_hook = [(m, idx * 0.45) for idx, m in enumerate([69, 69, 69, 69, 72, 72])]
    for dip_db in (4.0, 4.5, 5.0, 5.7):
        dip_amp = 10.0 ** (-dip_db / 20.0)
        depth = 1.0 - dip_amp
        dur_c = 6 * 0.45 + 0.2
        t_c = np.arange(int(dur_c * sr)) / sr
        env_c = np.ones_like(t_c)
        midi_c = np.full_like(t_c, 69.0)
        for idx, m in enumerate([69, 69, 69, 69, 72, 72]):
            t0, t1 = idx * 0.45, (idx + 1) * 0.45
            midi_c[(t_c >= t0) & (t_c < t1)] = m
            if idx > 0:
                env_c *= 1.0 - depth * np.exp(-0.5 * ((t_c - t0) / 0.020) ** 2)
        env_c *= (t_c < 6 * 0.45).astype(float)
        ph_c = 2.0 * math.pi * np.cumsum(440.0 * (2.0 ** ((midi_c - 69.0) / 12.0))) / sr
        y_dip = ((0.65 * np.sin(ph_c) + 0.25 * np.sin(2.0 * ph_c)) * env_c).astype(np.float32)
        dip_wav = tmp_path / f"legato_dip_{dip_db}.wav"
        sf.write(str(dip_wav), y_dip, sr)
        dip_notes = v2m.transcribe_monophonic(dip_wav)
        f1_dip = _note_f1([(n.midi, n.start_sec) for n in dip_notes], gt_hook)
        assert f1_dip == 1.0, f"shallow -{dip_db} dB dip expected F1 == 1.0, got {f1_dip:.3f}: {dip_notes}"

    # 3. ±40 cent vibrato (4.5 / 5.5 / 6.5 Hz, pure FM and up to 35% AM) -> 1 single note, 0 false splits!
    for vib_hz in (4.5, 5.5, 6.5):
        for am_depth in (0.0, 0.35):
            vib_wav = tmp_path / f"vib40_{vib_hz}_{am_depth}.wav"
            sf.write(
                str(vib_wav),
                _synth_events([(69, 0.0, 1.6, 1.0)], vib_cents=40.0, vib_hz=vib_hz, am_depth=am_depth),
                sr,
            )
            vib_notes = v2m.transcribe_monophonic(vib_wav)
            assert len(vib_notes) == 1 and vib_notes[0].midi == 69, (
                f"±40c vibrato ({vib_hz} Hz, am={am_depth}) falsely split into {vib_notes}"
            )


# ---------------------------------------------------------------------------
# 4. [R6-2 P1 #2, R6-2 P2 #2, R6-3A P2] DSP residual gate, Drop phase & warning
# ---------------------------------------------------------------------------


@needs_dsp
def test_r6_2_remix_dsp_residual_gate_blocks_ghost_chords_and_keeps_real_chords(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf
    from scipy import signal

    sr = 22050
    dur = 8.0
    n = int(sr * dur)
    rng = np.random.default_rng(77)

    # Shared drums + saturated 808 bassline (4 bars @ 120 BPM).
    bass = np.zeros(n, dtype=np.float64)
    for bi, m in enumerate((36, 43, 41, 39)):
        i0, i1 = int(bi * 2.0 * sr), int((bi * 2.0 + 1.8) * sr)
        tt = np.arange(i1 - i0) / sr
        f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
        bass[i0:i1] += 0.50 * np.tanh(1.8 * (np.sin(2.0 * math.pi * f0 * tt) + 0.3 * np.sin(4.0 * math.pi * f0 * tt)))

    dl = np.zeros(n, dtype=np.float64)
    dr = np.zeros(n, dtype=np.float64)
    sos_bp = signal.butter(3, [300.0 / (sr / 2.0), 4500.0 / (sr / 2.0)], btype="bandpass", output="sos")
    for b in range(16):
        i0 = int(b * 0.5 * sr)
        ln = min(int(0.15 * sr), n - i0)
        tk = np.arange(ln) / sr
        k = 0.65 * np.sin(2.0 * math.pi * np.cumsum(52.0 + 130.0 * np.exp(-tk * 40.0)) / sr) * np.exp(-tk * 16.0)
        dl[i0 : i0 + ln] += k
        dr[i0 : i0 + ln] += k
    for b in range(8):
        i0 = int((b * 1.0 + 0.5) * sr)
        ln = min(int(0.45 * sr), n - i0)
        ts = np.arange(ln) / sr
        dl[i0 : i0 + ln] += 0.42 * signal.sosfilt(sos_bp, rng.normal(0.0, 1.0, ln)) * np.exp(-ts * 6.0)
        dr[i0 : i0 + ln] += 0.42 * signal.sosfilt(sos_bp, rng.normal(0.0, 1.0, ln)) * np.exp(-ts * 6.0)

    # A. Drums+bass-only loop (NO chords!) -> MUST produce 0 ghost chords!
    pk_db = max(float(np.max(np.abs(bass + dl))), float(np.max(np.abs(bass + dr))), 1e-6)
    db_only_wav = tmp_path / "drums_bass_only.wav"
    sf.write(
        str(db_only_wav),
        np.column_stack([(bass + dl) / pk_db * 0.9, (bass + dr) / pk_db * 0.9]).astype(np.float32),
        sr,
        subtype="PCM_24",
    )
    flp_db = tmp_path / "drums_bass_only.flp"
    res_db = stem_separation.remix_audio_to_flp(
        db_only_wav, flp_db, stems_dir=tmp_path / "stems_db",
        style="trap", target_bpm=120.0, backend="dsp", bars=4, dry_run=False,
    )
    assert res_db["ok"] is True
    assert res_db["stem_transcription"]["chords"]["used"] is False
    assert res_db["stem_transcription"]["chords"]["chord_count"] == 0
    parsed_db = flp_parser.inspect_flp(flp_db)
    assert "Remix Chords" not in [c["name"] for c in parsed_db["channels"]]
    assert "Remix Chords" not in [p["name"] for p in parsed_db["patterns"]]

    # B. Real chord+drums+bass mix -> MUST still compile every chord!
    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    for t0, t1, midis in ((0.0, 4.0, (60, 63, 67)), (4.0, 8.0, (65, 68, 72))):
        i0, i1 = int(t0 * sr), int(t1 * sr)
        tt = np.arange(i1 - i0) / sr
        for m in midis:
            tone = 0.16 * np.sin(2.0 * math.pi * (440.0 * 2.0 ** ((m - 69) / 12.0)) * tt)
            pad_l[i0:i1] += tone
            pad_r[i0:i1] -= tone
    pk_ch = max(float(np.max(np.abs(bass + dl + pad_l))), float(np.max(np.abs(bass + dr + pad_r))), 1e-6)
    ch_wav = tmp_path / "drums_bass_chords.wav"
    sf.write(
        str(ch_wav),
        np.column_stack([(bass + dl + pad_l) / pk_ch * 0.9, (bass + dr + pad_r) / pk_ch * 0.9]).astype(np.float32),
        sr,
        subtype="PCM_24",
    )
    flp_ch = tmp_path / "drums_bass_chords.flp"
    res_ch = stem_separation.remix_audio_to_flp(
        ch_wav, flp_ch, stems_dir=tmp_path / "stems_ch",
        style="trap", target_bpm=120.0, backend="dsp", bars=4, dry_run=False,
    )
    assert res_ch["ok"] is True
    assert res_ch["stem_transcription"]["chords"]["used"] is True
    assert res_ch["stem_transcription"]["chords"]["chord_count"] >= 2
    parsed_ch = flp_parser.inspect_flp(flp_ch)
    assert "Remix Chords" in [c["name"] for c in parsed_ch["channels"]]
    assert "Remix Chords" in [p["name"] for p in parsed_ch["patterns"]]


@needs_dsp
def test_r6_2_remix_drop_midi_patterns_phase_aligned_with_vocals_and_dsp_warning(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    sr = 22050
    dur = 16.0  # 8 full bars @ 120 BPM
    n = int(sr * dur)
    tt_all = np.arange(n) / sr

    bass = np.zeros(n)
    for bi, m in enumerate([36, 41, 43, 39, 36, 41, 43, 39]):
        i0, i1 = int(bi * 2.0 * sr), int((bi * 2.0 + 1.8) * sr)
        tt = np.arange(i1 - i0) / sr
        bass[i0:i1] += 0.45 * np.sin(2.0 * math.pi * (440.0 * 2.0 ** ((m - 69) / 12.0)) * tt)
    pad_l = np.zeros(n)
    pad_r = np.zeros(n)
    for bi, midis in enumerate([(60, 63, 67), (65, 68, 72), (67, 70, 74), (63, 67, 70)] * 2):
        i0, i1 = int(bi * 2.0 * sr), int((bi + 1) * 2.0 * sr)
        tt = np.arange(i1 - i0) / sr
        for m in midis:
            s = 0.14 * np.sin(2.0 * math.pi * (440.0 * 2.0 ** ((m - 69) / 12.0)) * tt)
            pad_l[i0:i1] += s
            pad_r[i0:i1] -= s
    vox = 0.35 * np.sin(2.0 * math.pi * 523.25 * tt_all)
    mix_wav = tmp_path / "song_8bar.wav"
    left = bass + pad_l + vox
    right = bass + pad_r + vox
    pk = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-6)
    sf.write(str(mix_wav), np.column_stack([left / pk * 0.9, right / pk * 0.9]).astype(np.float32), sr)

    # [R6-3A P2]: separate_stems with backend="dsp" returns clear warning + backend_note!
    sep = stem_separation.separate_stems(mix_wav, output_dir=tmp_path / "sep_warn", backend="dsp")
    assert sep["ok"] is True and sep["backend"] == "dsp"
    assert isinstance(sep.get("warning"), str) and "dsp" in sep["warning"].lower()
    assert "demucs" in sep["warning"].lower() or "roformer" in sep["warning"].lower()
    assert isinstance(sep.get("backend_note"), str) and "dsp" in sep["backend_note"].lower()
    assert "demucs" in sep["backend_note"].lower() and "bs_roformer" in sep["backend_note"].lower()

    # [R6-2 P2 #2]: Remix Drop MIDI patterns stay 100% phase-aligned with continuous Stem - Vocals!
    out_flp = tmp_path / "phase_aligned_8bar.flp"
    res = stem_separation.remix_audio_to_flp(
        mix_wav, out_flp, stems_dir=tmp_path / "stems_pa",
        style="trap", target_bpm=120.0, backend="dsp", bars=8, dry_run=False,
    )
    assert res["ok"] is True
    assert "warning" in res["separation"] and "backend_note" in res["separation"]

    parsed = flp_parser.inspect_flp(out_flp)
    arr = parsed["arrangements"][0]
    ppq = parsed["ppq"]
    bar_ticks = ppq * 4
    markers = {m["name"]: m["position_ticks"] for m in arr["markers"]}
    assert markers["Intro"] == 0
    assert markers["Drop"] == 2 * bar_ticks  # bar 3 (0-based bar 2)

    # Every audio stem clip AND every compiled MIDI pattern clip starts at tick 0 (bar 1)
    # and spans the full 8 bars, so bars 3..8 in the Drop align 1:1 with bars 3..8 of vocals!
    ch_clips = [c for c in arr["clips"] if c.get("kind") == "channel"]
    pat_clips = [c for c in arr["clips"] if c.get("kind") == "pattern"]
    assert ch_clips and pat_clips
    assert all(c["position_ticks"] == 0 for c in ch_clips)
    assert all(c["position_ticks"] == 0 for c in pat_clips), f"Phase-shifted pattern clip found: {pat_clips}"
    assert all(c["length_ticks"] == 8 * bar_ticks for c in pat_clips), pat_clips


# ---------------------------------------------------------------------------
# 5. [R6-2 P2 #3 & #4] Exact BPM in song_to_dnb_flip, quiet silent librosa,
#    and Patch Mine compact row source_version + handoff_hint
# ---------------------------------------------------------------------------


@needs_audio
def test_r6_2_song_to_dnb_flip_nails_exact_124_bpm_over_librosa_drift(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    # Synthesize an exact 124.00 BPM 4-bar house beat + melody (librosa beat_track drifts to ~123.05 BPM!).
    sr = 22050
    bpm = 124.0
    beat_sec = 60.0 / bpm
    dur = 16.0 * beat_sec  # exact 4 bars
    n = int(round(sr * dur))
    y = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(124)

    for b in range(16):
        i0 = int(round(b * beat_sec * sr))
        ln = min(int(0.16 * sr), n - i0)
        if ln > 0:
            tk = np.arange(ln) / sr
            y[i0 : i0 + ln] += 0.70 * np.sin(2.0 * math.pi * np.cumsum(52.0 + 130.0 * np.exp(-tk * 40.0)) / sr) * np.exp(-tk * 16.0)
        if b % 2 == 1:
            ln_s = min(int(0.14 * sr), n - i0)
            if ln_s > 0:
                ts = np.arange(ln_s) / sr
                y[i0 : i0 + ln_s] += 0.35 * rng.normal(0.0, 1.0, ln_s) * np.exp(-ts * 18.0)
    # Add a clear A-minor melody on top.
    for bi, m in enumerate((69, 72, 76, 74)):
        i0 = int(round(bi * 4.0 * beat_sec * sr))
        i1 = min(n, int(round((bi * 4.0 + 2.0) * beat_sec * sr)))
        tt = np.arange(i1 - i0) / sr
        y[i0:i1] += 0.25 * np.sin(2.0 * math.pi * (440.0 * 2.0 ** ((m - 69) / 12.0)) * tt)

    loop_wav = tmp_path / "house_124bpm.wav"
    sf.write(str(loop_wav), (y / max(float(np.max(np.abs(y))), 1e-6) * 0.9).astype(np.float32), sr)

    reg = _ToolRegistrar()
    audio_tools.register(reg)
    res = reg.tools["song_to_dnb_flip"](
        audio_path=str(loop_wav),
        target_bpm=174.0,
        dnb_style="modern",
        dnb_bars=4,
        dry_run=True,
    )
    assert res["ok"] is True
    assert res["source_bpm_used"] == pytest.approx(124.0, abs=0.15), res
    assert res["detected_bpm"] == pytest.approx(124.0, abs=0.2), res


@needs_audio
def test_r6_2_audio_analysis_silent_wavs_emit_zero_librosa_warnings(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    sr = 22050
    cases = [
        ("silent_2s.wav", np.zeros(sr * 2, dtype=np.float32)),
        ("near_silent_2s.wav", np.full(sr * 2, 1e-7, dtype=np.float32)),
        ("short_silent.wav", np.zeros(512, dtype=np.float32)),
        ("subnormal.wav", np.full(sr, 1e-40, dtype=np.float32)),
    ]
    for fname, arr in cases:
        wav_path = tmp_path / fname
        sf.write(str(wav_path), arr, sr, subtype="FLOAT")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            analysis = audio_analysis.analyze_audio(wav_path, extract_melody=True)
        bad_warnings = [
            w for w in caught if issubclass(w.category, (UserWarning, RuntimeWarning))
        ]
        assert bad_warnings == [], f"{fname} emitted warnings: {[str(w.message) for w in bad_warnings]}"
        assert analysis.tempo_bpm == 0.0
        assert analysis.beats_sec == []
        assert analysis.onsets_sec == []
        assert analysis.notes == []


def test_r6_2_plugin_patch_mine_search_compact_source_version_and_handoff_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_rows = [
        {
            "id": 7,
            "kind": "channel",
            "source_kind": "fst_generator",
            "origin": "factory",
            "name": "Dark 808 Sub",
            "plugin": "Sytrus",
            "plugins": ["Sytrus"],
            "role_tags": ["bass", "808"],
            "source_version": "26.1.7",
            "source_path": r"C:\FL\Presets\Dark 808 Sub.fst",
            "channel_index": None,
            "mixer_track": None,
            "ch_type": 2,
            "color_bgr": 0,
            "sample_path": None,
            "slot_count": 0,
            "slots": [],
            "warnings": [],
            "sha256": "a" * 64,
        },
        {
            "id": 12,
            "kind": "mixer",
            "source_kind": "fst_mixer",
            "origin": "user",
            "name": "Vocal Chain",
            "plugin": "Fruity Parametric EQ 2",
            "plugins": ["Fruity Parametric EQ 2", "Fruity Limiter"],
            "role_tags": ["vocal"],
            "source_version": "24.2.1",
            "source_path": r"C:\FL\Mixer\Vocal Chain.fst",
            "channel_index": None,
            "mixer_track": 3,
            "ch_type": None,
            "color_bgr": 0,
            "sample_path": None,
            "slot_count": 2,
            "slots": [
                {"slot": 0, "plugin": "Fruity Parametric EQ 2", "display_name": "EQ", "state_bytes": 1024},
                {"slot": 1, "plugin": "Fruity Limiter", "display_name": "Lim", "state_bytes": 2048},
            ],
            "warnings": [],
            "sha256": "b" * 64,
        },
    ]
    monkeypatch.setattr(
        patch_mine,
        "search_patches",
        lambda *_a, **_k: {"ok": True, "db_path": "mem.sqlite", "count": 2, "indexed_total": 2, "results": fake_rows},
    )

    reg = _ToolRegistrar()
    plugin_tools.register(reg)
    search_fn = reg.tools["plugin_patch_mine_search"]

    compact = search_fn(query="", limit=10, include_slots_detail=False)
    assert compact["ok"] is True
    assert isinstance(compact.get("handoff_hint"), str) and "\n" not in compact["handoff_hint"]
    assert '{"patch_id": row["id"]}' in compact["handoff_hint"]
    assert "flp_build" in compact["handoff_hint"]
    assert compact["results"][0]["source_version"] == "26.1.7"
    assert compact["results"][1]["source_version"] == "24.2.1"
    assert compact["results"][1]["slots"] == ["Fruity Parametric EQ 2", "Fruity Limiter"]
    assert "sha256" not in compact["results"][0]

    detailed = search_fn(query="", limit=10, include_slots_detail=True)
    assert detailed["ok"] is True
    assert '{"patch_id": row["id"]}' in detailed["handoff_hint"]
    assert isinstance(detailed["results"][1]["slots"][0], dict)
