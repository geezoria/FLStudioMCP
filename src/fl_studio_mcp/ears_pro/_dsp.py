"""Spectral measurement, audio decoding, and section-aware energy/dynamics DSP."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Sequence

from .. import loudness
from ._profiles import (
    BAND_CENTERS,
    BAND_EDGES,
    GENRE_PROFILES,
    MAX_ANALYSIS_SECONDS,
    MAX_HZ,
    MIN_SPECTRUM_SECONDS,
    N_BANDS,
    _DROP_WORDS,
    _FLOOR_DB,
    _attr,
    _db10,
    _finite,
    _genre_bands,
    _interp_log,
    _r,
)


# ---------------------------------------------------------------------------
# Spectra
# ---------------------------------------------------------------------------


def band_spectrum(path: str | os.PathLike) -> dict[str, Any]:
    """1/3-octave band levels of a mono-summed WAV, relative to total power (dB).

    Returns ``centers_hz``, ``relative_db`` (30 values), ``valid`` (False above
    Nyquist), ``sample_rate`` and ``seconds``. Raises ``ValueError`` on silence
    and on clips shorter than ``MIN_SPECTRUM_SECONDS``, whose spectrum is too
    coarse to fit an EQ to.
    """
    import numpy as np
    import soundfile as sf
    from scipy import signal

    p = Path(path)
    if p.is_file() and p.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    min_sec = _attr("MIN_SPECTRUM_SECONDS", MIN_SPECTRUM_SECONDS)
    try:
        with sf.SoundFile(str(path)) as src:
            rate, frames = src.samplerate, src.frames
            if not frames or rate < 8000:
                raise ValueError(f"Expected nonempty audio at 8 kHz or above: {path}")
            if frames < max(256, int(min_sec * rate)):
                raise ValueError(f"Audio is too short for a spectral fit ({frames / rate:.3f} s; need at least "
                                 f"{min_sec:g} s): {path}")
            nper = min(32768, 2 ** int(math.ceil(math.log2(rate / 2))))
            if frames < nper:
                nper = max(256, 2 ** int(math.floor(math.log2(max(frames, 256)))))
            acc = None
            weight = 0
            freqs = None
            for x in src.blocks(blocksize=max(nper * 8, rate * 10), dtype="float64", always_2d=True):
                if not np.isfinite(x).all():
                    raise ValueError("Audio contains non-finite (NaN/Inf) samples")
                if x.shape[1] > 2:
                    x = loudness.downmix_to_stereo(x, keep_mono=True)
                mono = x.mean(axis=1)
                if len(mono) < nper:
                    if acc is not None:
                        continue
                    mono = np.pad(mono, (0, nper - len(mono)))
                freqs, psd = signal.welch(mono, fs=rate, nperseg=nper, detrend=False)
                acc = psd * len(mono) if acc is None else acc + psd * len(mono)
                weight += len(mono)
    except sf.LibsndfileError as exc:
        raise ValueError(f"Could not decode audio file '{path}': {exc}") from exc
    if acc is None or not weight:
        raise ValueError(f"No audio frames in {path}")
    psd = acc / weight
    df = float(freqs[1] - freqs[0])
    total = float(psd.sum() * df)
    if total <= 1e-20:
        raise ValueError(f"Audio is silent: {path}")
    nyquist = rate / 2
    rel, valid = [], []
    for (lo, hi), center in zip(BAND_EDGES, BAND_CENTERS):
        mask = (freqs >= lo) & (freqs < hi)
        if mask.any():
            power = float(psd[mask].sum() * df)
        else:
            power = float(np.interp(center, freqs, psd) * (hi - lo))
        rel.append(max(_FLOOR_DB, _db10(power / total)))
        valid.append(hi < nyquist * 0.98)
    return {"centers_hz": list(BAND_CENTERS), "relative_db": rel, "valid": valid,
            "sample_rate": rate, "seconds": frames / rate}


def six_band_db(relative_db: Sequence[float]) -> dict[str, float]:
    """Aggregate a 30-band relative spectrum into ``loudness.BANDS`` (Sub…Air)."""
    loud_mod = _attr("loudness", loudness)
    out = {}
    for name, lo, hi, _ in loud_mod.BANDS:
        power = sum(10 ** (v / 10) for c, v in zip(BAND_CENTERS, relative_db) if lo <= c < hi)
        out[name] = _db10(power)
    return out


def _as_spectrum(value: Any, name: str) -> dict[str, Any] | None:
    """Return a spectrum dict for a path / 30-value list / spectrum dict, else None."""
    if isinstance(value, dict) and "relative_db" in value:
        rel = [_finite(v, name) for v in value["relative_db"]]
        valid = list(value.get("valid") or [True] * len(rel))
    elif isinstance(value, (list, tuple)):
        rel = [_finite(v, name) for v in value]
        valid = [True] * len(rel)
    elif isinstance(value, (str, os.PathLike)) and Path(value).is_file():
        return _attr("band_spectrum", band_spectrum)(value)
    else:
        return None
    if len(rel) != N_BANDS:
        raise ValueError(f"{name} must have {N_BANDS} band values, got {len(rel)}")
    return {"relative_db": rel, "valid": valid,
            "sample_rate": value.get("sample_rate") if isinstance(value, dict) else None}


def spectral_delta_db(current: Any, target: Any) -> dict[str, Any]:
    """Level-matched 30-band difference ``current - target`` in dB.

    ``current`` is a WAV path, a 30-value relative spectrum or a ``band_spectrum``
    dict. ``target`` is any of those, a ``mix_converge`` genre name
    (``"modern_trap"``…), or an object/dict with ``bands_relative_db``. Genre
    targets only define six bands, so their delta is interpolated smoothly in
    log-frequency between the six band centres.
    """
    loud_mod = _attr("loudness", loudness)
    profiles = _attr("GENRE_PROFILES", GENRE_PROFILES)
    as_spec = _attr("_as_spectrum", _as_spectrum)
    genre_fn = _attr("_genre_bands", _genre_bands)
    six_band_fn = _attr("six_band_db", six_band_db)

    cur = as_spec(current, "current")
    if cur is None:
        raise ValueError(f"current must be an existing audio file or a {N_BANDS}-band spectrum")
    weights = [1.0 if ok else 0.0 for ok in cur["valid"]]
    genre = genre_fn(target)
    if genre is not None:
        label, bands = genre
        mix6 = six_band_fn(cur["relative_db"])
        pts = []
        for name, lo, hi, _ in loud_mod.BANDS:
            if name in bands and mix6.get(name, _FLOOR_DB) > _FLOOR_DB + 1:
                pts.append((math.sqrt(lo * min(hi, MAX_HZ * 1.2)), mix6[name] - bands[name]))
        if not pts:
            raise ValueError("Target defines no bands that overlap the mix spectrum")
        delta = [_interp_log(pts, f) for f in BAND_CENTERS]
    else:
        tgt = as_spec(target, "target")
        if tgt is None:
            raise ValueError(
                f"Unknown target {target!r}: pass a reference audio path, a {N_BANDS}-band spectrum "
                f"or a genre profile ({', '.join(sorted(profiles))})")
        label = "reference" if isinstance(target, (str, os.PathLike)) else "spectrum"
        delta = [c - t for c, t in zip(cur["relative_db"], tgt["relative_db"])]
        weights = [w if ok else 0.0 for w, ok in zip(weights, tgt["valid"])]
    # Half weight at the extremes, where room modes and anti-alias filters dominate.
    weights = [w * (0.5 if c < 30 or c > 16000 else 1.0) for w, c in zip(weights, BAND_CENTERS)]
    if sum(weights) <= 0:
        raise ValueError("No valid analysis bands (sample rate too low?)")
    mean = sum(d * w for d, w in zip(delta, weights)) / sum(weights)
    delta = [(d - mean) if w > 0 else 0.0 for d, w in zip(delta, weights)]
    return {"centers_hz": list(BAND_CENTERS), "delta_db": delta, "weights": weights, "target": label,
            "sample_rate": cur.get("sample_rate")}


# ---------------------------------------------------------------------------
# Section-aware energy & dynamics
# ---------------------------------------------------------------------------


def _read_audio(path: str | os.PathLike):
    import numpy as np
    import soundfile as sf

    p = Path(path)
    if p.is_file() and p.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    max_sec = _attr("MAX_ANALYSIS_SECONDS", MAX_ANALYSIS_SECONDS)
    try:
        with sf.SoundFile(str(path)) as src:
            rate = src.samplerate
            if not src.frames or rate < 4000:
                raise ValueError(f"Expected nonempty audio at 4 kHz or above: {path}")
            max_frames = int(math.floor(max_sec * rate))
            if src.frames > max_frames:
                raise ValueError(f"Audio exceeds the {max_sec:g} second analysis limit: {path}")
            chunks: list[Any] = []
            total = 0
            for block in src.blocks(blocksize=65536, dtype="float32", always_2d=True):
                if block.size == 0:
                    continue
                if not np.isfinite(block).all():
                    raise ValueError("Audio contains non-finite (NaN/Inf) samples")
                if total + len(block) > max_frames:
                    raise ValueError(f"Audio exceeds the {max_sec:g} second analysis limit: {path}")
                if block.shape[1] > 2:
                    block = loudness.downmix_to_stereo(block, keep_mono=True).astype(np.float32, copy=False)
                chunks.append(np.ascontiguousarray(block, dtype=np.float32))
                total += len(block)
    except sf.LibsndfileError as exc:
        raise ValueError(f"Could not decode audio file '{path}': {exc}") from exc
    if not chunks or total == 0:
        raise ValueError(f"Expected nonempty audio at 4 kHz or above: {path}")
    data = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
    return data, rate


def _marker_time(marker: Any) -> tuple[float, str | None]:
    if isinstance(marker, dict):
        for key in ("start_sec", "time", "seconds", "sec", "start"):
            if key in marker:
                return _finite(marker[key], "marker time"), marker.get("name") or marker.get("label")
        raise ValueError("Marker dicts need a 'start_sec' or 'time' field")
    return _finite(marker, "marker"), None


def section_bounds(duration: float, *, markers: Sequence[Any] | None = None, bpm: float | None = None,
                   bars_per_section: int = 8, beats_per_bar: float = 4.0,
                   labels: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Split ``duration`` seconds into sections by marker start times or by bars at ``bpm``."""
    if isinstance(duration, bool):
        raise ValueError("duration must be a positive finite number")
    duration = _finite(duration, "duration")
    if duration <= 0:
        raise ValueError("Audio has no duration")
    starts: list[tuple[float, str | None]] = []
    if markers:
        for m in markers:
            t, name = _marker_time(m)
            if 0 <= t < duration:
                starts.append((t, name))
        starts.sort(key=lambda s: s[0])
        dedup: list[tuple[float, str | None]] = []
        for t, name in starts:
            if dedup and t - dedup[-1][0] < 0.05:
                continue
            dedup.append((t, name))
        starts = dedup
        if not starts or starts[0][0] > 0.05:
            starts.insert(0, (0.0, "start"))
    elif bpm is not None:
        if isinstance(bpm, bool):
            raise ValueError("bpm must be a number between 20 and 400")
        bpm = _finite(bpm, "bpm")
        if not 20 <= bpm <= 400:
            raise ValueError("bpm must be between 20 and 400")
        if isinstance(bars_per_section, bool):
            raise ValueError("bars_per_section must be >= 1")
        bars_val = _finite(bars_per_section, "bars_per_section")
        if int(bars_val) < 1:
            raise ValueError("bars_per_section must be >= 1")
        if isinstance(beats_per_bar, bool):
            raise ValueError("beats_per_bar must be a finite number >= 0.25")
        bpb = _finite(beats_per_bar, "beats_per_bar")
        if bpb < 0.25:
            raise ValueError(f"beats_per_bar must be a finite number >= 0.25, got {beats_per_bar!r}")
        length = int(bars_val) * bpb * 60.0 / bpm
        count = max(1, int(math.ceil(duration / length - 1e-9)))
        if count > 1 and duration - (count - 1) * length < 0.25 * length:
            count -= 1  # fold a short tail into the last section
        starts = [(i * length, None) for i in range(count)]
    else:
        raise ValueError("Pass markers (start times in seconds) or bpm")
    out = []
    for i, (t, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else duration
        label = labels[i] if labels and i < len(labels) else (name or f"section_{i + 1}")
        out.append({"index": i, "label": str(label), "start_sec": t, "end_sec": end})
    return out


def _energy_score(lufs: float | None, centroid: float | None, crest: float | None,
                  width: float | None) -> float:
    if lufs is None:
        return 0.0
    loud = min(1.0, max(0.0, (lufs + 40) / 34))
    bright = min(1.0, max(0.0, math.log2(centroid / 250) / 5)) if centroid else 0.0
    dense = min(1.0, max(0.0, (18 - crest) / 12)) if crest is not None else 0.0
    wide = min(1.0, max(0.0, (width or 0.0) / 0.8))
    return round(100 * (0.6 * loud + 0.15 * bright + 0.15 * dense + 0.1 * wide), 1)


def _analyze_array(x, rate: int, bounds: list[dict[str, Any]], envelope_hop_sec: float) -> dict[str, Any]:
    import numpy as np
    from scipy import signal

    loud_mod = _attr("loudness", loudness)
    frames, channels = x.shape
    # Keep filter coefficients and running state in double precision. Only a
    # bounded block needs that precision, even across section boundaries.
    k_sos = np.asarray(loud_mod._k_filter(rate))
    low_sos = signal.butter(4, 200, fs=rate, output="sos")
    k_state = np.zeros((len(k_sos), 2, channels))
    low_state = np.zeros((len(low_sos), 2, channels))
    kpower = np.empty(frames, dtype=np.float32)
    low = np.empty_like(x)
    block_size = 65536
    for i in range(0, frames, block_size):
        sl = slice(i, i + block_size)
        block = x[sl].astype(np.float64)
        weighted, k_state = signal.sosfilt(k_sos, block, axis=0, zi=k_state)
        kpower[sl] = np.sum(weighted * weighted, axis=1)
        low[sl], low_state = signal.sosfilt(low_sos, block, axis=0, zi=low_state)
    hop = max(1, round(rate / 10))

    def lufs_of(a: int, b: int) -> float | None:
        n = (b - a) // hop
        if n < 4:
            return None
        energies = kpower[a:a + n * hop].reshape(n, hop).mean(axis=1, dtype=np.float64)
        gated = loud_mod._gated(loud_mod._windows(energies, 4), -10)
        if not len(gated):
            return None
        return 10 * math.log10(float(gated.mean())) - 0.691

    def corr(a, b) -> float | None:
        l, r = a - a.mean(), b - b.mean()
        den = math.sqrt(float(np.dot(l, l)) * float(np.dot(r, r)))
        return float(np.clip(np.dot(l, r) / den, -1, 1)) if den > 1e-20 else None

    sections = []
    for sec in bounds:
        a = max(0, int(round(sec["start_sec"] * rate)))
        b = min(frames, int(round(sec["end_sec"] * rate)))
        if a >= frames or b <= a:
            continue
        seg = x[a:b]
        power = float(np.mean(seg * seg))
        rms = 10 * math.log10(power) if power > 1e-20 else None
        peak = float(np.abs(seg).max())
        peak_db = 20 * math.log10(peak) if peak > 1e-10 else None
        ctx = x[max(0, a - 16):min(frames, b + 16)]
        tp = peak
        if len(ctx) >= 8:
            for i in range(0, len(ctx), block_size):
                # Overlap the FIR support to avoid artificial peaks at block edges.
                left = max(0, i - 16)
                up = signal.resample_poly(ctx[left:i + block_size + 16], 4, 1, axis=0, padtype="edge")
                start = 4 * (i - left)
                tp = max(tp, float(np.abs(up[start:start + 4 * block_size]).max()))
        tp_db = 20 * math.log10(tp) if tp > 1e-10 else None
        crest = peak_db - rms if peak_db is not None and rms is not None else None
        left_ch, right_ch = seg[:, 0].astype(np.float64), seg[:, -1].astype(np.float64)
        mid_vec = left_ch + right_ch
        side_vec = left_ch - right_ch
        mid_sq = float(np.dot(mid_vec, mid_vec))
        side_sq = float(np.dot(side_vec, side_vec))
        width = math.sqrt(side_sq / mid_sq) if mid_sq > 1e-12 * max(side_sq, 1.0) else None
        low_corr = corr(low[a:b, 0], low[a:b, -1])
        mono = seg.mean(axis=1)
        centroid = None
        if len(mono) >= 64 and power > 1e-20:
            f, p = signal.welch(mono, fs=rate, nperseg=min(4096, len(mono)), detrend=False)
            if p.sum() > 0:
                centroid = float((f * p).sum() / p.sum())
        lufs = lufs_of(a, b)
        sections.append({
            **sec, "start_sec": round(sec["start_sec"], 3), "end_sec": round(sec["end_sec"], 3),
            "integrated_lufs": _r(lufs), "rms_dbfs": _r(rms), "true_peak_dbtp": _r(tp_db),
            "crest_db": _r(crest), "stereo_width": _r(width, 3), "low_end_correlation": _r(low_corr, 3),
            "spectral_centroid_hz": _r(centroid, 1),
            "energy_score": _energy_score(lufs, centroid, crest, width)})

    n = frames // hop
    envelope: list[float] = []
    if n >= 4:
        momentary = loud_mod._windows(kpower[:n * hop].reshape(n, hop).mean(axis=1, dtype=np.float64), 4)
        step = max(1, round(envelope_hop_sec / 0.1))
        for i in range(0, len(momentary), step):
            v = float(momentary[i])
            envelope.append(round(max(-70.0, 10 * math.log10(v) - 0.691), 2) if v > 0 else -70.0)
    return {"sections": sections, "seconds": round(frames / rate, 3), "sample_rate": rate,
            "channels": channels,
            "envelope": {"hop_sec": max(1, round(envelope_hop_sec / 0.1)) * 0.1, "start_sec": 0.4,
                         "lufs": envelope, "floor_lufs": -70.0}}


def _contrast(sections: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    valid = [s for s in sections if s["integrated_lufs"] is not None]
    flags: list[str] = []
    if not valid:
        return {"drop_vs_intro_lufs_delta": None, "dynamic_range_health": {"status": "unknown"},
                "intro_index": None, "drop_index": None}, ["Every section is silent or too short to measure."]
    intro = next((s for s in valid if "intro" in s["label"].lower()), valid[0])
    drop = next((s for s in valid if any(w in s["label"].lower() for w in _DROP_WORDS)), None)
    if drop is None:
        drop = max(valid, key=lambda s: s["energy_score"])
    delta = drop["integrated_lufs"] - intro["integrated_lufs"]
    levels = [s["integrated_lufs"] for s in valid]
    spread = max(levels) - min(levels)
    loudest = max(valid, key=lambda s: s["integrated_lufs"])
    crests = [s["crest_db"] for s in valid if s["crest_db"] is not None]
    mean_crest = sum(crests) / len(crests) if crests else None
    energies = [s["energy_score"] for s in sections]
    if len(valid) < 2:
        status, summary = "unknown", "Only one measurable section."
    elif spread < 1.5:
        status, summary = "flat", "Sections sit within 1.5 LU of each other: little arrangement contrast."
    elif spread > 12:
        status, summary = "extreme", "Sections differ by more than 12 LU: quiet parts may get lost on playback."
    else:
        status, summary = "healthy", "Section loudness contrast is in a musical range."
    if loudest["crest_db"] is not None and loudest["crest_db"] < 6:
        status = "over_limited" if status in ("healthy", "flat") else status
        flags.append(f"'{loudest['label']}' has {loudest['crest_db']:.1f} dB crest factor: "
                     "the loudest part is heavily limited.")
    if drop is not intro:
        if delta < 0:
            flags.append(f"'{drop['label']}' is {-delta:.1f} LU quieter than '{intro['label']}'.")
        elif delta < 2:
            flags.append(f"'{drop['label']}' only lifts {delta:+.1f} LU over '{intro['label']}': "
                         "thin the intro or add weight to the drop.")
    for s in sections:
        if s["true_peak_dbtp"] is not None and s["true_peak_dbtp"] > -1:
            flags.append(f"'{s['label']}' true peak {s['true_peak_dbtp']:+.1f} dBTP exceeds -1 dBTP.")
        if s["low_end_correlation"] is not None and s["low_end_correlation"] < 0.3:
            flags.append(f"'{s['label']}' low-end correlation {s['low_end_correlation']:.2f}: check bass mono/phase.")
    if len(energies) >= 3 and max(energies) - min(energies) < 5:
        flags.append("Energy scores barely change across sections: the arrangement may feel static.")
    contrast = {
        "intro_index": intro["index"], "drop_index": drop["index"],
        "drop_vs_intro_lufs_delta": _r(delta),
        "loudest_index": loudest["index"],
        "quietest_index": min(valid, key=lambda s: s["integrated_lufs"])["index"],
        "section_lufs_range_lu": _r(spread),
        "energy_range": _r(max(energies) - min(energies), 1),
        "lufs_delta_vs_previous": [
            _r(s["integrated_lufs"] - p["integrated_lufs"])
            if s["integrated_lufs"] is not None and p["integrated_lufs"] is not None else None
            for p, s in zip(sections, sections[1:])],
        "dynamic_range_health": {"status": status, "summary": summary,
                                 "section_lufs_range_lu": _r(spread), "mean_crest_db": _r(mean_crest)},
    }
    return contrast, flags


def analyze_sections(path: str | os.PathLike, *, markers: Sequence[Any] | None = None,
                     bpm: float | None = None, bars_per_section: int = 8, beats_per_bar: float = 4.0,
                     labels: Sequence[str] | None = None, reference_path: str | os.PathLike | None = None,
                     reference_markers: Sequence[Any] | None = None, reference_bpm: float | None = None,
                     reference_labels: Sequence[str] | None = None,
                     envelope_hop_sec: float = 0.5,
                     spectrogram_png: str | os.PathLike | None = None,
                     comparison_png: str | os.PathLike | None = None) -> dict[str, Any]:
    """Per-section loudness, dynamics, width and brightness, plus section contrast.

    Sections start at ``markers`` (seconds, or dicts with ``start_sec``/``time``
    and ``name``) or every ``bars_per_section`` bars at ``bpm``. With
    ``reference_path`` the reference is cut the same way (its own markers/bpm
    when given) and compared section by section (mix minus reference). When
    ``spectrogram_png`` and/or ``comparison_png`` paths are supplied, those PNGs
    are written and advertised in ``_media_candidates`` for native MCP image
    responses.
    """
    from ._visuals import collect_media_candidates, render_section_comparison_png, render_spectrogram_png

    read_audio_fn = _attr("_read_audio", _read_audio)
    bounds_fn = _attr("section_bounds", section_bounds)
    analyze_fn = _attr("_analyze_array", _analyze_array)
    contrast_fn = _attr("_contrast", _contrast)
    spec_png_fn = _attr("render_spectrogram_png", render_spectrogram_png)
    cmp_png_fn = _attr("render_section_comparison_png", render_section_comparison_png)
    collect_fn = _attr("collect_media_candidates", collect_media_candidates)

    x, rate = read_audio_fn(path)
    bounds = bounds_fn(len(x) / rate, markers=markers, bpm=bpm, bars_per_section=bars_per_section,
                       beats_per_bar=beats_per_bar, labels=labels)
    result = analyze_fn(x, rate, bounds, envelope_hop_sec)
    del x
    contrast, flags = contrast_fn(result["sections"])
    out: dict[str, Any] = {"path": str(path), **result, "contrast": contrast, "flags": flags,
                           "reference": None, "comparison": None}
    if reference_path is not None:
        rx, rrate = read_audio_fn(reference_path)
        if reference_markers is None and reference_bpm is None:
            reference_markers, reference_bpm = markers, bpm
        rbounds = bounds_fn(len(rx) / rrate, markers=reference_markers, bpm=reference_bpm,
                            bars_per_section=bars_per_section, beats_per_bar=beats_per_bar,
                            labels=reference_labels or labels)
        ref = analyze_fn(rx, rrate, rbounds, envelope_hop_sec)
        rcontrast, rflags = contrast_fn(ref["sections"])
        out["reference"] = {"path": str(reference_path), **ref, "contrast": rcontrast, "flags": rflags}

        def diff(a, b):
            return _r(a - b) if a is not None and b is not None else None

        comparison = []
        for m, r in zip(result["sections"], ref["sections"]):
            comparison.append({
                "index": m["index"], "label": m["label"], "reference_label": r["label"],
                "lufs_delta": diff(m["integrated_lufs"], r["integrated_lufs"]),
                "energy_delta": diff(m["energy_score"], r["energy_score"]),
                "crest_delta_db": diff(m["crest_db"], r["crest_db"]),
                "width_delta": diff(m["stereo_width"], r["stereo_width"]),
                "centroid_ratio": _r(m["spectral_centroid_hz"] / r["spectral_centroid_hz"], 3)
                if m["spectral_centroid_hz"] and r["spectral_centroid_hz"] else None})
        out["comparison"] = comparison
        mdi, rdi = contrast["drop_vs_intro_lufs_delta"], rcontrast["drop_vs_intro_lufs_delta"]
        out["contrast"]["vs_reference"] = {
            "drop_vs_intro_lufs_delta_diff": diff(mdi, rdi),
            "section_lufs_range_diff": diff(contrast.get("section_lufs_range_lu"),
                                            rcontrast.get("section_lufs_range_lu"))}
        if mdi is not None and rdi is not None and rdi - mdi >= 2:
            flags.append(f"Reference drop lifts {rdi:+.1f} LU over its intro; yours lifts {mdi:+.1f} LU.")
        if len(result["sections"]) != len(ref["sections"]):
            flags.append(f"Section counts differ (mix {len(result['sections'])}, reference "
                         f"{len(ref['sections'])}); compared the first {len(comparison)}.")

    renders: dict[str, Any] = {}
    if spectrogram_png is not None:
        starts = [float(s["start_sec"]) for s in out.get("sections") or [] if s.get("start_sec")]
        renders["spectrogram"] = spec_png_fn(path, spectrogram_png, markers=starts)
    if comparison_png is not None:
        renders["comparison"] = cmp_png_fn(out, comparison_png)
    if renders:
        out["renders"] = renders
    out["_media_candidates"] = collect_fn(*renders.values())
    return out
