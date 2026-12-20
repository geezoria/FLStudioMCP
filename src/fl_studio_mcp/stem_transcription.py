"""Musical stem-to-MIDI transcription & micro-timing groove extraction engine.

Pure `numpy` / `scipy` / `soundfile` MIR engine (all heavy dependencies are
imported strictly lazily inside functions so core MCP server startup stays light):

- `transcribe_bass_stem`: Low-pass filtered (< 320 Hz) YIN fundamental pitch
  tracker (28-260 Hz) with median smoothing, octave-jump sanity checks, legato
  and re-articulation segmentation, and sustained pitch-glide detection that
  emits FL Studio Piano Roll `slide=True` notes.
- `transcribe_harmonic_stem`: Stereo-safe bar/beat-aligned 12-bin chromagram
  chord recognition (`major`, `minor`, `maj7`, `min7`, `dom7`, `sus2`, `sus4`,
  `dim`) with minimal voice-led MIDI chord notes and optional top-voice lead
  melody tracking (using optional `basic_pitch` if installed, else harmonic
  salience peak tracking).
- `extract_audio_groove`: High-resolution transient onset detector mapping hits
  to a 16th-note grid to compute per-step micro-timing offsets (`offset_ms`,
  `offset_fraction`), relative velocity profiles, aggregate `swing_pct` (50.0
  straight to 66.7 triplet swing), and a ready-to-apply groove template
  compatible with `compose_context.transfer_groove`.
"""

from __future__ import annotations

import importlib.util
import io
import logging
import math
import numbers
import os
import wave
from pathlib import Path
from typing import Any

from . import compose_context

log = logging.getLogger(__name__)

_NOTE_NAMES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_ENHARMONIC: dict[str, str] = {
    "DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#",
    "CB": "B", "FB": "E", "E#": "F", "B#": "C",
}
_SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
}

# Canonical chord templates: (quality_name, display_suffix, semitone_intervals)
CHORD_TEMPLATES: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("major", "", (0, 4, 7)),
    ("minor", "m", (0, 3, 7)),
    ("maj7", "maj7", (0, 4, 7, 11)),
    ("min7", "m7", (0, 3, 7, 10)),
    ("dom7", "7", (0, 4, 7, 10)),
    ("maj9", "maj9", (0, 4, 7, 11, 2)),
    ("min9", "m9", (0, 3, 7, 10, 2)),
    ("dom9", "9", (0, 4, 7, 10, 2)),
    ("add9", "add9", (0, 4, 7, 2)),
    ("m7b5", "m7b5", (0, 3, 6, 10)),
    ("sus2", "sus2", (0, 2, 7)),
    ("sus4", "sus4", (0, 5, 7)),
    ("7sus4", "7sus4", (0, 5, 7, 10)),
    ("dim", "dim", (0, 3, 6)),
    ("11", "11", (0, 7, 10, 2, 5)),
    ("11", "11", (0, 4, 7, 10, 2, 5)),
    ("11", "11", (0, 4, 7, 10, 5)),
    ("min11", "m11", (0, 3, 7, 10, 2, 5)),
    ("min11", "m11", (0, 3, 7, 10, 5)),
    ("13", "13", (0, 4, 7, 10, 2, 9)),
    ("13", "13", (0, 4, 7, 10, 9)),
    ("13", "13", (0, 4, 10, 2, 9)),
    ("maj13", "maj13", (0, 4, 7, 11, 2, 9)),
    ("min13", "m13", (0, 3, 7, 10, 2, 9)),
)

MAX_ANALYSIS_SEC = 240.0


def _require_dsp() -> tuple[Any, Any]:
    try:
        import numpy as np
        from scipy import signal
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Stem transcription requires optional `[audio]` dependencies (`numpy`, `scipy`). "
            'Install with: pip install "flmcp-studio[audio]"'
        ) from exc
    return np, signal


def _validate_num(name: str, value: Any, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or not (lo <= v <= hi):
        raise ValueError(f"{name} must be a finite number between {lo:g} and {hi:g}, got {value!r}")
    return v


def _read_wav_stdlib_stereo(path: Path) -> tuple[Any, int]:
    np, _ = _require_dsp()
    from .loudness import downmix_to_stereo

    if path.is_file() and path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = min(wf.getnframes(), int(sr * MAX_ANALYSIS_SEC) if sr > 0 else 0)
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError) as exc:
        raise ValueError(f"Could not decode audio file '{path}': {exc}") from exc

    if sr < 4000 or ch < 1 or not raw:
        raise ValueError(f"Invalid or empty WAV audio in {path.name}")
    if sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8)
        b = b[: len(b) - len(b) % 3].reshape(-1, 3).astype(np.int32)
        ints = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        ints = np.where(ints >= (1 << 23), ints - (1 << 24), ints)
        data = ints.astype(np.float64) / float(1 << 23)
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")

    usable = len(data) - (len(data) % ch)
    arr = data[:usable].reshape(-1, ch)
    stereo = downmix_to_stereo(arr, keep_mono=False) if ch != 2 else arr
    return np.ascontiguousarray(stereo, dtype=np.float64), int(sr)


def _load_stereo_audio(audio_path: str | os.PathLike[str]) -> tuple[Any, int]:
    """Decode WAV/FLAC/OGG/MP3 (and FL Studio Ogg-in-WAV) into float64 `(frames, 2)`."""
    np, _ = _require_dsp()
    from .loudness import downmix_to_stereo

    if not isinstance(audio_path, (str, os.PathLike)) or not str(audio_path).strip():
        raise ValueError("audio_path must be a file path")
    path = Path(audio_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    try:
        import soundfile as sf
    except (ImportError, OSError):
        sf = None

    if sf is not None:
        source: Any = str(path)
        try:
            info = sf.info(source)
        except Exception as exc:  # noqa: BLE001
            from .sample_library import _extract_embedded_ogg

            ogg = _extract_embedded_ogg(path)
            if ogg is None:
                if path.suffix.lower() == ".wav":
                    return _read_wav_stdlib_stereo(path)
                raise ValueError(f"Could not decode audio file '{path}': {exc}") from exc
            source = io.BytesIO(ogg)
            try:
                info = sf.info(source)
            except Exception as ogg_exc:  # noqa: BLE001
                raise ValueError(f"Could not decode audio file '{path}': {ogg_exc}") from ogg_exc
            source.seek(0)
        sr = int(info.samplerate)
        if sr < 4000:
            raise ValueError(f"Audio sample rate too low ({sr} Hz) in {path.name}")
        limit = int(sr * MAX_ANALYSIS_SEC)
        try:
            with sf.SoundFile(source) as fh:
                n_read = min(fh.frames, limit) if fh.frames > 0 else limit
                arr = fh.read(n_read, dtype="float64", always_2d=True)
        except sf.LibsndfileError as exc:
            raise ValueError(f"Could not decode audio file '{path}': {exc}") from exc
        if arr.size == 0:
            raise ValueError(f"Audio file contains zero frames: {path.name}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Audio contains non-finite (NaN/Inf) samples: {path.name}")
        stereo = downmix_to_stereo(arr, keep_mono=False) if arr.shape[1] != 2 else arr
        stereo = np.ascontiguousarray(stereo, dtype=np.float64)
        stereo[np.abs(stereo) < 1e-30] = 0.0
        return stereo, sr

    if path.suffix.lower() != ".wav":
        raise RuntimeError(
            f"Reading {path.suffix} requires optional `soundfile` (`pip install \"flmcp-studio[audio]\"`)."
        )
    stereo, sr = _read_wav_stdlib_stereo(path)
    if not np.all(np.isfinite(stereo)):
        raise ValueError(f"Audio contains non-finite (NaN/Inf) samples: {path.name}")
    stereo[np.abs(stereo) < 1e-30] = 0.0
    return stereo, sr


def _resolve_bpm(audio_path: Path, bpm: float | None, beats_per_bar: float) -> float:
    if bpm is not None:
        return round(_validate_num("bpm", bpm, 10.0, 522.0), 3)
    try:
        from . import drum_transcribe

        est = drum_transcribe.estimate_tempo(audio_path, beats_per_bar=beats_per_bar).get("bpm")
        if est is not None and math.isfinite(float(est)) and 40.0 <= float(est) <= 240.0:
            return round(float(est), 2)
    except Exception as exc:  # noqa: BLE001
        log.debug("Tempo estimation fallback for %s: %s", audio_path.name, exc)
    return 120.0


def _parse_key_scale(key: str | None) -> tuple[int, set[int]] | None:
    if not key or not key.strip():
        return None
    parts = key.strip().split()
    head = parts[0]
    root_raw = head[:2] if len(head) >= 2 and head[1] in ("#", "b", "B") else head[:1]
    canon = _ENHARMONIC.get(root_raw.upper(), root_raw.upper())
    if canon not in _NOTE_NAMES:
        return None
    root_pc = _NOTE_NAMES.index(canon)
    tail = (head[len(root_raw) :] + " " + " ".join(parts[1:])).strip().lower()
    if tail in ("m", "min", "minor"):
        scale = "minor"
    elif tail in ("maj", "major", ""):
        scale = "major" if tail else "minor"
    elif tail in _SCALE_INTERVALS:
        scale = tail
    else:
        scale = "minor"
    pcs = {(root_pc + iv) % 12 for iv in _SCALE_INTERVALS[scale]}
    return root_pc, pcs


# ---------------------------------------------------------------------------
# 1. Bass Stem Transcription (YIN F0 + Glide/Slide Detection)
# ---------------------------------------------------------------------------


def _yin_frame_f0(
    frame: Any,
    sr: float,
    min_lag: int,
    max_lag: int,
    threshold: float = 0.18,
) -> tuple[float | None, float]:
    """Estimate F0 (Hz) and confidence (0..1) of one frame via YIN CMNDF."""
    np, _ = _require_dsp()
    w = len(frame)
    max_tau = min(max_lag, w // 2)
    if max_tau <= min_lag + 1:
        return None, 0.0

    x = frame - float(np.mean(frame))
    x[np.abs(x) < 1e-30] = 0.0
    # Window length for difference comparisons: W_eff = w - max_tau
    w_eff = w - max_tau
    if w_eff < 16:
        return None, 0.0

    # Fast FFT-based YIN difference function:
    # d(tau) = sum_{j=0}^{w_eff-1} (x[j] - x[j+tau])^2
    #        = e0 + e_tau - 2 * xcorr(tau)
    x0 = x[:w_eff]
    e0 = float(np.dot(x0, x0))
    if e0 <= 1e-12:
        return None, 0.0

    sq = x * x
    csq = np.concatenate([[0.0], np.cumsum(sq)])
    taus = np.arange(max_tau + 1)
    e_tau = csq[taus + w_eff] - csq[taus]

    nfft = 1 << (w + w_eff - 1).bit_length()
    X_full = np.fft.rfft(x, nfft)
    X_ref = np.fft.rfft(x0, nfft)
    xcorr = np.fft.irfft(X_full * np.conj(X_ref), nfft)[: max_tau + 1]
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * xcorr)

    # Cumulative mean normalized difference function (CMNDF).
    cmndf = np.ones(max_tau + 1, dtype=np.float64)
    running = np.cumsum(diff[1:])
    idx = np.arange(1, max_tau + 1, dtype=np.float64)
    nonzero = running > 1e-15
    cmndf[1:] = np.where(nonzero, diff[1:] * idx / np.maximum(running, 1e-15), 1.0)

    # First local minimum below `threshold` in [min_lag, max_tau].
    search = cmndf[min_lag : max_tau + 1]
    tau = -1
    below = np.flatnonzero(search < threshold)
    if below.size > 0:
        cand = int(below[0]) + min_lag
        while cand + 1 <= max_tau and cmndf[cand + 1] < cmndf[cand]:
            cand += 1
        tau = cand
    else:
        cand = int(np.argmin(search)) + min_lag
        if float(cmndf[cand]) < 0.38:
            tau = cand

    if tau < min_lag or tau > max_tau:
        return None, 0.0

    val = float(cmndf[tau])
    refined_tau = float(tau)
    if 1 <= tau < max_tau:
        a, b, c = float(cmndf[tau - 1]), float(cmndf[tau]), float(cmndf[tau + 1])
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-12:
            shift = max(-0.5, min(0.5, 0.5 * (a - c) / denom))
            refined_tau = tau + shift

    f0 = sr / max(1e-6, refined_tau)
    conf = max(0.0, min(1.0, 1.0 - val))
    return f0, conf


def _median_smooth_voiced(midi_arr: Any, voiced: Any, radius: int = 2) -> Any:
    """Apply local 5-frame octave-spike filter and median smoothing strictly inside contiguous voiced runs."""
    np, _ = _require_dsp()
    out = midi_arr.copy()
    n = len(out)
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i
        while j < n and voiced[j]:
            j += 1
        seg = midi_arr[i:j]
        seg_len = j - i
        if seg_len >= 3:
            # Local 5-frame neighborhood spike filter (k-2..k+2, edge-clamped when seg_len >= 5):
            # fixes isolated 1-2 frame octave glitches without folding genuine sustained 1-octave glides.
            deglitched = seg.copy()
            win_size = min(seg_len, 5)
            for k in range(seg_len):
                lo = max(0, min(k - 2, seg_len - win_size))
                hi = lo + win_size
                local_med = float(np.median(seg[lo:hi]))
                if abs(seg[k] - local_med) > 10.5 and abs((seg[k] - 12.0) - local_med) < 2.0:
                    deglitched[k] = seg[k] - 12.0
                elif abs(seg[k] - local_med) > 10.5 and abs((seg[k] + 12.0) - local_med) < 2.0:
                    deglitched[k] = seg[k] + 12.0

            smoothed = np.empty_like(deglitched)
            for k in range(seg_len):
                lo = max(0, k - radius)
                hi = min(seg_len, k + radius + 1)
                smoothed[k] = float(np.median(deglitched[lo:hi]))
            out[i:j] = smoothed
        i = j
    return out


def _snap_bass_midi(midi_float: float, scale_pcs: set[int] | None) -> int:
    """Round continuous MIDI pitch to `21..64`, softly breaking near-half ties into `scale_pcs`."""
    lo_m = int(math.floor(midi_float))
    frac = midi_float - lo_m
    if scale_pcs is not None and 0.38 <= frac <= 0.62:
        c_lo = lo_m % 12 in scale_pcs
        c_hi = (lo_m + 1) % 12 in scale_pcs
        if c_lo and not c_hi:
            m = lo_m
        elif c_hi and not c_lo:
            m = lo_m + 1
        else:
            m = int(round(midi_float))
    else:
        m = int(round(midi_float))
    return max(21, min(64, m))


def transcribe_bass_stem(
    audio_path: str | os.PathLike[str],
    *,
    bpm: float | None = None,
    key: str | None = None,
    include_slides: bool = True,
    min_note_sec: float = 0.08,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Transcribe an isolated bass/808 stem into MIDI notes (21..64) with pitch-glide slide notes.

    Low-pass filters to `< 320 Hz`, estimates frame-wise fundamental frequency via YIN
    (`28-260 Hz`), applies median smoothing & octave-jump checks, segments notes by RMS
    onsets and pitch transitions, and emits FL Piano Roll `slide=True` notes whenever
    a sustained pitch glide spans `>= 1.5` semitones.
    """
    np, signal = _require_dsp()
    min_note_sec = _validate_num("min_note_sec", min_note_sec, 0.02, 2.0)
    bpb = _validate_num("beats_per_bar", beats_per_bar, 1.0, 16.0)
    path = Path(audio_path).expanduser().resolve()
    stereo, sr = _load_stereo_audio(path)
    eff_bpm = _resolve_bpm(path, bpm, bpb)

    mono = stereo.mean(axis=1)
    n_samples = len(mono)
    duration_sec = n_samples / float(sr)
    bar_sec = bpb * 60.0 / eff_bpm
    total_bars = round(duration_sec / bar_sec, 4)

    if n_samples < 256 or float(np.max(np.abs(mono))) < 1e-4:
        return {
            "ok": True,
            "bpm": eff_bpm,
            "bars": total_bars,
            "notes": [],
            "key_hint": None,
            "note_count": 0,
            "slide_count": 0,
        }

    # 1. Band-limit to bass register (24 Hz .. 320 Hz) via zero-phase Butterworth SOS.
    nyq = 0.5 * sr
    lp_hz = min(320.0, nyq * 0.45)
    hp_hz = min(24.0, lp_hz * 0.25)
    sos_bp = signal.butter(4, [hp_hz, lp_hz], btype="bandpass", fs=sr, output="sos")
    padlen = min(27, max(0, n_samples - 1))
    bass_sig = signal.sosfiltfilt(sos_bp, mono, padlen=padlen) if n_samples > 30 else mono.copy()
    bass_sig[np.abs(bass_sig) < 1e-30] = 0.0

    # 2. Decimate to ~4410 Hz for fast, high-resolution YIN pitch tracking.
    decim = max(1, int(sr // 4410))
    ds = bass_sig[::decim]
    ds_sr = float(sr) / decim
    win = max(64, int(round(0.072 * ds_sr)))
    hop = max(8, int(round(0.015 * ds_sr)))
    if len(ds) < win:
        ds = np.pad(ds, (0, win - len(ds)))

    n_frames = 1 + max(0, (len(ds) - win) // hop)
    hop_sec = hop / ds_sr
    frame_times = (np.arange(n_frames) * hop) / ds_sr

    min_lag = max(2, int(math.floor(ds_sr / 260.0)))
    max_lag = min(win // 2, int(math.ceil(ds_sr / 28.0)))

    rms_arr = np.zeros(n_frames, dtype=np.float64)
    f0_arr = np.full(n_frames, np.nan, dtype=np.float64)
    conf_arr = np.zeros(n_frames, dtype=np.float64)

    for fi in range(n_frames):
        s0 = fi * hop
        frame = ds[s0 : s0 + win]
        rms_arr[fi] = math.sqrt(float(np.mean(frame * frame)) + 1e-18)

    peak_rms = float(np.max(rms_arr)) if n_frames else 0.0
    if peak_rms < 1e-4:
        return {
            "ok": True,
            "bpm": eff_bpm,
            "bars": total_bars,
            "notes": [],
            "key_hint": None,
            "note_count": 0,
            "slide_count": 0,
        }

    rms_gate = max(1e-4, peak_rms * 0.09)
    for fi in range(n_frames):
        if rms_arr[fi] < rms_gate:
            continue
        s0 = fi * hop
        f0, conf = _yin_frame_f0(ds[s0 : s0 + win], ds_sr, min_lag, max_lag)
        if f0 is not None and 27.5 <= f0 <= 265.0 and conf >= 0.50:
            f0_arr[fi] = f0
            conf_arr[fi] = conf

    voiced = np.isfinite(f0_arr)
    midi_raw = np.where(voiced, 69.0 + 12.0 * np.log2(np.where(voiced, f0_arr, 440.0) / 440.0), np.nan)
    midi_smooth = _median_smooth_voiced(midi_raw, voiced, radius=2)

    # 3. Segment contiguous voiced regions, also splitting on sharp RMS re-attacks (same-pitch retrigger).
    energy_runs: list[tuple[int, int]] = []
    fi = 0
    while fi < n_frames:
        if not voiced[fi]:
            fi += 1
            continue
        run_s = fi
        while fi < n_frames and voiced[fi]:
            fi += 1
        run_e = fi

        # Check for internal RMS dip + re-attack inside [run_s, run_e).
        sub_start = run_s
        local_peak = float(rms_arr[sub_start])
        k = sub_start + 1
        while k < run_e - 1:
            local_peak = max(local_peak, float(rms_arr[k]))
            if rms_arr[k] < 0.28 * local_peak and rms_arr[k + 1] > rms_arr[k] * 1.9 and (k - sub_start) * hop_sec >= min_note_sec:
                energy_runs.append((sub_start, k))
                sub_start = k + 1
                local_peak = float(rms_arr[sub_start])
                k = sub_start + 1
                continue
            k += 1
        energy_runs.append((sub_start, run_e))

    parsed_key = _parse_key_scale(key)
    scale_pcs = parsed_key[1] if parsed_key is not None else None

    # 4. Within each energy run, emit either clean steady note(s) or carrier + slide note on glides.
    notes: list[dict[str, Any]] = []
    slide_count = 0
    min_frames = max(2, int(round(min_note_sec / hop_sec)))
    # Refine each onset start slightly via frame RMS rise.
    rms_ref = float(np.percentile(rms_arr[voiced], 85)) if np.any(voiced) else peak_rms

    def _emit_note(
        s_idx: int,
        e_idx: int,
        pitch_f: float,
        *,
        is_slide: bool = False,
        custom_start_sec: float | None = None,
        custom_end_sec: float | None = None,
    ) -> None:
        nonlocal slide_count
        t0 = float(frame_times[s_idx]) if custom_start_sec is None else custom_start_sec
        t1 = float(min(duration_sec, frame_times[min(n_frames - 1, e_idx)] + hop_sec)) if custom_end_sec is None else custom_end_sec
        dur_s = max(0.03, t1 - t0)
        seg_rms = float(np.max(rms_arr[s_idx:max(s_idx + 1, e_idx)]))
        seg_conf = float(np.mean(conf_arr[s_idx:max(s_idx + 1, e_idx)]))
        vel = round(max(0.28, min(1.0, 0.35 + 0.65 * (seg_rms / max(rms_ref, 1e-6)))), 3)
        midi_num = _snap_bass_midi(pitch_f, scale_pcs)
        entry: dict[str, Any] = {
            "midi": midi_num,
            "time_bars": round(t0 / bar_sec, 5),
            "duration_bars": round(dur_s / bar_sec, 5),
            "velocity": vel,
            "time_sec": round(t0, 4),
            "duration_sec": round(dur_s, 4),
            "confidence": round(seg_conf, 3),
        }
        if is_slide:
            entry["slide"] = True
            slide_count += 1
        notes.append(entry)

    for run_s, run_e in energy_runs:
        if run_e - run_s < min_frames:
            continue

        # Walk inside energy run to find pitch changes (step jumps vs continuous glides).
        seg_m = midi_smooth[run_s:run_e]
        seg_len = run_e - run_s
        cursor = 0
        while cursor < seg_len:
            rem = seg_len - cursor
            if rem < min_frames:
                break
            head_end = min(seg_len, cursor + max(3, min(6, rem)))
            p0 = float(np.median(seg_m[cursor:head_end]))

            # Find first index where smoothed pitch departs from p0 by >= 0.80 semitones.
            depart = -1
            for k in range(cursor + 1, seg_len):
                if abs(float(seg_m[k]) - p0) >= 0.80:
                    depart = k
                    break

            if depart < 0:
                # Constant-pitch note through end of run.
                _emit_note(run_s + cursor, run_e, float(np.median(seg_m[cursor:seg_len])))
                break

            # Inspect the trajectory from `depart` onward to distinguish glide vs instant step.
            # Find where pitch stabilizes after departing (or reaches the end of the run).
            # Check remaining median / tail pitch.
            tail_window_start = max(depart, seg_len - max(3, min(6, seg_len - depart)))
            p_tail = float(np.median(seg_m[tail_window_start:seg_len]))

            # Look for the first arrival near a new plateau (slope flattens < 0.18 st/frame for >= 2 frames).
            settle = seg_len - 1
            for k in range(depart + 1, seg_len - 1):
                if abs(float(seg_m[k + 1]) - float(seg_m[k])) < 0.18 and abs(float(seg_m[k]) - p0) >= 0.80:
                    # Check if plateau holds for at least 2 frames.
                    if k + 2 >= seg_len or abs(float(seg_m[k + 2]) - float(seg_m[k])) < 0.25:
                        settle = k
                        break

            p_target = float(np.median(seg_m[settle : min(seg_len, settle + 5)])) if settle < seg_len else p_tail
            glide_span_st = abs(p_target - p0)
            # Walk backward from `depart` to find where continuous drift past 0.25 st began.
            glide_s = depart
            while glide_s > cursor + 1 and abs(float(seg_m[glide_s - 1]) - p0) >= 0.25:
                glide_s -= 1
            trans_frames = max(0, settle - glide_s)

            # True pitch glide: continuous drift across >= 3 frames (~45 ms) spanning >= 1.5 semitones.
            is_glide = glide_span_st >= 1.5 and trans_frames >= 3
            if is_glide:
                # Carrier spans from cursor to end of settled target (or next major pitch break).
                carrier_end = seg_len
                for k in range(settle + 2, seg_len):
                    if abs(float(seg_m[k]) - p_target) >= 0.90:
                        carrier_end = k
                        break
                t_c0 = float(frame_times[run_s + cursor])
                t_c1 = float(min(duration_sec, frame_times[min(n_frames - 1, run_s + carrier_end - 1)] + hop_sec))
                _emit_note(run_s + cursor, run_s + carrier_end, p0, custom_start_sec=t_c0, custom_end_sec=t_c1)
                if include_slides:
                    t_g0 = max(t_c0 + 0.02, float(frame_times[run_s + glide_s]))
                    t_g1 = min(t_c1, max(t_g0 + 0.04, float(frame_times[min(n_frames - 1, run_s + settle)])))
                    if t_g1 > t_g0 + 0.015:
                        _emit_note(
                            run_s + glide_s,
                            run_s + max(glide_s + 1, settle),
                            p_target,
                            is_slide=True,
                            custom_start_sec=t_g0,
                            custom_end_sec=t_g1,
                        )
                cursor = carrier_end
            else:
                # Legato pitch jump: emit first note up to `depart`, continue from `depart`.
                if depart - cursor >= min_frames:
                    _emit_note(run_s + cursor, run_s + depart, float(np.median(seg_m[cursor:depart])))
                    cursor = depart
                else:
                    # Very brief transient pitch wobble before settling: absorb into main note.
                    _emit_note(run_s + cursor, run_e, float(np.median(seg_m[depart:seg_len])))
                    break

    notes.sort(key=lambda n: (n["time_bars"], 1 if n.get("slide") else 0, n["midi"]))

    carrier_notes = [n for n in notes if not n.get("slide")]
    key_hint: str | None = None
    if carrier_notes:
        kinfo = compose_context.infer_key(carrier_notes)
        key_hint = f"{kinfo['root']} {kinfo['scale']}"

    return {
        "ok": True,
        "bpm": eff_bpm,
        "bars": total_bars,
        "notes": notes,
        "key_hint": key_hint,
        "note_count": len(notes),
        "slide_count": slide_count,
    }


# ---------------------------------------------------------------------------
# 2. Harmonic Chord & Lead Melody Stem Transcription
# ---------------------------------------------------------------------------


def _build_chord_template_matrix() -> tuple[Any, list[tuple[int, str, str, tuple[int, ...]]]]:
    np, _ = _require_dsp()
    rows: list[Any] = []
    meta: list[tuple[int, str, str, tuple[int, ...]]] = []
    for root in range(12):
        for qual, suf, intervals in CHORD_TEMPLATES:
            vec = np.zeros(12, dtype=np.float64)
            for idx_iv, iv in enumerate(intervals):
                # Subtle emphasis on root & triad tones stabilizes root vs inversion choice.
                w = 1.06 if idx_iv == 0 else (1.02 if idx_iv == 1 else 1.0)
                vec[(root + iv) % 12] = w
            vec /= float(np.linalg.norm(vec))
            rows.append(vec)
            meta.append((root, qual, f"{_NOTE_NAMES[root]}{suf}", intervals))
    return np.stack(rows, axis=0), meta


def _window_chroma_stereo(seg_stereo: Any, sr: int | float) -> tuple[Any, Any]:
    """Compute high-resolution stereo 12-bin chroma `(chord_chroma, bass_chroma)` over 40-2200 Hz.

    Decimates audio to `<= 11025 Hz` (anti-aliased `resample_poly`) and runs a Blackman-windowed
    `n_fft=8192` STFT (`df <= 1.35 Hz/bin`) with COLA edge padding, quadratic log-power peak
    interpolation, and fundamental-aware 3rd/5th-harmonic overtone subtraction so low-octave
    bass roots (`E1-B2`) never alias into adjacent semitones at 44.1/48 kHz and rich
    piano/pad harmonics never turn dominant 7th chords (e.g. `C#7`) into `maj7` or `9`.
    """
    np, signal = _require_dsp()
    n_orig = seg_stereo.shape[0]
    if sr > 11025:
        decim = int(math.ceil(sr / 11025.0))
        if n_orig >= decim * 16:
            seg = signal.resample_poly(seg_stereo, 1, decim, axis=0)
            eff_sr = float(sr) / float(decim)
        else:
            seg = np.asarray(seg_stereo, dtype=np.float64)
            eff_sr = float(sr)
    else:
        seg = np.asarray(seg_stereo, dtype=np.float64)
        eff_sr = float(sr)
    seg = np.where(np.abs(seg) < 1e-30, 0.0, seg)

    n = seg.shape[0]
    if n < 32 or eff_sr < 1000.0:
        return np.zeros(12, dtype=np.float64), np.zeros(12, dtype=np.float64)

    win_len = min(n, 4096) if n < 8192 else min(n, 6144)
    n_fft = 8192
    while n_fft < win_len:
        n_fft *= 2
    hop = max(256, win_len // 4)
    win = np.blackman(win_len)
    win_norm = float(np.sum(win)) or 1.0
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / eff_sr)
    df = eff_sr / float(n_fft)

    f_min = 40.0
    f_max = min(2200.0, 0.48 * eff_sr)
    k_lo = max(1, int(math.floor(f_min / df)))
    k_hi = min(len(freqs) - 2, int(math.ceil(f_max / df)))
    if k_hi <= k_lo:
        return np.zeros(12, dtype=np.float64), np.zeros(12, dtype=np.float64)

    # Center-pad by win_len // 2 (COLA) so bar-start bass roots and bar-end notes receive
    # uniform integrated window weight, and sum L/R power incoherently so wide phase-inverted
    # stereo pads never cancel.
    pad = win_len // 2
    seg_p = np.pad(seg, ((pad, pad), (0, 0)), mode="constant")
    starts = list(range(0, max(1, seg_p.shape[0] - win_len + 1), hop))
    n_frames = len(starts)
    frame_pwrs = np.empty((n_frames, len(freqs)), dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for fi, s0 in enumerate(starts):
            chunk = seg_p[s0 : s0 + win_len]
            if chunk.shape[0] < win_len:
                chunk = np.pad(chunk, ((0, win_len - chunk.shape[0]), (0, 0)))
            spec_l = np.fft.rfft(chunk[:, 0] * win, n=n_fft)
            spec_r = np.fft.rfft(chunk[:, 1] * win, n=n_fft)
            pwr = (spec_l.real ** 2 + spec_l.imag ** 2) + (spec_r.real ** 2 + spec_r.imag ** 2)
            pwr /= win_norm * win_norm
            frame_pwrs[fi] = np.where(pwr < 1e-30, 0.0, pwr)

        pwr_mean = np.mean(frame_pwrs, axis=0)
        if n_frames >= 4:
            interior = frame_pwrs[1:-1] if n_frames >= 5 else frame_pwrs
            pwr_med = np.median(interior, axis=0)
            # Sustained chord tones retain full median power while brief moving melody passing
            # tones above 480 Hz are strongly attenuated.
            blend_med = np.where(freqs > 480.0, 0.70, 0.25)
            pwr_acc = (1.0 - blend_med) * pwr_mean + blend_med * pwr_med
        else:
            pwr_acc = pwr_mean
    pwr_acc = np.where(pwr_acc < 1e-30, 0.0, pwr_acc)

    band_max = float(np.max(pwr_acc[k_lo : k_hi + 1]))
    if band_max <= 1e-24:
        return np.zeros(12, dtype=np.float64), np.zeros(12, dtype=np.float64)
    thresh = 1e-4 * band_max

    # Local peak-picking with quadratic (parabolic) interpolation in log-power collapses each
    # partial to its true frequency without main-lobe bin smearing into neighboring semitones.
    peaks: list[tuple[float, float]] = []
    for k in range(k_lo, k_hi + 1):
        pk = float(pwr_acc[k])
        if pk < thresh or pk <= float(pwr_acc[k - 1]) or pk < float(pwr_acc[k + 1]):
            continue
        lm0 = math.log(max(float(pwr_acc[k - 1]), 1e-30))
        lm1 = math.log(max(pk, 1e-30))
        lm2 = math.log(max(float(pwr_acc[k + 1]), 1e-30))
        denom = lm0 - 2.0 * lm1 + lm2
        delta = (0.5 * (lm0 - lm2) / denom) if abs(denom) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
        f_peak = (k + delta) * df
        if f_min <= f_peak <= f_max:
            p_interp = math.exp(lm1 - 0.25 * (lm0 - lm2) * delta)
            peaks.append((f_peak, p_interp))

    if not peaks:
        return np.zeros(12, dtype=np.float64), np.zeros(12, dtype=np.float64)

    # Fundamental-aware overtone suppression (3rd, 5th, 6th harmonics): removes harmonic-series
    # leakage (e.g., major-3rd's 3rd harmonic creating a phantom major 7th on dominant 7th chords
    # like C#7 -> C#maj7, or 5th's 3rd harmonic creating a phantom 9th) while preserving pure
    # sine chord tones and real played upper voices.
    orig_p = [p[1] for p in peaks]
    adj_p = list(orig_p)
    n_pk = len(peaks)

    def _find_peak_near(target_f: float) -> int:
        tol = max(1.8, 0.022 * target_f)
        best_j = -1
        best_d = tol
        for j in range(n_pk):
            d = abs(peaks[j][0] - target_f)
            if d <= best_d:
                best_d = d
                best_j = j
        return best_j

    for i in range(n_pk):
        f0 = peaks[i][0]
        p0 = adj_p[i]
        if p0 <= 1e-24 or f0 * 3.0 > f_max:
            continue
        j2 = _find_peak_near(2.0 * f0)
        j3 = _find_peak_near(3.0 * f0)
        j5 = _find_peak_near(5.0 * f0) if f0 * 5.0 <= f_max else -1
        j6 = _find_peak_near(6.0 * f0) if f0 * 6.0 <= f_max else -1
        p2 = orig_p[j2] if j2 >= 0 else 0.0
        p5 = orig_p[j5] if j5 >= 0 else 0.0

        if p2 > 0.015 * p0:
            if j3 >= 0:
                adj_p[j3] = max(0.0, adj_p[j3] - min(0.16 * p0, 0.55 * p2))
            if j5 >= 0:
                adj_p[j5] = max(0.0, adj_p[j5] - min(0.06 * p0, 0.28 * p2))
            if j6 >= 0:
                adj_p[j6] = max(0.0, adj_p[j6] - min(0.03 * p0, 0.16 * p2))
        elif p5 > 0.005 * p0:
            if j3 >= 0:
                adj_p[j3] = max(0.0, adj_p[j3] - min(0.14 * p0, adj_p[j3]))
            if j5 >= 0:
                adj_p[j5] = max(0.0, adj_p[j5] - min(0.06 * p0, adj_p[j5]))

    # Aggregate pitch-class energy with octave-doubling normalization (`max_oct + 0.15 * rest`)
    # so octave-doubled roots never drown upper chord extensions (e.g. m9/11/13 above 520 Hz).
    pc_octave_bins: list[dict[int, float]] = [{} for _ in range(12)]
    bass_c = np.zeros(12, dtype=np.float64)
    for (f_pk, p_orig), p_clean in zip(peaks, adj_p):
        midi_f = 69.0 + 12.0 * math.log2(f_pk / 440.0)
        nearest = int(round(midi_f))
        dev = abs(midi_f - nearest)
        if dev > 0.38:
            continue
        tune_w = math.exp(-0.5 * (dev / 0.20) ** 2)
        pc = nearest % 12
        oct_idx = nearest // 12
        if p_clean > 0.0:
            # Preserve the full chord + upper-extension zone (130-780 Hz covers roots through 9th/11th/13th);
            # taper gracefully above 780 Hz so sustained upper extensions survive while high melody notes fade.
            if f_pk < 130.0:
                reg_w = 0.92
            elif f_pk <= 780.0:
                reg_w = 1.0
            elif f_pk <= 1050.0:
                reg_w = 0.72
            else:
                reg_w = 0.15
            contrib = p_clean * tune_w * reg_w
            pc_octave_bins[pc][oct_idx] = pc_octave_bins[pc].get(oct_idx, 0.0) + contrib
        if 40.0 <= f_pk <= 240.0 and p_orig > 0.0:
            bass_w = (120.0 / max(f_pk, 45.0)) ** 1.6
            bass_c[pc] += p_orig * tune_w * bass_w

    full_c = np.zeros(12, dtype=np.float64)
    for pc, oct_map in enumerate(pc_octave_bins):
        if not oct_map:
            continue
        vals = sorted(oct_map.values(), reverse=True)
        full_c[pc] = vals[0] + 0.15 * sum(vals[1:])

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        full_c = np.power(np.maximum(full_c, 0.0), 0.50)
    full_c[np.abs(full_c) < 1e-30] = 0.0
    bass_c[np.abs(bass_c) < 1e-30] = 0.0
    return full_c, bass_c


def _voice_lead_chord(
    root_pc: int,
    intervals: tuple[int, ...],
    prev_voicing: list[int] | None,
    *,
    bass_pc: int | None = None,
) -> list[int]:
    """Choose a clean closed-position MIDI voicing near C4-C5 with minimal movement from `prev_voicing`."""
    pcs = list(dict.fromkeys((root_pc + iv) % 12 for iv in intervals))
    best_voicing: list[int] | None = None
    best_cost = 1e9
    for base_oct in (48, 60):
        for inv in range(len(pcs)):
            rot = pcs[inv:] + pcs[:inv]
            voicing = [base_oct + rot[0]]
            for pc in rot[1:]:
                nxt = base_oct + pc
                while nxt <= voicing[-1]:
                    nxt += 12
                voicing.append(nxt)
            avg = sum(voicing) / len(voicing)
            if not (55.0 <= avg <= 74.0):
                continue
            if prev_voicing is None:
                # Prefer root position around C4 (MIDI 60..68) for the first chord.
                cost = abs(avg - 63.5) + (0.0 if inv == 0 else 1.5)
            else:
                prev_upper = prev_voicing[1:] if len(prev_voicing) > len(voicing) else prev_voicing
                k = min(len(voicing), len(prev_upper))
                cost = sum(abs(voicing[i] - prev_upper[i]) for i in range(k)) + 0.2 * abs(avg - 64.0)
            if cost < best_cost:
                best_cost = cost
                best_voicing = voicing
    if best_voicing is None:
        voicing = [60 + root_pc]
        for iv in intervals[1:]:
            nxt = 60 + ((root_pc + iv) % 12)
            while nxt <= voicing[-1]:
                nxt += 12
            voicing.append(nxt)
        best_voicing = voicing
    if bass_pc is not None and bass_pc != root_pc:
        upper_lo = best_voicing[0]
        target_hi = upper_lo - 3
        b_midi = (target_hi // 12) * 12 + (bass_pc % 12)
        while b_midi > target_hi:
            b_midi -= 12
        b_midi = max(28, min(55, b_midi))
        if b_midi < best_voicing[0]:
            return [b_midi, *best_voicing]
    return best_voicing


def _extract_top_voice_melody(
    stereo: Any,
    sr: int,
    *,
    bpm: float,
    beats_per_bar: float,
    audio_path: Path,
) -> list[dict[str, Any]]:
    """Extract top-voice lead melody notes (uses optional `basic_pitch` if installed, else harmonic salience)."""
    np, _ = _require_dsp()
    bar_sec = beats_per_bar * 60.0 / bpm

    # Optional Tier B: Basic Pitch neural polyphonic/melody transcription when installed.
    if importlib.util.find_spec("basic_pitch") is not None:
        try:
            from basic_pitch.inference import predict

            _model_out, _midi_data, note_events = predict(str(audio_path))
            mel_notes: list[dict[str, Any]] = []
            for start_s, end_s, pitch_midi, amplitude, *_rest in note_events:
                m = int(round(pitch_midi))
                if not (52 <= m <= 100) or (end_s - start_s) < 0.06:
                    continue
                mel_notes.append({
                    "midi": m,
                    "time_bars": round(float(start_s) / bar_sec, 5),
                    "duration_bars": round(max(0.03125, float(end_s - start_s) / bar_sec), 5),
                    "velocity": round(max(0.25, min(1.0, float(amplitude))), 3),
                    "confidence": round(max(0.3, min(1.0, float(amplitude))), 3),
                })
            if mel_notes:
                mel_notes.sort(key=lambda item: (item["time_bars"], item["midi"]))
                return mel_notes
        except Exception as exc:  # noqa: BLE001 - fall back to harmonic salience tracker
            log.debug("basic_pitch melody extraction skipped (%s); using harmonic salience tracker", exc)

    # Pure numpy harmonic salience top-voice tracker (MIDI 60..92 -> 261.6..1661 Hz).
    step_sec = 0.5 * (60.0 / bpm)  # eighth-note resolution
    step_samples = max(512, int(round(step_sec * sr)))
    n = stereo.shape[0]
    n_steps = n // step_samples
    if n_steps < 1:
        return []

    global_rms = math.sqrt(float(np.mean(stereo * stereo)) + 1e-18)
    if global_rms < 1e-4:
        return []

    n_fft = min(4096, 1 << max(9, (min(step_samples, 4096) - 1).bit_length()))
    win = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    nyq = 0.48 * sr

    # Precompute MIDI 60..92 harmonic bin indices (h=1..4).
    cand_midis = list(range(60, 93))
    cand_bins: list[list[tuple[int, float]]] = []
    for m in cand_midis:
        f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
        hbins: list[tuple[int, float]] = []
        for h in range(1, 5):
            fh = f0 * h
            if fh >= nyq:
                break
            b_idx = int(round(fh * n_fft / sr))
            if 1 <= b_idx < len(freqs) - 1:
                hbins.append((b_idx, 1.0 / h))
        cand_bins.append(hbins)

    step_picks: list[tuple[int, float, float] | None] = []
    for si in range(n_steps):
        seg = stereo[si * step_samples : (si + 1) * step_samples]
        seg_rms = math.sqrt(float(np.mean(seg * seg)) + 1e-18)
        if seg_rms < max(1e-4, 0.12 * global_rms):
            step_picks.append(None)
            continue
        chunk = seg[:n_fft]
        if chunk.shape[0] < n_fft:
            chunk = np.pad(chunk, ((0, n_fft - chunk.shape[0]), (0, 0)))
        sl = np.fft.rfft(chunk[:, 0] * win)
        sr_fft = np.fft.rfft(chunk[:, 1] * win)
        pwr = (sl.real ** 2 + sl.imag ** 2) + (sr_fft.real ** 2 + sr_fft.imag ** 2)
        tot_p = float(np.sum(pwr)) + 1e-18

        sal = np.zeros(len(cand_midis), dtype=np.float64)
        for ci, hbins in enumerate(cand_bins):
            s_val = 0.0
            for b_idx, w in hbins:
                s_val += w * float(np.max(pwr[b_idx - 1 : b_idx + 2]))
            sal[ci] = s_val

        max_sal = float(np.max(sal)) if sal.size else 0.0
        if max_sal <= 1e-14:
            step_picks.append(None)
            continue
        # Pick highest-pitched salient peak >= 60% of max salience (top voice of a chord/melody),
        # suppressing octave-above overtone candidates whenever `cand_midi - 12` has equal or higher salience.
        prominent = [
            int(ci)
            for ci in np.flatnonzero(sal >= 0.60 * max_sal)
            if not (ci >= 12 and float(sal[ci - 12]) >= float(sal[ci]))
        ]
        best_ci = prominent[-1] if prominent else int(np.argmax(sal))
        conf = max(0.0, min(1.0, (float(sal[best_ci]) / tot_p) * 3.0))
        if conf < 0.25:
            step_picks.append(None)
            continue
        vel = round(max(0.3, min(1.0, 0.4 + 0.55 * (seg_rms / max(global_rms * 1.5, 1e-6)))), 3)
        step_picks.append((cand_midis[best_ci], vel, round(conf, 3)))

    # Merge consecutive identical melody pitches into clean note spans.
    notes: list[dict[str, Any]] = []
    i = 0
    while i < len(step_picks):
        pick = step_picks[i]
        if pick is None:
            i += 1
            continue
        midi_m, vel_sum, conf_sum = pick[0], pick[1], pick[2]
        j = i + 1
        while j < len(step_picks) and step_picks[j] is not None and step_picks[j][0] == midi_m:
            vel_sum += step_picks[j][1]
            conf_sum += step_picks[j][2]
            j += 1
        cnt = j - i
        t_bars = (i * step_sec) / bar_sec
        d_bars = ((cnt * step_sec) / bar_sec) * 0.94
        notes.append({
            "midi": midi_m,
            "time_bars": round(t_bars, 5),
            "duration_bars": round(max(0.03125, d_bars), 5),
            "velocity": round(vel_sum / cnt, 3),
            "confidence": round(conf_sum / cnt, 3),
        })
        i = j
    return notes


def transcribe_harmonic_stem(
    audio_path: str | os.PathLike[str],
    *,
    bpm: float | None = None,
    beats_per_chord: float = 4.0,
    extract_melody: bool = True,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Recognize chords & optional lead melody from a harmonic stem (`other`/`keys`/`pad`).

    Computes stereo-incoherent bar/beat-aligned 12-bin pitch-class chromagrams over
    `55-2200 Hz`, scores against canonical chord templates (`major`, `minor`, `maj7`,
    `min7`, `dom7`, `sus2`, `sus4`, `dim`), merges consecutive identical chords, and
    emits clean voice-led MIDI `chord_notes` plus optional top-voice `melody_notes`.
    """
    np, _ = _require_dsp()
    bpc = _validate_num("beats_per_chord", beats_per_chord, 0.5, 32.0)
    bpb = _validate_num("beats_per_bar", beats_per_bar, 1.0, 16.0)
    path = Path(audio_path).expanduser().resolve()
    stereo, sr = _load_stereo_audio(path)
    eff_bpm = _resolve_bpm(path, bpm, bpb)

    n_samples = stereo.shape[0]
    duration_sec = n_samples / float(sr)
    bar_sec = bpb * 60.0 / eff_bpm
    total_bars = round(duration_sec / bar_sec, 4)

    global_rms = math.sqrt(float(np.mean(stereo * stereo)) + 1e-18)
    if n_samples < 256 or global_rms < 1e-4:
        return {
            "ok": True,
            "bpm": eff_bpm,
            "bars": total_bars,
            "chords": [],
            "chord_notes": [],
            "melody_notes": [],
            "progression_summary": "",
        }

    templates, meta = _build_chord_template_matrix()
    templates[np.abs(templates) < 1e-30] = 0.0

    # Pre-decimate once for chord chroma (<= 11025 Hz) so window boundaries avoid per-window
    # resampling transients while keeping original full-band `stereo` for melody tracking.
    _, signal = _require_dsp()
    if sr > 11025:
        decim = int(math.ceil(sr / 11025.0))
        if n_samples >= decim * 16:
            chroma_stereo = signal.resample_poly(stereo, 1, decim, axis=0)
            chroma_stereo[np.abs(chroma_stereo) < 1e-30] = 0.0
            chroma_sr = float(sr) / float(decim)
        else:
            chroma_stereo, chroma_sr = stereo, float(sr)
    else:
        chroma_stereo, chroma_sr = stereo, float(sr)
    n_chroma = chroma_stereo.shape[0]

    win_sec = bpc * 60.0 / eff_bpm
    win_bars = bpc / bpb
    n_windows = max(1, int(math.ceil(duration_sec / max(0.05, win_sec) - 1e-6)))

    raw_windows: list[dict[str, Any] | None] = []
    for wi in range(n_windows):
        t0 = wi * win_sec
        t1 = min(duration_sec, (wi + 1) * win_sec)
        if t1 - t0 < min(0.12, win_sec * 0.25):
            continue
        i0 = int(round(t0 * sr))
        i1 = min(n_samples, int(round(t1 * sr)))
        seg = stereo[i0:i1]
        if seg.shape[0] < 256:
            raw_windows.append(None)
            continue
        win_rms = math.sqrt(float(np.mean(seg * seg)) + 1e-18)
        if win_rms < max(1e-4, 0.06 * global_rms):
            raw_windows.append(None)
            continue

        c0 = int(round(t0 * chroma_sr))
        c1 = min(n_chroma, int(round(t1 * chroma_sr)))
        c_seg = chroma_stereo[c0:c1]
        if c_seg.shape[0] < 32:
            c_seg, c_rate = seg, sr
        else:
            c_rate = chroma_sr
        chroma, bass_c = _window_chroma_stereo(c_seg, c_rate)
        c_norm = float(np.linalg.norm(chroma))
        if c_norm <= 1e-12:
            raw_windows.append(None)
            continue
        c_unit = chroma / c_norm
        c_unit[np.abs(c_unit) < 1e-30] = 0.0

        # Polyphony gate: require at least 2 distinct pitch classes with >= 24% of peak bin
        # (in compressed amplitude chroma) so single monophonic tones don't hallucinate chords.
        c_max = float(np.max(c_unit))
        active_pcs = int(np.sum(c_unit >= 0.24 * c_max))
        if active_pcs < 2:
            raw_windows.append(None)
            continue

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = templates @ c_unit
        bass_sum = float(np.sum(bass_c))
        bass_max = float(np.max(bass_c))
        bass_ratio = (bass_max / bass_sum) if (bass_max > 1e-12 and bass_sum > 1e-12) else 0.0
        # Apply +0.075 bass-root bonus whenever 40-240 Hz exhibits a clear dominant bass peak
        # (strong enough to break equal-cardinality root ties without letting a 3-note subset
        # beat a 4-note slash chord like Dm7/F or Fmaj7/A).
        clear_bass = bass_ratio >= 0.30
        bass_root = int(np.argmax(bass_c)) if clear_bass else -1

        best_idx = -1
        best_val = -1e9
        best_cos = 0.0
        for idx_t, (root_pc, qual, _label, intervals) in enumerate(meta):
            cos = float(scores[idx_t])
            bonus = 0.075 if (bass_root == root_pc) else 0.0
            if len(intervals) == 3:
                bonus += 0.015
            # Penalize chords missing a defining chord tone (< 22% of peak compressed chroma).
            missing = sum(1 for iv in intervals if c_unit[(root_pc + iv) % 12] < 0.22 * c_max)
            val = cos + bonus - 0.12 * missing
            if val > best_val:
                best_val = val
                best_cos = cos
                best_idx = idx_t

        if best_idx < 0 or best_cos < 0.68:
            raw_windows.append(None)
            continue

        root_pc, qual, label, intervals = meta[best_idx]
        # Emit slash-bass notation (`root/bass`) when low-register bass pitch class != chord root
        # with strong confidence (`bass_ratio >= 0.45`).
        slash_bass_pc: int | None = None
        if bass_root >= 0 and bass_root != root_pc and bass_ratio >= 0.45:
            slash_bass_pc = bass_root
            label = f"{label}/{_NOTE_NAMES[slash_bass_pc]}"
        raw_windows.append({
            "root_pc": root_pc,
            "root": _NOTE_NAMES[root_pc],
            "bass_pc": slash_bass_pc if slash_bass_pc is not None else root_pc,
            "bass": _NOTE_NAMES[slash_bass_pc] if slash_bass_pc is not None else _NOTE_NAMES[root_pc],
            "is_slash": slash_bass_pc is not None,
            "quality": qual,
            "label": label,
            "intervals": intervals,
            "start_bar": round(wi * win_bars, 5),
            "end_bar": round(min(total_bars, (wi + 1) * win_bars), 5),
            "confidence": round(max(0.0, min(1.0, best_cos)), 3),
        })

    # Merge consecutive identical chords & apply minimal voice leading.
    merged: list[dict[str, Any]] = []
    for entry in raw_windows:
        if entry is None:
            continue
        if (
            merged
            and merged[-1]["root"] == entry["root"]
            and merged[-1]["quality"] == entry["quality"]
            and merged[-1].get("bass") == entry.get("bass")
            and abs(merged[-1]["end_bar"] - entry["start_bar"]) <= 1e-3
        ):
            prev = merged[-1]
            prev["end_bar"] = entry["end_bar"]
            prev["_confs"].append(entry["confidence"])
            prev["confidence"] = round(sum(prev["_confs"]) / len(prev["_confs"]), 3)
        else:
            merged.append({**entry, "_confs": [entry["confidence"]]})

    chords: list[dict[str, Any]] = []
    chord_notes: list[dict[str, Any]] = []
    prev_voicing: list[int] | None = None
    for item in merged:
        voicing = _voice_lead_chord(
            item["root_pc"],
            item["intervals"],
            prev_voicing,
            bass_pc=item["bass_pc"] if item.get("is_slash") else None,
        )
        prev_voicing = voicing
        chord_obj: dict[str, Any] = {
            "root": item["root"],
            "bass": item["bass"],
            "is_slash": bool(item.get("is_slash")),
            "quality": item["quality"],
            "label": item["label"],
            "start_bar": item["start_bar"],
            "end_bar": item["end_bar"],
            "confidence": item["confidence"],
            "midi_notes": voicing,
        }
        chords.append(chord_obj)
        span_bars = max(0.0625, item["end_bar"] - item["start_bar"])
        vel = round(max(0.45, min(0.92, 0.58 + 0.28 * item["confidence"])), 3)
        for m in voicing:
            chord_notes.append({
                "midi": m,
                "time_bars": item["start_bar"],
                "duration_bars": round(span_bars * 0.96, 5),
                "velocity": vel,
            })

    melody_notes = (
        _extract_top_voice_melody(stereo, sr, bpm=eff_bpm, beats_per_bar=bpb, audio_path=path)
        if extract_melody
        else []
    )

    return {
        "ok": True,
        "bpm": eff_bpm,
        "bars": total_bars,
        "chords": chords,
        "chord_notes": chord_notes,
        "melody_notes": melody_notes,
        "progression_summary": " | ".join(c["label"] for c in chords),
    }


# ---------------------------------------------------------------------------
# 3. Micro-Timing Groove Extraction (compatible with compose_context.transfer_groove)
# ---------------------------------------------------------------------------


def extract_audio_groove(
    audio_path: str | os.PathLike[str],
    *,
    bpm: float | None = None,
    grid_steps: int = 16,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Extract per-step micro-timing offsets, velocity profile & swing from a drum/percussion stem.

    Detects transient onsets, maps each hit to its nearest grid step (`0..grid_steps-1`),
    computes per-step `offset_ms`, `offset_fraction`, and relative velocity, aggregate
    `swing_pct` (`50.0` straight to `66.7` triplet swing), and returns a `groove_template`
    whose `source_notes` plugs directly into `compose_context.transfer_groove`.
    """
    np, _ = _require_dsp()
    if isinstance(grid_steps, bool) or not isinstance(grid_steps, numbers.Integral) or not (4 <= int(grid_steps) <= 64):
        raise ValueError("grid_steps must be an integer between 4 and 64")
    grid = int(grid_steps)
    bpb = _validate_num("beats_per_bar", beats_per_bar, 1.0, 16.0)
    path = Path(audio_path).expanduser().resolve()
    stereo, sr = _load_stereo_audio(path)
    eff_bpm = _resolve_bpm(path, bpm, bpb)

    mono = stereo.mean(axis=1)
    if len(mono) > 0:
        mono = mono - float(np.mean(mono))
        mono[np.abs(mono) < 1e-30] = 0.0
    n_samples = len(mono)
    bar_sec = bpb * 60.0 / eff_bpm
    step_sec = bar_sec / grid

    def _empty_response() -> dict[str, Any]:
        empty_steps = [
            {
                "step": i,
                "hit_count": 0,
                "offset_ms": 0.0,
                "offset_fraction": 0.0,
                "offset_bars": 0.0,
                "velocity": None,
            }
            for i in range(grid)
        ]
        groove_obj = {
            "steps_per_bar": grid,
            "active_slots": [],
            "slot_counts": [0] * grid,
            "offsets_bars": [0.0] * grid,
            "velocities": [None] * grid,
            "mean_odd_swing_bars": 0.0,
        }
        return {
            "ok": True,
            "bpm": eff_bpm,
            "grid_steps": grid,
            "onset_count": 0,
            "swing_pct": 50.0,
            "steps": empty_steps,
            "groove": groove_obj,
            "groove_template": {
                **groove_obj,
                "swing_pct": 50.0,
                "offsets_ms": [0.0] * grid,
                "source_notes": [],
            },
        }

    if n_samples < 512 or float(np.max(np.abs(mono))) < 1e-4:
        return _empty_response()

    # High-resolution broadband log-spectral flux onset detector.
    scale = 2 ** max(0, int(round(math.log2(max(1.0, sr / 22050.0)))))
    n_fft = 512 * scale
    hop = 128 * scale
    pad = n_fft // 2
    xp = np.concatenate([np.zeros(pad), mono, np.zeros(pad + n_fft)])
    n_frames = 1 + (len(xp) - n_fft) // hop
    win = np.hanning(n_fft + 1)[:-1]

    mag = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float64)
    for fi in range(n_frames):
        s0 = fi * hop
        spec = np.fft.rfft(xp[s0 : s0 + n_fft] * win)
        mag[fi] = np.hypot(spec.real, spec.imag)

    peak_mag = float(np.max(mag))
    if peak_mag <= 1e-12:
        return _empty_response()
    logmag = np.log1p(500.0 * (mag / peak_mag))
    flux = np.maximum(0.0, np.diff(logmag, axis=0, prepend=logmag[:1])).mean(axis=1)
    flux = np.convolve(flux, np.array([0.2, 0.6, 0.2]), mode="same")

    flux_max = float(np.max(flux))
    if flux_max <= 1e-12:
        return _empty_response()
    odf = flux / flux_max
    frame_rate = sr / float(hop)

    # Adaptive local-maximum peak picking with 40 ms refractory period.
    radius = max(2, int(round(0.09 * frame_rate)))
    cs = np.concatenate([[0.0], np.cumsum(odf)])
    idx_arr = np.arange(n_frames)
    lo_arr = np.clip(idx_arr - radius, 0, n_frames)
    hi_arr = np.clip(idx_arr + radius + 1, 0, n_frames)
    local_mean = (cs[hi_arr] - cs[lo_arr]) / np.maximum(hi_arr - lo_arr, 1)
    thresh = local_mean + 0.14
    refractory = max(1, int(math.ceil(0.040 * frame_rate)))

    peaks: list[int] = []
    last = -refractory - 1
    for i in range(1, n_frames - 1):
        if odf[i] < thresh[i] or odf[i] < 0.08:
            continue
        if odf[i] < odf[i - 1] or odf[i] <= odf[i + 1]:
            continue
        if i - last < refractory:
            if peaks and odf[i] > odf[peaks[-1]]:
                peaks[-1] = i
                last = i
            continue
        peaks.append(i)
        last = i

    if not peaks:
        return _empty_response()

    # Refine each onset timestamp via fine 1 ms time-domain envelope rise around the flux peak.
    env_hop = max(1, int(round(sr * 0.001)))
    m_env = n_samples // env_hop
    td_env = np.abs(mono[: m_env * env_hop]).reshape(m_env, env_hop).max(axis=1) if m_env else np.zeros(1)

    onsets: list[tuple[float, float]] = []
    for p in peaks:
        approx_sec = max(0.0, (p * hop + n_fft / 2.0 - pad) / float(sr))
        if approx_sec >= n_samples / float(sr):
            continue
        c_e = int(round(approx_sec * sr / env_hop))
        a_e = max(0, c_e - 28)
        b_e = min(len(td_env), c_e + 18)
        if b_e - a_e >= 4:
            seg_e = td_env[a_e:b_e]
            # Lookback 3 ms rise finds exact transient leading edge.
            lb = 3
            padded_e = np.concatenate([np.zeros(lb), td_env[:b_e]])
            cur_e = padded_e[a_e + lb : b_e + lb]
            prev_e = np.max(np.stack([padded_e[a_e + j : b_e + j] for j in range(lb)]), axis=0)
            rise = cur_e - prev_e
            top_r = float(np.max(rise))
            if top_r > 0:
                k_e = int(np.argmax(rise >= 0.55 * top_r))
                t_sec = max(0.0, (a_e + k_e) * env_hop / float(sr))
            else:
                t_sec = approx_sec
            strength = float(np.max(seg_e))
        else:
            t_sec = approx_sec
            strength = float(odf[p])
        if strength > 1e-5:
            onsets.append((t_sec, strength))

    if not onsets:
        return _empty_response()

    strength_ref = float(np.percentile([s for _, s in onsets], 90)) or 1.0
    slot_fracs: list[list[float]] = [[] for _ in range(grid)]
    slot_vels: list[list[float]] = [[] for _ in range(grid)]
    odd_fracs: list[float] = []

    for t_sec, strength in onsets:
        pos = t_sec / step_sec
        k = int(round(pos))
        slot = k % grid
        frac = pos - k  # in [-0.5, +0.5]
        if abs(frac) <= 0.48:
            slot_fracs[slot].append(frac)
            vel = max(0.25, min(1.0, 0.25 + 0.75 * (strength / max(strength_ref, 1e-6))))
            slot_vels[slot].append(vel)
            if k % 2 == 1:
                odd_fracs.append(frac)

    steps_info: list[dict[str, Any]] = []
    offsets_bars: list[float] = []
    offsets_ms_list: list[float] = []
    velocities: list[float | None] = []
    slot_counts: list[int] = []
    active_slots: list[int] = []
    source_notes: list[dict[str, Any]] = []

    max_safe_bar_off = (0.44 / grid)
    for slot in range(grid):
        fracs = slot_fracs[slot]
        vels = slot_vels[slot]
        cnt = len(fracs)
        slot_counts.append(cnt)
        if cnt > 0:
            active_slots.append(slot)
            med_frac = float(np.median(fracs))
            med_ms = med_frac * step_sec * 1000.0
            med_bars = med_frac / float(grid)
            med_vel = round(float(np.median(vels)), 3)
            offsets_bars.append(round(med_bars, 5))
            offsets_ms_list.append(round(med_ms, 2))
            velocities.append(med_vel)
            steps_info.append({
                "step": slot,
                "hit_count": cnt,
                "offset_ms": round(med_ms, 2),
                "offset_fraction": round(med_frac, 4),
                "offset_bars": round(med_bars, 5),
                "velocity": med_vel,
            })
            # Build canonical source note compatible with `compose_context.transfer_groove`.
            clamped_off = max(-max_safe_bar_off, min(max_safe_bar_off, med_bars))
            # Place on bar 1 (base 1.0) so negative micro-offsets on step 0 never clip below 0.0!
            source_notes.append({
                "midi": 36,
                "time_bars": round(1.0 + (slot / float(grid)) + clamped_off, 5),
                "duration_bars": round(1.0 / float(grid), 5),
                "velocity": med_vel,
            })
        else:
            offsets_bars.append(0.0)
            offsets_ms_list.append(0.0)
            velocities.append(None)
            steps_info.append({
                "step": slot,
                "hit_count": 0,
                "offset_ms": 0.0,
                "offset_fraction": 0.0,
                "offset_bars": 0.0,
                "velocity": None,
            })

    if odd_fracs:
        med_odd_frac = max(-0.4, min(0.6, float(np.median(odd_fracs))))
    else:
        med_odd_frac = 0.0
    swing_pct = round(50.0 + 50.0 * med_odd_frac, 1)
    mean_odd_swing_bars = round(med_odd_frac / float(grid), 5)

    groove_obj = {
        "steps_per_bar": grid,
        "active_slots": active_slots,
        "slot_counts": slot_counts,
        "offsets_bars": offsets_bars,
        "velocities": velocities,
        "mean_odd_swing_bars": mean_odd_swing_bars,
    }

    return {
        "ok": True,
        "bpm": eff_bpm,
        "grid_steps": grid,
        "onset_count": len(onsets),
        "swing_pct": swing_pct,
        "steps": steps_info,
        "groove": groove_obj,
        "groove_template": {
            **groove_obj,
            "swing_pct": swing_pct,
            "offsets_ms": offsets_ms_list,
            "source_notes": source_notes,
        },
    }
