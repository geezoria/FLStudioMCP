"""Finish a mix for release: hold its true peaks, trim its ends, and check the file that goes out."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .dsp import SR, db, fade, low_cut, np, signal, to_db

_LOOK_MS = 1.5
_RELEASE_DB_PER_MS = 0.15
_CHUNK, _EDGE = 1 << 18, 256
_SILENCE_DB = -72.0
_TAIL_S = 0.3
# What a file has to pass before it goes out.
_MOST_DC, _MOST_MONO_LOSS_DB, _MOST_LOW_LOSS_DB = 0.001, 3.0, 1.0


def _as_2d(x: Any, dtype: Any = float) -> tuple[Any, bool]:
    arr = np.asarray(x, dtype=dtype)
    if arr.ndim == 1:
        return arr[:, None], True
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"expected 1D or 2D audio, got shape {arr.shape}")
    return arr, False


def true_peaks(x: Any) -> Any:
    """The highest level around every sample, between the samples too (4x oversampled)."""
    arr, _ = _as_2d(x, np.float32)
    out = np.zeros(len(arr), dtype=np.float32)
    for start in range(0, len(arr), _CHUNK):
        low, high, stop = max(0, start - _EDGE), min(len(arr), start + _CHUNK + _EDGE), min(len(arr), start + _CHUNK)
        # Reduce long vectors in place. Per-frame reductions over just two
        # channels, then four phases, dominate the cost on stereo material.
        block = np.ascontiguousarray(arr[low:high].T)
        fine = signal.resample_poly(block, 4, 1, axis=-1)
        np.abs(fine, out=fine)
        peaks = out[start:stop]
        for channel, phases in zip(block, fine):
            np.maximum(peaks, np.abs(channel[start - low:stop - low]), out=peaks)
            for phase in range(4):
                samples = phases[phase::4][start - low:stop - low]
                np.maximum(peaks, samples, out=peaks)
    return out


def limit(x: Any, ceiling_db: float) -> Any:
    """Bring the true peaks under `ceiling_db`; what is quieter comes up to it.

    FL's own limiter only sees the samples, and a loud drum & bass master goes 1 to 2 dB over between
    them. Turning the whole track down for that would cost those 2 dB; this takes 0.2 LU.
    """
    from scipy.ndimage import minimum_filter1d

    if isinstance(ceiling_db, bool) or not isinstance(ceiling_db, (int, float)) or not math.isfinite(ceiling_db):
        raise ValueError(f"ceiling_db must be a finite number, got {ceiling_db!r}")
    out, was_1d = _as_2d(x, float)
    if not len(out):
        return out[:, 0] if was_1d else out
    if not np.all(np.isfinite(out)):
        raise ValueError("the audio contains non-finite samples")
    top = db(ceiling_db)
    look = round(_LOOK_MS * SR / 1000.0)
    window = signal.windows.hann(2 * look + 3)[1:-1]
    peaks = true_peaks(out)
    if (highest := float(peaks.max(initial=0.0))) < top:
        res = out * (top / highest) if highest > db(_SILENCE_DB) else out
        return res[:, 0] if was_1d else res
    # Smoothing the gain lets a little through, so a second look is needed.
    for _ in range(4):
        gain = minimum_filter1d(20.0 * np.log10(np.minimum(1.0, top / np.maximum(peaks, 1e-9))), 2 * look + 1)
        rise = np.arange(len(gain)) * (_RELEASE_DB_PER_MS * 1000.0 / SR)
        gain = np.minimum(0.0, np.minimum.accumulate(gain - rise) + rise)
        gain = np.convolve(np.pad(gain, look, "edge"), window / window.sum(), "valid")
        out = out * (10.0 ** (gain / 20.0))[:, None]
        peaks = true_peaks(out)
        if float(peaks.max()) <= top * db(0.05):
            break
    if (highest := float(peaks.max(initial=0.0))) > top * db(0.05):
        out = out * (top / highest)
    return out[:, 0] if was_1d else out


def trim(x: Any) -> Any:
    """Centre the wave and cut the silence after the last echo; the start stays where bar 1 is."""
    arr, was_1d = _as_2d(x, float)
    if not len(arr):
        raise ValueError("the mix is silent")
    if not np.all(np.isfinite(arr)):
        raise ValueError("the audio contains non-finite samples")
    loud = np.flatnonzero(np.abs(arr).max(axis=1) > db(_SILENCE_DB))
    if not len(loud):
        raise ValueError("the mix is silent")
    # Clipping leaves the wave a little off centre.
    done = fade(low_cut(np.array(arr[:min(len(arr), int(loud[-1]) + round(_TAIL_S * SR))]), 5.0, 1), out_ms=40.0)
    return done[:, 0] if was_1d else done


def write(path: Path, x: Any, tags: Mapping[str, str] | None = None) -> Path:
    """A 24-bit WAV, or an MP3 with 320 kbit/s if `path` says so."""
    import soundfile as sf

    arr, _ = _as_2d(x, float)
    path.parent.mkdir(parents=True, exist_ok=True)
    mp3 = path.suffix.lower() == ".mp3"
    how = {"format": "MP3", "subtype": "MPEG_LAYER_III", "compression_level": 0.0, "bitrate_mode": "CONSTANT"} if mp3 else {
        "format": "WAV", "subtype": "PCM_24"}
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=path.suffix)
    os.close(fd)
    try:
        with sf.SoundFile(name, "w", samplerate=SR, channels=arr.shape[1], **how) as out:
            for tag, text in (tags or {}).items():
                if text:
                    setattr(out, tag, text)
            # libsndfile's MP3 encoder puts everything of one call on the stack.
            for start in range(0, len(arr), 1 << 16):
                out.write(arr[start:start + (1 << 16)])
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return path


def check(path: Path, ceiling_db: float) -> dict[str, Any]:
    """Measure a finished file and say what would get it sent back: `{"facts": {...}, "wrong": [...]}`."""
    from .. import loudness

    import soundfile as sf

    found = loudness.measure(str(path))
    wrong = []
    peak = found["true_peak_dbtp"]
    if peak is None:
        wrong.append("the file is silent")
    elif peak > ceiling_db + 0.1:
        wrong.append(f"true peak {peak:.1f} dBTP, over the {ceiling_db:g} it should keep")
    if (found["dc_offset"] or 0.0) > _MOST_DC:
        wrong.append(f"the wave sits off centre by {found['dc_offset']:.3f} (DC)")
    if (lost := -(found["mono_loss_db"] or 0.0)) > _MOST_MONO_LOSS_DB:
        wrong.append(f"{lost:.1f} dB disappear when a club plays it in mono")
    if (lost := -(found["low_end_mono_loss_db"] or 0.0)) > _MOST_LOW_LOSS_DB:
        wrong.append(f"the bass loses {lost:.1f} dB in mono")
    with sf.SoundFile(str(path)) as src:
        head = src.read(round(0.5 * src.samplerate), always_2d=True)
        src.seek(max(0, src.frames - round(0.02 * src.samplerate)))
        end = src.read(always_2d=True)
        rate = src.samplerate
    if peak is not None:
        first = np.flatnonzero(np.abs(head).max(axis=1) > db(-60.0)) if len(head) else np.empty(0, dtype=int)
        if not len(first) or first[0] > 0.1 * rate:
            wrong.append("it starts with silence, so a DJ's cue point is off")
        if len(end) and float(to_db(np.abs(end).max())) > -50.0:
            wrong.append("it is cut off before it has faded")
    facts = {"integrated_lufs": found["integrated_lufs"], "loudest_lufs": found["short_term_max_lufs"], "true_peak_dbtp": peak,
             "crest_db": found["crest_db"], "length_s": found["seconds"]}
    return {"facts": {name: round(value, 1) for name, value in facts.items() if value is not None}, "wrong": wrong}
