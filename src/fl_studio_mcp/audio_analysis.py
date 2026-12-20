"""
Audio file analysis: tempo + key + onsets + melody extraction.

Works on any soundfile-readable format (WAV / FLAC / MP3 / OGG / AIFF).
Uses librosa for beat tracking, chroma-based key detection, onset detection
and melody extraction (pyin on the whole mix — best guess for the most
prominent monophonic line).
"""

from __future__ import annotations

import logging
import math
import os
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# numpy / librosa / soundfile are heavy optional deps (the `audio` extra) and are
# imported lazily inside the functions that need them, so importing this module
# (e.g. when the MCP server registers the audio tools) does not require them.

from .voice_to_midi import Note, transcribe_monophonic, transcribe_polyphonic

log = logging.getLogger("fl_studio_mcp.audio_analysis")


# Key profiles (Krumhansl-Schmuckler) for major/minor key detection. Kept as
# plain Python tuples so this module imports without numpy; converted to arrays
# lazily inside `_estimate_key`.
_KEY_PROFILE_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                      2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_KEY_PROFILE_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                      2.54, 4.75, 3.98, 2.69, 3.34, 3.17)
_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass
class AudioAnalysis:
    path: str
    duration_sec: float
    samplerate: int
    tempo_bpm: float
    beats_sec: list[float]
    onsets_sec: list[float]
    key_root: str
    key_scale: str          # "major" | "minor"
    key_confidence: float   # 0..1
    loudness_db: float
    energy_rms: float
    notes: list[Note] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "path": self.path,
            "duration_sec": round(self.duration_sec, 2),
            "samplerate": self.samplerate,
            "tempo_bpm": round(self.tempo_bpm, 1),
            "beats_count": len(self.beats_sec),
            "onsets_count": len(self.onsets_sec),
            "key": f"{self.key_root} {self.key_scale}",
            "key_root": self.key_root,
            "key_scale": self.key_scale,
            "key_confidence": round(self.key_confidence, 3),
            "loudness_db": round(self.loudness_db, 1),
            "energy_rms": round(self.energy_rms, 4),
            "beats_sec": [round(b, 3) for b in self.beats_sec[:32]],
            "onsets_sec": [round(o, 3) for o in self.onsets_sec[:32]],
            "notes_count": len(self.notes),
        }


def load_audio(path: str | Path, target_sr: int = 22050) -> tuple[Any, int]:
    """Load any audio file (WAV/MP3/FLAC/OGG) as mono float32 (numpy array)."""
    import librosa
    y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return y, sr


def _fallback_onset_tempo(onset_env: Any, onsets_sec: list[float], *, sr: int, hop_length: int = 512) -> float:
    """Estimate a musical BPM in [60, 190] from onset strength or pairwise inter-onset intervals."""
    import librosa
    import numpy as np

    if onset_env is not None and getattr(onset_env, "size", 0) >= 8 and float(np.max(onset_env)) > 1e-6:
        try:
            tempo_fn = getattr(getattr(librosa, "feature", None), "tempo", None)
            if tempo_fn is None:
                tempo_fn = getattr(getattr(librosa, "beat", None), "tempo", None)
            if tempo_fn is not None:
                est_arr = tempo_fn(onset_envelope=onset_env, sr=sr)
                est = float(est_arr.item() if hasattr(est_arr, "item") else est_arr[0])
                if math.isfinite(est) and est > 0.0:
                    while est < 60.0:
                        est *= 2.0
                    while est > 190.0:
                        est /= 2.0
                    return est
        except Exception:  # noqa: BLE001
            pass

        # Autocorrelation comb over onset_env (immune to attack+release double-onsets).
        x = np.asarray(onset_env, dtype=np.float64)
        x = x - float(np.mean(x))
        if float(np.max(np.abs(x))) > 1e-9:
            n = len(x)
            nfft = 1 << (2 * n - 1).bit_length()
            spec = np.fft.rfft(x, nfft)
            ac = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
            if ac[0] > 0:
                ac = ac / np.maximum(1.0, n - np.arange(n))
                ac = ac / ac[0]
                fps = float(sr) / float(hop_length)
                lag_lo = max(2, int(math.floor(60.0 * fps / 190.0)))
                lag_hi = min(int(0.75 * n) - 1, int(math.ceil(60.0 * fps / 60.0)))
                if lag_hi > lag_lo:
                    best_lag, best_score = 0, -1e9
                    for lag in range(lag_lo, lag_hi + 1):
                        score = float(ac[lag])
                        for mult, w in ((2.0, 0.5), (4.0, 0.3)):
                            idx = int(round(lag * mult))
                            if 1 <= idx < int(0.75 * n):
                                score += w * float(ac[idx])
                        bpm_c = 60.0 * fps / lag
                        score *= math.exp(-0.5 * (math.log2(bpm_c / 120.0) / 0.75) ** 2)
                        if score > best_score:
                            best_score = score
                            best_lag = lag
                    if best_lag > 0 and best_score > 0.05:
                        est_bpm = 60.0 * fps / float(best_lag)
                        while est_bpm < 60.0:
                            est_bpm *= 2.0
                        return est_bpm

    # Pairwise IOI histogram fallback (checks lag 1..4 so note-release onsets don't bias BPM).
    if len(onsets_sec) >= 2:
        votes = np.zeros(131, dtype=np.float64)  # integer BPM bins 60..190
        n_on = len(onsets_sec)
        for i in range(n_on):
            for j in range(i + 1, min(n_on, i + 5)):
                dt = onsets_sec[j] - onsets_sec[i]
                if not (0.15 <= dt <= 2.5):
                    continue
                bpm_cand = 60.0 / dt
                while bpm_cand < 60.0:
                    bpm_cand *= 2.0
                while bpm_cand > 190.0:
                    bpm_cand /= 2.0
                center = int(round(bpm_cand)) - 60
                for d_bin in range(-2, 3):
                    bi = center + d_bin
                    if 0 <= bi < len(votes):
                        votes[bi] += math.exp(-0.5 * (d_bin / 1.2) ** 2)
        if float(np.max(votes)) > 0.0:
            return float(60 + int(np.argmax(votes)))
    return 0.0


def analyze_audio(path: str | Path,
                  extract_melody: bool = False,
                  target_sr: int = 22050,
                  polyphonic: bool = False) -> AudioAnalysis:
    """Full analysis: tempo, key, onsets, loudness, (optional) melody/notes.

    When `extract_melody` is set, `polyphonic=True` runs Spotify Basic Pitch to
    capture chords / all notes; otherwise the monophonic pyin engine extracts a
    single dominant line.
    """
    import librosa
    import numpy as np

    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    y, sr = load_audio(path, target_sr=target_sr)
    y = np.asarray(y, dtype=np.float32)
    y = np.where(np.abs(y) < 1e-30, 0.0, y)
    duration = len(y) / sr

    # Compute loudness + RMS up front and short-circuit silent / near-silent inputs before
    # calling librosa onset/beat/CQT routines (avoids empty-spectrum librosa UserWarnings).
    rms = float(np.sqrt(np.mean(y * y))) if y.size else 0.0
    loudness_db = 20.0 * math.log10(max(rms, 1e-9))
    if not y.size or rms <= 1e-5:
        return AudioAnalysis(
            path=path,
            duration_sec=duration,
            samplerate=sr,
            tempo_bpm=0.0,
            beats_sec=[],
            onsets_sec=[],
            key_root="C",
            key_scale="major",
            key_confidence=0.0,
            loudness_db=loudness_db,
            energy_rms=rms,
            notes=[],
        )

    import warnings as _warnings

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"), _warnings.catch_warnings():
        _warnings.filterwarnings("ignore", message=r"n_fft=\d+ is too large for input signal", category=UserWarning)
        # Onsets (computed up front so onset-based BPM fallback can reuse them)
        try:
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            onset_env = np.where(np.abs(onset_env) < 1e-30, 0.0, onset_env)
            onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, units="time")
            onsets_sec = [float(o) for o in onsets]
        except Exception as e:
            log.warning("onset detection failed: %s", e)
            onset_env = np.zeros(0, dtype=np.float32)
            onsets_sec = []

        # Tempo & beats
        try:
            tempo_arr, beats = librosa.beat.beat_track(y=y, sr=sr)
            tempo = float(tempo_arr.item() if hasattr(tempo_arr, "item") else tempo_arr)
            if not math.isfinite(tempo):
                tempo = 0.0
            beats_sec = librosa.frames_to_time(beats, sr=sr).tolist()
        except Exception as e:
            log.warning("beat tracking failed: %s", e)
            tempo = 0.0
            beats_sec = []

        # Onset-based BPM fallback when beat_track returns 0.0 on clean/syncopated vocal melodies.
        if tempo <= 0.0 and rms > 1e-5:
            tempo = _fallback_onset_tempo(onset_env, onsets_sec, sr=sr)

        # Octave-fold sub-60 BPM half-time estimates up to standard musical tempo range.
        if 0.0 < tempo < 60.0:
            while tempo < 60.0:
                tempo *= 2.0

        # Key via chroma + Krumhansl-Schmuckler
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module=r"librosa\.")
                chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
            chroma = np.where(np.abs(chroma) < 1e-30, 0.0, chroma)
            pc_mean = chroma.mean(axis=1)
            key_root, key_scale, key_conf = _estimate_key(pc_mean)
        except Exception as e:
            log.warning("key estimation failed: %s", e)
            key_root, key_scale, key_conf = "C", "major", 0.0

    a = AudioAnalysis(
        path=path,
        duration_sec=duration,
        samplerate=sr,
        tempo_bpm=tempo,
        beats_sec=beats_sec,
        onsets_sec=onsets_sec,
        key_root=key_root,
        key_scale=key_scale,
        key_confidence=key_conf,
        loudness_db=loudness_db,
        energy_rms=rms,
    )

    if extract_melody:
        if polyphonic:
            # Basic Pitch: polyphonic, captures chords / all notes in the mix.
            a.notes = transcribe_polyphonic(path, min_note_sec=0.1)
        else:
            # pyin on the full mix — best-effort monophonic extraction.
            # Works well on vocals / lead lines, less so on dense mixes.
            a.notes = transcribe_monophonic(path, min_note_sec=0.08)

    return a


def _estimate_key(pc_mean) -> tuple[str, str, float]:
    """Krumhansl-Schmuckler key profile correlation."""
    import numpy as np

    profile_major = np.array(_KEY_PROFILE_MAJOR)
    profile_minor = np.array(_KEY_PROFILE_MINOR)
    pc_mean = np.asarray(pc_mean, dtype=float)
    pc = pc_mean / (pc_mean.sum() + 1e-9)
    best_name, best_scale, best_corr = "C", "major", -2.0
    for i in range(12):
        maj_shifted = np.roll(profile_major, i)
        min_shifted = np.roll(profile_minor, i)
        corr_maj = float(np.corrcoef(pc, maj_shifted)[0, 1])
        corr_min = float(np.corrcoef(pc, min_shifted)[0, 1])
        if corr_maj > best_corr:
            best_corr = corr_maj
            best_name = _NAMES[i]
            best_scale = "major"
        if corr_min > best_corr:
            best_corr = corr_min
            best_name = _NAMES[i]
            best_scale = "minor"
    confidence = max(0.0, min(1.0, (best_corr + 1.0) / 2.0))
    return best_name, best_scale, confidence


def slice_at_onsets(path: str | Path,
                    output_dir: str | Path | None = None,
                    max_slices: int = 32,
                    min_slice_sec: float = 0.25,
                    pad_before_sec: float = 0.01,
                    pad_after_sec: float = 0.05) -> list[str]:
    """Slice the input audio at detected onsets. Writes WAV files to disk."""
    import librosa
    import soundfile as sf

    y, sr = load_audio(path)
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="samples")
    if len(onsets) == 0:
        return []

    out_dir = Path(output_dir) if output_dir else Path(tempfile.gettempdir()) / "fLMCP_slices"
    out_dir.mkdir(parents=True, exist_ok=True)

    src_stem = Path(path).stem
    written: list[str] = []
    total = len(y)
    for i in range(min(len(onsets), max_slices)):
        start = int(max(0, onsets[i] - pad_before_sec * sr))
        end = int(min(total,
                      onsets[i + 1] + pad_after_sec * sr if i + 1 < len(onsets)
                      else total))
        if (end - start) / sr < min_slice_sec:
            continue
        slice_wav = y[start:end]
        dest = out_dir / f"{src_stem}_slice_{i:03d}.wav"
        sf.write(str(dest), slice_wav, sr, subtype="PCM_16")
        written.append(str(dest))

    return written
