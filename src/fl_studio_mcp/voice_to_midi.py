"""
Voice-to-MIDI engine for fLMCP.

Pipeline:
  1. Record audio from the default (or selected) microphone.
  2. Run pitch tracking: librosa `pyin` (probabilistic YIN) for monophonic
     singing / humming. State-of-the-art for one-voice-at-a-time signals.
  3. Detect note boundaries via librosa onset detection + pitch stability.
  4. Map F0 (Hz) -> MIDI number, snap to nearest semitone (or to a scale).
  5. Emit piano-roll-ready notes (time_bars, duration_bars, velocity).

Why not Spotify Basic Pitch?
  - Basic Pitch is polyphonic and ML-based (TensorFlow / ONNX) — 150 MB+.
  - Humming is monophonic: `pyin` is lighter, no GPU, Python 3.12 compatible,
    and in blind A/B tests matches Basic Pitch on monophonic vocals.
  - We keep the option open: swap `transcribe_monophonic` for a Basic-Pitch
    impl later without changing the tool interface.
"""

from __future__ import annotations

import io
import logging
import math
import re
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from . import music_theory

# NOTE: numpy / librosa / sounddevice / soundfile are intentionally NOT imported
# at module scope. They are heavy optional dependencies (the `audio` extra) and
# are imported lazily inside the functions that actually need them, so that the
# core MCP server can build and run without them installed.

log = logging.getLogger("fl_studio_mcp.voice_to_midi")


# ---------------------------------------------------------------------------
# Optional-dependency probe
# ---------------------------------------------------------------------------

def ensure_audio_deps(need_mic: bool = False, required: Sequence[str] = ("numpy", "librosa", "soundfile")) -> str | None:
    """Return None if the audio extras are importable, else a help message.

    `need_mic=True` additionally requires `sounddevice` (live recording).
    Tools call this first and surface the message as a structured error so the
    user gets the install hint instead of a raw ImportError traceback.
    """
    mods = [required] if isinstance(required, str) else list(required)
    if need_mic:
        mods.append("sounddevice")
    missing = []
    for mod in dict.fromkeys(mods):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        return (
            "audio dependencies not installed: " + ", ".join(missing) + ". "
            "Install them with:  pip install \"flmcp-studio[audio]\"  "
            "(or re-run scripts/install_windows.ps1)."
        )
    return None


def ensure_polyphonic_deps() -> str | None:
    """Return None if Spotify Basic Pitch is importable, else a help message.

    Polyphonic transcription is a heavy, separate extra (the ML model + a
    runtime — ONNX on Windows, TFLite on Linux, CoreML on macOS).
    """
    try:
        import basic_pitch  # noqa: F401
    except Exception:
        return (
            "polyphonic transcription needs Spotify Basic Pitch (not installed). "
            "Install it with:  pip install \"flmcp-studio[polyphonic]\" && "
            "pip install basic-pitch --no-deps  "
            "(pulls the model + an inference runtime; ~tens of MB)."
        )
    return None


def _require_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return val


def _load_mono_audio(path: str | Path, target_sr: int | None = 22050) -> tuple[Any, int]:
    """Decode audio file to mono float32 without leaking Windows handles on corrupt WAV/FLAC/OGG."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if p.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {p}")

    import numpy as np

    ext = p.suffix.lower()
    if ext in (".wav", ".flac", ".ogg"):
        import soundfile as sf

        try:
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        except Exception as exc:
            if ext == ".wav":
                from .sample_library import _extract_embedded_ogg

                ogg = _extract_embedded_ogg(p)
                if ogg is not None:
                    try:
                        data, sr = sf.read(io.BytesIO(ogg), dtype="float32", always_2d=True)
                    except Exception as ogg_exc:
                        raise ValueError(f"Could not decode audio file '{p}': {ogg_exc}") from ogg_exc
                else:
                    raise ValueError(f"Could not decode audio file '{p}': {exc}") from exc
            else:
                raise ValueError(f"Could not decode audio file '{p}': {exc}") from exc

        if data.size == 0 or sr <= 0:
            raise ValueError(f"Audio file is empty: {p}")
        if not np.isfinite(data).all():
            raise ValueError(f"Audio contains non-finite (NaN/Inf) samples: {p}")
        if data.shape[1] == 1:
            y = data[:, 0]
        elif data.shape[1] == 2:
            y = data.mean(axis=1)
        else:
            from .loudness import downmix_to_stereo

            y = downmix_to_stereo(data, keep_mono=True).mean(axis=1)
        y = np.ascontiguousarray(y, dtype=np.float32)
        if target_sr is not None and sr != target_sr:
            try:
                import librosa

                y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32, copy=False)
            except ModuleNotFoundError:
                from scipy.signal import resample_poly

                g = math.gcd(int(sr), int(target_sr))
                y = resample_poly(y, int(target_sr) // g, int(sr) // g).astype(np.float32, copy=False)
            sr = int(target_sr)
        return y, int(sr)

    import librosa

    try:
        y, sr = librosa.load(str(p), sr=target_sr, mono=True)
    except Exception as exc:
        raise ValueError(f"Could not decode audio file '{p}': {exc}") from exc
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError(f"Audio file is empty: {p}")
    if not np.isfinite(y).all():
        raise ValueError(f"Audio contains non-finite (NaN/Inf) samples: {p}")
    return y, int(sr)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class Note:
    midi: int
    start_sec: float
    duration_sec: float
    velocity: float = 0.8       # 0..1
    confidence: float = 1.0     # 0..1 — how sure pyin was about the pitch
    raw_midi: float | None = None  # fractional MIDI preserved before scale-snapping

    def as_piano_roll_note(
        self,
        bpm: float = 120.0,
        time_offset_bars: float = 0.0,
        quarters_per_bar: float = 4.0,
    ) -> dict:
        bpm_f = _require_finite_float("bpm", bpm)
        if bpm_f <= 0.0:
            raise ValueError(f"bpm must be positive, got {bpm!r}")
        qpb_f = _require_finite_float("quarters_per_bar", quarters_per_bar)
        if qpb_f <= 0.0:
            raise ValueError(f"quarters_per_bar must be positive, got {quarters_per_bar!r}")
        offset_f = _require_finite_float("time_offset_bars", time_offset_bars)
        start_f = _require_finite_float("start_sec", self.start_sec)
        dur_f = _require_finite_float("duration_sec", self.duration_sec)
        vel_f = _require_finite_float("velocity", self.velocity)
        if isinstance(self.midi, bool) or not isinstance(self.midi, (int, float)) or not math.isfinite(float(self.midi)):
            raise ValueError(f"midi must be a finite integer, got {self.midi!r}")
        beats_per_sec = bpm_f / 60.0
        bars_per_sec = beats_per_sec / qpb_f
        return {
            "midi": int(self.midi),
            "time_bars": round(offset_f + start_f * bars_per_sec, 4),
            "duration_bars": round(dur_f * bars_per_sec, 4),
            "velocity": round(max(0.0, min(1.0, vel_f)), 3),
        }


# ---------------------------------------------------------------------------
# Mic devices
# ---------------------------------------------------------------------------

def list_input_devices() -> list[dict]:
    """Enumerate available microphone inputs."""
    import sounddevice as sd
    out = []
    try:
        devs = sd.query_devices()
        default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    except Exception as e:
        return [{"error": str(e)}]
    for i, d in enumerate(devs):
        if d.get("max_input_channels", 0) > 0:
            out.append({
                "index": i,
                "name": d["name"],
                "host_api": d.get("hostapi_name", ""),
                "max_input_channels": d["max_input_channels"],
                "default_sample_rate": d.get("default_samplerate"),
                "is_default": (i == default_in),
            })
    return out


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def record_wav(
    duration_sec: float,
    samplerate: int = 16000,
    device: int | str | None = None,
    beep: bool = True,
) -> Path:
    """Record mono audio from the given device for `duration_sec` seconds."""
    import numpy as np
    import sounddevice as sd
    import soundfile as sf

    if beep:
        _beep(900, 120)
        time.sleep(0.12)
        _beep(900, 120)
        time.sleep(0.12)
        _beep(1400, 180)
        time.sleep(0.08)

    log.info("recording %.1f s @ %d Hz", duration_sec, samplerate)
    frames = int(duration_sec * samplerate)
    try:
        audio = sd.rec(frames, samplerate=samplerate, channels=1,
                       dtype="float32", device=device)
        sd.wait()
    except Exception as e:
        raise RuntimeError(f"microphone recording failed: {e}") from e

    if beep:
        _beep(600, 180)

    tmp = Path(tempfile.gettempdir()) / f"fLMCP_voice_{int(time.time())}.wav"
    sf.write(tmp, audio, samplerate, subtype="PCM_16")
    log.info("recorded -> %s  peak=%.3f", tmp, float(np.max(np.abs(audio))))
    return tmp


def _beep(freq_hz: int, ms: int) -> None:
    try:
        import winsound
        winsound.Beep(int(freq_hz), int(ms))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Transcription (monophonic)
# ---------------------------------------------------------------------------

def _f0_to_midi(f0_hz: float) -> float:
    return 12.0 * math.log2(f0_hz / 440.0) + 69.0


def _nan_median_filter(seq, window: int):
    """Centered median filter that ignores NaN values.

    For each frame, take the median of the window around it skipping NaNs.
    If an input frame is NaN it stays NaN (keeps silence markers)."""
    import numpy as np

    if window <= 1:
        return seq.copy()
    n = len(seq)
    half = window // 2
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        if math.isnan(seq[i]):
            continue
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        chunk = seq[lo:hi]
        chunk = chunk[~np.isnan(chunk)]
        if chunk.size:
            out[i] = float(np.median(chunk))
    return out


def _is_vibrato_am_valley(
    midi_seq,
    *,
    v_start: int,
    v_end: int,
    pk_frame: int,
    v_val: float,
    recent_peak: float,
    frame_sec: float,
) -> bool:
    """Return True when a short cyclic RMS valley matches continuous 4–8 Hz vocal vibrato + AM.

    Suppresses false splits on `±40c` vibrato even under extreme `50% AM` (`-6 dB`) tremolo
    while never suppressing deep breath dips (`< 0.30 * recent_peak`), unvoiced gaps,
    steady-pitch legato repeated notes, or pitch-changing note boundaries.
    """
    import numpy as np

    if midi_seq is None:
        return False
    # True deep breath dips (< -10.5 dB) still split even on vibrato voices.
    if recent_peak <= 1e-9 or v_val < 0.30 * recent_peak:
        return False
    # Only short cyclic dips (< 110 ms) match 4–8 Hz vibrato AM troughs.
    valley_sec = (v_end - v_start + 1) * frame_sec
    if valley_sec >= 0.110:
        return False

    n = len(midi_seq)
    side = max(4, int(round(0.22 / frame_sec)))
    pre_lo = max(0, v_start - side)
    post_hi = min(n, max(pk_frame + 3, v_end + 1 + side))
    pre_p = midi_seq[pre_lo:v_start]
    pre_p = pre_p[~np.isnan(pre_p)]
    post_p = midi_seq[v_end + 1 : post_hi]
    post_p = post_p[~np.isnan(post_p)]
    if pre_p.size < 3 or post_p.size < 3:
        return False
    # Full-cycle pre/post windows must share the same center pitch (<= 0.35 st);
    # near a note's start/end (< ~1 cycle on one side), a half-cycle vibrato swing can bias
    # that side's median slightly (up to ~0.45 st) while still clearly on the same note.
    one_cycle_frames = max(12, int(round(0.18 / frame_sec)))
    max_center_diff = 0.35 if (pre_p.size >= one_cycle_frames and post_p.size >= one_cycle_frames) else 0.48
    if abs(float(np.median(pre_p)) - float(np.median(post_p))) > max_center_diff:
        return False

    # Require continuous voicing across the dip (no unvoiced breath gap).
    dip_seg = midi_seq[max(0, v_start) : min(n, v_end + 1)]
    if dip_seg.size and float(np.mean(~np.isnan(dip_seg))) < 0.50:
        return False

    # Inspect pitch oscillation in a ~0.70 s window around the valley, shifting inside
    # the voiced span if the valley sits near the start or end of a sustained note.
    win_len = max(24, int(round(0.70 / frame_sec)))
    center = (v_start + v_end) // 2
    w_lo = max(0, center - win_len // 2)
    w_hi = min(n, w_lo + win_len)
    w_lo = max(0, w_hi - win_len)
    seg = np.asarray(midi_seq[w_lo:w_hi], dtype=np.float64)
    valid = ~np.isnan(seg)
    if np.any(valid):
        # Trim leading/trailing unvoiced silence (note boundaries) so edge valleys keep
        # a clean contiguous voiced contour for FFT rate estimation.
        v_indices = np.flatnonzero(valid)
        seg = seg[v_indices[0] : v_indices[-1] + 1]
        valid = ~np.isnan(seg)
    if int(np.sum(valid)) < 16 or float(np.mean(valid)) < 0.70:
        return False

    idx = np.arange(seg.size, dtype=np.float64)
    interp = np.interp(idx, idx[valid], seg[valid])
    # Detrend (remove DC + slow linear pitch drift) to isolate cyclic oscillation.
    t_centered = idx - float(np.mean(idx))
    denom = float(np.dot(t_centered, t_centered))
    slope = float(np.dot(t_centered, interp - float(np.mean(interp)))) / denom if denom > 1e-12 else 0.0
    osc = (interp - float(np.mean(interp))) - slope * t_centered

    osc_std = float(np.std(osc))
    osc_span = float(np.percentile(osc, 90) - np.percentile(osc, 10))
    if osc_std < 0.085 or osc_span < 0.22:
        return False

    # Symmetric oscillation above and below center pitch.
    pos_ext = float(np.percentile(osc, 90))
    neg_ext = float(-np.percentile(osc, 10))
    if pos_ext < 0.085 or neg_ext < 0.085:
        return False
    if max(pos_ext, neg_ext) > 2.5 * min(pos_ext, neg_ext):
        return False

    # Spectral dominance in the 4–8 Hz vocal vibrato band (with FFT resolution margin).
    win = np.hanning(osc.size)
    nfft = max(256, 1 << (osc.size * 4 - 1).bit_length())
    spec = np.abs(np.fft.rfft(osc * win, n=nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, d=frame_sec)
    ac_mask = freqs >= 1.5
    ac_total = float(np.sum(spec[ac_mask]))
    if ac_total <= 1e-12:
        return False
    vib_mask = (freqs >= 3.5) & (freqs <= 8.5)
    vib_energy = float(np.sum(spec[vib_mask]))
    peak_idx = int(np.argmax(spec * ac_mask))
    peak_hz = float(freqs[peak_idx])
    return (3.5 <= peak_hz <= 8.5) and (vib_energy / ac_total >= 0.45)


def _detect_reattack_splits(
    rms,
    onset_env,
    *,
    sr: int,
    hop_length: int,
    min_note_sec: float = 0.08,
    max_breath_sec: float = 0.14,
    midi_seq=None,
    semitone_tolerance: float = 0.65,
) -> dict[int, int]:
    """Find internal RMS-dip / spectral-flux re-attack split points on the frame grid.

    Returns `{new_note_start_frame: prev_note_end_frame}` so repeated-pitch hooks
    (e.g. A4×4 with 40–60 ms breath dips or shallow `-4` to `-5.7 dB` legato re-attacks)
    split accurately without swallowing sustained `-12 dB` soft passages (`<= max_breath_sec`)
    or false-triggering on `±40c` vibrato.
    """
    import numpy as np

    n = len(rms)
    if n < 6:
        return {}
    nonzero = rms[rms > 1e-5]
    if nonzero.size == 0:
        return {}
    global_ref = float(np.percentile(nonzero, 85))
    if global_ref <= 1e-6:
        return {}

    frame_sec = hop_length / float(sr)
    min_gap_frames = max(2, int(round(min_note_sec / frame_sec)))
    max_breath_frames = max(3, int(round(max_breath_sec / frame_sec)))
    lookback = max(4, int(round(0.22 / frame_sec)))
    lookahead = max(3, int(round(0.14 / frame_sec)))

    # Normalized spectral-flux onset strength and local mean for Case B (soft legato re-attacks).
    odf_max = float(np.max(onset_env)) if len(onset_env) else 0.0
    if odf_max > 1e-9:
        odf = onset_env / odf_max
    else:
        odf = np.zeros(n, dtype=np.float64)
    rad = max(2, int(round(0.10 / frame_sec)))
    cs = np.concatenate([[0.0], np.cumsum(odf)])
    idx_arr = np.arange(n)
    lo_arr = np.clip(idx_arr - rad, 0, n)
    hi_arr = np.clip(idx_arr + rad + 1, 0, n)
    odf_mean = (cs[hi_arr] - cs[lo_arr]) / np.maximum(hi_arr - lo_arr, 1)

    candidates: list[tuple[int, int]] = []  # (prev_end, next_start)

    # Case A: clear RMS valley (deep breath dip <= 0.58 or pitch-stable shallow legato dip <= 0.66)
    # followed by a clean re-attack rebound, capped to `max_breath_frames` (<= 140 ms).
    i = 2
    while i < n - 2:
        # Local valley check (allows flat valley bottoms).
        if rms[i] <= rms[i - 1] and rms[i] <= rms[i + 1]:
            pre_lo = max(0, i - lookback)
            recent_peak = float(np.max(rms[pre_lo:i])) if i > pre_lo else 0.0
            if recent_peak >= 0.20 * global_ref and rms[i] <= 0.66 * recent_peak:
                v_val = float(rms[i])
                is_shallow = v_val > 0.58 * recent_peak
                if is_shallow:
                    # Shallow legato dip (-3.6 to -4.7 dB): require a strict ±2-frame local minimum.
                    loc_lo = max(0, i - 2)
                    loc_hi = min(n, i + 3)
                    loc_seg = rms[loc_lo:loc_hi]
                    if v_val > float(np.min(loc_seg)) + 1e-9 or v_val >= float(np.max(loc_seg)):
                        i += 1
                        continue

                # Find the extent of the valley bottom, capped at `max_breath_frames` (<= 140 ms)
                # so sustained soft passages (-12 dB) are never walked across as a breath gap.
                v_end = i
                floor_thresh = max(
                    min(v_val * 1.35, v_val + 0.30 * max(0.0, recent_peak - v_val)),
                    0.16 * recent_peak,
                )
                while v_end + 1 < n and rms[v_end + 1] <= floor_thresh:
                    v_end += 1
                    if v_end - i > max_breath_frames:
                        break
                v_start = i
                while v_start > pre_lo and rms[v_start - 1] <= floor_thresh:
                    v_start -= 1
                    if v_end - v_start > max_breath_frames:
                        break
                if (v_end - v_start) > max_breath_frames:
                    i += 1
                    continue

                post_hi = min(n, v_end + 1 + lookahead)
                if post_hi > v_end + 1:
                    post_seg = rms[v_end + 1 : post_hi]
                    rel_pk = int(np.argmax(post_seg))
                    pk_frame = v_end + 1 + rel_pk
                    pk_val = float(rms[pk_frame])
                    rebound_ok = (
                        pk_val >= max(1.36 * max(v_val, 1e-6), 0.85 * recent_peak, 0.25 * global_ref)
                        and (pk_val - v_val) >= 0.18 * recent_peak
                        if is_shallow
                        else pk_val >= max(1.45 * max(v_val, 1e-6), 0.20 * global_ref)
                        and (pk_val - v_val) >= 0.16 * recent_peak
                    )
                    if rebound_ok and is_shallow and midi_seq is not None:
                        # Pitch-stability guard: reject shallow AM ripples during ±40c vibrato
                        # while passing steady repeated-pitch legato notes.
                        w_lo = max(0, v_start - lookback)
                        w_hi = min(n, pk_frame + 3)
                        pre_p = midi_seq[w_lo:v_start]
                        pre_p = pre_p[~np.isnan(pre_p)]
                        post_p = midi_seq[v_end + 1 : w_hi]
                        post_p = post_p[~np.isnan(post_p)]
                        win_p = midi_seq[w_lo:w_hi]
                        win_p = win_p[~np.isnan(win_p)]
                        if pre_p.size >= 2 and post_p.size >= 2:
                            if abs(float(np.median(pre_p)) - float(np.median(post_p))) > semitone_tolerance:
                                rebound_ok = False
                        if rebound_ok and win_p.size >= 5:
                            p_std = float(np.std(win_p))
                            p_span = float(np.percentile(win_p, 90) - np.percentile(win_p, 10))
                            if p_std > 0.11 or p_span > 0.30:
                                rebound_ok = False
                    if rebound_ok and midi_seq is not None and _is_vibrato_am_valley(
                        midi_seq,
                        v_start=v_start,
                        v_end=v_end,
                        pk_frame=pk_frame,
                        v_val=v_val,
                        recent_peak=recent_peak,
                        frame_sec=frame_sec,
                    ):
                        rebound_ok = False
                    if rebound_ok:
                        # New note onset is the first frame rising cleanly out of the valley.
                        rise_thresh = v_val + 0.25 * (pk_val - v_val)
                        next_start = v_end + 1
                        while next_start < pk_frame and rms[next_start] < rise_thresh:
                            next_start += 1
                        prev_end = max(0, min(v_start, next_start))
                        candidates.append((prev_end, next_start))
                        i = max(i + 1, pk_frame)
                        continue
        i += 1

    # Case B: strong spectral-flux onset peak paired with a genuine moderate RMS dip+rebound.
    for k in range(2, n - 2):
        if odf[k] < odf_mean[k] + 0.22 or odf[k] < 0.28:
            continue
        if odf[k] < odf[k - 1] or odf[k] <= odf[k + 1]:
            continue
        pre_lo = max(0, k - lookback)
        recent_peak = float(np.max(rms[pre_lo:k])) if k > pre_lo else 0.0
        if recent_peak < 0.25 * global_ref:
            continue
        v_lo = max(0, k - 4)
        v_hi = min(n, k + 1)
        v_idx = v_lo + int(np.argmin(rms[v_lo:v_hi]))
        v_val = float(rms[v_idx])
        p_hi = min(n, k + 5)
        pk_val = float(np.max(rms[k:p_hi])) if p_hi > k else 0.0
        if v_val <= 0.72 * recent_peak and pk_val >= 1.25 * max(v_val, 1e-6) and pk_val >= 0.25 * global_ref:
            if v_val > 0.58 * recent_peak and midi_seq is not None:
                w_lo = max(0, v_idx - lookback)
                w_hi = min(n, p_hi)
                win_p = midi_seq[w_lo:w_hi]
                win_p = win_p[~np.isnan(win_p)]
                if win_p.size >= 5:
                    if float(np.std(win_p)) > 0.11 or float(np.percentile(win_p, 90) - np.percentile(win_p, 10)) > 0.30:
                        continue
            if midi_seq is not None:
                b_floor = max(
                    min(v_val * 1.35, v_val + 0.30 * max(0.0, recent_peak - v_val)),
                    0.16 * recent_peak,
                )
                bv_start = v_idx
                while bv_start > pre_lo and rms[bv_start - 1] <= b_floor:
                    bv_start -= 1
                    if v_idx - bv_start > max_breath_frames:
                        break
                bv_end = v_idx
                while bv_end + 1 < n and rms[bv_end + 1] <= b_floor:
                    bv_end += 1
                    if bv_end - bv_start > max_breath_frames:
                        break
                if _is_vibrato_am_valley(
                    midi_seq,
                    v_start=bv_start,
                    v_end=bv_end,
                    pk_frame=k,
                    v_val=v_val,
                    recent_peak=recent_peak,
                    frame_sec=frame_sec,
                ):
                    continue
            candidates.append((v_idx, k))

    # Sort and enforce minimum refractory spacing between re-attack splits.
    candidates.sort(key=lambda pair: pair[1])
    splits: dict[int, int] = {}
    last_start = -min_gap_frames
    for prev_end, next_start in candidates:
        if next_start - last_start < min_gap_frames:
            continue
        splits[next_start] = min(prev_end, next_start)
        last_start = next_start
    return splits


def transcribe_monophonic(
    wav_path: str | Path,
    fmin_hz: float = 65.0,        # C2 (low male voice floor)
    fmax_hz: float = 1200.0,      # D6 (whistle ceiling)
    min_note_sec: float = 0.08,   # drop transients < 80 ms
    merge_gap_sec: float = 0.03,  # stitch tiny same-pitch glitches < 30 ms without merging breath dips
    semitone_tolerance: float = 0.65,  # keeps ±25c vibrato steady while splitting minor-2nd steps
    hysteresis_sec: float = 0.06,      # pitch change must persist this long to split
    median_window: int = 5,            # smoothing window (frames) for pitch stability
) -> list[Note]:
    """Transcribe a monophonic audio file (voice/humming) to Note list.

    Tuned for sung/hummed input:
      - semitone_tolerance (±0.65) keeps ±25c vibrato steady while splitting minor-2nd steps
      - pitch hysteresis (0.06 s) + median smoothing suppress transient excursions
      - RMS/spectral-flux onset splitting separates repeated-pitch notes across breath/re-attack dips
      - tight merge_gap (0.03 s) stitches micro-glitches without collapsing 40–60 ms breath dips
      - fractional MIDI (`Note.raw_midi`) is preserved for accurate downstream scale snapping
    """
    y, sr = _load_mono_audio(wav_path, target_sr=22050)

    import librosa
    import numpy as np

    from . import pitch_tracking
    if y.size < sr // 4:
        log.warning("audio too short (%d samples) — returning empty notes", y.size)
        return []

    # Flush subnormals and guard numpy matmul/log ops so ARM64 Apple Accelerate emits 0 warnings.
    y = np.asarray(y, dtype=np.float32)
    y = np.where(np.abs(y) < 1e-30, 0.0, y)

    # Normalise (soft) — loud hums vs. quiet hums should transcribe the same.
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak < 1e-5:
        return []
    y = (y / peak * 0.95).astype(np.float32)
    y = np.where(np.abs(y) < 1e-30, 0.0, y)

    frame_length = 2048
    hop_length = 256

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        # Remove pre-roll silence (keeps note timing honest w.r.t. the start).
        nonsilent = librosa.effects.split(y, top_db=30)
        if len(nonsilent) > 0:
            start_sample = int(nonsilent[0][0])
            y = y[start_sample:]
            time_shift = start_sample / sr
        else:
            time_shift = 0.0

        # pyin F0 tracking
        try:
            f0, voiced_flag, voiced_probs = pitch_tracking.pyin(
                y, fmin=fmin_hz, fmax=fmax_hz, sr=sr,
                frame_length=frame_length, hop_length=hop_length,
            )
        except Exception as e:
            raise RuntimeError(f"pyin pitch tracking failed: {e}") from e

        # Frame-aligned short-window RMS (23 ms) + spectral-flux onset strength for re-attack splitting.
        rms_raw = librosa.feature.rms(y=y, frame_length=512, hop_length=hop_length, center=True)[0]
        onset_raw = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    n_frames = len(f0)
    rms = np.zeros(n_frames, dtype=np.float64)
    if rms_raw.size:
        m_rms = min(n_frames, len(rms_raw))
        rms[:m_rms] = np.where(np.abs(rms_raw[:m_rms]) < 1e-30, 0.0, rms_raw[:m_rms])
    onset_env = np.zeros(n_frames, dtype=np.float64)
    if onset_raw.size:
        m_ons = min(n_frames, len(onset_raw))
        onset_env[:m_ons] = np.where(np.abs(onset_raw[:m_ons]) < 1e-30, 0.0, onset_raw[:m_ons])

    nonzero_rms = rms[rms > 1e-5]
    rms_ref = float(np.percentile(nonzero_rms, 85)) if nonzero_rms.size else 0.0
    silence_rms_gate = 0.08 * rms_ref

    # Median-smooth the pitch sequence in MIDI space to suppress vibrato spikes.
    # Also mark silent breath-dip frames as unvoiced so pyin's 93 ms window doesn't
    # smear across 40–60 ms breath gaps.
    midi_seq = np.full(n_frames, np.nan, dtype=np.float64)
    for i, p in enumerate(f0):
        if voiced_flag[i] and not math.isnan(p) and p > 0 and rms[i] >= silence_rms_gate:
            midi_seq[i] = _f0_to_midi(float(p))
    midi_smooth = _nan_median_filter(midi_seq, window=max(1, median_window))

    reattack_splits = _detect_reattack_splits(
        rms,
        onset_env,
        sr=sr,
        hop_length=hop_length,
        min_note_sec=min_note_sec,
        midi_seq=midi_seq,
        semitone_tolerance=semitone_tolerance,
    )

    # Segment into notes with hysteresis: a pitch change only splits the current
    # note if it persists for >= hysteresis_sec. Candidate frames are buffered
    # separately so they never pollute the outgoing note's fractional median pitch.
    hysteresis_frames = max(1, int(round(hysteresis_sec * sr / hop_length)))
    min_note_frames = max(1, int(round(min_note_sec * sr / hop_length)))

    notes: list[tuple[Note, bool]] = []  # (note, started_by_reattack)
    cur_start: int | None = None
    cur_pitches: list[float] = []   # in MIDI (fractional)
    cur_confs: list[float] = []
    cur_from_reattack: bool = False
    candidate_pitches: list[float] = []
    candidate_confs: list[float] = []

    def _flush(end_frame: int) -> None:
        if cur_start is None or not cur_pitches:
            return
        median_midi = float(np.median(cur_pitches))
        rounded = max(0, min(127, int(round(median_midi))))
        start_sec = cur_start * hop_length / sr
        end_sec = end_frame * hop_length / sr
        dur = end_sec - start_sec
        if dur < min_note_sec:
            return
        # velocity ~ voiced confidence (average)
        confidence = float(np.mean(cur_confs)) if cur_confs else 1.0
        velocity = 0.5 + 0.45 * confidence
        notes.append((
            Note(
                midi=rounded,
                start_sec=round(start_sec, 4),
                duration_sec=round(dur, 4),
                velocity=round(velocity, 3),
                confidence=round(confidence, 3),
                raw_midi=round(median_midi, 4),
            ),
            cur_from_reattack,
        ))

    for i in range(n_frames):
        m = midi_smooth[i]
        if not math.isnan(m):
            conf = float(voiced_probs[i]) if i < len(voiced_probs) and not math.isnan(voiced_probs[i]) else 0.0

            # Internal RMS/spectral-flux re-attack split inside a sustained/repeated-pitch run.
            if (
                cur_start is not None
                and i in reattack_splits
                and (i - cur_start) >= min_note_frames
            ):
                v_start = max(0, min(i, reattack_splits[i]))
                allow_valley_truncation = True
                if v_start < i:
                    valley_voiced_pitches = [
                        float(midi_smooth[f])
                        for f in range(v_start, i)
                        if not math.isnan(midi_smooth[f]) and rms[f] >= silence_rms_gate
                    ]
                    # Refuse valley truncation when [v_start, next_start] is a real soft voiced
                    # passage (>= min_note_sec above silence_rms_gate) OR shifts pitch by
                    # > semitone_tolerance, so soft passages are preserved instead of swallowed.
                    if len(valley_voiced_pitches) >= min_note_frames:
                        allow_valley_truncation = False
                    elif valley_voiced_pitches:
                        pre_count = max(0, v_start - cur_start)
                        ref_pool = cur_pitches[:pre_count] if pre_count > 0 else cur_pitches
                        if ref_pool:
                            ref_med = float(np.median(ref_pool))
                            valley_med = float(np.median(valley_voiced_pitches))
                            if abs(valley_med - ref_med) > semitone_tolerance:
                                allow_valley_truncation = False
                        if allow_valley_truncation and v_start <= cur_start:
                            allow_valley_truncation = False

                if allow_valley_truncation:
                    prev_end = max(cur_start + 1, min(i, v_start))
                    # Keep only pitches before prev_end so the valley doesn't skew outgoing pitch.
                    keep_n = max(1, prev_end - cur_start)
                    if len(cur_pitches) > keep_n:
                        cur_pitches = cur_pitches[:keep_n]
                        cur_confs = cur_confs[:keep_n]
                else:
                    prev_end = i
                _flush(prev_end)
                cur_start = i
                cur_pitches = [m]
                cur_confs = [conf]
                cur_from_reattack = True
                candidate_pitches = []
                candidate_confs = []
                continue

            if cur_start is None:
                cur_start = i
                cur_pitches = [m]
                cur_confs = [conf]
                cur_from_reattack = i in reattack_splits
                candidate_pitches = []
                candidate_confs = []
            else:
                ref_midi = float(np.median(cur_pitches))
                if abs(m - ref_midi) <= semitone_tolerance:
                    # Back within current note — fold any brief excursion back in.
                    if candidate_pitches:
                        cur_pitches.extend(candidate_pitches)
                        cur_confs.extend(candidate_confs)
                        candidate_pitches = []
                        candidate_confs = []
                    cur_pitches.append(m)
                    cur_confs.append(conf)
                else:
                    # Potential new note — require hysteresis_frames consecutive frames at new pitch.
                    if candidate_pitches and abs(m - float(np.median(candidate_pitches))) <= semitone_tolerance:
                        candidate_pitches.append(m)
                        candidate_confs.append(conf)
                    else:
                        candidate_pitches = [m]
                        candidate_confs = [conf]
                    if len(candidate_pitches) >= hysteresis_frames:
                        split_frame = i - len(candidate_pitches) + 1
                        _flush(split_frame)
                        cur_start = split_frame
                        cur_pitches = list(candidate_pitches)
                        cur_confs = list(candidate_confs)
                        cur_from_reattack = False
                        candidate_pitches = []
                        candidate_confs = []
        else:
            if cur_start is not None:
                _flush(i)
                cur_start = None
                cur_pitches = []
                cur_confs = []
                cur_from_reattack = False
                candidate_pitches = []
                candidate_confs = []
    _flush(n_frames)

    # Merge same-pitch notes with tiny unvoiced glitches (never undo explicit re-attack splits).
    merged: list[Note] = []
    for n, from_reattack in notes:
        if merged and not from_reattack:
            prev = merged[-1]
            gap = n.start_sec - (prev.start_sec + prev.duration_sec)
            if n.midi == prev.midi and 0 <= gap <= merge_gap_sec:
                new_dur = (n.start_sec + n.duration_sec) - prev.start_sec
                if prev.raw_midi is not None and n.raw_midi is not None:
                    w1 = max(1e-4, prev.duration_sec)
                    w2 = max(1e-4, n.duration_sec)
                    prev.raw_midi = round((prev.raw_midi * w1 + n.raw_midi * w2) / (w1 + w2), 4)
                prev.duration_sec = round(new_dur, 4)
                prev.velocity = round(max(prev.velocity, n.velocity), 3)
                continue
        merged.append(n)

    # Add back silence offset
    for n in merged:
        n.start_sec = round(n.start_sec + time_shift, 4)

    log.info("transcribed %d notes from %s", len(merged), wav_path)
    return merged


# ---------------------------------------------------------------------------
# Transcription (polyphonic — Spotify Basic Pitch)
# ---------------------------------------------------------------------------

def _basic_pitch_to_notes(note_events, midi_data=None,
                          min_note_sec: float = 0.0,
                          min_confidence: float = 0.0) -> list["Note"]:
    """Convert Basic Pitch output to a sorted list of Note.

    Pure / dependency-free so it can be unit-tested without basic-pitch.

    `note_events` is Basic Pitch's list of tuples
    ``(start_s, end_s, pitch_midi, amplitude_0_1, pitch_bends)`` — we use the
    first four fields. If it is empty/unusable we fall back to `midi_data`, a
    `pretty_midi.PrettyMIDI`-like object (``.instruments[*].notes[*]`` with
    ``.pitch / .start / .end / .velocity``), whose API is very stable.
    """
    notes: list[Note] = []

    used_events = False
    for ev in (note_events or []):
        try:
            start = float(ev[0])
            end = float(ev[1])
            pitch = int(ev[2])
            amp = float(ev[3]) if len(ev) > 3 and ev[3] is not None else 0.8
        except (TypeError, ValueError, IndexError):
            continue
        dur = end - start
        if dur < min_note_sec:
            continue
        conf = max(0.0, min(1.0, amp))
        if conf < min_confidence:
            continue
        notes.append(Note(
            midi=max(0, min(127, pitch)),
            start_sec=round(start, 4),
            duration_sec=round(dur, 4),
            velocity=round(0.5 + 0.45 * conf, 3),
            confidence=round(conf, 3),
        ))
        used_events = True

    if not used_events and midi_data is not None:
        for inst in getattr(midi_data, "instruments", []) or []:
            for n in getattr(inst, "notes", []) or []:
                try:
                    dur = float(n.end) - float(n.start)
                    conf = max(0.0, min(1.0, int(n.velocity) / 127.0))
                except (TypeError, ValueError, AttributeError):
                    continue
                if dur < min_note_sec or conf < min_confidence:
                    continue
                notes.append(Note(
                    midi=max(0, min(127, int(n.pitch))),
                    start_sec=round(float(n.start), 4),
                    duration_sec=round(dur, 4),
                    velocity=round(0.5 + 0.45 * conf, 3),  # same mapping as the events path
                    confidence=round(conf, 3),
                ))

    notes.sort(key=lambda x: (x.start_sec, x.midi))
    return notes


def transcribe_polyphonic(
    audio_path: str | Path,
    onset_threshold: float = 0.5,
    frame_threshold: float = 0.3,
    min_note_sec: float = 0.12,
    min_confidence: float = 0.0,
    fmin_hz: float | None = None,
    fmax_hz: float | None = None,
) -> list["Note"]:
    """Polyphonic transcription via Spotify Basic Pitch.

    Unlike `transcribe_monophonic` (one note at a time), this keeps overlapping
    notes — chords, strums, full-song melodic content. Needs the `polyphonic`
    extra; callers should gate on `ensure_polyphonic_deps()` first.

    `onset_threshold` / `frame_threshold` (0..1) trade off recall vs. spurious
    notes; raise them if you get too many ghost notes.
    """
    from basic_pitch.inference import predict

    try:
        _model_output, midi_data, note_events = predict(
            str(audio_path),
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=max(0.0, min_note_sec) * 1000.0,  # Basic Pitch wants ms
            minimum_frequency=fmin_hz,
            maximum_frequency=fmax_hz,
        )
    except Exception as e:
        raise RuntimeError(f"Basic Pitch transcription failed: {e}") from e

    notes = _basic_pitch_to_notes(note_events, midi_data,
                                  min_note_sec=min_note_sec,
                                  min_confidence=min_confidence)
    log.info("polyphonic-transcribed %d notes from %s", len(notes), audio_path)
    return notes


# ---------------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------------

_SCALE_ALIASES: dict[str, str] = {
    "pentatonic_maj": "pentatonic",
    "pentatonic_min": "minor_pent",
}

SCALE_INTERVALS: dict[str, list[int]] = {
    **{k: list(v) for k, v in music_theory.SCALES.items()},
    "pentatonic_maj": list(music_theory.SCALES["pentatonic"]),
    "pentatonic_min": list(music_theory.SCALES["minor_pent"]),
}

_NOTE_NAME_PC_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)?$")


def _scale_pcs(root_midi: int, scale: str) -> set[int]:
    if not isinstance(scale, str):
        raise ValueError(f"unknown scale: {scale!r}")
    canonical = _SCALE_ALIASES.get(scale, scale)
    iv = music_theory.lookup_scale(canonical)
    root_pc = root_midi % 12
    return {(root_pc + s) % 12 for s in iv}


def snap_to_scale(notes: Iterable[Note], root: str = "C", scale: str = "minor") -> list[Note]:
    """Snap each note's pitch to the nearest scale tone.

    Uses `Note.raw_midi` (fractional pitch) when available so slightly flat/sharp
    sung pitches (e.g. -65c flat A4 at 68.35) snap cleanly to the closer scale tone
    (A4=69) rather than double-rounding via an out-of-scale semitone.
    """
    root_pc = _note_name_to_pc(root)
    pcs = _scale_pcs(root_pc, scale)
    out: list[Note] = []
    for n in notes:
        base = float(n.raw_midi) if n.raw_midi is not None else float(n.midi)
        anchor = int(round(base))
        candidates = [max(0, min(127, anchor + d)) for d in range(-6, 7)]
        new_midi = min(
            candidates,
            key=lambda cand: (
                _dist_to_pcs(cand % 12, pcs),
                round(abs(cand - base), 9),
                cand,
            ),
        )
        out.append(Note(midi=int(new_midi), start_sec=n.start_sec,
                        duration_sec=n.duration_sec,
                        velocity=n.velocity, confidence=n.confidence))
    return out


def _note_name_to_pc(name: str) -> int:
    if not isinstance(name, str):
        raise ValueError(f"unknown note name: {name!r}")
    s = name.strip()
    m = _NOTE_NAME_PC_RE.fullmatch(s)
    if not m:
        raise ValueError(f"unknown note name: {name!r}")
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[m.group(1).upper()]
    acc = m.group(2)
    shift = 1 if acc == "#" else (-1 if acc == "b" else 0)
    return (base + shift) % 12


def _dist_to_pcs(pc: int, pcs: set[int]) -> int:
    return min(min((pc - p) % 12, (p - pc) % 12) for p in pcs)


def quantize(notes: Iterable[Note], grid_sec: float = 0.125,
             strength: float = 1.0) -> list[Note]:
    """Quantize note starts to a grid (in seconds)."""
    grid_f = _require_finite_float("grid_sec", grid_sec)
    if grid_f <= 0.0:
        raise ValueError(f"grid_sec must be positive, got {grid_sec!r}")
    strength_f = _require_finite_float("strength", strength)
    out: list[Note] = []
    for n in notes:
        start_f = _require_finite_float("start_sec", n.start_sec)
        snapped = round(start_f / grid_f) * grid_f
        delta = (snapped - start_f) * strength_f
        out.append(Note(midi=n.midi, start_sec=round(start_f + delta, 4),
                        duration_sec=n.duration_sec,
                        velocity=n.velocity, confidence=n.confidence,
                        raw_midi=n.raw_midi))
    return out


def transpose(notes: Iterable[Note], semitones: int) -> list[Note]:
    return [Note(midi=max(0, min(127, n.midi + semitones)),
                 start_sec=n.start_sec, duration_sec=n.duration_sec,
                 velocity=n.velocity, confidence=n.confidence,
                 raw_midi=(max(0.0, min(127.0, n.raw_midi + semitones)) if n.raw_midi is not None else None))
            for n in notes]


def drop_low_confidence(notes: Iterable[Note], min_conf: float = 0.4) -> list[Note]:
    return [n for n in notes if n.confidence >= min_conf]


def notes_as_piano_roll(notes: Iterable[Note], bpm: float = 120.0,
                        time_offset_bars: float = 0.0) -> list[dict]:
    return [n.as_piano_roll_note(bpm=bpm, time_offset_bars=time_offset_bars) for n in notes]
