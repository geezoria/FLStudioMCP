"""Vocal Production Engine: sibilance analysis, FL stock vocal chains, vocal/beat balance and acapella matching.

All heavy DSP / audio dependencies (``numpy``, ``scipy``, ``soundfile``,
``librosa``, and ``audio_analysis``) are imported **lazily** inside the
functions that use them so importing this module keeps server startup fast and
dependency-free. Never prints to stdout.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Style & pitch-correction presets (FL Studio stock FX parameter conventions)
# ---------------------------------------------------------------------------

EQ2 = "Fruity Parametric EQ 2"
LIMITER = "Fruity Limiter"
MAXIMUS = "Maximus"
PITCHER = "Pitcher"
REVERB = "Fruity Reeverb 2"
DELAY = "Fruity Delay 3"

VOCAL_STYLES: dict[str, dict[str, Any]] = {
    "modern_pop": {
        "description": "Polished, bright, forward commercial pop vocal with controlled sibilance and airy sheen.",
        "hpf_hz": 95.0,
        "hpf_order": 2,
        "demud_hz": 260.0,
        "demud_db": -2.0,
        "default_deess_hz": 6800.0,
        "default_deess_db": -3.5,
        "comp_threshold_db": -18.0,
        "comp_ratio": 3.5,
        "comp_attack_ms": 10.0,
        "comp_release_ms": 90.0,
        "ceiling_db": -1.0,
        "presence_hz": 3200.0,
        "presence_db": 1.8,
        "air_hz": 10500.0,
        "air_db": 2.5,
        "target_vocal_to_beat_db": 1.5,
        "target_presence_margin_db": 2.0,
        "sends": [
            {
                "role": "reverb_send",
                "name": "Vox Plate Reverb",
                "color": "cyan",
                "plugin": REVERB,
                "send_level_db": -14.0,
                "return_hpf_hz": 250.0,
                "return_lpf_hz": 7500.0,
                "params": {
                    "Decay time": "1.6 sec",
                    "Predelay": "28 ms",
                    "Room size": "68",
                    "Dry level": "0%",
                    "Wet level": "100%",
                },
            },
            {
                "role": "delay_send",
                "name": "Vox 1/4-Note Delay",
                "color": "teal",
                "plugin": DELAY,
                "send_level_db": -18.0,
                "return_hpf_hz": 300.0,
                "return_lpf_hz": 5500.0,
                "params": {
                    "Tempo sync": {"value": 1.0, "display": "On"},
                    "Time": {"value": 191 / 767, "display": "4:0"},
                    "Feedback level": {"value": 22 / 125, "display": "22%"},
                    "Input wet": {"value": 1.0, "display": "100%"},
                    "Output wet": {"value": 1.0, "display": "100%"},
                    "Output dry": {"value": 0.0, "display": "0%"},
                },
            },
        ],
    },
    "rap_dry": {
        "description": "Tight, dry, punchy up-front rap vocal with fast transient control and minimal room tail.",
        "hpf_hz": 85.0,
        "hpf_order": 2,
        "demud_hz": 240.0,
        "demud_db": -2.5,
        "default_deess_hz": 6400.0,
        "default_deess_db": -3.5,
        "comp_threshold_db": -20.0,
        "comp_ratio": 4.5,
        "comp_attack_ms": 8.0,
        "comp_release_ms": 75.0,
        "ceiling_db": -1.0,
        "presence_hz": 3000.0,
        "presence_db": 1.5,
        "air_hz": 10000.0,
        "air_db": 1.0,
        "target_vocal_to_beat_db": 2.0,
        "target_presence_margin_db": 2.5,
        "sends": [
            {
                "role": "reverb_send",
                "name": "Vox Plate Reverb",
                "color": "cyan",
                "plugin": REVERB,
                "send_level_db": -22.0,
                "return_hpf_hz": 300.0,
                "return_lpf_hz": 5500.0,
                "params": {
                    "Decay time": "0.55 sec",
                    "Predelay": "12 ms",
                    "Room size": "32",
                    "Dry level": "0%",
                    "Wet level": "100%",
                },
            },
        ],
    },
    "airy_rnb": {
        "description": "Warm, silky, lush R&B vocal with smooth dynamics, airy top shelf and diffuse plate space.",
        "hpf_hz": 80.0,
        "hpf_order": 2,
        "demud_hz": 280.0,
        "demud_db": -1.5,
        "default_deess_hz": 7200.0,
        "default_deess_db": -3.0,
        "comp_threshold_db": -17.0,
        "comp_ratio": 3.0,
        "comp_attack_ms": 14.0,
        "comp_release_ms": 115.0,
        "ceiling_db": -1.0,
        "presence_hz": 3500.0,
        "presence_db": 1.2,
        "air_hz": 11500.0,
        "air_db": 3.0,
        "target_vocal_to_beat_db": 1.0,
        "target_presence_margin_db": 1.5,
        "sends": [
            {
                "role": "reverb_send",
                "name": "Vox Plate Reverb",
                "color": "cyan",
                "plugin": REVERB,
                "send_level_db": -11.5,
                "return_hpf_hz": 220.0,
                "return_lpf_hz": 8500.0,
                "params": {
                    "Decay time": "2.2 sec",
                    "Predelay": "32 ms",
                    "Room size": "78",
                    "Dry level": "0%",
                    "Wet level": "100%",
                },
            },
            {
                "role": "delay_send",
                "name": "Vox 1/4-Note Delay",
                "color": "teal",
                "plugin": DELAY,
                "send_level_db": -16.0,
                "return_hpf_hz": 280.0,
                "return_lpf_hz": 5000.0,
                "params": {
                    "Tempo sync": {"value": 1.0, "display": "On"},
                    "Time": {"value": 191 / 767, "display": "4:0"},
                    "Feedback level": {"value": 28 / 125, "display": "28%"},
                    "Input wet": {"value": 1.0, "display": "100%"},
                    "Output wet": {"value": 1.0, "display": "100%"},
                    "Output dry": {"value": 0.0, "display": "0%"},
                },
            },
        ],
    },
    "radio_podcast": {
        "description": "Broadcast speech clarity: clean low cut, steady compression, controlled sibilance, dry delivery.",
        "hpf_hz": 90.0,
        "hpf_order": 2,
        "demud_hz": 220.0,
        "demud_db": -2.5,
        "default_deess_hz": 6500.0,
        "default_deess_db": -4.0,
        "comp_threshold_db": -20.0,
        "comp_ratio": 4.0,
        "comp_attack_ms": 10.0,
        "comp_release_ms": 100.0,
        "ceiling_db": -1.0,
        "presence_hz": 3500.0,
        "presence_db": 2.0,
        "air_hz": 10000.0,
        "air_db": 0.5,
        "target_vocal_to_beat_db": 6.0,
        "target_presence_margin_db": 4.0,
        "sends": [],
    },
    "aggressive_trap": {
        "description": "Energetic, hard-tuned trap vocal with steep low cut, firm compression, bright presence and rhythmic throws.",
        "hpf_hz": 110.0,
        "hpf_order": 4,
        "demud_hz": 300.0,
        "demud_db": -3.0,
        "default_deess_hz": 6800.0,
        "default_deess_db": -4.0,
        "comp_threshold_db": -21.0,
        "comp_ratio": 5.0,
        "comp_attack_ms": 6.0,
        "comp_release_ms": 65.0,
        "ceiling_db": -0.8,
        "presence_hz": 3800.0,
        "presence_db": 2.2,
        "air_hz": 10000.0,
        "air_db": 3.0,
        "target_vocal_to_beat_db": 1.5,
        "target_presence_margin_db": 2.0,
        "sends": [
            {
                "role": "reverb_send",
                "name": "Vox Plate Reverb",
                "color": "cyan",
                "plugin": REVERB,
                "send_level_db": -13.0,
                "return_hpf_hz": 320.0,
                "return_lpf_hz": 6000.0,
                "params": {
                    "Decay time": "1.9 sec",
                    "Predelay": "35 ms",
                    "Room size": "72",
                    "Dry level": "0%",
                    "Wet level": "100%",
                },
            },
            {
                "role": "delay_send",
                "name": "Vox 1/4-Note Delay",
                "color": "teal",
                "plugin": DELAY,
                "send_level_db": -15.5,
                "return_hpf_hz": 350.0,
                "return_lpf_hz": 4800.0,
                "params": {
                    "Tempo sync": {"value": 1.0, "display": "On"},
                    "Time": {"value": 191 / 767, "display": "4:0"},
                    "Feedback level": {"value": 30 / 125, "display": "30%"},
                    "Input wet": {"value": 1.0, "display": "100%"},
                    "Output wet": {"value": 1.0, "display": "100%"},
                    "Output dry": {"value": 0.0, "display": "0%"},
                },
            },
        ],
    },
    "intimate_acoustic": {
        "description": "Warm, organic acoustic/indie/folk vocal with gentle 80 Hz HPF, subtle low-mid control, light 2:1 opto-style compression and silky 10 kHz air.",
        "hpf_hz": 80.0,
        "hpf_order": 2,
        "demud_hz": 250.0,
        "demud_db": -1.5,
        "default_deess_hz": 7000.0,
        "default_deess_db": -2.5,
        "comp_threshold_db": -16.0,
        "comp_ratio": 2.0,
        "comp_attack_ms": 18.0,
        "comp_release_ms": 130.0,
        "ceiling_db": -1.0,
        "presence_hz": 3200.0,
        "presence_db": 0.8,
        "air_hz": 10000.0,
        "air_db": 2.0,
        "target_vocal_to_beat_db": 2.0,
        "target_presence_margin_db": 2.0,
        "sends": [
            {
                "role": "reverb_send",
                "name": "Vox Intimate Room",
                "color": "cyan",
                "plugin": REVERB,
                "send_level_db": -16.5,
                "return_hpf_hz": 240.0,
                "return_lpf_hz": 6500.0,
                "params": {
                    "Decay time": "1.2 sec",
                    "Predelay": "18 ms",
                    "Room size": "52",
                    "Dry level": "0%",
                    "Wet level": "100%",
                },
            },
        ],
    },
    "rock": {
        "description": "Punchy, cutting rock vocal with 100 Hz HPF, 300 Hz mud carve, firm 4:1 compression, 3 kHz bite and controlled sibilance.",
        "hpf_hz": 100.0,
        "hpf_order": 2,
        "demud_hz": 300.0,
        "demud_db": -3.0,
        "default_deess_hz": 6500.0,
        "default_deess_db": -3.5,
        "comp_threshold_db": -20.0,
        "comp_ratio": 4.0,
        "comp_attack_ms": 8.0,
        "comp_release_ms": 75.0,
        "ceiling_db": -1.0,
        "presence_hz": 3000.0,
        "presence_db": 2.5,
        "air_hz": 10000.0,
        "air_db": 1.2,
        "target_vocal_to_beat_db": 1.5,
        "target_presence_margin_db": 2.5,
        "sends": [
            {
                "role": "reverb_send",
                "name": "Vox Plate Reverb",
                "color": "cyan",
                "plugin": REVERB,
                "send_level_db": -15.5,
                "return_hpf_hz": 300.0,
                "return_lpf_hz": 6000.0,
                "params": {
                    "Decay time": "1.3 sec",
                    "Predelay": "22 ms",
                    "Room size": "60",
                    "Dry level": "0%",
                    "Wet level": "100%",
                },
            },
            {
                "role": "delay_send",
                "name": "Vox 1/4-Note Delay",
                "color": "teal",
                "plugin": DELAY,
                "send_level_db": -17.5,
                "return_hpf_hz": 320.0,
                "return_lpf_hz": 4500.0,
                "params": {
                    "Tempo sync": {"value": 1.0, "display": "On"},
                    "Time": {"value": 191 / 767, "display": "4:0"},
                    "Feedback level": {"value": 20 / 125, "display": "20%"},
                    "Input wet": {"value": 1.0, "display": "100%"},
                    "Output wet": {"value": 1.0, "display": "100%"},
                    "Output dry": {"value": 0.0, "display": "0%"},
                },
            },
        ],
    },
}

VOCAL_STYLE_ALIASES: dict[str, str] = {
    "pop": "modern_pop",
    "rap": "rap_dry",
    "rnb": "airy_rnb",
    "r&b": "airy_rnb",
    "acoustic": "intimate_acoustic",
    "indie": "intimate_acoustic",
    "folk": "intimate_acoustic",
    "podcast": "radio_podcast",
    "trap": "aggressive_trap",
    "rock_vocal": "rock",
}

# Pitcher Speed knob normalized positions (0.0 = fastest/hardest, 1.0 = slowest/subtlest).
PITCH_SPEEDS: dict[str, dict[str, Any]] = {
    "subtle": {"normalized": 0.78, "display_hint": "Slow", "description": "Transparent pitch nudge preserving vibrato."},
    "natural": {"normalized": 0.55, "display_hint": "Medium", "description": "Natural modern vocal tuning."},
    "tight": {"normalized": 0.30, "display_hint": "Fast-Med", "description": "Polished pop/R&B pitch lock."},
    "fast": {"normalized": 0.12, "display_hint": "Fast", "description": "Audible crisp modern auto-tune."},
    "hard": {"normalized": 0.03, "display_hint": "Max Fast", "description": "Hard-tuned T-Pain / aggressive trap effect."},
}

_PC_NAMES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NOTE_TO_PC: dict[str, int] = {
    "c": 0, "b#": 0,
    "c#": 1, "db": 1,
    "d": 2,
    "d#": 3, "eb": 3,
    "e": 4, "fb": 4,
    "f": 5, "e#": 5,
    "f#": 6, "gb": 6,
    "g": 7,
    "g#": 8, "ab": 8,
    "a": 9,
    "a#": 10, "bb": 10,
    "b": 11, "cb": 11,
}
_SCALE_ALIASES: dict[str, str] = {
    "major": "major", "maj": "major", "ionian": "major",
    "minor": "minor", "min": "minor", "aeolian": "minor", "natural minor": "minor", "natural_minor": "minor",
    "chromatic": "chromatic", "all": "chromatic",
    "harmonic minor": "harmonic_minor", "harmonic_minor": "harmonic_minor",
    "melodic minor": "melodic_minor", "melodic_minor": "melodic_minor",
    "pentatonic major": "pentatonic_major", "major pentatonic": "pentatonic_major",
    "pentatonic minor": "pentatonic_minor", "minor pentatonic": "pentatonic_minor",
    "dorian": "dorian", "phrygian": "phrygian", "lydian": "lydian", "mixolydian": "mixolydian",
}
_PITCHER_SCALE_NORM: dict[str, float] = {
    "chromatic": 0.0,
    "major": 1 / 6,
    "minor": 2 / 6,
    "pentatonic_major": 3 / 6,
    "pentatonic_minor": 4 / 6,
    "harmonic_minor": 5 / 6,
}

_FLOOR_DB = -120.0


# ---------------------------------------------------------------------------
# Small pure-Python helpers
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _db10(power: float) -> float:
    return 10.0 * math.log10(power) if power > 0.0 else _FLOOR_DB


def _db20(amp: float) -> float:
    return 20.0 * math.log10(amp) if amp > 0.0 else _FLOOR_DB


def _q_to_eq2_width(q: float) -> float:
    """Convert RBJ Q-factor to calibrated PEQ2 normalized `Band N width` clamped to [0.15, 0.85]."""
    clamped_q = _clamp(float(q), 0.0625, 16.0)
    raw = 0.5 - math.log2(clamped_q) / 8.0
    return round(_clamp(raw, 0.15, 0.85), 4)


def _send_level_from_db(db: float) -> float:
    """Convert a dB send level (e.g. -14.0 dB) to FL Studio's 0..1 send knob position (0.8 = 0 dB)."""
    if not math.isfinite(db) or db <= -60.0:
        return 0.0
    curve = 2.9974
    unity = 0.8
    gain_lin = 10.0 ** (float(db) / 20.0)
    pos = math.log1p(gain_lin * math.expm1(curve * unity)) / curve
    return round(_clamp(pos, 0.0, 1.0), 4)


def _validate_style(style: str) -> str:
    raw = str(style or "").strip().lower()
    key = VOCAL_STYLE_ALIASES.get(raw, raw)
    if key not in VOCAL_STYLES:
        norm = re.sub(r"[\s\-]+", "_", raw)
        key = VOCAL_STYLE_ALIASES.get(norm, norm)
    if key not in VOCAL_STYLES:
        raise ValueError(f"Unknown vocal style {style!r}. Choose from {', '.join(VOCAL_STYLES)}")
    return key


def _parse_key_and_scale(key: str | None, scale: str | None = None) -> tuple[str | None, int | None, str | None]:
    """Parse key root (e.g. 'F#', 'Bb', 'A minor') and optional scale."""
    parsed_scale: str | None = None
    if scale is not None and str(scale).strip():
        s_raw = str(scale).strip().lower()
        parsed_scale = _SCALE_ALIASES.get(s_raw, s_raw)

    if key is None or not str(key).strip():
        return None, None, parsed_scale

    raw = str(key).strip().replace("♯", "#").replace("♭", "b")
    m = re.match(r"^([A-Ga-g][#b]?)(?:\s*(.+))?$", raw)
    if not m:
        raise ValueError(f"Unrecognized musical key {key!r}. Expected a note name such as 'C', 'F#', 'Bb', or 'A minor'.")
    root_token = m.group(1).lower()
    pc = _NOTE_TO_PC.get(root_token)
    if pc is None:
        raise ValueError(f"Unrecognized musical key {key!r}.")
    if m.group(2) and parsed_scale is None:
        tail = m.group(2).strip().lower()
        if tail == "m":
            parsed_scale = "minor"
        else:
            parsed_scale = _SCALE_ALIASES.get(tail, tail)
    return _PC_NAMES[pc], pc, parsed_scale


def _shortest_semitones(source_pc: int, target_pc: int) -> int:
    """Signed semitone delta in [-6, +6] that moves `source_pc` to `target_pc`."""
    diff = (target_pc - source_pc) % 12
    if diff > 6:
        diff -= 12
    return diff


# ---------------------------------------------------------------------------
# Lazy DSP helpers
# ---------------------------------------------------------------------------

def _load_audio_mono(audio_path: str | Path) -> tuple[Any, int]:
    """Load an audio file as mono float64 numpy array + native sample rate."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            'Vocal audio analysis requires optional `[audio]` dependencies (`numpy`, `scipy`, `soundfile`). '
            'Install with: pip install "flmcp-studio[audio]"'
        ) from exc

    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    samples = None
    rate = 0
    try:
        import soundfile as sf

        data, rate = sf.read(str(path), dtype="float64", always_2d=True)
        samples = data.mean(axis=1)
    except Exception as sf_exc:
        try:
            import librosa

            data, rate = librosa.load(str(path), sr=None, mono=True)
            samples = np.asarray(data, dtype=np.float64)
        except Exception as lib_exc:
            raise ValueError(f"Could not read audio file {path}: {sf_exc}") from lib_exc

    if samples is None or samples.size == 0 or rate < 8000:
        raise ValueError(f"Expected nonempty audio at 8 kHz or above: {path}")
    if not np.isfinite(samples).all():
        raise ValueError(f"Audio contains non-finite samples: {path}")
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms <= 1e-10:
        raise ValueError(f"Audio is silent: {path}")
    return samples, int(rate)


def _k_weighted_short_term_lufs(mono: Any, sr: int) -> dict[str, Any]:
    """BS.1770 K-weighted active short-term LUFS that gracefully handles clips under 3 s."""
    import numpy as np
    from scipy import signal

    from . import loudness

    k_sos = np.asarray(loudness._k_filter(sr), dtype=np.float64)
    weighted = signal.sosfilt(k_sos, mono)
    hop = max(1, int(round(sr / 10)))  # 100 ms blocks
    full = (len(weighted) // hop) * hop
    if full >= hop:
        blocks = np.mean(weighted[:full].reshape(-1, hop) ** 2, axis=1)
    else:
        blocks = np.array([float(np.mean(weighted * weighted))], dtype=np.float64)

    def _to_lufs(power: float) -> float:
        return _db10(power) - 0.691

    abs_gate = 10.0 ** ((-70.0 + 0.691) / 10.0)
    short = loudness._windows(blocks, 30)  # 3.0 s windows
    momentary = loudness._windows(blocks, 4)  # 0.4 s windows

    if len(short) > 0:
        window_mode = "3s_short_term"
        active = short[short >= abs_gate]
        if len(active) > 0:
            rel_gate = float(np.mean(active)) * (10.0 ** (-10.0 / 10.0))
            gated = active[active >= rel_gate]
            used = gated if len(gated) > 0 else active
            st_lufs = _to_lufs(float(np.percentile(used, 75)))
        else:
            st_lufs = _to_lufs(float(np.mean(short)))
        st_max = _to_lufs(float(np.max(short)))
    elif len(momentary) > 0:
        window_mode = "400ms_momentary"
        active = momentary[momentary >= abs_gate]
        if len(active) > 0:
            rel_gate = float(np.mean(active)) * (10.0 ** (-10.0 / 10.0))
            gated = active[active >= rel_gate]
            used = gated if len(gated) > 0 else active
            st_lufs = _to_lufs(float(np.percentile(used, 75)))
        else:
            st_lufs = _to_lufs(float(np.mean(momentary)))
        st_max = _to_lufs(float(np.max(momentary)))
    else:
        window_mode = "full_clip"
        mean_p = float(np.mean(weighted * weighted))
        st_lufs = _to_lufs(mean_p)
        st_max = st_lufs

    gated_mom = loudness._gated(momentary, -10) if len(momentary) > 0 else np.empty(0)
    if len(gated_mom) > 0:
        integrated = _to_lufs(float(np.mean(gated_mom)))
    else:
        integrated = _to_lufs(float(np.mean(weighted * weighted)))

    return {
        "short_term_lufs": st_lufs,
        "short_term_max_lufs": st_max,
        "integrated_lufs": integrated,
        "window_mode": window_mode,
    }


def _parabolic_peak_hz(freqs: Any, mag_power: Any, peak_idx: int) -> float:
    """Sub-bin parabolic interpolation in log-power around `peak_idx`."""
    if 0 < peak_idx < len(mag_power) - 1:
        y0 = math.log(max(float(mag_power[peak_idx - 1]), 1e-30))
        y1 = math.log(max(float(mag_power[peak_idx]), 1e-30))
        y2 = math.log(max(float(mag_power[peak_idx + 1]), 1e-30))
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = _clamp(0.5 * (y0 - y2) / denom, -0.5, 0.5)
            df = float(freqs[1] - freqs[0])
            return float(freqs[peak_idx]) + delta * df
    return float(freqs[peak_idx])


# ---------------------------------------------------------------------------
# 1. Vocal Sibilance & Dynamics Measurement
# ---------------------------------------------------------------------------

def measure_vocal_sibilance(audio_path: str | Path) -> dict[str, Any]:
    """Measure vocal sibilance (4–10 kHz), dominant sibilance peak frequency, crest factor,
    and dynamic range, returning calibrated de-esser and compressor recommendations."""
    try:
        import numpy as np
        from scipy import signal
    except ImportError as exc:
        raise RuntimeError(
            'Vocal sibilance measurement requires optional `[audio]` dependencies (`numpy`, `scipy`, `soundfile`). '
            'Install with: pip install "flmcp-studio[audio]"'
        ) from exc

    mono, sr = _load_audio_mono(audio_path)
    nyquist = sr / 2.0
    if nyquist <= 4100.0:
        raise ValueError(
            f"Sample rate {sr} Hz is too low to measure 4–10 kHz sibilance (need > 8.2 kHz)."
        )

    duration = len(mono) / float(sr)
    peak_amp = float(np.max(np.abs(mono)))
    rms_amp = float(np.sqrt(np.mean(mono * mono)))
    peak_dbfs = _db20(peak_amp)
    rms_dbfs = _db20(rms_amp)
    crest_db = max(0.0, peak_dbfs - rms_dbfs)

    # Dynamic range over 100 ms RMS frames (50 ms hop) across active vocal frames.
    win_len = max(64, int(round(sr * 0.1)))
    hop_len = max(32, win_len // 2)
    if len(mono) >= win_len:
        n_frames = 1 + (len(mono) - win_len) // hop_len
        starts = np.arange(n_frames) * hop_len
        frame_rms_db = np.array(
            [_db20(float(np.sqrt(np.mean(mono[s:s + win_len] ** 2)))) for s in starts],
            dtype=np.float64,
        )
        active_frames = frame_rms_db[frame_rms_db > -60.0]
        if len(active_frames) >= 2:
            p10, p95 = np.percentile(active_frames, [10, 95])
            dynamic_range_db = max(0.0, float(p95 - p10))
        else:
            dynamic_range_db = 0.0
    else:
        dynamic_range_db = 0.0

    # Band boundaries
    sib_lo = 4000.0
    sib_hi = min(10000.0, nyquist * 0.98)
    body_lo = 180.0
    body_hi = min(2800.0, nyquist * 0.90)

    # High-resolution Welch PSD for whole-clip band energies
    nperseg = min(4096, len(mono))
    if nperseg >= 512:
        nperseg = 2 ** int(math.floor(math.log2(nperseg)))
    freqs_w, psd_w = signal.welch(mono, fs=sr, nperseg=nperseg, detrend=False)
    df_w = float(freqs_w[1] - freqs_w[0]) if len(freqs_w) > 1 else 1.0
    sib_mask_w = (freqs_w >= sib_lo) & (freqs_w <= sib_hi)
    body_mask_w = (freqs_w >= body_lo) & (freqs_w <= body_hi)

    sib_power = float(psd_w[sib_mask_w].sum() * df_w) if sib_mask_w.any() else 0.0
    body_power = float(psd_w[body_mask_w].sum() * df_w) if body_mask_w.any() else 0.0
    sibilance_band_db = _db10(sib_power)
    body_band_db = _db10(body_power)
    sibilance_to_body_db = sibilance_band_db - body_band_db

    # STFT across short frames so brief "S"/"SH" bursts aren't drowned out by vowels
    stft_nper = min(2048, len(mono))
    if stft_nper >= 256:
        stft_nper = 2 ** int(math.floor(math.log2(stft_nper)))
    f_stft, _, zxx = signal.stft(mono, fs=sr, nperseg=stft_nper, noverlap=stft_nper // 2, boundary=None)
    power_tf = np.abs(zxx) ** 2  # shape (n_freq, n_time)
    if power_tf.ndim == 2 and power_tf.shape[1] > 0:
        sib_m = (f_stft >= sib_lo) & (f_stft <= sib_hi)
        body_m = (f_stft >= body_lo) & (f_stft <= body_hi)
        frame_total = np.sum(power_tf, axis=0)
        frame_sib = np.sum(power_tf[sib_m, :], axis=0) if sib_m.any() else np.zeros(power_tf.shape[1])
        frame_body = np.sum(power_tf[body_m, :], axis=0) if body_m.any() else np.zeros(power_tf.shape[1])

        # Active frames above -55 dB relative to loudest frame
        max_ft = float(np.max(frame_total))
        active_idx = np.where(frame_total >= max_ft * (10.0 ** (-55.0 / 10.0)))[0]
        if len(active_idx) == 0:
            active_idx = np.arange(power_tf.shape[1])

        # Floor frame body power against typical voiced body (-3 dB) so quiet inter-phrase
        # breath gaps cannot explode the sibilance-to-body ratio into false severe alerts.
        active_body = frame_body[active_idx]
        max_body = float(np.max(active_body)) if len(active_body) else 0.0
        if max_body > 1e-24:
            voiced_body = active_body[active_body >= max_body * (10.0 ** (-25.0 / 10.0))]
            body_ref = float(np.median(voiced_body)) if len(voiced_body) else max_body
            body_floor = body_ref * 0.5
        else:
            body_floor = 0.0

        ratios_db = np.array(
            [_db10(float(frame_sib[i])) - _db10(max(float(frame_body[i]), body_floor)) for i in active_idx],
            dtype=np.float64,
        )
        peak_sibilance_to_body_db = float(np.percentile(ratios_db, 95))

        # Focus peak-frequency search on the top 25% most sibilant active frames
        sib_vals = frame_sib[active_idx]
        if float(np.max(sib_vals)) > 0.0:
            thresh = float(np.percentile(sib_vals, 75))
            top_frames = active_idx[sib_vals >= thresh]
            if len(top_frames) == 0:
                top_frames = active_idx
            sib_spec = np.mean(power_tf[:, top_frames], axis=1)
        else:
            sib_spec = np.mean(power_tf[:, active_idx], axis=1)

        sib_indices = np.where(sib_m)[0]
        if len(sib_indices) > 0 and float(np.max(sib_spec[sib_indices])) > 0.0:
            local_best = int(sib_indices[int(np.argmax(sib_spec[sib_indices]))])
            sibilance_peak_hz = _parabolic_peak_hz(f_stft, sib_spec, local_best)
            mean_sib_bin = float(np.mean(sib_spec[sib_indices])) + 1e-30
            peak_sharpness = float(sib_spec[local_best]) / mean_sib_bin
        else:
            sibilance_peak_hz = 6800.0
            peak_sharpness = 2.0
    else:
        peak_sibilance_to_body_db = sibilance_to_body_db
        sib_indices_w = np.where(sib_mask_w)[0]
        if len(sib_indices_w) > 0 and float(np.max(psd_w[sib_indices_w])) > 0.0:
            best_w = int(sib_indices_w[int(np.argmax(psd_w[sib_indices_w]))])
            sibilance_peak_hz = _parabolic_peak_hz(freqs_w, psd_w, best_w)
            peak_sharpness = float(psd_w[best_w]) / (float(np.mean(psd_w[sib_indices_w])) + 1e-30)
        else:
            sibilance_peak_hz = 6800.0
            peak_sharpness = 2.0

    sibilance_peak_hz = _clamp(sibilance_peak_hz, sib_lo, sib_hi)

    # Sibilance severity & calibrated de-esser recommendation.
    # Require measurable absolute energy in the 4–10 kHz sibilance band (> -65 dBFS)
    # so out-of-band signals (e.g. a pure 15 kHz sine with only window-leakage energy
    # in 4–10 kHz) are never misclassified as severe vocal sibilance.
    effective_sib_db = max(sibilance_to_body_db, peak_sibilance_to_body_db - 4.0)
    if sibilance_band_db <= -65.0:
        severity = "low"
        deess_needed = False
        cut_db = 0.0
    else:
        if effective_sib_db > -4.0:
            severity = "severe"
        elif effective_sib_db > -10.0:
            severity = "high"
        elif effective_sib_db > -17.0:
            severity = "moderate"
        else:
            severity = "low"

        deess_needed = severity in ("moderate", "high", "severe")
        if deess_needed:
            cut_db = -round(_clamp(1.5 + (effective_sib_db + 17.0) * 0.28, 1.5, 6.5), 2)
        elif effective_sib_db > -24.0:
            cut_db = -1.0
        else:
            cut_db = 0.0

    # Narrow resonant whistle gets higher Q; wide hiss gets wider Q
    deess_q = round(_clamp(1.8 + 0.35 * math.log10(max(1.0, peak_sharpness)), 1.8, 3.6), 2)
    deess_rec: dict[str, Any] = {
        "needed": deess_needed,
        "center_hz": round(sibilance_peak_hz, 1),
        "cut_db": cut_db,
        "q": deess_q,
        "recommended_plugin": EQ2,
        "maximus_band_hz": [
            round(max(3500.0, sibilance_peak_hz - 1200.0), 1),
            round(min(12000.0, sibilance_peak_hz + 1800.0), 1),
        ],
    }
    if severity == "severe":
        deess_rec["optional_manual_advisory"] = (
            f"Extreme sibilance around {round(sibilance_peak_hz, 1):g} Hz: pre- and post-comp "
            f"{EQ2} surgical notches apply full automated de-essing; {MAXIMUS} high-band compression "
            "can optionally be dialed in manually in the FL Studio UI for extra dynamic control."
        )

    # Calibrated compressor recommendation derived from crest factor & dynamic range
    target_gr_db = _clamp(2.0 + 0.35 * max(0.0, crest_db - 6.0) + 0.15 * dynamic_range_db, 2.0, 9.0)
    raw_threshold = min(peak_dbfs - target_gr_db * 1.35, rms_dbfs + 1.5)
    comp_threshold_db = round(_clamp(raw_threshold, -36.0, -4.0), 2)
    comp_ratio = round(_clamp(1.8 + 0.22 * max(0.0, crest_db - 5.0), 1.8, 6.0), 2)
    comp_attack_ms = round(_clamp(16.0 - 0.5 * max(0.0, crest_db - 8.0), 5.0, 18.0), 1)
    comp_release_ms = round(_clamp(120.0 - 2.0 * dynamic_range_db, 55.0, 140.0), 1)
    comp_rec = {
        "threshold_db": comp_threshold_db,
        "ratio": comp_ratio,
        "attack_ms": comp_attack_ms,
        "release_ms": comp_release_ms,
        "target_gain_reduction_db": round(target_gr_db, 2),
        "ceiling_db": -1.0,
    }

    return {
        "ok": True,
        "path": str(Path(audio_path).expanduser()),
        "sample_rate": sr,
        "duration_sec": round(duration, 3),
        "sibilance_band_hz": [round(sib_lo, 1), round(sib_hi, 1)],
        "sibilance_band_db": round(sibilance_band_db, 2),
        "body_band_db": round(body_band_db, 2),
        "sibilance_to_body_db": round(sibilance_to_body_db, 2),
        "peak_sibilance_to_body_db": round(peak_sibilance_to_body_db, 2),
        "sibilance_peak_hz": round(sibilance_peak_hz, 1),
        "sibilance_severity": severity,
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "crest_db": round(crest_db, 2),
        "dynamic_range_db": round(dynamic_range_db, 2),
        "de_esser": deess_rec,
        "compressor": comp_rec,
    }


# ---------------------------------------------------------------------------
# 2. Vocal FX Chain Planner
# ---------------------------------------------------------------------------

def _pitcher_stage(
    key: str | None,
    key_pc: int | None,
    scale: str | None,
    pitch_speed: str,
) -> dict[str, Any]:
    speed_key = str(pitch_speed or "natural").strip().lower()
    if speed_key not in PITCH_SPEEDS:
        raise ValueError(f"Unknown pitch_speed {pitch_speed!r}. Choose from {', '.join(PITCH_SPEEDS)}")
    speed_spec = PITCH_SPEEDS[speed_key]

    eff_scale = scale or ("minor" if key_pc is not None else "chromatic")
    scale_norm = _PITCHER_SCALE_NORM.get(eff_scale, _PITCHER_SCALE_NORM["minor"])
    key_norm = round(key_pc / 11.0, 4) if key_pc is not None else 0.0

    param_targets = [
        {
            "logical_name": "speed",
            "search_substrings": ["speed", "retune", "correction speed"],
            "value_normalized": speed_spec["normalized"],
            "display_hint": speed_spec["display_hint"],
            "best_effort": True,
        },
        {
            "logical_name": "key",
            "search_substrings": ["key", "root", "pitch key"],
            "value_normalized": key_norm,
            "display_hint": key or "C",
            "best_effort": True,
        },
        {
            "logical_name": "scale",
            "search_substrings": ["scale", "mode"],
            "value_normalized": round(scale_norm, 4),
            "display_hint": eff_scale,
            "best_effort": True,
        },
        {
            "logical_name": "mix",
            "search_substrings": ["mix", "wet", "effect level"],
            "value_normalized": 1.0,
            "display_hint": "100%",
            "best_effort": True,
        },
        {
            "logical_name": "gender",
            "search_substrings": ["gender", "formant"],
            "value_normalized": 0.5,
            "display_hint": "Neutral",
            "best_effort": True,
        },
    ]

    return {
        "role": "pitch_correction",
        "plugin": PITCHER,
        "mix": 1.0,
        "param_matching": "find_param_case_insensitive",
        "best_effort": True,
        "key": key,
        "scale": eff_scale,
        "pitch_speed": speed_key,
        "params": {t["logical_name"]: {"value": t["value_normalized"], "display": t["display_hint"]} for t in param_targets},
        "param_targets": param_targets,
        "note": (
            "Pitcher parameter labels vary slightly across FL Studio builds; resolve each target via "
            "plugin_find_param (case-insensitive substring match) and skip unmatched controls gracefully."
        ),
    }


def plan_vocal_chain(
    *,
    style: str = "modern_pop",
    key: str | None = None,
    scale: str | None = None,
    pitch_correction: bool = True,
    pitch_speed: str = "natural",
    sibilance_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an ordered FL Studio stock vocal FX chain calibrated to style and optional measurements."""
    style_key = _validate_style(style)
    preset = VOCAL_STYLES[style_key]
    norm_key, key_pc, norm_scale = _parse_key_and_scale(key, scale)

    speed_key = str(pitch_speed or "natural").strip().lower()
    if speed_key not in PITCH_SPEEDS:
        raise ValueError(f"Unknown pitch_speed {pitch_speed!r}. Choose from {', '.join(PITCH_SPEEDS)}")

    calibrated = isinstance(sibilance_metrics, dict) and bool(sibilance_metrics)
    notes: list[str] = []
    chain: list[dict[str, Any]] = []

    # 1. Optional Pitcher
    if pitch_correction:
        chain.append(_pitcher_stage(norm_key, key_pc, norm_scale, speed_key))
        notes.append(
            "Pitcher targets are best-effort and matched via case-insensitive substring lookup (find_param) "
            "so minor label changes across FL builds degrade gracefully."
        )
        if style_key == "radio_podcast":
            notes.append("Note: spoken podcast/radio vocals usually omit Pitcher; pass pitch_correction=False to skip it.")

    # 2. Cleanup HPF & De-mud EQ2 + calibrated De-esser + Presence/Air tone consolidated
    #    to <= 4 total FX slots (<= 2 EQ2 instances) on the vocal insert.
    deess_info = (sibilance_metrics or {}).get("de_esser") if isinstance(sibilance_metrics, dict) else None
    peak_hz = preset["default_deess_hz"]
    cut_db = preset["default_deess_db"]
    deess_q = 2.6
    severity = "moderate"
    if isinstance(sibilance_metrics, dict):
        if isinstance(sibilance_metrics.get("sibilance_peak_hz"), (int, float)):
            peak_hz = _clamp(float(sibilance_metrics["sibilance_peak_hz"]), 4000.0, 10000.0)
        if isinstance(deess_info, dict):
            if isinstance(deess_info.get("center_hz"), (int, float)):
                peak_hz = _clamp(float(deess_info["center_hz"]), 4000.0, 10000.0)
            if isinstance(deess_info.get("cut_db"), (int, float)):
                cut_db = _clamp(float(deess_info["cut_db"]), -8.0, 0.0)
            if isinstance(deess_info.get("q"), (int, float)):
                deess_q = _clamp(float(deess_info["q"]), 1.2, 4.5)
        if isinstance(sibilance_metrics.get("sibilance_severity"), str):
            severity = sibilance_metrics["sibilance_severity"]

    peak_hz = round(peak_hz, 1)
    cut_db = round(cut_db, 2)
    deess_q = round(deess_q, 2)
    deess_width_norm = _q_to_eq2_width(deess_q)
    # Split surgical Band 6 de-essing cleanly across pre-comp cleanup (~60% so sibilants do not
    # trigger compressor pumping) and post-comp tone polish (~40% to smooth presence/air lift),
    # guaranteeing exact total attenuation == cut_db without relying on un-automatable Maximus.
    if cut_db < 0.0:
        pre_deess_db = round(cut_db * 0.6, 2)
        post_deess_db = round(cut_db - pre_deess_db, 2)
    else:
        pre_deess_db = 0.0
        post_deess_db = 0.0

    def _band6_deess_params(level_db: float) -> dict[str, Any]:
        return {
            "Band 6 type": {"value": 6 / 7, "display": "Peaking"},
            "Band 6 freq": f"{peak_hz:g} Hz",
            "Band 6 level": f"{level_db:g} dB",
            "Band 6 width": {"value": deess_width_norm, "display": f"{round(deess_width_norm * 100)}%"},
        }

    pre_deess_params = _band6_deess_params(pre_deess_db)
    post_deess_params = _band6_deess_params(post_deess_db)

    tone_params: dict[str, Any] = {}
    if preset["presence_db"] != 0.0:
        tone_params.update({
            "Band 5 type": {"value": 6 / 7, "display": "Peaking"},
            "Band 5 freq": f"{preset['presence_hz']:g} Hz",
            "Band 5 level": f"{preset['presence_db']:g} dB",
        })
    if preset["air_db"] != 0.0:
        tone_params.update({
            "Band 7 type": {"value": 1.0, "display": "High shelf"},
            "Band 7 freq": f"{preset['air_hz']:g} Hz",
            "Band 7 level": f"{preset['air_db']:g} dB",
        })

    hpf_order_val = 0.75 if preset["hpf_order"] >= 4 else 0.5
    hpf_order_disp = "4" if preset["hpf_order"] >= 4 else "2"
    cleanup_params: dict[str, Any] = {
        "Band 1 type": {"value": 3 / 7, "display": "High pass"},
        "Band 1 order": {"value": hpf_order_val, "display": hpf_order_disp},
        "Band 1 freq": f"{preset['hpf_hz']:g} Hz",
        "Band 3 type": {"value": 6 / 7, "display": "Peaking"},
        "Band 3 freq": f"{preset['demud_hz']:g} Hz",
        "Band 3 level": f"{preset['demud_db']:g} dB",
    }
    if cut_db < 0.0:
        cleanup_params.update(pre_deess_params)

    maximus_low = round(max(3500.0, peak_hz - 1200.0), 1)
    maximus_high = round(min(12000.0, peak_hz + 1800.0), 1)
    maximus_advisory: dict[str, Any] = {
        "plugin": MAXIMUS,
        "manual_only": True,
        "band_hz": [maximus_low, maximus_high],
        "center_hz": peak_hz,
        "target_reduction_db": cut_db,
        "note": (
            f"Optional manual UI polish for extreme sibilance ({peak_hz:g} Hz): "
            f"automated pre/post {EQ2} Band 6 notches already apply {cut_db:g} dB de-essing; "
            f"add {MAXIMUS} high-band compression ({maximus_low:g}–{maximus_high:g} Hz) manually if desired."
        ),
    }

    # Dynamics / Compression (Fruity Limiter) calibrated from crest factor when measured
    comp_threshold = preset["comp_threshold_db"]
    comp_ratio = preset["comp_ratio"]
    comp_attack = preset["comp_attack_ms"]
    comp_release = preset["comp_release_ms"]
    crest_used: float | None = None
    predicted_gr_db: float | None = None

    if isinstance(sibilance_metrics, dict):
        crest_val = sibilance_metrics.get("crest_db")
        measured_comp = sibilance_metrics.get("compressor")
        if isinstance(measured_comp, dict) and isinstance(measured_comp.get("threshold_db"), (int, float)):
            # Blend measured compressor settings with style bias so style character stays distinct
            style_ratio_bias = preset["comp_ratio"] - 3.5
            comp_threshold = round(_clamp(float(measured_comp["threshold_db"]), -36.0, -4.0), 2)
            comp_ratio = round(_clamp(float(measured_comp.get("ratio", comp_ratio)) + 0.5 * style_ratio_bias, 1.5, 7.0), 2)
            comp_attack = round(_clamp(0.5 * float(measured_comp.get("attack_ms", comp_attack)) + 0.5 * preset["comp_attack_ms"], 4.0, 20.0), 1)
            comp_release = round(_clamp(0.5 * float(measured_comp.get("release_ms", comp_release)) + 0.5 * preset["comp_release_ms"], 50.0, 150.0), 1)
            if isinstance(measured_comp.get("target_gain_reduction_db"), (int, float)):
                predicted_gr_db = _clamp(float(measured_comp["target_gain_reduction_db"]), 2.0, 9.0)
        elif isinstance(crest_val, (int, float)) and math.isfinite(float(crest_val)):
            c = float(crest_val)
            style_ratio_bias = preset["comp_ratio"] - 3.5
            comp_ratio = round(_clamp(2.0 + 0.22 * max(0.0, c - 5.0) + 0.5 * style_ratio_bias, 1.5, 7.0), 2)
            comp_threshold = round(_clamp(-12.0 - 0.65 * max(0.0, c - 4.0), -34.0, -6.0), 2)
            comp_attack = round(_clamp(preset["comp_attack_ms"] - 0.3 * max(0.0, c - 10.0), 4.0, 18.0), 1)
        if isinstance(crest_val, (int, float)) and math.isfinite(float(crest_val)):
            crest_used = round(float(crest_val), 2)

    if predicted_gr_db is None:
        crest_contrib = 0.25 * max(0.0, crest_used - 8.0) if crest_used is not None else 0.0
        predicted_gr_db = _clamp(
            2.5 + 0.6 * max(0.0, comp_ratio - 2.0) + max(0.0, (-comp_threshold - 16.0) * 0.25) + crest_contrib,
            2.0,
            9.0,
        )
    predicted_gr_db = round(predicted_gr_db, 2)
    # Calibrated post-compression makeup Gain (+2.0..+4.5 dB scaled by predicted GR) into ceiling
    # so vocal loudness stays consistent instead of dropping 4-6 dB after compression.
    makeup_gain_db = round(_clamp(1.6 + 0.36 * predicted_gr_db, 2.0, 4.5), 2)

    compressor_stage: dict[str, Any] = {
        "role": "compressor",
        "plugin": LIMITER,
        "mix": 1.0,
        "param_matching": "exact_verified",
        "best_effort": False,
        "calibrated_from_crest_db": crest_used,
        "settings": {
            "threshold_db": comp_threshold,
            "ratio": comp_ratio,
            "attack_ms": comp_attack,
            "release_ms": comp_release,
            "predicted_gain_reduction_db": predicted_gr_db,
            "makeup_gain_db": makeup_gain_db,
            "ceiling_db": preset["ceiling_db"],
        },
        "params": {
            "Comp threshold": f"{comp_threshold:g} dB",
            "Comp ratio": f"{comp_ratio:g} ratio",
            "Comp attack time": f"{comp_attack:g} ms",
            "Comp release time": f"{comp_release:g} ms",
            "Gain": f"{makeup_gain_db:g} dB",
            "Limiter ceiling": f"{preset['ceiling_db']:g} dB",
        },
    }

    severe_deess = severity == "severe" or cut_db <= -5.0
    manual_advisories: list[dict[str, Any]] = []

    # Clean vocal signal flow for BOTH moderate and severe sibilance (<= 4 FX slots total):
    #   Stage 1: Strictly subtractive pre-comp Cleanup EQ (HPF + De-mud + narrow Band 6 de-ess notch)
    #   Stage 2: Compressor + calibrated Gain makeup into ceiling (Fruity Limiter)
    #   Stage 3: Post-comp Presence/Air tone + surgical Band 6 de-ess polish (Fruity Parametric EQ 2)
    cleanup_stage: dict[str, Any] = {
        "role": "cleanup_eq",
        "plugin": EQ2,
        "mix": 1.0,
        "param_matching": "exact_verified",
        "best_effort": False,
        "also_handles": ["pre_comp_de_esser"] if cut_db < 0.0 else [],
        "center_hz": peak_hz,
        "pre_comp_deess_db": pre_deess_db,
        "q": deess_q,
        "width_norm": deess_width_norm,
        "params": cleanup_params,
    }
    chain.append(cleanup_stage)
    chain.append(compressor_stage)

    post_eq_params = {**tone_params, **post_deess_params}
    post_stage: dict[str, Any] = {
        "role": "de_esser",
        "plugin": EQ2,
        "mix": 1.0,
        "center_hz": peak_hz,
        "cut_db": cut_db,
        "pre_comp_cut_db": pre_deess_db,
        "post_comp_cut_db": post_deess_db,
        "q": deess_q,
        "width_norm": deess_width_norm,
        "param_matching": "exact_verified",
        "best_effort": False,
        "also_handles": ["presence_air_eq"] if tone_params else [],
        "params": post_eq_params,
    }
    if severe_deess:
        post_stage["optional_manual_advisory"] = maximus_advisory
        manual_advisories.append(maximus_advisory)
        notes.append(maximus_advisory["note"])
    chain.append(post_stage)

    # Number ordered slots 0..N-1 for convenience
    for idx, stage in enumerate(chain):
        stage["order"] = idx

    sends = [dict(s) for s in preset["sends"]]
    if not sends:
        notes.append(f"Style {style_key!r} is dry by design; no reverb or delay sends recommended.")

    out_plan: dict[str, Any] = {
        "ok": True,
        "style": style_key,
        "description": preset["description"],
        "key": norm_key,
        "scale": norm_scale,
        "pitch_correction": bool(pitch_correction),
        "pitch_speed": speed_key if pitch_correction else None,
        "calibrated_from_measurement": calibrated,
        "slot_count": len(chain),
        "chain": chain,
        "sends": sends,
        "notes": notes,
    }
    if manual_advisories:
        out_plan["manual_advisories"] = manual_advisories
    return out_plan


# ---------------------------------------------------------------------------
# 3. Vocal vs Beat Balance & Masking Pocket Analysis
# ---------------------------------------------------------------------------

def measure_vocal_balance(
    vocal_audio_path: str | Path,
    beat_audio_path: str | Path,
    *,
    style: str = "modern_pop",
    current_vocal_db: float | None = None,
    current_beat_db: float | None = None,
) -> dict[str, Any]:
    """Compare vocal short-term LUFS and 1–4 kHz presence against the beat/instrumental,
    returning exact vocal fader shift (dB) and instrumental pocket carve frequency."""
    try:
        import numpy as np
        from scipy import signal
    except ImportError as exc:
        raise RuntimeError(
            'Vocal balance measurement requires optional `[audio]` dependencies (`numpy`, `scipy`, `soundfile`). '
            'Install with: pip install "flmcp-studio[audio]"'
        ) from exc

    style_key = _validate_style(style)
    preset = VOCAL_STYLES[style_key]

    vox, vox_sr = _load_audio_mono(vocal_audio_path)
    beat, beat_sr = _load_audio_mono(beat_audio_path)

    vox_peak_dbfs = _db20(float(np.max(np.abs(vox))))
    beat_peak_dbfs = _db20(float(np.max(np.abs(beat))))

    vox_lufs = _k_weighted_short_term_lufs(vox, vox_sr)
    beat_lufs = _k_weighted_short_term_lufs(beat, beat_sr)

    vocal_st = vox_lufs["short_term_lufs"]
    beat_st = beat_lufs["short_term_lufs"]
    vocal_to_beat_db = vocal_st - beat_st
    target_ratio_db = float(preset["target_vocal_to_beat_db"])
    raw_fader_shift_db = round(_clamp(target_ratio_db - vocal_to_beat_db, -12.0, 12.0), 2)

    # Always enforce fader_shift_db <= available_headroom_db (<= -1.0 dBFS safe ceiling),
    # even when available_headroom_db < 0 (already clipping vocal) or raw_fader_shift_db <= 0!
    # Shift any remaining ratio deficit onto beat_trim_db so vocal-to-beat LUFS ratio holds with zero clipping.
    safe_ceiling_dbfs = -1.0
    available_headroom_db = safe_ceiling_dbfs - vox_peak_dbfs
    headroom_capped = False
    beat_trim_db = 0.0
    if raw_fader_shift_db > available_headroom_db:
        fader_shift_db = round(_clamp(available_headroom_db, -24.0, 12.0), 2)
        headroom_capped = True
        beat_trim_db = round(_clamp(fader_shift_db - raw_fader_shift_db, -24.0, 0.0), 2)
    else:
        fader_shift_db = raw_fader_shift_db
    projected_vocal_peak_dbfs = round(vox_peak_dbfs + fader_shift_db, 2)

    # Presence band (1–4 kHz) comparison & masking pocket frequency
    pres_lo = 1000.0
    pres_hi = min(4000.0, min(vox_sr, beat_sr) * 0.49)
    if pres_hi <= pres_lo + 100.0:
        raise ValueError("Sample rate too low to analyze 1–4 kHz vocal presence band.")

    def _welch_presence(samples: Any, sr: int) -> tuple[Any, Any, float]:
        nper = min(4096, len(samples))
        if nper >= 256:
            nper = 2 ** int(math.floor(math.log2(nper)))
        f, p = signal.welch(samples, fs=sr, nperseg=nper, detrend=False)
        df = float(f[1] - f[0]) if len(f) > 1 else 1.0
        m = (f >= pres_lo) & (f <= pres_hi)
        band_power = float(p[m].sum() * df) if m.any() else 0.0
        return f, p, _db10(band_power)

    f_v, p_v, vox_pres_db = _welch_presence(vox, vox_sr)
    f_b, p_b, beat_pres_db = _welch_presence(beat, beat_sr)

    # Interpolate both PSDs onto a common log-spaced grid across 1–4 kHz to pinpoint max overlap
    grid_hz = np.geomspace(pres_lo, pres_hi, 128)
    v_interp = np.maximum(np.interp(grid_hz, f_v, p_v), 1e-30)
    b_interp = np.maximum(np.interp(grid_hz, f_b, p_b), 1e-30)

    # Normalized spectral overlap highlights the exact frequency where BOTH vocal and beat peak
    v_norm = v_interp / (float(np.sum(v_interp)) + 1e-30)
    b_norm = b_interp / (float(np.sum(b_interp)) + 1e-30)
    overlap = np.sqrt(v_norm * b_norm)
    best_idx = int(np.argmax(overlap))
    pocket_carve_hz = round(float(grid_hz[best_idx]), 1)

    presence_delta_db = vox_pres_db - beat_pres_db
    # Account for both the safe vocal fader shift and any headroom-compensating beat trim
    projected_presence_delta_db = presence_delta_db + fader_shift_db - beat_trim_db
    target_presence_margin = float(preset["target_presence_margin_db"])
    presence_deficit = target_presence_margin - projected_presence_delta_db

    if presence_deficit >= 3.0:
        masking_risk = "high"
        pocket_cut_db = -round(_clamp(1.5 + 0.45 * presence_deficit, 2.0, 4.5), 2)
    elif presence_deficit >= 0.5:
        masking_risk = "moderate"
        pocket_cut_db = -round(_clamp(1.0 + 0.4 * presence_deficit, 1.5, 3.0), 2)
    else:
        masking_risk = "low"
        pocket_cut_db = -1.0 if presence_deficit > -1.5 else 0.0

    pocket_q = 1.6 if masking_risk == "high" else 2.0

    def _volume_action_args(current_db: float | None, shift_db: float, track_label: str) -> tuple[dict[str, Any], str | None]:
        if isinstance(current_db, (int, float)) and not isinstance(current_db, bool) and math.isfinite(float(current_db)):
            abs_db = round(_clamp(float(current_db) + shift_db, -60.0, 5.6), 2)
            return {"db": abs_db}, None
        return {}, (
            f"Relative shift ({shift_db:+.2f} dB): mixer_set_volume_db expects absolute `db`; "
            f"read the {track_label}'s current volume_db via mixer_track_info and pass "
            f"db = current_volume_db + ({shift_db:+.2f})."
        )

    recommended_actions: list[dict[str, Any]] = []
    if abs(fader_shift_db) >= 0.3:
        cap_note = (
            f" (pulled down from clipping peak {vox_peak_dbfs:+.2f} dBFS to {safe_ceiling_dbfs:.1f} dBFS ceiling)"
            if headroom_capped and available_headroom_db < 0.0
            else (
                f" (capped from {raw_fader_shift_db:+.2f} dB to preserve <= {safe_ceiling_dbfs:.1f} dBFS peak headroom)"
                if headroom_capped
                else ""
            )
        )
        vox_args, vox_note = _volume_action_args(current_vocal_db, fader_shift_db, "vocal track")
        vox_act: dict[str, Any] = {
            "target": "vocal_track",
            "tool": "mixer_set_volume_db",
            "router": "fl_mixer",
            "router_action": "set_volume_db",
            "args": vox_args,
            "delta_db": fader_shift_db,
            "reason": (
                f"Vocal sits at {vocal_to_beat_db:+.1f} dB vs beat (target {target_ratio_db:+.1f} dB for {style_key}); "
                f"shift vocal fader by {fader_shift_db:+.2f} dB{cap_note}."
            ),
        }
        if vox_note:
            vox_act["note"] = vox_note
        recommended_actions.append(vox_act)
    if headroom_capped and beat_trim_db <= -0.3:
        beat_args, beat_note = _volume_action_args(current_beat_db, beat_trim_db, "beat bus")
        beat_reason = (
            f"Vocal peak is clipping at {vox_peak_dbfs:+.2f} dBFS ({abs(available_headroom_db):.2f} dB over "
            f"{safe_ceiling_dbfs:.1f} dBFS); pull vocal down by {fader_shift_db:+.2f} dB and beat bus down "
            f"by {beat_trim_db:+.2f} dB to preserve vocal-to-beat balance cleanly."
            if available_headroom_db < 0.0
            else (
                f"Vocal peak is {vox_peak_dbfs:.2f} dBFS (only {max(0.0, available_headroom_db):.2f} dB headroom "
                f"below {safe_ceiling_dbfs:.1f} dBFS); pull beat bus down by {beat_trim_db:+.2f} dB instead of clipping the vocal."
            )
        )
        beat_act: dict[str, Any] = {
            "target": "beat_bus",
            "tool": "mixer_set_volume_db",
            "router": "fl_mixer",
            "router_action": "set_volume_db",
            "args": beat_args,
            "delta_db": beat_trim_db,
            "reason": beat_reason,
        }
        if beat_note:
            beat_act["note"] = beat_note
        recommended_actions.append(beat_act)
    if pocket_cut_db < 0.0:
        recommended_actions.append({
            "target": "beat_bus",
            "tool": "mixer_set_eq_band",
            "router": "fl_mixer",
            "router_action": "set_eq_band",
            "args": {
                "band": 1,
                "freq_hz": pocket_carve_hz,
                "gain_db": pocket_cut_db,
            },
            "cut_db": pocket_cut_db,
            "q": pocket_q,
            "reason": (
                f"Vocal and beat overlap strongly around {pocket_carve_hz:g} Hz "
                f"(presence delta {presence_delta_db:+.1f} dB); carve {pocket_cut_db:g} dB on the beat bus."
            ),
        })

    return {
        "ok": True,
        "style": style_key,
        "vocal_path": str(Path(vocal_audio_path).expanduser()),
        "beat_path": str(Path(beat_audio_path).expanduser()),
        "vocal_short_term_lufs": round(vocal_st, 2),
        "beat_short_term_lufs": round(beat_st, 2),
        "vocal_integrated_lufs": round(vox_lufs["integrated_lufs"], 2),
        "beat_integrated_lufs": round(beat_lufs["integrated_lufs"], 2),
        "vocal_peak_dbfs": round(vox_peak_dbfs, 2),
        "beat_peak_dbfs": round(beat_peak_dbfs, 2),
        "available_vocal_headroom_db": round(available_headroom_db, 2),
        "projected_vocal_peak_dbfs": projected_vocal_peak_dbfs,
        "headroom_capped": headroom_capped,
        "uncapped_vocal_fader_shift_db": raw_fader_shift_db,
        "window_mode": {"vocal": vox_lufs["window_mode"], "beat": beat_lufs["window_mode"]},
        "vocal_to_beat_lufs_db": round(vocal_to_beat_db, 2),
        "target_vocal_to_beat_db": round(target_ratio_db, 2),
        "recommended_vocal_fader_shift_db": fader_shift_db,
        "recommended_beat_fader_shift_db": beat_trim_db,
        "presence_band_hz": [round(pres_lo, 1), round(pres_hi, 1)],
        "vocal_presence_db": round(vox_pres_db, 2),
        "beat_presence_db": round(beat_pres_db, 2),
        "presence_delta_db": round(presence_delta_db, 2),
        "pocket_carve_hz": pocket_carve_hz,
        "pocket_carve_q": pocket_q,
        "recommended_beat_pocket_cut_db": pocket_cut_db,
        "masking_risk": masking_risk,
        "recommended_actions": recommended_actions,
    }


# ---------------------------------------------------------------------------
# 4. Acapella BPM / Key Alignment Planner
# ---------------------------------------------------------------------------

def plan_acapella_match(
    acapella_path: str | Path,
    *,
    project_bpm: float | None = None,
    project_key: str | None = None,
    project_scale: str | None = None,
) -> dict[str, Any]:
    """Detect acapella BPM & key via lazy `audio_analysis.analyze_audio`, compute half/double-time
    BPM candidates and shortest `-6..+6` semitone transpose, and emit exact FL MCP tool calls."""
    from . import audio_analysis

    if project_bpm is not None:
        try:
            proj_bpm = float(project_bpm)
        except (TypeError, ValueError):
            raise ValueError("project_bpm must be a positive number") from None
        if not math.isfinite(proj_bpm) or not 10.0 <= proj_bpm <= 522.0:
            raise ValueError("project_bpm must be between 10 and 522 BPM")
    else:
        proj_bpm = None

    proj_key_norm, proj_pc, proj_scale_norm = _parse_key_and_scale(project_key, project_scale)

    try:
        analysis = audio_analysis.analyze_audio(acapella_path, extract_melody=False)
    except ImportError as exc:
        raise RuntimeError(
            'Acapella BPM/key analysis requires optional `[audio]` dependencies (`numpy`, `scipy`, `soundfile`, `librosa`). '
            'Install with: pip install "flmcp-studio[audio]"'
        ) from exc
    detected_bpm = float(analysis.tempo_bpm or 0.0)
    acap_key, acap_pc, acap_scale = _parse_key_and_scale(analysis.key_root, analysis.key_scale)

    # Half / detected / double-time BPM candidates
    bpm_candidates: list[dict[str, Any]] = []
    if detected_bpm > 0.0:
        for label, mult in (("half_time", 0.5), ("detected", 1.0), ("double_time", 2.0)):
            cand = round(detected_bpm * mult, 2)
            if 20.0 <= cand <= 320.0 or label == "detected":
                entry: dict[str, Any] = {"relation": label, "bpm": cand}
                if proj_bpm is not None:
                    entry["delta_from_project_bpm"] = round(cand - proj_bpm, 2)
                    entry["stretch_ratio"] = round(proj_bpm / cand, 4)
                    entry["stretch_percent"] = round(((proj_bpm / cand) - 1.0) * 100.0, 2)
                bpm_candidates.append(entry)

    recommended_bpm: float | None = None
    best_candidate: dict[str, Any] | None = None
    if bpm_candidates:
        if proj_bpm is not None:
            best_candidate = min(bpm_candidates, key=lambda c: abs(c["bpm"] - proj_bpm))
        else:
            best_candidate = next((c for c in bpm_candidates if c["relation"] == "detected"), bpm_candidates[0])
        recommended_bpm = float(best_candidate["bpm"])

    # Key & shortest semitone transpose (-6..+6)
    transpose_beat_semitones: int | None = None
    transpose_acapella_semitones: int | None = None
    root_transpose_semitones: int | None = None
    mode_alignment = "unknown"

    if proj_pc is not None and acap_pc is not None:
        root_transpose_semitones = _shortest_semitones(proj_pc, acap_pc)
        if proj_scale_norm and acap_scale and proj_scale_norm != acap_scale:
            if proj_scale_norm == "major" and acap_scale == "minor":
                # Relative major of a minor acapella sits +3 semitones above its minor tonic
                target_pc_for_beat = (acap_pc + 3) % 12
                transpose_beat_semitones = _shortest_semitones(proj_pc, target_pc_for_beat)
                mode_alignment = "relative_major_to_minor"
            elif proj_scale_norm == "minor" and acap_scale == "major":
                # Relative minor of a major acapella sits -3 semitones below its major tonic
                target_pc_for_beat = (acap_pc - 3) % 12
                transpose_beat_semitones = _shortest_semitones(proj_pc, target_pc_for_beat)
                mode_alignment = "relative_minor_to_major"
            else:
                transpose_beat_semitones = root_transpose_semitones
                mode_alignment = "root_aligned_different_modes"
        else:
            transpose_beat_semitones = root_transpose_semitones
            mode_alignment = "exact_scale" if (proj_scale_norm == acap_scale) else "assumed_same_scale"

        transpose_acapella_semitones = _shortest_semitones(acap_pc, (acap_pc - transpose_beat_semitones) % 12)

    recommended_tools: list[dict[str, Any]] = []
    if recommended_bpm is not None and (proj_bpm is None or abs(recommended_bpm - proj_bpm) >= 0.1):
        recommended_tools.append({
            "tool": "transport_set_tempo",
            "router": "fl_transport",
            "router_action": "set_tempo",
            "args": {"bpm": recommended_bpm},
            "reason": (
                f"Align project tempo to acapella {best_candidate['relation'].replace('_', '-')} tempo "
                f"({recommended_bpm:g} BPM)."
                if best_candidate is not None else f"Set project tempo to {recommended_bpm:g} BPM."
            ),
        })
    if transpose_beat_semitones is not None and transpose_beat_semitones != 0:
        recommended_tools.append({
            "tool": "piano_roll_transpose",
            "router": "fl_piano_roll",
            "router_action": "transpose",
            "args": {"semitones": int(transpose_beat_semitones)},
            "reason": (
                f"Transpose melodic/chord Piano Roll patterns by {transpose_beat_semitones:+d} semitones "
                f"to match {acap_key} {acap_scale or ''} ({mode_alignment}).".strip()
            ),
        })

    return {
        "ok": True,
        "acapella_path": str(Path(acapella_path).expanduser()),
        "detected": {
            "bpm": round(detected_bpm, 2),
            "key": f"{acap_key} {acap_scale}" if acap_key and acap_scale else acap_key,
            "key_root": acap_key,
            "key_scale": acap_scale,
            "key_confidence": round(float(analysis.key_confidence), 3),
            "duration_sec": round(float(analysis.duration_sec), 2),
            "loudness_db": round(float(analysis.loudness_db), 1),
        },
        "project": {
            "bpm": proj_bpm,
            "key_root": proj_key_norm,
            "key_scale": proj_scale_norm,
        },
        "bpm_candidates": bpm_candidates,
        "recommended_bpm": recommended_bpm,
        "best_bpm_candidate": best_candidate,
        "transpose_semitones": transpose_beat_semitones,
        "transpose_beat_to_acapella_semitones": transpose_beat_semitones,
        "transpose_acapella_to_beat_semitones": transpose_acapella_semitones,
        "root_transpose_semitones": root_transpose_semitones,
        "mode_alignment": mode_alignment,
        "recommended_tools": recommended_tools,
    }
