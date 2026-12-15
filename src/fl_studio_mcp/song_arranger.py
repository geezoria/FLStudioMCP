"""Reference Blueprint Song Arranger & Audio Structure Extractor.

Turns a 4–8 bar FL Studio sketch `.flp` into a full multi-section arrangement
using either:
- Built-in genre templates (`ARRANGEMENT_TEMPLATES`: `pop_standard`,
  `trap_banger`, `house_club`, `dnb_roller`, `edm_festival`)
- A structural blueprint extracted from a reference audio track via
  `extract_audio_structure(...)`
- A caller-supplied custom `blueprint` dict

Arrangements run through real `flp_transaction` transactions (previewed by
default with `commit=False`, or committed when `commit=True`), cloning and
thinning source patterns per section (preserving originals), adding optional
1-bar drum transition fills via `compose_context.compose_companion`, optional
tempo-synced riser & impact Audio Clips via `audio_synth`, optional filter-sweep
/ energy automation clips, section markers, and Playlist lane names.

All heavy audio libraries (`numpy`, `scipy`, `soundfile`, `librosa`) are
imported lazily inside functions so importing this module has zero audio
dependencies (`tests/test_lazy_imports.py`). Never prints to stdout.
"""

from __future__ import annotations

import copy
import logging
import math
import re
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import compose_context, flp_builder, flp_parser, flp_transaction, project_memory

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Built-in arrangement templates
# ---------------------------------------------------------------------------

ARRANGEMENT_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "pop_standard": [
        {
            "name": "Intro", "bars": 4, "density": 0.35, "energy_target": 0.30,
            "active_roles": ["pad", "chords", "arp"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Verse 1", "bars": 8, "density": 0.55, "energy_target": 0.50,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Pre-Chorus 1", "bars": 4, "density": 0.72, "energy_target": 0.68,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "pad", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Chorus 1", "bars": 8, "density": 0.95, "energy_target": 0.95,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 2", "bars": 8, "density": 0.60, "energy_target": 0.55,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "arp", "vocal"],
            "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Pre-Chorus 2", "bars": 4, "density": 0.76, "energy_target": 0.72,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "pad", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Chorus 2", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Bridge", "bars": 8, "density": 0.45, "energy_target": 0.42,
            "active_roles": ["pad", "chords", "vocal"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Final Chorus", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.30, "energy_target": 0.25,
            "active_roles": ["pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "trap_banger": [
        {
            "name": "Intro", "bars": 4, "density": 0.35, "energy_target": 0.32,
            "active_roles": ["pad", "chords", "lead"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Hook 1", "bars": 8, "density": 0.95, "energy_target": 0.95,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "lead", "chords", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 1", "bars": 12, "density": 0.65, "energy_target": 0.62,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Pre-Hook", "bars": 4, "density": 0.50, "energy_target": 0.55,
            "active_roles": ["hats", "pad", "lead", "chords"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Hook 2", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 2", "bars": 8, "density": 0.70, "energy_target": 0.68,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Hook 3", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.30, "energy_target": 0.25,
            "active_roles": ["pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "house_club": [
        {
            "name": "Intro", "bars": 8, "density": 0.40, "energy_target": 0.38,
            "active_roles": ["kick", "hats", "drums"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Groove", "bars": 8, "density": 0.65, "energy_target": 0.62,
            "active_roles": ["kick", "snare", "hats", "drums", "bass"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Build 1", "bars": 8, "density": 0.75, "energy_target": 0.72,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "pad", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 16, "density": 0.95, "energy_target": 0.95,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Breakdown", "bars": 8, "density": 0.40, "energy_target": 0.35,
            "active_roles": ["pad", "chords", "vocal"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 2", "bars": 4, "density": 0.80, "energy_target": 0.78,
            "active_roles": ["snare", "hats", "chords", "lead", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 12, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 8, "density": 0.35, "energy_target": 0.30,
            "active_roles": ["kick", "hats"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "dnb_roller": [
        {
            "name": "Intro", "bars": 8, "density": 0.35, "energy_target": 0.30,
            "active_roles": ["pad", "chords", "fx"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 1", "bars": 8, "density": 0.70, "energy_target": 0.68,
            "active_roles": ["hats", "drums", "pad", "arp", "lead"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 16, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Roller", "bars": 8, "density": 0.85, "energy_target": 0.85,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Breakdown", "bars": 8, "density": 0.38, "energy_target": 0.32,
            "active_roles": ["pad", "chords", "vocal"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 2", "bars": 4, "density": 0.78, "energy_target": 0.75,
            "active_roles": ["snare", "hats", "drums", "lead", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 12, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 8, "density": 0.35, "energy_target": 0.28,
            "active_roles": ["hats", "drums", "pad"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "edm_festival": [
        {
            "name": "Intro", "bars": 8, "density": 0.40, "energy_target": 0.35,
            "active_roles": ["kick", "pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Breakdown 1", "bars": 8, "density": 0.50, "energy_target": 0.48,
            "active_roles": ["pad", "chords", "lead", "vocal"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Build 1", "bars": 8, "density": 0.80, "energy_target": 0.78,
            "active_roles": ["snare", "hats", "drums", "chords", "lead", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 16, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Breakdown 2", "bars": 8, "density": 0.42, "energy_target": 0.38,
            "active_roles": ["pad", "chords", "vocal"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 2", "bars": 4, "density": 0.85, "energy_target": 0.82,
            "active_roles": ["snare", "hats", "drums", "lead", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 12, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.30, "energy_target": 0.25,
            "active_roles": ["pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
}

_ROLE_EXPANSIONS: dict[str, tuple[str, ...]] = {
    **project_memory.ROLE_FAMILIES,
    "808": ("808", "bass"),
    "piano": ("chords", "pad"),
    "keys": ("chords", "pad"),
    "strings": ("pad", "chords"),
    "guitar": ("chords", "lead", "arp"),
    "synth": ("lead", "pad", "chords", "arp"),
}

_HIGH_ENERGY_SECTION_RE = re.compile(r"drop|chorus|hook", re.IGNORECASE)
_BUILD_SECTION_RE = re.compile(r"build|pre[\s_-]?chorus|pre[\s_-]?hook", re.IGNORECASE)
_DRUM_ROLES = frozenset({"kick", "snare", "hats", "drums"})
_MELODIC_ROLES = frozenset({"lead", "pad", "chords", "arp", "vocal"})


# ---------------------------------------------------------------------------
# Audio Structure Extraction (lazy numpy / soundfile / librosa)
# ---------------------------------------------------------------------------

def _load_mono_audio(path: Path, target_sr: int = 22050) -> tuple[Any, int]:
    """Load mono float32 audio lazily via librosa, soundfile, or stdlib wave."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            'Audio structure extraction requires numpy. Install with: pip install "flmcp-studio[audio]"'
        ) from exc

    try:
        from . import audio_analysis
        y, sr = audio_analysis.load_audio(path, target_sr=target_sr)
        return np.asarray(y, dtype=np.float32), int(sr)
    except Exception:
        pass

    try:
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        return np.asarray(mono, dtype=np.float32), int(sr)
    except Exception:
        pass

    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise RuntimeError(f"Unsupported WAV sample width {sw} without soundfile/librosa")
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        return arr, int(sr)

    raise RuntimeError(
        f"Could not decode {path.name}; install audio extras with: pip install \"flmcp-studio[audio]\""
    )


def _detect_spectral_flux_onsets(y: Any, sr: int) -> list[float]:
    """Fast pure-numpy half-wave rectified spectral-flux onset timestamps (seconds)."""
    import numpy as np

    n_fft = 1024
    hop = 512
    n = len(y)
    if n < n_fft:
        return []
    n_frames = 1 + (n - n_fft) // hop
    if n_frames < 3:
        return []

    win = np.hanning(n_fft).astype(np.float32)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = y[idx] * win
    mag = np.abs(np.fft.rfft(frames, axis=1))
    diff = np.maximum(0.0, np.diff(mag, axis=0))
    flux = diff.sum(axis=1)

    global_peak = float(flux.max()) if flux.size else 0.0
    if global_peak <= 1e-6:
        return []

    # Moving-average local threshold over ~0.5 s window.
    win_frames = max(3, int(round(0.5 * sr / hop)))
    kernel = np.ones(win_frames, dtype=np.float64) / float(win_frames)
    local_mean = np.convolve(flux, kernel, mode="same")
    thresh = np.maximum(local_mean + 0.45 * float(np.std(flux)), 0.06 * global_peak)

    min_gap_frames = max(1, int(round(0.05 * sr / hop)))
    onsets_sec: list[float] = []
    last_frame = -min_gap_frames
    for i in range(1, len(flux) - 1):
        if i - last_frame < min_gap_frames:
            continue
        if flux[i] > thresh[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
            onsets_sec.append(((i + 1) * hop) / float(sr))
            last_frame = i
    return onsets_sec


def _bar_spectral_brightness(seg: Any, sr: int) -> float:
    """Normalized log-frequency spectral centroid in [0, 1] (150 Hz -> 0.0, 8 kHz -> 1.0)."""
    import numpy as np

    if len(seg) < 64:
        return 0.0
    n_fft = min(4096, 1 << max(6, int(math.floor(math.log2(len(seg))))))
    hop = max(64, n_fft // 2)
    n_frames = max(1, 1 + (len(seg) - n_fft) // hop)
    win = np.hanning(n_fft).astype(np.float64)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = seg[idx].astype(np.float64) * win
    mag = np.abs(np.fft.rfft(frames, axis=1)).mean(axis=0)
    total = float(mag.sum())
    if total <= 1e-12:
        return 0.0
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    centroid_hz = float((freqs * mag).sum() / total)
    lo_hz, hi_hz = 150.0, min(8000.0, 0.45 * sr)
    if hi_hz <= lo_hz:
        return 0.5
    norm = math.log2(max(centroid_hz, lo_hz) / lo_hz) / math.log2(hi_hz / lo_hz)
    return max(0.0, min(1.0, norm))


def _label_extracted_sections(raw_sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign musical section labels, active_roles_hint, transitions, and filter_sweep flags."""
    count = len(raw_sections)
    base_labels: list[str] = []
    seen_high_energy = False

    for i, sec in enumerate(raw_sections):
        rel_e = float(sec["energy_target"])
        dens = float(sec["density"])
        bright = float(sec["brightness"])
        slope = float(sec["_slope"])
        next_e = float(raw_sections[i + 1]["energy_target"]) if i + 1 < count else rel_e
        prev_e = float(raw_sections[i - 1]["energy_target"]) if i > 0 else rel_e

        if count == 1:
            label = "Chorus" if (rel_e >= 0.65 and dens >= 0.45) else "Verse"
        elif i == 0:
            if rel_e >= 0.78 and next_e < rel_e - 0.12:
                label = "Drop" if dens >= 0.6 else "Chorus"
            else:
                label = "Intro"
        elif i == count - 1:
            if rel_e <= 0.60 or rel_e < prev_e - 0.10:
                label = "Outro"
            else:
                label = "Drop" if dens >= 0.6 else "Chorus"
        else:
            if rel_e >= 0.72:
                label = "Drop" if (dens >= 0.60 and bright >= 0.40) else "Chorus"
            elif next_e >= 0.72 and rel_e < next_e - 0.10 and (slope > 0.04 or rel_e >= 0.35):
                label = "Build" if slope > 0.08 or bright >= 0.45 else "Pre-Chorus"
            elif rel_e <= 0.42 and seen_high_energy:
                label = "Breakdown"
            elif rel_e <= 0.38 and prev_e > rel_e + 0.15:
                label = "Breakdown"
            else:
                label = "Verse"

        if rel_e >= 0.72:
            seen_high_energy = True
        base_labels.append(label)

    # Disambiguate repeated labels (e.g. Drop 1, Drop 2).
    totals: dict[str, int] = defaultdict(int)
    for lbl in base_labels:
        totals[lbl] += 1
    running: dict[str, int] = defaultdict(int)

    out: list[dict[str, Any]] = []
    for i, (sec, base_lbl) in enumerate(zip(raw_sections, base_labels)):
        running[base_lbl] += 1
        name = f"{base_lbl} {running[base_lbl]}" if totals[base_lbl] > 1 else base_lbl
        rel_e = float(sec["energy_target"])
        dens = float(sec["density"])
        bright = float(sec["brightness"])

        if base_lbl in ("Drop", "Chorus"):
            roles = ["kick", "808", "bass", "snare", "hats", "drums", "lead", "chords", "pad", "arp", "vocal"]
            transition_in: str | None = "impact" if i > 0 else None
            filter_sweep = False
        elif base_lbl in ("Build", "Pre-Chorus"):
            roles = ["snare", "hats", "drums", "chords", "pad", "arp", "lead", "vocal"]
            if rel_e >= 0.55:
                roles.insert(0, "kick")
            transition_in = "riser" if i > 0 else None
            filter_sweep = True
        elif base_lbl == "Verse":
            roles = ["kick", "snare", "hats", "bass", "chords", "vocal"]
            if bright >= 0.50:
                roles.append("arp")
            transition_in = "fill" if i > 0 else None
            filter_sweep = False
        else:  # Intro / Breakdown / Outro
            roles = ["pad", "chords"]
            if dens >= 0.25:
                roles.append("arp")
            if bright >= 0.55:
                roles.append("hats")
            if dens >= 0.38:
                roles.append("vocal")
            transition_in = None
            filter_sweep = base_lbl == "Breakdown"

        out.append({
            "name": name,
            "start_bar": int(sec["start_bar"]),
            "end_bar": int(sec["end_bar"]),
            "bars": int(sec["bars"]),
            "energy_lufs": round(float(sec["energy_lufs"]), 2),
            "energy_target": round(rel_e, 3),
            "density": round(dens, 3),
            "brightness": round(bright, 3),
            "active_roles_hint": list(roles),
            "active_roles": list(roles),
            "transition_in": transition_in,
            "filter_sweep": filter_sweep,
        })
    return out


def extract_audio_structure(
    audio_path: str | Path,
    *,
    bpm: float | None = None,
    min_section_bars: int = 4,
    max_sections: int = 16,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Segment a reference audio track into labeled musical sections and a Session Console energy curve.

    Detects BPM via `audio_analysis` when `bpm` is omitted, computes bar-aligned RMS
    energy, spectral centroid brightness, and onset density, finds structural novelty
    boundaries at multiples of `min_section_bars`, and returns an arrangement blueprint.
    """
    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if isinstance(min_section_bars, bool) or not isinstance(min_section_bars, int) or min_section_bars < 1:
        raise ValueError("min_section_bars must be an integer >= 1")
    if isinstance(max_sections, bool) or not isinstance(max_sections, int) or max_sections < 1:
        raise ValueError("max_sections must be an integer >= 1")
    if (isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float))
            or not math.isfinite(beats_per_bar) or not 0.25 <= float(beats_per_bar) <= 32.0):
        raise ValueError("beats_per_bar must be between 0.25 and 32")
    if bpm is not None:
        if (isinstance(bpm, bool) or not isinstance(bpm, (int, float))
                or not math.isfinite(bpm) or not 20.0 <= float(bpm) <= 300.0):
            raise ValueError("bpm must be between 20 and 300")

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            'Audio structure extraction requires numpy. Install with: pip install "flmcp-studio[audio]"'
        ) from exc

    warnings: list[str] = []
    eff_bpm: float
    if bpm is not None:
        eff_bpm = float(bpm)
    else:
        try:
            from . import audio_analysis
            analysis = audio_analysis.analyze_audio(path, extract_melody=False)
            detected = float(analysis.tempo_bpm)
            if math.isfinite(detected) and 20.0 <= detected <= 300.0:
                eff_bpm = detected
            else:
                eff_bpm = 120.0
                warnings.append("BPM detection returned an out-of-range value; defaulted to 120.0 BPM")
        except Exception as exc:  # noqa: BLE001 - degrade cleanly if librosa unavailable
            eff_bpm = 120.0
            warnings.append(f"Automatic BPM detection failed ({exc}); defaulted to 120.0 BPM")

    y, sr = _load_mono_audio(path, target_sr=22050)
    if y.size == 0 or sr <= 0:
        raise ValueError(f"Audio file is empty: {path}")

    duration_sec = len(y) / float(sr)
    sec_per_bar = float(beats_per_bar) * 60.0 / eff_bpm
    total_bars = max(1, int(round(duration_sec / sec_per_bar)))

    onsets_sec = _detect_spectral_flux_onsets(y, sr)
    bar_onset_counts = [0] * total_bars
    for t_sec in onsets_sec:
        b_idx = int(t_sec / sec_per_bar)
        if 0 <= b_idx < total_bars:
            bar_onset_counts[b_idx] += 1

    bar_rms: list[float] = []
    bar_lufs: list[float] = []
    bar_bright: list[float] = []
    for b in range(total_bars):
        i0 = int(round(b * sec_per_bar * sr))
        i1 = min(len(y), int(round((b + 1) * sec_per_bar * sr)))
        seg = y[i0:i1]
        if seg.size == 0:
            rms = 0.0
            bright = 0.0
        else:
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
            bright = _bar_spectral_brightness(seg, sr)
        lufs = max(-70.0, 20.0 * math.log10(max(rms, 1e-7)) - 0.691)
        bar_rms.append(rms)
        bar_lufs.append(lufs)
        bar_bright.append(bright)

    peak_rms = max(bar_rms) if bar_rms else 0.0
    hi_lufs = max(bar_lufs) if bar_lufs else -70.0
    lo_lufs = min(bar_lufs) if bar_lufs else -70.0
    lufs_span = max(12.0, hi_lufs - lo_lufs)
    bar_rel_energy = [
        max(0.0, min(1.0, (val - (hi_lufs - lufs_span)) / lufs_span))
        for val in bar_lufs
    ]

    onset_arr = np.asarray(bar_onset_counts, dtype=np.float64)
    onset_scale = max(4.0, float(np.percentile(onset_arr, 95)) if onset_arr.size else 4.0)
    bar_density: list[float] = []
    for b in range(total_bars):
        raw_d = min(1.0, bar_onset_counts[b] / onset_scale)
        # Gate silence and allow loud sustained sections a modest non-zero density floor.
        activity = (bar_rms[b] / peak_rms) if peak_rms > 1e-7 else 0.0
        if activity < 0.05:
            d = raw_d * (activity / 0.05)
        else:
            d = max(raw_d, 0.25 * bar_rel_energy[b])
        bar_density.append(max(0.0, min(1.0, d)))

    # Structural novelty at bar multiples of `min_section_bars`.
    candidates = list(range(min_section_bars, total_bars - min_section_bars + 1, min_section_bars))
    scored_cuts: list[tuple[float, int]] = []
    for c in candidates:
        w = min(min_section_bars, c, total_bars - c)
        left_e = sum(bar_rel_energy[c - w:c]) / w
        right_e = sum(bar_rel_energy[c:c + w]) / w
        left_b = sum(bar_bright[c - w:c]) / w
        right_b = sum(bar_bright[c:c + w]) / w
        left_d = sum(bar_density[c - w:c]) / w
        right_d = sum(bar_density[c:c + w]) / w
        novelty = math.sqrt(
            1.5 * (right_e - left_e) ** 2
            + 1.0 * (right_b - left_b) ** 2
            + 1.0 * (right_d - left_d) ** 2
        )
        if novelty >= 0.25:
            scored_cuts.append((novelty, c))

    scored_cuts.sort(key=lambda item: (-item[0], item[1]))
    chosen_cuts: list[int] = []
    max_cuts = max(0, max_sections - 1)
    for _score, c in scored_cuts:
        if len(chosen_cuts) >= max_cuts:
            break
        if all(abs(c - existing) >= min_section_bars for existing in chosen_cuts):
            chosen_cuts.append(c)
    chosen_cuts.sort()

    boundaries = [0, *chosen_cuts, total_bars]
    raw_sections: list[dict[str, Any]] = []
    for s0, s1 in zip(boundaries[:-1], boundaries[1:]):
        n_bars = s1 - s0
        if n_bars <= 0:
            continue
        seg_lufs = sum(bar_lufs[s0:s1]) / n_bars
        seg_rel = sum(bar_rel_energy[s0:s1]) / n_bars
        seg_dens = sum(bar_density[s0:s1]) / n_bars
        seg_bright = sum(bar_bright[s0:s1]) / n_bars
        mid = s0 + max(1, n_bars // 2)
        first_half = sum(bar_rel_energy[s0:mid]) / max(1, mid - s0)
        second_half = sum(bar_rel_energy[mid:s1]) / max(1, s1 - mid) if mid < s1 else first_half
        raw_sections.append({
            "start_bar": s0 + 1,   # 1-based FL Playlist bar index
            "end_bar": s1 + 1,     # half-open: end_bar - start_bar == bars
            "bars": n_bars,
            "energy_lufs": seg_lufs,
            "energy_target": seg_rel,
            "density": seg_dens,
            "brightness": seg_bright,
            "_slope": second_half - first_half,
        })

    sections = _label_extracted_sections(raw_sections)

    # Session Console compatible energy_curve (0-based bar x-axis matching session_console.py).
    ref_points = [{"bar": float(b), "lufs": round(bar_lufs[b], 2)} for b in range(total_bars)]
    ref_points.append({"bar": float(total_bars), "lufs": round(bar_lufs[-1], 2)})
    energy_curve = {
        "sections": [
            {
                "name": s["name"],
                "start_bar": float(s["start_bar"] - 1),
                "end_bar": float(s["end_bar"] - 1),
            }
            for s in sections
        ],
        "reference": ref_points,
        "current": [],
        "axis_unit": "bar",
    }

    return {
        "ok": True,
        "source": "audio_reference",
        "audio_path": str(path.resolve()),
        "bpm": round(eff_bpm, 2),
        "beats_per_bar": float(beats_per_bar),
        "total_bars": int(total_bars),
        "duration_sec": round(duration_sec, 3),
        "sections": sections,
        "energy_curve": energy_curve,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Blueprint normalization & Arrangement Engine
# ---------------------------------------------------------------------------

def _template_to_blueprint(template_name: str, *, bpm: float, beats_per_bar: float) -> dict[str, Any]:
    key = str(template_name or "").strip().lower()
    if key not in ARRANGEMENT_TEMPLATES:
        available = ", ".join(sorted(ARRANGEMENT_TEMPLATES))
        raise ValueError(f"Unknown arrangement template {template_name!r}; choose from: {available}")
    raw = copy.deepcopy(ARRANGEMENT_TEMPLATES[key])
    cursor = 1
    sections: list[dict[str, Any]] = []
    ref_points: list[dict[str, Any]] = []
    for item in raw:
        bars = int(item["bars"])
        e_target = float(item["energy_target"])
        lufs = round(-24.0 + 16.0 * max(0.0, min(1.0, e_target)), 2)
        sec = {
            "name": str(item["name"]),
            "start_bar": cursor,
            "end_bar": cursor + bars,
            "bars": bars,
            "density": float(item["density"]),
            "energy_target": e_target,
            "energy_lufs": lufs,
            "active_roles": list(item["active_roles"]),
            "active_roles_hint": list(item["active_roles"]),
            "transition_in": item.get("transition_in"),
            "filter_sweep": bool(item.get("filter_sweep", False)),
        }
        sections.append(sec)
        ref_points.append({"bar": float(cursor - 1), "lufs": lufs})
        ref_points.append({"bar": float(cursor + bars - 1), "lufs": lufs})
        cursor += bars
    total_bars = cursor - 1
    return {
        "ok": True,
        "source": "template",
        "template": key,
        "bpm": float(bpm),
        "beats_per_bar": float(beats_per_bar),
        "total_bars": total_bars,
        "sections": sections,
        "energy_curve": {
            "sections": [
                {"name": s["name"], "start_bar": float(s["start_bar"] - 1), "end_bar": float(s["end_bar"] - 1)}
                for s in sections
            ],
            "reference": ref_points,
            "current": [],
            "axis_unit": "bar",
        },
    }


def _normalize_blueprint(blueprint: dict[str, Any], *, bpm: float, beats_per_bar: float) -> dict[str, Any]:
    if not isinstance(blueprint, dict):
        raise ValueError("blueprint must be a dict containing a non-empty 'sections' list")
    raw_sections = blueprint.get("sections")
    if not isinstance(raw_sections, list) or not raw_sections:
        raise ValueError("blueprint['sections'] must be a non-empty list")

    cursor = 1
    sections: list[dict[str, Any]] = []
    for i, item in enumerate(raw_sections):
        if not isinstance(item, dict):
            raise ValueError(f"blueprint['sections'][{i}] must be a dict")
        name = str(item.get("name") or f"Section {i + 1}").strip()
        if "bars" in item and item["bars"] is not None:
            bars = int(round(float(item["bars"])))
        elif "start_bar" in item and "end_bar" in item:
            bars = int(round(float(item["end_bar"]) - float(item["start_bar"])))
        else:
            bars = 4
        if bars < 1:
            raise ValueError(f"Section {name!r} must have bars >= 1")
        density = max(0.0, min(1.0, float(item.get("density", 0.75))))
        energy_target = max(0.0, min(1.0, float(item.get("energy_target", density))))
        energy_lufs = item.get("energy_lufs")
        if energy_lufs is None or not math.isfinite(float(energy_lufs)):
            energy_lufs = round(-24.0 + 16.0 * energy_target, 2)
        else:
            energy_lufs = round(float(energy_lufs), 2)
        roles_raw = item.get("active_roles") or item.get("active_roles_hint") or []
        active_roles = [str(r).strip().lower() for r in roles_raw if str(r).strip()]
        if not active_roles:
            active_roles = ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"]
        transition_in = item.get("transition_in")
        if transition_in is not None:
            transition_in = str(transition_in).strip().lower()
            if transition_in not in ("riser", "fill", "impact"):
                raise ValueError(f"Section {name!r} has invalid transition_in {transition_in!r}")
        filter_sweep = bool(item.get("filter_sweep", bool(_BUILD_SECTION_RE.search(name))))
        sections.append({
            "name": name,
            "start_bar": cursor,
            "end_bar": cursor + bars,
            "bars": bars,
            "density": density,
            "energy_target": energy_target,
            "energy_lufs": energy_lufs,
            "active_roles": active_roles,
            "active_roles_hint": list(active_roles),
            "transition_in": transition_in,
            "filter_sweep": filter_sweep,
        })
        cursor += bars

    total_bars = cursor - 1
    out = dict(blueprint)
    out.setdefault("source", "custom_blueprint")
    out["bpm"] = float(blueprint.get("bpm") or bpm)
    out["beats_per_bar"] = float(blueprint.get("beats_per_bar") or beats_per_bar)
    out["total_bars"] = total_bars
    out["sections"] = sections
    return out


def _expand_roles(roles: list[str]) -> set[str]:
    expanded: set[str] = set()
    for role in roles:
        r = role.strip().lower()
        expanded.add(r)
        for member in _ROLE_EXPANSIONS.get(r, ()):
            expanded.add(member)
    return expanded


def _metrical_priority(
    pos_ticks: int,
    ticks_per_bar: float,
    role: str,
    beats_per_bar: float = 4.0,
) -> float:
    """Rank a note's musical anchor importance inside a bar (higher = keep first)."""
    if ticks_per_bar <= 0:
        return 0.5
    bpb = float(beats_per_bar) if (beats_per_bar and math.isfinite(beats_per_bar) and beats_per_bar > 0) else 4.0
    in_bar = (pos_ticks % ticks_per_bar) / ticks_per_bar
    beat_pos = in_bar * bpb
    downbeat_tol = min(0.06, 0.02 * bpb)
    beat_tol = min(0.10, 0.03 * bpb)
    # Snap near-bar-end wraparound back to downbeat 0.0.
    if beat_pos < downbeat_tol or (bpb - beat_pos) < downbeat_tol:
        return 1.0
    nearest_beat = round(beat_pos)
    on_beat = 1 <= nearest_beat < bpb - 1e-6 and abs(beat_pos - nearest_beat) < beat_tol
    # Backbeats (beats 2 & 4 in 4/4, beat 2 in 3/4, beats 2 & 4 in 5/4) are top anchors for snare/clap.
    if role == "snare":
        if on_beat and nearest_beat % 2 == 1:
            return 0.98
        if abs(bpb - round(bpb)) > 1e-6 and bpb >= 1.5:
            mid_eighth = round(bpb) * 0.5
            if abs(beat_pos - mid_eighth) < beat_tol:
                return 0.98
    if on_beat:
        # Secondary strong beat: exact half-bar when on a whole beat (beat 3 in 4/4, beat 4 in 6/4),
        # or nearest whole beat to half-bar in larger odd meters (e.g. beat 3 in 5/4 or 7/8).
        if abs(bpb / 2.0 - nearest_beat) < 1e-6:
            return 0.85
        if bpb >= 3.5 and nearest_beat == int(round(bpb / 2.0)):
            return 0.85
        return 0.70
    # Eighth-note pulse (2 subdivisions per quarter note).
    if abs((beat_pos * 2.0) - round(beat_pos * 2.0)) < 0.12:
        return 0.50
    return 0.30


def _thin_notes(
    notes: list[dict[str, Any]],
    *,
    density: float,
    energy_target: float,
    role: str,
    ticks_per_bar: float,
    beats_per_bar: float = 4.0,
) -> list[dict[str, Any]]:
    """Create a musically thinned copy of `notes` preserving metrical anchors."""
    if not notes:
        return []
    vel_scale = 0.78 + 0.22 * max(0.0, min(1.0, energy_target))
    if density >= 0.90 or len(notes) <= 1:
        kept = list(notes)
    else:
        target_count = max(1, int(round(len(notes) * max(0.05, density))))
        scored = [
            (
                _metrical_priority(int(n["position_ticks"]), ticks_per_bar, role, beats_per_bar=beats_per_bar)
                + 0.15 * float(n.get("velocity", 0.78)),
                -int(n["position_ticks"]),
                idx,
                n,
            )
            for idx, n in enumerate(notes)
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen_indices = {item[2] for item in scored[:target_count]}
        kept = [notes[i] for i in sorted(chosen_indices)]

    out: list[dict[str, Any]] = []
    for n in kept:
        item = dict(n)
        base_vel = float(item.get("velocity", 0.78))
        item["velocity"] = round(max(0.15, min(1.0, base_vel * vel_scale)), 3)
        item["length_ticks"] = max(1, int(item.get("length_ticks", 24)))
        item["position_ticks"] = max(0, int(item.get("position_ticks", 0)))
        out.append(item)
    out.sort(key=lambda item: (int(item["position_ticks"]), int(item["midi"])))
    return out


def _extract_channel_sources(
    inspected: dict[str, Any],
    inferred_roles: dict[str, dict[str, Any]],
    *,
    ppq: int,
    beats_per_bar: float,
) -> dict[int, dict[str, Any]]:
    """Collect each channel's richest source loop notes, role, and loop length from the FLP."""
    ticks_per_bar = ppq * beats_per_bar
    ch_meta: dict[int, dict[str, Any]] = {int(c["index"]): c for c in inspected.get("channels") or []}
    candidates: dict[int, list[tuple[int, int, str | None, list[dict[str, Any]], int]]] = defaultdict(list)

    for pat in inspected.get("patterns") or []:
        pat_notes = pat.get("notes") or []
        if not pat_notes:
            continue
        pat_idx = int(pat["index"])
        by_ch: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for n in pat_notes:
            by_ch[int(n["channel"])].append(dict(n))
        for ch_idx, notes in by_ch.items():
            max_end = max(int(n["position_ticks"]) + max(1, int(n["length_ticks"])) for n in notes)
            loop_bars = max(1, int(math.ceil(max_end / ticks_per_bar)))
            candidates[ch_idx].append((len(notes), loop_bars, pat.get("name"), notes, pat_idx))

    sources: dict[int, dict[str, Any]] = {}
    for ch_idx in sorted(candidates):
        best_count, loop_bars, pat_name, notes, pat_idx = max(candidates[ch_idx], key=lambda item: item[0])
        meta = ch_meta.get(ch_idx, {})
        role_info = inferred_roles.get(str(ch_idx)) or {}
        role = str(role_info.get("role") or "other")
        if role == "other" and pat_name:
            pat_role, _conf = project_memory.infer_role(pat_name)
            if pat_role != "other":
                role = pat_role
        name = str(meta.get("name") or role_info.get("name") or f"Channel {ch_idx + 1}")
        sources[ch_idx] = {
            "channel": ch_idx,
            "name": name,
            "role": role,
            "mixer_track": meta.get("mixer_track"),
            "source_pattern": pat_idx,
            "loop_bars": loop_bars,
            "notes": sorted(notes, key=lambda item: (int(item["position_ticks"]), int(item["midi"]))),
        }
    return sources


def _build_drum_fill_notes(
    sources: dict[int, dict[str, Any]],
    *,
    ppq: int,
    beats_per_bar: float,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Build a 1-bar drum transition fill using `compose_context.compose_companion(role='drum_variation')`.

    Returns `(flp_notes_for_1_bar, participating_drum_channels)`.
    """
    drum_sources = [src for src in sources.values() if src["role"] in _DRUM_ROLES]
    if not drum_sources:
        return [], []

    ticks_per_bar = ppq * beats_per_bar

    # Build musical context from melodic notes (or any project notes, else default C minor).
    melodic_notes = [n for src in sources.values() if src["role"] in _MELODIC_ROLES for n in src["notes"]]
    context_seed = melodic_notes or [n for src in sources.values() for n in src["notes"]]
    if context_seed:
        ctx = compose_context.analyze_musical_context(
            context_seed, bars=4, ppq=ppq, beats_per_bar=beats_per_bar,
        )
    else:
        ctx = {
            "bars": 4,
            "key": {"root": "C", "root_pc": 0, "scale": "minor"},
            "chords": [
                {"bar": b, "chord": "Cm", "root": "C", "root_pc": 0, "quality": "min", "pcs": [0, 3, 7]}
                for b in range(4)
            ],
            "groove": {"offsets_bars": [0.0] * 16},
        }

    # Check if there is a multi-pitch drum kit channel (e.g. FPC).
    kit_src = next((s for s in drum_sources if len({int(n["midi"]) for n in s["notes"]}) >= 2), None)
    if kit_src is not None:
        norm_kit = compose_context.normalize_notes(kit_src["notes"], ppq=ppq, beats_per_bar=beats_per_bar)
        comp = compose_context.compose_companion(
            ctx, role="drum_variation", drum_notes=norm_kit, bars=4, seed=42,
        )
        fill_notes: list[dict[str, Any]] = []
        for n in comp["notes"]:
            t_bar = float(n["time_bars"])
            if 3.0 <= t_bar < 4.0:
                local_bar = t_bar - 3.0
                pos_ticks = max(0, int(round(local_bar * ticks_per_bar)))
                len_ticks = max(1, int(round(float(n["duration_bars"]) * ticks_per_bar)))
                fill_notes.append({
                    "channel": kit_src["channel"],
                    "midi": int(n["midi"]),
                    "position_ticks": pos_ticks,
                    "length_ticks": len_ticks,
                    "velocity": round(float(n["velocity"]), 3),
                })
        return fill_notes, [kit_src["channel"]]

    # Otherwise combine single-pitch drum sampler channels (kick -> 36, snare -> 38, hats -> 42).
    role_to_gm = {"kick": 36, "snare": 38, "hats": 42, "drums": 38}
    gm_to_channel: dict[int, tuple[int, int]] = {}
    combined_drums: list[dict[str, Any]] = []
    participating: list[int] = []
    for src in drum_sources:
        gm = role_to_gm.get(src["role"], 38)
        orig_midi = int(src["notes"][0]["midi"]) if src["notes"] else 60
        if gm not in gm_to_channel:
            gm_to_channel[gm] = (src["channel"], orig_midi)
        participating.append(src["channel"])
        for n in src["notes"]:
            combined_drums.append({
                "midi": gm,
                "time_bars": int(n["position_ticks"]) / ticks_per_bar,
                "duration_bars": max(1, int(n["length_ticks"])) / ticks_per_bar,
                "velocity": float(n.get("velocity", 0.85)),
            })

    fallback_ch = (drum_sources[0]["channel"], int(drum_sources[0]["notes"][0]["midi"]))
    comp = compose_context.compose_companion(
        ctx, role="drum_variation", drum_notes=combined_drums, bars=4, seed=42,
    )
    fill_notes = []
    for n in comp["notes"]:
        t_bar = float(n["time_bars"])
        if 3.0 <= t_bar < 4.0:
            ch_idx, target_midi = gm_to_channel.get(int(n["midi"]), fallback_ch)
            local_bar = t_bar - 3.0
            pos_ticks = max(0, int(round(local_bar * ticks_per_bar)))
            len_ticks = max(1, int(round(float(n["duration_bars"]) * ticks_per_bar)))
            fill_notes.append({
                "channel": ch_idx,
                "midi": target_midi,
                "position_ticks": pos_ticks,
                "length_ticks": len_ticks,
                "velocity": round(float(n["velocity"]), 3),
            })
    return fill_notes, participating


def _get_tx_manager() -> flp_transaction.FlpTransactionManager:
    """Return the shared process-wide FLP transaction manager."""
    from .tools.project import get_tx_manager
    return get_tx_manager()


def _commit_helpers(reopen: bool) -> tuple[Any, Any]:
    """Resolve `(check_changed_fn, reopen_fn)` for `commit=True` without blocking offline runs."""
    reopen_fn = None
    check_changed_fn = None
    if reopen:
        from . import fl_render
        from .tools import project as project_tools

        reopen_fn = project_tools._reopen_fn(True)
        if fl_render.fl_instance_count() > 0:
            check_changed_fn = project_tools._changed_flag_check()
    return check_changed_fn, reopen_fn


def _synthesize_transition_wavs(
    assets_root: Path,
    *,
    need_riser: bool,
    riser_bars: float = 4.0,
    riser_bars_list: list[float] | None = None,
    need_impact: bool,
    bpm: float,
    beats_per_bar: float,
) -> tuple[dict[str, Any], list[str]]:
    """Synthesize tempo-synced per-duration riser and impact WAVs via `audio_synth`, degrading gracefully."""
    warnings: list[str] = []
    paths_out: dict[str, Any] = {}
    durations = (
        sorted({round(float(d), 4) for d in riser_bars_list if float(d) > 0})
        if riser_bars_list is not None
        else ([round(float(riser_bars), 4)] if need_riser else [])
    )
    if not durations and not need_impact:
        return paths_out, warnings

    try:
        from . import audio_synth
    except Exception as exc:  # noqa: BLE001
        warnings.append(
            f"Transition FX audio synthesis unavailable ({exc}); skipped riser/impact Audio Clips."
        )
        return paths_out, warnings

    synth_fn = getattr(audio_synth, "synthesize_one_shot", None) or getattr(audio_synth, "synthesize_oneshot", None)
    if synth_fn is None:
        warnings.append("audio_synth.synthesize_one_shot unavailable; skipped riser/impact Audio Clips.")
        return paths_out, warnings

    eff_bpm = max(40.0, min(300.0, float(bpm)))
    try:
        assets_root.mkdir(parents=True, exist_ok=True)
        if need_riser and durations:
            risers_map: dict[float, str] = {}
            max_44_bars = 55.0 * eff_bpm / 240.0
            for r_bars in durations:
                # `synthesize_riser` computes seconds as `duration_bars * 4 * 60 / bpm`;
                # scale by `beats_per_bar / 4` so odd meters stay tempo-synced!
                riser_44_bars = max(0.25, min(16.0, float(r_bars) * float(beats_per_bar) / 4.0))
                riser_44_bars = min(riser_44_bars, max_44_bars)
                riser_path = assets_root / f"riser_{int(round(eff_bpm))}bpm_{r_bars:g}bars.wav"
                synth_fn(
                    "riser",
                    riser_path,
                    duration_bars=riser_44_bars,
                    bpm=eff_bpm,
                    style="noise_sweep",
                    overwrite=True,
                )
                risers_map[r_bars] = str(riser_path.resolve())
            paths_out["risers"] = risers_map
            paths_out["riser"] = risers_map[durations[-1]]
        if need_impact:
            impact_sec = max(1.0, min(4.0, float(beats_per_bar) * 60.0 / eff_bpm))
            impact_path = assets_root / "impact.wav"
            synth_fn("impact", impact_path, duration_sec=impact_sec, overwrite=True)
            paths_out["impact"] = str(impact_path.resolve())
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        warnings.append(
            f"Transition FX audio synthesis skipped ({exc}); install \"flmcp-studio[audio]\" for riser/impact WAVs."
        )
        return {}, warnings

    return paths_out, warnings


def arrange_song_from_blueprint(
    project_path: str | Path,
    *,
    blueprint: dict[str, Any] | None = None,
    reference_path: str | Path | None = None,
    template: str = "pop_standard",
    include_fills: bool = True,
    include_transitions: bool = True,
    include_automation: bool = True,
    assets_dir: str | Path | None = None,
    beats_per_bar: float | None = None,
    commit: bool = False,
    reopen: bool = False,
) -> dict[str, Any]:
    """Arrange a saved FL Studio `.flp` sketch into a full song following a template or audio blueprint.

    Queues cloned/thinned section pattern variations (preserving originals, existing Audio Clips,
    user automation clips, non-source pattern clips, and existing Playlist track names), optional
    1-bar drum transition fills, optional tempo-synced per-duration riser/impact Audio Clips,
    optional filter-sweep / energy automation clips, section markers, and Playlist placements
    inside an `flp_transaction`. Previews by default (`commit=False`); pass `commit=True` to
    write & version-archive the arranged `.flp`.
    """
    if beats_per_bar is not None:
        if (isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float))
                or not math.isfinite(beats_per_bar) or not 0.25 <= float(beats_per_bar) <= 32.0):
            raise ValueError("beats_per_bar must be between 0.25 and 32")

    proj_path = Path(project_path).expanduser().resolve()
    inspected = flp_parser.inspect_flp(proj_path)
    if not inspected.get("ok"):
        raise ValueError(f"Could not inspect FLP project {proj_path}: {inspected.get('error')}")

    if beats_per_bar is None:
        ts = inspected.get("time_signature")
        if (
            isinstance(ts, dict)
            and isinstance(ts.get("numerator"), int)
            and isinstance(ts.get("denominator"), int)
            and ts["numerator"] > 0
            and ts["denominator"] > 0
        ):
            derived_bpb = float(ts["numerator"]) * 4.0 / float(ts["denominator"])
            eff_bpb = derived_bpb if (math.isfinite(derived_bpb) and 0.25 <= derived_bpb <= 32.0) else 4.0
        else:
            eff_bpb = 4.0
    else:
        eff_bpb = float(beats_per_bar)

    ppq = int(inspected.get("ppq") or 96)
    project_bpm = float(inspected.get("tempo") or 128.0)
    ticks_per_bar = ppq * eff_bpb

    mem = project_memory.load_memory(proj_path)
    inferred_roles = project_memory.infer_channel_roles(inspected.get("channels") or [], existing=mem)
    sources = _extract_channel_sources(inspected, inferred_roles, ppq=ppq, beats_per_bar=eff_bpb)

    warnings: list[str] = []
    if blueprint is not None:
        bp = _normalize_blueprint(blueprint, bpm=project_bpm, beats_per_bar=eff_bpb)
    elif reference_path is not None:
        bp = extract_audio_structure(reference_path, beats_per_bar=eff_bpb)
        warnings.extend(bp.get("warnings") or [])
    else:
        bp = _template_to_blueprint(template, bpm=project_bpm, beats_per_bar=eff_bpb)

    bp_sections: list[dict[str, Any]] = bp["sections"]
    if not sources:
        warnings.append(
            "Project has no source pattern notes; queueing section markers and arrangement scaffolding only."
        )

    existing_ch_count = max((int(c["index"]) for c in inspected.get("channels") or []), default=-1) + 1
    existing_pat_ids = {int(p["index"]) for p in inspected.get("patterns") or []}
    next_pat_idx = max(existing_pat_ids, default=0) + 1

    # Preserve existing Audio Clips, Automation Clips, non-source clips, and user track names
    # by offsetting newly arranged lanes past all existing clip tracks and named playlist tracks.
    ver_nums = tuple(int(v) for v in re.findall(r"\d+", inspected.get("fl_version") or "")[:3])
    max_playlist_tracks = 500 if (not ver_nums or ver_nums >= (12, 9, 1)) else 199
    arr0 = (inspected.get("arrangements") or [{}])[0]
    existing_clips = list(arr0.get("clips") or [])
    max_existing_clip_track = max(
        (int(c["track"]) for c in existing_clips if isinstance(c.get("track"), int)),
        default=0,
    )
    max_named_track = max(
        (int(t["index"]) for t in (arr0.get("tracks") or []) if t.get("name")),
        default=0,
    )
    lane_offset = max(max_existing_clip_track, max_named_track)

    ordered_channels = sorted(sources)
    ch_to_lane: dict[int, int] = {}
    track_names: dict[str, str] = {}
    next_lane = lane_offset + 1
    for ch_idx in ordered_channels:
        if next_lane > max_playlist_tracks:
            warnings.append(
                f"Playlist track ceiling ({max_playlist_tracks}) reached; skipping lane for {sources[ch_idx]['name']!r}."
            )
            break
        ch_to_lane[ch_idx] = next_lane
        track_names[str(next_lane)] = sources[ch_idx]["name"]
        next_lane += 1

    # Decide which sections get a 1-bar drum fill immediately before them.
    fill_bar_starts: list[float] = []
    fill_notes: list[dict[str, Any]] = []
    fill_drum_channels: set[int] = set()
    if include_fills:
        if sources:
            fill_notes, drum_chs = _build_drum_fill_notes(sources, ppq=ppq, beats_per_bar=eff_bpb)
            fill_drum_channels = set(drum_chs)
            if not fill_notes:
                warnings.append("No drum channels detected in project; skipped 1-bar drum transition fills.")
            else:
                for i, sec in enumerate(bp_sections):
                    if i == 0 or sec["start_bar"] < 2:
                        continue
                    wants_fill = (
                        sec.get("transition_in") in ("fill", "impact")
                        or bool(_HIGH_ENERGY_SECTION_RE.search(sec["name"]))
                    )
                    if wants_fill:
                        fill_bar_starts.append(float(sec["start_bar"] - 1))
        else:
            warnings.append("No drum channels detected in project; skipped 1-bar drum transition fills.")
    fill_bar_set = set(fill_bar_starts)

    # Plan section patterns & Playlist placements (preserving all original patterns!).
    new_patterns: list[dict[str, Any]] = []
    placements: list[dict[str, Any]] = []
    section_active_counts: list[int] = []
    pattern_cache: dict[tuple[int, str], int] = {}
    hit_pattern_ceiling = False

    for sec in bp_sections:
        expanded = _expand_roles(sec.get("active_roles") or sec.get("active_roles_hint") or [])
        sec_density = float(sec["density"])
        sec_energy = float(sec["energy_target"])
        sec_start = float(sec["start_bar"])
        sec_bars = float(sec["bars"])

        active_chs = [
            ch_idx for ch_idx in ordered_channels
            if ch_idx in ch_to_lane and (
                sources[ch_idx]["role"] in expanded
                or (sources[ch_idx]["role"] == "other" and (sec_density >= 0.55 or sec_energy >= 0.55))
            )
        ]
        # Graceful fallback: never leave a section empty if the project has notes.
        if not active_chs and ch_to_lane:
            melodic_or_bass = [
                ch_idx for ch_idx in ordered_channels
                if ch_idx in ch_to_lane and sources[ch_idx]["role"] in (_MELODIC_ROLES | {"bass", "808"})
            ]
            active_chs = melodic_or_bass[:2] if melodic_or_bass else [c for c in ordered_channels if c in ch_to_lane][:1]
        section_active_counts.append(len(active_chs))

        for ch_idx in active_chs:
            src = sources[ch_idx]
            # If a 1-bar drum fill replaces the final bar of this section, trim (or replace for 1-bar
            # sections) regular drum clips BEFORE allocating a pattern so clips never overlap.
            effective_bars = sec_bars
            last_bar = sec_start + sec_bars - 1.0
            if (
                ch_idx in fill_drum_channels
                and last_bar in fill_bar_set
                and fill_notes
                and next_pat_idx <= 999
            ):
                effective_bars = sec_bars - 1.0
            if effective_bars <= 1e-6:
                continue

            thinned = _thin_notes(
                src["notes"],
                density=sec_density,
                energy_target=sec_energy,
                role=src["role"],
                ticks_per_bar=ticks_per_bar,
                beats_per_bar=eff_bpb,
            )
            if not thinned:
                continue
            # Reuse an already-cloned pattern if we approach FL's 999 pattern limit.
            sig = repr([(n["position_ticks"], n["length_ticks"], n["midi"], n["velocity"]) for n in thinned])
            if next_pat_idx > 950 and (ch_idx, sig) in pattern_cache:
                pat_idx = pattern_cache[(ch_idx, sig)]
            elif next_pat_idx > 999:
                if not hit_pattern_ceiling:
                    warnings.append(
                        "Reached FL Studio's 999-pattern ceiling; skipped remaining uncached section patterns."
                    )
                    hit_pattern_ceiling = True
                if not pattern_cache:
                    break
                continue
            else:
                pat_idx = next_pat_idx
                next_pat_idx += 1
                new_patterns.append({
                    "index": pat_idx,
                    "name": f"{sec['name']} - {src['name']}",
                    "notes": thinned,
                })
                pattern_cache[(ch_idx, sig)] = pat_idx

            loop_bars = float(src["loop_bars"])
            cur = sec_start
            rem = effective_bars
            lane = ch_to_lane[ch_idx]
            while rem > 1e-6:
                clip_len = min(loop_bars, rem)
                placements.append({
                    "pattern": pat_idx,
                    "track": lane,
                    "start_bar": cur,
                    "length_bars": clip_len,
                })
                cur += clip_len
                rem -= clip_len

        if hit_pattern_ceiling and not pattern_cache:
            break

    # Add 1-bar drum fill pattern & placements.
    fills_added = 0
    if fill_notes and fill_bar_starts and next_pat_idx <= 999:
        fill_lane: int | None = None
        if len(fill_drum_channels) == 1:
            sole_drum = next(iter(fill_drum_channels))
            fill_lane = ch_to_lane.get(sole_drum)
        if fill_lane is None and next_lane <= max_playlist_tracks:
            fill_lane = next_lane
            track_names[str(fill_lane)] = "Drum Fills"
            next_lane += 1
        if fill_lane is not None:
            fill_pat_idx = next_pat_idx
            next_pat_idx += 1
            new_patterns.append({
                "index": fill_pat_idx,
                "name": "Drum Transition Fill",
                "notes": fill_notes,
            })
            for fb in fill_bar_starts:
                placements.append({
                    "pattern": fill_pat_idx,
                    "track": fill_lane,
                    "start_bar": fb,
                    "length_bars": 1.0,
                })
                fills_added += 1

    # Plan & synthesize transition riser + impact Audio Clips.
    riser_spots: list[tuple[float, float]] = []  # (start_bar, length_bars)
    impact_spots: list[tuple[float, float]] = []
    if include_transitions:
        for i, sec in enumerate(bp_sections):
            t_in = sec.get("transition_in")
            if i > 0:
                prev = bp_sections[i - 1]
                wants_riser = (
                    t_in == "riser"
                    or (
                        t_in == "impact"
                        and (prev.get("filter_sweep") or bool(_BUILD_SECTION_RE.search(prev["name"])))
                    )
                )
                if wants_riser and prev["bars"] >= 1:
                    r_len = min(4.0, float(prev["bars"]))
                    r_start = float(sec["start_bar"]) - r_len
                    if r_start >= 1.0:
                        riser_spots.append((r_start, r_len))
            if t_in == "impact":
                impact_spots.append((float(sec["start_bar"]), min(2.0, float(sec["bars"]))))

    extra_channels: list[dict[str, Any]] = []
    transitions_added = 0
    if include_transitions and (riser_spots or impact_spots):
        wav_dir = (
            Path(assets_dir).expanduser().resolve()
            if assets_dir is not None
            else proj_path.parent / f"{proj_path.stem}_assets"
        )
        riser_durations = sorted({round(length, 4) for _, length in riser_spots})
        synth_wavs, synth_warns = _synthesize_transition_wavs(
            wav_dir,
            need_riser=bool(riser_spots),
            riser_bars_list=riser_durations,
            need_impact=bool(impact_spots),
            bpm=project_bpm,
            beats_per_bar=eff_bpb,
        )
        warnings.extend(synth_warns)

        if synth_wavs and next_lane <= max_playlist_tracks:
            fx_lane = next_lane
            track_names[str(fx_lane)] = "Transitions FX"
            next_lane += 1
            routed_tracks = [
                int(c["mixer_track"])
                for c in inspected.get("channels") or []
                if isinstance(c.get("mixer_track"), int) and int(c["mixer_track"]) > 0
            ]
            fx_mixer = min(125, max(routed_tracks, default=0) + 1)

            riser_wavs: dict[float, str] = synth_wavs.get("risers") or {}
            if riser_wavs:
                riser_ch_by_len: dict[float, int] = {}
                for r_bars in sorted(riser_wavs):
                    riser_ch_idx = existing_ch_count + len(extra_channels)
                    extra_channels.append({
                        "name": f"FX Riser ({r_bars:g} bar)",
                        "kind": "audio_clip",
                        "sample_path": riser_wavs[r_bars],
                        "mixer_track": fx_mixer,
                        "color": "cyan",
                    })
                    riser_ch_by_len[r_bars] = riser_ch_idx
                for r_start, r_len in riser_spots:
                    r_key = round(r_len, 4)
                    if r_key in riser_ch_by_len:
                        placements.append({
                            "channel": riser_ch_by_len[r_key],
                            "track": fx_lane,
                            "start_bar": r_start,
                            "length_bars": r_len,
                        })
                        transitions_added += 1

            if "impact" in synth_wavs:
                impact_ch_idx = existing_ch_count + len(extra_channels)
                extra_channels.append({
                    "name": "FX Impact",
                    "kind": "audio_clip",
                    "sample_path": synth_wavs["impact"],
                    "mixer_track": fx_mixer,
                    "color": "red",
                })
                for imp_start, imp_len in impact_spots:
                    placements.append({
                        "channel": impact_ch_idx,
                        "track": fx_lane,
                        "start_bar": imp_start,
                        "length_bars": imp_len,
                    })
                    transitions_added += 1

    # Plan build-up filter-sweep / energy automation clips.
    auto_ops: list[dict[str, Any]] = []
    target_supported = flp_builder.automation_target_supported()
    if include_automation and next_lane <= max_playlist_tracks:
        auto_lane = next_lane
        track_names[str(auto_lane)] = "Arrangement Automation"
        next_lane += 1

        # Choose a sensible typed target if this build supports ev 227 parameter linking.
        auto_target: dict[str, Any] | None = None
        if target_supported:
            target_ch = next(
                (ch for ch in ordered_channels if sources[ch]["role"] in _MELODIC_ROLES),
                ordered_channels[0] if ordered_channels else None,
            )
            if target_ch is not None:
                auto_target = {"kind": "channel_cutoff", "channel": target_ch}
            else:
                auto_target = {"kind": "master_volume"}

        # Cap fallback master_volume curves at <= 0.8 (0 dB unity; 1.0 would boost +5.6 dB).
        is_master_vol = bool(auto_target and auto_target.get("kind") == "master_volume")
        max_auto_val = 0.8 if is_master_vol else 1.0

        sweep_sections = [s for s in bp_sections if s.get("filter_sweep")]
        if sweep_sections:
            for sec in sweep_sections:
                bars_f = float(sec["bars"])
                points = [
                    {"bar": 0.0, "value": round(0.25 * max_auto_val, 3), "mode": "single_curve", "tension": 0.0},
                    {"bar": round(bars_f * 0.75, 4), "value": round(0.78 * max_auto_val, 3), "mode": "single_curve", "tension": 0.25},
                    {"bar": bars_f, "value": round(1.0 * max_auto_val, 3), "mode": "single_curve", "tension": 0.35},
                ]
                op_payload: dict[str, Any] = {
                    "name": f"Filter Sweep - {sec['name']}",
                    "points": points,
                    "color": "purple",
                    "track": auto_lane,
                    "start_bar": float(sec["start_bar"]),
                }
                if auto_target is not None:
                    op_payload["target"] = dict(auto_target)
                auto_ops.append(op_payload)
        else:
            # Fallback: full-song energy contour clip following blueprint energy_target.
            energy_pts: list[dict[str, Any]] = []
            for sec in bp_sections:
                s0 = float(sec["start_bar"] - 1)
                s1 = float(sec["end_bar"] - 1)
                val = round(0.2 + (max_auto_val - 0.2) * float(sec["energy_target"]), 3)
                if not energy_pts:
                    energy_pts.append({"bar": 0.0, "value": val, "mode": "single_curve", "tension": 0.0})
                else:
                    step_bar = s0 if s0 > energy_pts[-1]["bar"] else min(s1, round(s0 + 1e-4, 6))
                    energy_pts.append({"bar": step_bar, "value": val, "mode": "single_curve", "tension": 0.0})
                energy_pts.append({"bar": s1, "value": val, "mode": "single_curve", "tension": 0.0})
            op_payload = {
                "name": "Arrangement Energy",
                "points": energy_pts,
                "color": "purple",
                "track": auto_lane,
                "start_bar": 1.0,
            }
            if auto_target is not None:
                op_payload["target"] = dict(auto_target)
            auto_ops.append(op_payload)

        if auto_ops and not target_supported:
            warnings.append(
                "Automation clips created unlinked (flp_builder.automation_target_supported() is False in this "
                "build); link them to a filter cutoff or bus volume in FL Studio."
            )

    markers = [{"name": sec["name"], "bar": float(sec["start_bar"])} for sec in bp_sections]

    # Only remove existing clips of the source sketch patterns (never Audio Clips, user
    # automation clips, or non-source pattern clips) before adding the arranged placements.
    source_pattern_ids = {
        int(src["source_pattern"])
        for src in sources.values()
        if src.get("source_pattern") is not None
    }
    source_pat_ids_on_playlist = sorted({
        int(c["pattern"])
        for c in existing_clips
        if c.get("kind") == "pattern" and c.get("pattern") in source_pattern_ids
    })

    # Open a real flp_transaction and queue in strict order:
    # delete_clips (source sketch patterns only) -> add_channels -> add_patterns ->
    # add_placements -> add_automation_clip -> add_markers -> set_track_names
    mgr = _get_tx_manager()
    tx_label = (
        f"Arrange song ({bp.get('template') or bp.get('source') or 'blueprint'}, "
        f"{len(bp_sections)} sections, {bp['total_bars']} bars)"
    )
    tx_info = mgr.begin(proj_path, label=tx_label, beats_per_bar=eff_bpb)
    tx_id = tx_info["tx_id"]

    try:
        if source_pat_ids_on_playlist and placements:
            mgr.queue(tx_id, "delete_clips", pattern=source_pat_ids_on_playlist)
        if extra_channels:
            mgr.queue(tx_id, "add_channels", channels=extra_channels)
        if new_patterns:
            mgr.queue(tx_id, "add_patterns", patterns=new_patterns)
        if placements:
            mgr.queue(tx_id, "add_placements", placements=placements)
        for auto_payload in auto_ops:
            mgr.queue(tx_id, "add_automation_clip", **auto_payload)
        if markers:
            mgr.queue(tx_id, "add_markers", markers=markers)
        if track_names:
            mgr.queue(tx_id, "set_track_names", track_names=track_names)
        preview = mgr.preview(tx_id)
    except Exception:
        try:
            mgr.abort(tx_id)
        except Exception:  # noqa: BLE001
            pass
        raise

    committed = False
    commit_res: dict[str, Any] | None = None
    if commit:
        check_fn, reopen_fn = _commit_helpers(reopen)
        commit_res = mgr.commit(tx_id, check_changed_fn=check_fn, reopen_fn=reopen_fn)
        committed = bool(commit_res.get("ok"))
        if not committed:
            warnings.append(f"Transaction commit did not complete: {commit_res.get('error')}")

    # Build Session Console compatible planned_energy_curve with clean stepped transitions.
    total_ch = max(1, len(ordered_channels))
    ref_curve = list((bp.get("energy_curve") or {}).get("reference") or [])
    ref_lufs_vals = [float(p["lufs"]) for p in ref_curve if isinstance(p, dict) and isinstance(p.get("lufs"), (int, float))]
    lo_lufs = min(ref_lufs_vals) if ref_lufs_vals else -24.0
    hi_lufs = max(ref_lufs_vals) if ref_lufs_vals else -8.0
    if hi_lufs - lo_lufs < 4.0:
        lo_lufs, hi_lufs = -24.0, -8.0

    current_points: list[dict[str, Any]] = []
    for sec, active_cnt in zip(bp_sections, section_active_counts):
        s0 = float(sec["start_bar"] - 1)
        s1 = float(sec["end_bar"] - 1)
        ch_frac = active_cnt / float(total_ch) if ordered_channels else float(sec["energy_target"])
        planned_rel = max(0.0, min(1.0, 0.45 * ch_frac + 0.35 * float(sec["density"]) + 0.20 * float(sec["energy_target"])))
        planned_lufs = round(lo_lufs + planned_rel * (hi_lufs - lo_lufs), 2)
        start_x = s0 if (not current_points or s0 > current_points[-1]["bar"]) else min(s1, round(s0 + 1e-4, 6))
        current_points.append({"bar": start_x, "lufs": planned_lufs})
        current_points.append({"bar": s1, "lufs": planned_lufs})

    planned_energy_curve = {
        "sections": [
            {
                "name": s["name"],
                "start_bar": float(s["start_bar"] - 1),
                "end_bar": float(s["end_bar"] - 1),
            }
            for s in bp_sections
        ],
        "current": current_points,
        "reference": ref_curve,
        "axis_unit": "bar",
    }

    return {
        "ok": True,
        "tx_id": tx_id,
        "committed": committed,
        "project_path": str(proj_path),
        "blueprint": bp,
        "planned_energy_curve": planned_energy_curve,
        "channel_roles": inferred_roles,
        "summary": {
            "sections": len(bp_sections),
            "total_bars": bp["total_bars"],
            "new_patterns": len(new_patterns),
            "placements": len(placements) + len(auto_ops),
            "fills_added": fills_added,
            "transitions_added": transitions_added,
            "automation_clips_added": len(auto_ops),
            "automation_linked": bool(auto_ops and target_supported),
            "markers_added": len(markers),
        },
        "preview": preview,
        "commit": commit_res,
        "warnings": warnings,
    }


__all__ = [
    "ARRANGEMENT_TEMPLATES",
    "arrange_song_from_blueprint",
    "extract_audio_structure",
]
