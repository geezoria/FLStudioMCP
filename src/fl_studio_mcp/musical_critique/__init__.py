"""Musical & Rhythmic Ears 2.0: sub-phase, groove pocket, tonal clash, and arrangement critique.

Goes beyond raw LUFS and 7-band spectral tilt meters to deliver genuine musical and
rhythmic mix critique using only lazily imported ``numpy`` and ``scipy`` (plus
``soundfile`` with a stdlib ``wave`` fallback for file loading — zero new pip deps):

* :func:`analyze_sub_phase_and_low_end` (alias :func:`analyze_sub_phase`): 20–120 Hz
  mono-cancellation loss & phase correlation, sub-band onset density / kick-808 sustain
  crowding, and 200–450 Hz mud.
* :func:`analyze_groove_and_pocket` (alias :func:`analyze_groove`): broadband/HF
  spectral-flux onset envelope, tempo estimation, 16th-note grid micro-timing pocket
  tightness, swing percentage, and sloppy/weak-pulse flags.
* :func:`analyze_tonal_and_harmonic_clash` (alias :func:`analyze_harmony_and_mud`):
  pure-numpy STFT 12-bin chroma, Krumhansl-Schmuckler key inference/validation, per-bar
  out-of-key tonal clash timestamps, and 180–450 Hz low-mid harmonic mud entropy.
* :func:`analyze_arrangement_and_impact` (alias :func:`analyze_arrangement`): bar-level
  energy, sub-energy, and spectral centroid trajectories detecting drop impact and
  static-loop arrangement fatigue.
* :func:`critique_samples` / :func:`critique_audio` / :func:`critique_mix`: unified
  0–100 musical score, sub-scores, bar/timestamped issues, and actionable fLMCP tool
  recommendations.

Nothing here prints to stdout (the MCP channel) or imports heavy dependencies at
module import time.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

from ._harmony_arrangement import (
    _KEY_RE,
    _KS_MAJOR,
    _KS_MINOR,
    _NOTE_NAMES,
    _NOTE_TO_PC,
    _SCALE_ALIASES,
    _SCALE_INTERVALS,
    _build_chroma_filterbank,
    _infer_key_ks,
    _parse_key,
    analyze_arrangement_and_impact,
    analyze_tonal_and_harmonic_clash,
)
from ._phase_groove import (
    MAX_CRITIQUE_SECONDS,
    MIN_CRITIQUE_SECONDS,
    _bandpass,
    _clamp,
    _detect_onsets_and_envelope,
    _estimate_tempo,
    _prepare_audio,
    _prepare_audio_with_dc,
    _r,
    _read_wav_stdlib,
    _rf,
    _stft_magnitude,
    _validate_bpm,
    _validate_sr,
    analyze_groove_and_pocket,
    analyze_sub_phase_and_low_end,
    load_audio_samples,
)
from ._report import (
    _build_recommendations,
    _sanitize_json,
    critique_audio,
    critique_mix,
    critique_samples,
)

# Short public aliases matching the modularized Ears 2.0 API.
analyze_sub_phase = analyze_sub_phase_and_low_end
analyze_groove = analyze_groove_and_pocket
analyze_harmony_and_mud = analyze_tonal_and_harmonic_clash
analyze_arrangement = analyze_arrangement_and_impact

__all__ = [
    "MAX_CRITIQUE_SECONDS",
    "MIN_CRITIQUE_SECONDS",
    "_KEY_RE",
    "_KS_MAJOR",
    "_KS_MINOR",
    "_NOTE_NAMES",
    "_NOTE_TO_PC",
    "_SCALE_ALIASES",
    "_SCALE_INTERVALS",
    "_bandpass",
    "_build_chroma_filterbank",
    "_build_recommendations",
    "_clamp",
    "_detect_onsets_and_envelope",
    "_estimate_tempo",
    "_infer_key_ks",
    "_parse_key",
    "_prepare_audio",
    "_prepare_audio_with_dc",
    "_r",
    "_read_wav_stdlib",
    "_rf",
    "_sanitize_json",
    "_stft_magnitude",
    "_validate_bpm",
    "_validate_sr",
    "analyze_arrangement",
    "analyze_arrangement_and_impact",
    "analyze_groove",
    "analyze_groove_and_pocket",
    "analyze_harmony_and_mud",
    "analyze_sub_phase",
    "analyze_sub_phase_and_low_end",
    "analyze_tonal_and_harmonic_clash",
    "critique_audio",
    "critique_mix",
    "critique_samples",
    "load_audio_samples",
    "log",
]
