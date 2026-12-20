"""Canonical semantic sound-design controls and electronic synthesis fuzzy patterns.

Defines the 42-control musical ontology (35 core synth/FX controls + 7 modern
electronic synthesis controls: ``wt_pos``, ``wt_warp``, ``fm_amount``,
``lfo_rate``, ``lfo_depth``, ``filter_type``, ``mono_legato``), along with safe
normalized bounds and fuzzy matching rules for unknown 3rd-party VSTs.

Pure stdlib, Python 3.10+. Never prints to stdout.
"""

from __future__ import annotations

from typing import Any


def _sc(
    group: str,
    description: str,
    default_unit: str,
    safe_range: tuple[float, float] = (0.0, 1.0),
    polarity: int = 1,
) -> dict[str, Any]:
    return {
        "group": group,
        "description": description,
        "default_unit": default_unit,
        "polarity": polarity,
        "safe_range": safe_range,
    }


# Canonical Semantic Controls (42 keys: 35 core + 7 modern electronic synthesis)
SEMANTIC_CONTROLS: dict[str, dict[str, Any]] = {
    # Filter
    "cutoff": _sc("filter", "Primary filter cutoff frequency", "Hz"),
    "resonance": _sc("filter", "Primary filter resonance / Q", "%", (0.0, 0.92)),
    "filter_drive": _sc("filter", "Pre/post filter saturation or drive", "dB", (0.0, 0.95)),
    "filter_env_amount": _sc("filter", "Filter envelope modulation depth / amount", "%"),
    "filter_type": _sc("filter", "Primary filter topology / mode / slope selector (LP/BP/HP/Notch/Comb)", "mode", (0.0, 1.0)),
    # Amplitude Envelope
    "env_attack": _sc("amp_env", "Amplitude envelope attack time", "ms"),
    "env_decay": _sc("amp_env", "Amplitude envelope decay time", "ms"),
    "env_sustain": _sc("amp_env", "Amplitude envelope sustain level", "%"),
    "env_release": _sc("amp_env", "Amplitude envelope release time", "ms"),
    # Oscillators, Wavetable, FM & Pitch
    "osc1_level": _sc("osc", "Oscillator 1 / A output level", "%"),
    "osc2_level": _sc("osc", "Oscillator 2 / B output level", "%"),
    "sub_level": _sc("osc", "Sub-oscillator level", "%"),
    "noise_level": _sc("osc", "Noise generator level", "%"),
    "detune": _sc("osc", "Unison or oscillator detune spread", "%", (0.0, 0.9)),
    "unison_voices": _sc("osc", "Unison voice count / order", "voices"),
    "wt_pos": _sc("osc", "Wavetable position / frame index / timbre morph", "%", (0.0, 1.0)),
    "wt_warp": _sc("osc", "Wavetable warp / PWM / sync / spectral bend amount", "%", (0.0, 0.95)),
    "fm_amount": _sc("osc", "FM / cross-modulation index or operator modulation depth", "%", (0.0, 0.92)),
    "pitch_tune": _sc("pitch", "Master or primary oscillator pitch / coarse tune", "st"),
    "glide": _sc("pitch", "Portamento / glide time", "ms", (0.0, 0.85)),
    "mono_legato": _sc("pitch", "Monophonic / legato voice triggering mode", "mode", (0.0, 1.0)),
    # Modulation (LFO)
    "lfo_rate": _sc("mod", "Primary LFO modulation rate / speed / frequency", "Hz", (0.0, 1.0)),
    "lfo_depth": _sc("mod", "Primary LFO modulation depth / amplitude / amount", "%", (0.0, 0.95)),
    # Drive / Saturation
    "drive": _sc("drive", "Distortion / overdrive / input drive amount", "dB", (0.0, 0.95)),
    "saturation": _sc("drive", "Analog / harmonic saturation intensity", "%", (0.0, 0.95)),
    # Wet / Dry / Time FX
    "mix": _sc("mix", "Global dry/wet blend", "%"),
    "wet": _sc("mix", "Wet effect signal level", "%"),
    "dry": _sc("mix", "Dry unprocessed signal level", "%"),
    "decay_time": _sc("time_fx", "Reverb decay / tail time", "s", (0.0, 0.95)),
    "pre_delay": _sc("time_fx", "Reverb or echo pre-delay time", "ms", (0.0, 0.9)),
    "feedback": _sc("time_fx", "Delay / echo feedback regeneration", "%", (0.0, 0.9)),
    "delay_time": _sc("time_fx", "Delay / echo time", "ms"),
    # Dynamics
    "threshold": _sc("dynamics", "Compressor / limiter / gate threshold", "dB"),
    "ratio": _sc("dynamics", "Compression ratio", ":1"),
    "attack_ms": _sc("dynamics", "Compressor / limiter attack time", "ms"),
    "release_ms": _sc("dynamics", "Compressor / limiter release time", "ms"),
    "makeup_gain": _sc("dynamics", "Compressor / processor makeup gain", "dB", (0.0, 0.95)),
    "ceiling": _sc("dynamics", "Limiter output ceiling", "dB"),
    # Tone / Spatial / Output
    "highpass_hz": _sc("eq", "High-pass / low-cut filter frequency", "Hz"),
    "lowpass_hz": _sc("eq", "Low-pass / high-cut filter frequency", "Hz"),
    "stereo_width": _sc("spatial", "Stereo width / separation / spread", "%"),
    "output_gain": _sc("output", "Master / output volume or gain", "dB", (0.05, 0.95)),
}


# Fuzzy auto-matcher specs for the 7 modern electronic synthesis controls (confidence 0.60..0.90).
# Format matches `_matcher._FUZZY_SPECS`:
#   (semantic_key, ((regex, confidence), ...), exclude_regexes, token_keywords)
ELECTRONIC_FUZZY_SPECS: tuple[
    tuple[str, tuple[tuple[str, float], ...], tuple[str, ...], tuple[str, ...]],
    ...,
] = (
    (
        "wt_pos",
        (
            (r"\b(?:osc\s*[a1]?\s*)?(?:wt|wave\s*table|wavetable)\s*(?:pos(?:ition)?|index|frame|morph)\b", 0.89),
            (r"\b(?:wave\s*frame|frame\s*pos(?:ition)?|wt\s*pos)\b", 0.87),
            (r"\b(?:osc\s*[a1]\s*)?(?:timbre\s*mix|wave\s*morph)\b", 0.78),
        ),
        (r"\blfo\b", r"\bmod\b", r"\benv\b", r"\bosc\s*[b23]\b", r"\bfilter\b"),
        ("wavetable", "wt", "position", "frame"),
    ),
    (
        "wt_warp",
        (
            (r"\b(?:osc\s*[a1]?\s*)?(?:wt|wave\s*table|wavetable)?\s*warp(?:\s*(?:amt|amount|val(?:ue)?))?\b", 0.89),
            (r"\b(?:osc\s*[a1]?\s*)?phase\s*distortion(?:\s*(?:amt|amount|val(?:ue)?))?\b", 0.89),
            (r"\b(?:osc\s*[a1]?\s*)?(?:spectral\s*morph|pulse\s*width|pwm|sync\s*amt|prism\s*amount)\b", 0.82),
        ),
        (r"\bmode\b", r"\btype\b", r"\bmenu\b", r"\blfo\b", r"\bosc\s*[b23]\b"),
        ("wavetable", "warp", "pwm", "spectral"),
    ),
    (
        "fm_amount",
        (
            (r"\b(?:fm|freq(?:uency)?\s*mod(?:ulation)?|x-?mod|cross\s*mod)\s*(?:amt|amount|depth|index|level|mix)\b", 0.89),
            (r"\b(?:osc\s*[a1]\s*)?fm\s*(?:from\s*[b2]|mod)\b", 0.87),
            (r"\b(?:op\s*[12]\s*(?:to|->)\s*op\s*[12]|mod\s*index)\b", 0.84),
        ),
        (r"\bmode\b", r"\btype\b", r"\bsource\b", r"\bfilter\b", r"\blfo\b"),
        ("fm", "amount", "depth", "index"),
    ),
    (
        "lfo_rate",
        (
            (r"\blfo\s*1?\s*(?:rate|freq(?:uency)?|speed|tempo)\b", 0.89),
            (r"\bmod(?:ulation)?\s*lfo\s*(?:rate|speed)\b", 0.82),
        ),
        (r"\blfo\s*[2345678]\b", r"\bmode\b", r"\bsync\b", r"\bshape\b", r"\bdelay\b", r"\bchorus\b"),
        ("lfo", "rate", "speed", "freq"),
    ),
    (
        "lfo_depth",
        (
            (r"\blfo\s*1?\s*(?:depth|amt|amount|level|amp(?:litude)?|intensity)\b", 0.89),
            (r"\bmod(?:ulation)?\s*lfo\s*(?:depth|amt|amount)\b", 0.82),
        ),
        (r"\blfo\s*[2345678]\b", r"\brate\b", r"\bspeed\b", r"\bfreq\b", r"\bdelay\b", r"\bchorus\b"),
        ("lfo", "depth", "amount", "level"),
    ),
    (
        "filter_type",
        (
            (r"\b(?:filter\s*1?|flt\s*1?|vcf)\s*(?:type|mode|model|style|slope|topology)\b", 0.89),
            (r"\b(?:lp|hp|bp)\s*(?:mode|slope)\b", 0.76),
        ),
        (r"\bfilter\s*[23]\b", r"\bcutoff\b", r"\bfreq\b", r"\bres\b", r"\bdrive\b", r"\benv\b", r"\blfo\b"),
        ("filter", "type", "mode", "slope"),
    ),
    (
        "mono_legato",
        (
            (r"\b(?:mono\s*/?\s*legato|legato(?:\s*mode)?|mono\s*(?:mode|key)|voice\s*mode)\b", 0.88),
            (r"^mono$", 0.78),
        ),
        (r"\bglide\b", r"\bporta\b", r"\btime\b", r"\bsub\b", r"\bbass\b", r"\bchorus\b", r"\bdelay\b", r"\breverb\b", r"\bwidth\b"),
        ("mono", "legato"),
    ),
)

__all__ = [
    "ELECTRONIC_FUZZY_SPECS",
    "SEMANTIC_CONTROLS",
    "_sc",
]
