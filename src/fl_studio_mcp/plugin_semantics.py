"""Semantic plugin sound-design ontology for FL Studio stock and 3rd-party VST plugins.

Maps raw automatable parameter lists from FL Studio generators and mixer FX into a
35-control canonical musical ontology using:
- Wrapper noise filtering (MIDI CC #0..127, aftertouch, pitch bend, blank/placeholder slots)
- 33 curated plugin profiles (top 3rd-party synths & FX + FL Studio stock synths & FX)
- Fuzzy synonym/token auto-matching for any unknown 3rd-party VST
- Global unique-index conflict resolution (highest confidence wins per control and param index)
- 12 relative/bounded musical sound-design macros (+ aliases) and explicit real-unit /
  normalized parameter shaping via `plan_sound_shape`.

Pure stdlib, Python 3.10+. Never prints to stdout.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Canonical Semantic Controls (35 keys)
# ---------------------------------------------------------------------------

SEMANTIC_CONTROLS: dict[str, dict[str, Any]] = {
    # Filter
    "cutoff": {
        "group": "filter",
        "description": "Primary filter cutoff frequency",
        "default_unit": "Hz",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "resonance": {
        "group": "filter",
        "description": "Primary filter resonance / Q",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 0.92),
    },
    "filter_drive": {
        "group": "filter",
        "description": "Pre/post filter saturation or drive",
        "default_unit": "dB",
        "polarity": 1,
        "safe_range": (0.0, 0.95),
    },
    "filter_env_amount": {
        "group": "filter",
        "description": "Filter envelope modulation depth / amount",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    # Amplitude Envelope
    "env_attack": {
        "group": "amp_env",
        "description": "Amplitude envelope attack time",
        "default_unit": "ms",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "env_decay": {
        "group": "amp_env",
        "description": "Amplitude envelope decay time",
        "default_unit": "ms",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "env_sustain": {
        "group": "amp_env",
        "description": "Amplitude envelope sustain level",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "env_release": {
        "group": "amp_env",
        "description": "Amplitude envelope release time",
        "default_unit": "ms",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    # Oscillators & Pitch
    "osc1_level": {
        "group": "osc",
        "description": "Oscillator 1 / A output level",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "osc2_level": {
        "group": "osc",
        "description": "Oscillator 2 / B output level",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "sub_level": {
        "group": "osc",
        "description": "Sub-oscillator level",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "noise_level": {
        "group": "osc",
        "description": "Noise generator level",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "detune": {
        "group": "osc",
        "description": "Unison or oscillator detune spread",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 0.9),
    },
    "unison_voices": {
        "group": "osc",
        "description": "Unison voice count / order",
        "default_unit": "voices",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "pitch_tune": {
        "group": "pitch",
        "description": "Master or primary oscillator pitch / coarse tune",
        "default_unit": "st",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "glide": {
        "group": "pitch",
        "description": "Portamento / glide time",
        "default_unit": "ms",
        "polarity": 1,
        "safe_range": (0.0, 0.85),
    },
    # Drive / Saturation
    "drive": {
        "group": "drive",
        "description": "Distortion / overdrive / input drive amount",
        "default_unit": "dB",
        "polarity": 1,
        "safe_range": (0.0, 0.95),
    },
    "saturation": {
        "group": "drive",
        "description": "Analog / harmonic saturation intensity",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 0.95),
    },
    # Wet / Dry / Time FX
    "mix": {
        "group": "mix",
        "description": "Global dry/wet blend",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "wet": {
        "group": "mix",
        "description": "Wet effect signal level",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "dry": {
        "group": "mix",
        "description": "Dry unprocessed signal level",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "decay_time": {
        "group": "time_fx",
        "description": "Reverb decay / tail time",
        "default_unit": "s",
        "polarity": 1,
        "safe_range": (0.0, 0.95),
    },
    "pre_delay": {
        "group": "time_fx",
        "description": "Reverb or echo pre-delay time",
        "default_unit": "ms",
        "polarity": 1,
        "safe_range": (0.0, 0.9),
    },
    "feedback": {
        "group": "time_fx",
        "description": "Delay / echo feedback regeneration",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 0.9),
    },
    "delay_time": {
        "group": "time_fx",
        "description": "Delay / echo time",
        "default_unit": "ms",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    # Dynamics
    "threshold": {
        "group": "dynamics",
        "description": "Compressor / limiter / gate threshold",
        "default_unit": "dB",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "ratio": {
        "group": "dynamics",
        "description": "Compression ratio",
        "default_unit": ":1",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "attack_ms": {
        "group": "dynamics",
        "description": "Compressor / limiter attack time",
        "default_unit": "ms",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "release_ms": {
        "group": "dynamics",
        "description": "Compressor / limiter release time",
        "default_unit": "ms",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "makeup_gain": {
        "group": "dynamics",
        "description": "Compressor / processor makeup gain",
        "default_unit": "dB",
        "polarity": 1,
        "safe_range": (0.0, 0.95),
    },
    "ceiling": {
        "group": "dynamics",
        "description": "Limiter output ceiling",
        "default_unit": "dB",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    # Tone / Spatial / Output
    "highpass_hz": {
        "group": "eq",
        "description": "High-pass / low-cut filter frequency",
        "default_unit": "Hz",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "lowpass_hz": {
        "group": "eq",
        "description": "Low-pass / high-cut filter frequency",
        "default_unit": "Hz",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "stereo_width": {
        "group": "spatial",
        "description": "Stereo width / separation / spread",
        "default_unit": "%",
        "polarity": 1,
        "safe_range": (0.0, 1.0),
    },
    "output_gain": {
        "group": "output",
        "description": "Master / output volume or gain",
        "default_unit": "dB",
        "polarity": 1,
        "safe_range": (0.05, 0.95),
    },
}


# ---------------------------------------------------------------------------
# Helpers for profile specifications
# ---------------------------------------------------------------------------

def _ctrl(
    *patterns: str,
    exclude: Sequence[str] = (),
    polarity: int = 1,
    safe_range: tuple[float, float] = (0.0, 1.0),
) -> dict[str, Any]:
    return {
        "patterns": tuple(patterns),
        "exclude": tuple(exclude),
        "polarity": polarity,
        "safe_range": safe_range,
    }


def _profile(
    canonical: str,
    *,
    category: str,
    vendor: str,
    aliases: Sequence[str] = (),
    controls: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "canonical_name": canonical,
        "category": category,
        "vendor": vendor,
        "aliases": tuple(aliases),
        "controls": controls,
    }


# ---------------------------------------------------------------------------
# Curated Plugin Profiles (33 real FL Stock + Top 3rd-Party VSTs)
# ---------------------------------------------------------------------------

PLUGIN_PROFILES: dict[str, dict[str, Any]] = {
    # ---------------- 3rd-Party Synths (8) ----------------
    "Serum": _profile(
        "Serum",
        category="synth",
        vendor="Xfer Records",
        aliases=("Xfer Serum", "Serum 2", "SerumFX"),
        controls={
            "cutoff": _ctrl(r"^fil(?:ter)?\s*1?\s*cutoff$", r"\bfil(?:ter)?\s*1?\s*cutoff\b", exclude=(r"\blfo\b", r"\bmod\b", r"\benv\b")),
            "resonance": _ctrl(r"^fil(?:ter)?\s*1?\s*res(?:o|onance)?$", r"\bfil(?:ter)?\s*1?\s*res(?:o|onance)?\b"),
            "filter_drive": _ctrl(r"^fil(?:ter)?\s*1?\s*drive$", r"\bfil(?:ter)?\s*1?\s*drive\b"),
            "filter_env_amount": _ctrl(r"\bfil(?:ter)?\s*env\s*(?:amt|amount|depth)?\b", r"\benv\s*2\s*cutoff\b"),
            "env_attack": _ctrl(r"^env\s*1\s*(?:atk|attack)$", r"\benv\s*1\s*(?:atk|attack)\b"),
            "env_decay": _ctrl(r"^env\s*1\s*(?:dec|decay)$", r"\benv\s*1\s*(?:dec|decay)\b"),
            "env_sustain": _ctrl(r"^env\s*1\s*(?:sus|sustain)$", r"\benv\s*1\s*(?:sus|sustain)\b"),
            "env_release": _ctrl(r"^env\s*1\s*(?:rel|release)$", r"\benv\s*1\s*(?:rel|release)\b"),
            "osc1_level": _ctrl(r"^(?:osc\s*)?a\s*(?:vol|level)$", r"\bosc\s*a\s*(?:vol|level)\b"),
            "osc2_level": _ctrl(r"^(?:osc\s*)?b\s*(?:vol|level)$", r"\bosc\s*b\s*(?:vol|level)\b"),
            "sub_level": _ctrl(r"^sub\s*(?:osc\s*)?(?:vol|level)$", r"\bsub\s*(?:osc\s*)?(?:vol|level)\b"),
            "noise_level": _ctrl(r"^noise\s*(?:vol|level)$", r"\bnoise\s*(?:vol|level)\b"),
            "detune": _ctrl(r"^(?:osc\s*)?a\s*(?:unison\s*)?detune$", r"\ba\s*unisondetune\b", r"\bosc\s*a\s*detune\b"),
            "unison_voices": _ctrl(r"^(?:osc\s*)?a\s*unison(?:\s*voices)?$", r"\bosc\s*a\s*unison\b", exclude=(r"detune|blend|pan|phase",)),
            "pitch_tune": _ctrl(r"^(?:osc\s*)?a\s*coarse(?:\s*pit(?:ch)?)?$", r"\bmaster\s*tun(?:e|ing)\b"),
            "glide": _ctrl(r"^porta(?:mento)?(?:\s*time)?$", r"\bglide(?:\s*time)?\b"),
            "drive": _ctrl(r"^dist(?:ortion)?\s*drive$", r"\bdist(?:ortion)?\s*drive\b"),
            "mix": _ctrl(r"^rev(?:erb)?\s*mix$", r"^dist(?:ortion)?\s*(?:wet|mix)$"),
            "wet": _ctrl(r"^rev(?:erb)?\s*wet$", r"^del(?:ay)?\s*wet$"),
            "decay_time": _ctrl(r"^rev(?:erb)?\s*(?:size|decay)$", r"\brev(?:erb)?\s*(?:decay|size)\b"),
            "pre_delay": _ctrl(r"^rev(?:erb)?\s*pre\s*delay$", r"\brev(?:erb)?\s*predelay\b"),
            "feedback": _ctrl(r"^del(?:ay)?\s*(?:feed(?:back)?|fbk)$", r"\bdel(?:ay)?\s*feedback\b"),
            "delay_time": _ctrl(r"^del(?:ay)?\s*(?:time|l\s*time)$", r"\bdel(?:ay)?\s*time\b"),
            "lowpass_hz": _ctrl(r"^rev(?:erb)?\s*(?:hi(?:gh)?\s*cut|damp)$", r"\bhi(?:gh)?\s*cut\b"),
            "highpass_hz": _ctrl(r"^rev(?:erb)?\s*lo(?:w)?\s*cut$", r"\blo(?:w)?\s*cut\b"),
            "stereo_width": _ctrl(r"^rev(?:erb)?\s*width$", r"\bstereo\s*width\b", r"\bhyper\s*mix\b"),
            "output_gain": _ctrl(r"^master\s*vol(?:ume)?$", r"^main\s*vol(?:ume)?$", safe_range=(0.05, 0.95)),
        },
    ),
    "Vital": _profile(
        "Vital",
        category="synth",
        vendor="Vital Audio",
        aliases=("Vital Synth",),
        controls={
            "cutoff": _ctrl(r"^filter\s*1\s*cutoff$", r"\bfilter\s*1\s*cutoff\b"),
            "resonance": _ctrl(r"^filter\s*1\s*resonance$", r"\bfilter\s*1\s*res(?:onance)?\b"),
            "filter_drive": _ctrl(r"^filter\s*1\s*drive$", r"\bfilter\s*1\s*drive\b"),
            "filter_env_amount": _ctrl(r"\bfilter\s*1\s*env\b", r"\bfilter\s*env\s*(?:amt|amount|depth)\b"),
            "env_attack": _ctrl(r"^env\s*1\s*attack$", r"\benv\s*1\s*attack\b"),
            "env_decay": _ctrl(r"^env\s*1\s*decay$", r"\benv\s*1\s*decay\b"),
            "env_sustain": _ctrl(r"^env\s*1\s*sustain$", r"\benv\s*1\s*sustain\b"),
            "env_release": _ctrl(r"^env\s*1\s*release$", r"\benv\s*1\s*release\b"),
            "osc1_level": _ctrl(r"^osc\s*1\s*level$", r"\bosc\s*1\s*(?:level|vol)\b"),
            "osc2_level": _ctrl(r"^osc\s*2\s*level$", r"\bosc\s*2\s*(?:level|vol)\b"),
            "sub_level": _ctrl(r"^osc\s*3\s*level$", r"\bsub\s*level\b"),
            "noise_level": _ctrl(r"^sample\s*level$", r"\bnoise\s*level\b"),
            "detune": _ctrl(r"^osc\s*1\s*unison\s*detune$", r"\bunison\s*detune\b"),
            "unison_voices": _ctrl(r"^osc\s*1\s*unison\s*voices$", r"\bunison\s*voices\b"),
            "pitch_tune": _ctrl(r"^osc\s*1\s*transpose$", r"^voice\s*tune$"),
            "glide": _ctrl(r"^portamento\s*time$", r"\bglide\b"),
            "drive": _ctrl(r"^distortion\s*drive$", r"\bdist(?:ortion)?\s*drive\b"),
            "mix": _ctrl(r"^reverb\s*dry\s*wet$", r"^distortion\s*mix$"),
            "wet": _ctrl(r"^delay\s*dry\s*wet$", r"\breverb\s*wet\b"),
            "decay_time": _ctrl(r"^reverb\s*decay\s*time$", r"\breverb\s*decay\b"),
            "pre_delay": _ctrl(r"^reverb\s*delay$", r"\breverb\s*pre\s*delay\b"),
            "feedback": _ctrl(r"^delay\s*feedback$", r"\bdelay\s*feedback\b"),
            "delay_time": _ctrl(r"^delay\s*frequency$", r"\bdelay\s*time\b"),
            "highpass_hz": _ctrl(r"^reverb\s*pre\s*low\s*cutoff$", r"^eq\s*low\s*cutoff$"),
            "lowpass_hz": _ctrl(r"^reverb\s*pre\s*high\s*cutoff$", r"^eq\s*high\s*cutoff$"),
            "stereo_width": _ctrl(r"^chorus\s*spread$", r"\bstereo\s*width\b", r"^osc\s*1\s*stereo\s*spread$"),
            "output_gain": _ctrl(r"^volume$", r"^master\s*volume$", safe_range=(0.05, 0.95)),
        },
    ),
    "Diva": _profile(
        "Diva",
        category="synth",
        vendor="u-he",
        aliases=("u-he Diva",),
        controls={
            "cutoff": _ctrl(r"^vcf\s*1?:?\s*frequency$", r"\bvcf\s*1?:?\s*(?:freq(?:uency)?|cutoff)\b", r"\bcutoff\b"),
            "resonance": _ctrl(r"^vcf\s*1?:?\s*(?:resonance|emphasis)$", r"\bvcf\s*1?:?\s*(?:res|emphasis)\b"),
            "filter_drive": _ctrl(r"^vcf\s*1?:?\s*(?:feedback|overload|drive)$", r"\bfeedback\b"),
            "filter_env_amount": _ctrl(r"^vcf\s*1?:?\s*env\s*2$", r"\benv\s*2\s*(?:depth|mod|amt)\b"),
            "env_attack": _ctrl(r"^env\s*1:?\s*attack$", r"\benv\s*1:?\s*attack\b"),
            "env_decay": _ctrl(r"^env\s*1:?\s*decay$", r"\benv\s*1:?\s*decay\b"),
            "env_sustain": _ctrl(r"^env\s*1:?\s*sustain$", r"\benv\s*1:?\s*sustain\b"),
            "env_release": _ctrl(r"^env\s*1:?\s*release$", r"\benv\s*1:?\s*release\b"),
            "osc1_level": _ctrl(r"^osc:?\s*(?:volume\s*1|osc\s*1|vco\s*1)", r"\bvco\s*1\s*(?:vol|level)\b"),
            "osc2_level": _ctrl(r"^osc:?\s*(?:volume\s*2|osc\s*2|vco\s*2)", r"\bvco\s*2\s*(?:vol|level)\b"),
            "sub_level": _ctrl(r"^osc:?\s*sub", r"\bsub\s*(?:osc|vol|level)\b"),
            "noise_level": _ctrl(r"^osc:?\s*noise", r"\bnoise\s*(?:vol|level)\b"),
            "detune": _ctrl(r"^vco:?\s*detune", r"^main:?\s*detune", r"\bdetune\b"),
            "unison_voices": _ctrl(r"^main:?\s*stack", r"\bstack\s*voices\b"),
            "pitch_tune": _ctrl(r"^main:?\s*tune$", r"^vco:?\s*tune"),
            "glide": _ctrl(r"^main:?\s*glide$", r"\bglide\b"),
            "wet": _ctrl(r"^plate:?\s*wet$", r"^fx\s*1:?\s*wet$"),
            "dry": _ctrl(r"^plate:?\s*dry$", r"^fx\s*1:?\s*dry$"),
            "mix": _ctrl(r"^fx\s*1:?\s*mix$", r"^chorus:?\s*wet$"),
            "decay_time": _ctrl(r"^plate:?\s*decay$", r"\breverb\s*decay\b"),
            "pre_delay": _ctrl(r"^plate:?\s*pre\s*delay$"),
            "feedback": _ctrl(r"^delay:?\s*feedback$"),
            "delay_time": _ctrl(r"^delay:?\s*(?:time|center)$"),
            "output_gain": _ctrl(r"^main:?\s*output$", r"^main:?\s*volume$", safe_range=(0.05, 0.95)),
        },
    ),
    "Sylenth1": _profile(
        "Sylenth1",
        category="synth",
        vendor="LennarDigital",
        aliases=("LennarDigital Sylenth1", "Sylenth"),
        controls={
            "cutoff": _ctrl(r"^filter\s*a\s*cutoff$", r"^cutoff\s*a$", r"\bfilter\s*a\s*cutoff\b"),
            "resonance": _ctrl(r"^filter\s*a\s*resonance$", r"^reso(?:nance)?\s*a$"),
            "filter_drive": _ctrl(r"^filter\s*a\s*drive$", r"^drive\s*a$"),
            "filter_env_amount": _ctrl(r"^mod\s*env\s*1\s*dest\s*1\s*amt$", r"\bfilter\s*env\b"),
            "env_attack": _ctrl(r"^amp\s*env\s*a\s*attack$", r"\bamp\s*env\s*a\s*attack\b"),
            "env_decay": _ctrl(r"^amp\s*env\s*a\s*decay$", r"\bamp\s*env\s*a\s*decay\b"),
            "env_sustain": _ctrl(r"^amp\s*env\s*a\s*sustain$", r"\bamp\s*env\s*a\s*sustain\b"),
            "env_release": _ctrl(r"^amp\s*env\s*a\s*release$", r"\bamp\s*env\s*a\s*release\b"),
            "osc1_level": _ctrl(r"^osc\s*a1\s*volume$", r"\bosc\s*a1\s*vol"),
            "osc2_level": _ctrl(r"^osc\s*a2\s*volume$", r"\bosc\s*a2\s*vol"),
            "detune": _ctrl(r"^osc\s*a1\s*detune$", r"\bosc\s*a1\s*detune\b"),
            "unison_voices": _ctrl(r"^osc\s*a1\s*voices$", r"\bosc\s*a1\s*voices\b"),
            "pitch_tune": _ctrl(r"^osc\s*a1\s*(?:note|octave)$", r"\btranspose\b"),
            "glide": _ctrl(r"^porta(?:mento)?(?:\s*time)?$"),
            "drive": _ctrl(r"^distort(?:ion)?\s*amount$", r"\bdistort(?:ion)?\s*drive\b"),
            "mix": _ctrl(r"^reverb\s*dry/?wet$", r"^distort(?:ion)?\s*dry/?wet$"),
            "decay_time": _ctrl(r"^reverb\s*(?:size|decay)$"),
            "pre_delay": _ctrl(r"^reverb\s*pre-?delay$"),
            "feedback": _ctrl(r"^delay\s*feedback$"),
            "delay_time": _ctrl(r"^delay\s*(?:time\s*l|delay\s*l)$", r"\bdelay\s*time\b"),
            "stereo_width": _ctrl(r"^reverb\s*width$", r"^delay\s*width$", r"\bstereo\s*width\b"),
            "output_gain": _ctrl(r"^main\s*volume$", r"^mix\s*a$", safe_range=(0.05, 0.95)),
        },
    ),
    "Massive X": _profile(
        "Massive X",
        category="synth",
        vendor="Native Instruments",
        aliases=("Native Instruments Massive X", "Massive"),
        controls={
            "cutoff": _ctrl(r"^filter\s*(?:1\s*)?(?:frequency|cutoff)$", r"\bfilter\s*(?:freq|cutoff)\b"),
            "resonance": _ctrl(r"^filter\s*(?:1\s*)?resonance$", r"\bfilter\s*res(?:onance)?\b"),
            "filter_drive": _ctrl(r"^filter\s*(?:1\s*)?drive$", r"\bfilter\s*drive\b"),
            "env_attack": _ctrl(r"^env\s*1\s*attack$", r"^amp\s*env\s*attack$"),
            "env_decay": _ctrl(r"^env\s*1\s*decay$", r"^amp\s*env\s*decay$"),
            "env_sustain": _ctrl(r"^env\s*1\s*sustain$", r"^amp\s*env\s*sustain$"),
            "env_release": _ctrl(r"^env\s*1\s*release$", r"^amp\s*env\s*release$"),
            "osc1_level": _ctrl(r"^osc(?:illator)?\s*1\s*(?:level|amp|vol)$"),
            "osc2_level": _ctrl(r"^osc(?:illator)?\s*2\s*(?:level|amp|vol)$"),
            "noise_level": _ctrl(r"^noise\s*1?\s*(?:level|amp|vol)$"),
            "detune": _ctrl(r"^unison\s*(?:detune|spread|pitch)$", r"\bdetune\b"),
            "unison_voices": _ctrl(r"^unison\s*voices$"),
            "pitch_tune": _ctrl(r"^osc\s*1\s*pitch$", r"^master\s*tune$"),
            "glide": _ctrl(r"^glide(?:\s*time)?$"),
            "drive": _ctrl(r"\b(?:dist(?:ortion)?|nonlinear|shaper)\s*drive\b", r"^drive$"),
            "mix": _ctrl(r"^reverb\s*mix$", r"^fx\s*1\s*mix$"),
            "decay_time": _ctrl(r"^reverb\s*(?:size|decay)$"),
            "feedback": _ctrl(r"^delay\s*feedback$"),
            "delay_time": _ctrl(r"^delay\s*time$"),
            "stereo_width": _ctrl(r"^unison\s*stereo$", r"\bstereo\s*width\b"),
            "output_gain": _ctrl(r"^master\s*(?:volume|level|output)$", r"^output$", safe_range=(0.05, 0.95)),
        },
    ),
    "Omnisphere": _profile(
        "Omnisphere",
        category="synth",
        vendor="Spectrasonics",
        aliases=("Spectrasonics Omnisphere", "Omnisphere 2"),
        controls={
            "cutoff": _ctrl(r"^(?:a\s*)?filter\s*cutoff$", r"\bcutoff\b", exclude=(r"\blfo\b", r"\bmod\b")),
            "resonance": _ctrl(r"^(?:a\s*)?filter\s*resonance$", r"\bresonance\b"),
            "filter_env_amount": _ctrl(r"^(?:a\s*)?filter\s*env\s*(?:depth|amt|amount)$"),
            "env_attack": _ctrl(r"^(?:a\s*)?amp\s*env\s*attack$", r"\bamp\s*attack\b"),
            "env_decay": _ctrl(r"^(?:a\s*)?amp\s*env\s*decay$", r"\bamp\s*decay\b"),
            "env_sustain": _ctrl(r"^(?:a\s*)?amp\s*env\s*sustain$", r"\bamp\s*sustain\b"),
            "env_release": _ctrl(r"^(?:a\s*)?amp\s*env\s*release$", r"\bamp\s*release\b"),
            "osc1_level": _ctrl(r"^(?:layer\s*)?a\s*level$"),
            "osc2_level": _ctrl(r"^(?:layer\s*)?b\s*level$"),
            "detune": _ctrl(r"^(?:a\s*)?unison\s*detune$", r"\bunison\s*detune\b"),
            "unison_voices": _ctrl(r"^(?:a\s*)?unison\s*(?:depth|voices)$"),
            "pitch_tune": _ctrl(r"^(?:a\s*)?coarse\s*pitch$", r"\bpitch\s*coarse\b"),
            "glide": _ctrl(r"^(?:a\s*)?glide\s*time$", r"\bglide\b"),
            "drive": _ctrl(r"\b(?:tube|stomp|dist|drive)\s*(?:drive|gain|amt)?\b"),
            "mix": _ctrl(r"^reverb\s*mix$", r"^fx\s*mix$"),
            "decay_time": _ctrl(r"^reverb\s*(?:time|decay)$"),
            "pre_delay": _ctrl(r"^reverb\s*pre-?delay$"),
            "feedback": _ctrl(r"^delay\s*feedback$"),
            "delay_time": _ctrl(r"^delay\s*time$"),
            "output_gain": _ctrl(r"^(?:main|part)\s*(?:level|volume)$", safe_range=(0.05, 0.95)),
        },
    ),
    "Pigments": _profile(
        "Pigments",
        category="synth",
        vendor="Arturia",
        aliases=("Arturia Pigments", "Pigments 4", "Pigments 5", "Pigments 6"),
        controls={
            "cutoff": _ctrl(r"^filter\s*1\s*cutoff$", r"\bfilter\s*1\s*cutoff\b"),
            "resonance": _ctrl(r"^filter\s*1\s*resonance$", r"\bfilter\s*1\s*res"),
            "filter_drive": _ctrl(r"^filter\s*1\s*drive$", r"\bfilter\s*1\s*drive\b"),
            "filter_env_amount": _ctrl(r"^filter\s*1\s*env\b", r"\bfilter\s*1\s*fm\b"),
            "env_attack": _ctrl(r"^env\s*(?:vca|1)\s*attack$", r"\benv\s*vca\s*attack\b"),
            "env_decay": _ctrl(r"^env\s*(?:vca|1)\s*decay$", r"\benv\s*vca\s*decay\b"),
            "env_sustain": _ctrl(r"^env\s*(?:vca|1)\s*sustain$", r"\benv\s*vca\s*sustain\b"),
            "env_release": _ctrl(r"^env\s*(?:vca|1)\s*release$", r"\benv\s*vca\s*release\b"),
            "osc1_level": _ctrl(r"^engine\s*1\s*volume$", r"\bengine\s*1\s*(?:vol|level)\b"),
            "osc2_level": _ctrl(r"^engine\s*2\s*volume$", r"\bengine\s*2\s*(?:vol|level)\b"),
            "sub_level": _ctrl(r"^utility\s*sub\s*volume$", r"\bsub\s*(?:vol|level)\b"),
            "noise_level": _ctrl(r"^utility\s*noise\s*1?\s*volume$", r"\bnoise\s*1?\s*(?:vol|level)\b"),
            "detune": _ctrl(r"^engine\s*1\s*unison\s*detune$", r"\bunison\s*detune\b"),
            "unison_voices": _ctrl(r"^engine\s*1\s*unison\s*voices$", r"\bunison\s*voices\b"),
            "pitch_tune": _ctrl(r"^engine\s*1\s*coarse\s*tune$", r"\bcoarse\s*tune\b"),
            "glide": _ctrl(r"^glide\s*time$", r"\bglide\b"),
            "drive": _ctrl(r"^distortion\s*drive$", r"\boverdrive\b"),
            "mix": _ctrl(r"^fx\s*(?:bus\s*)?(?:dry/?wet|mix)$", r"^reverb\s*dry/?wet$"),
            "decay_time": _ctrl(r"^reverb\s*decay$"),
            "pre_delay": _ctrl(r"^reverb\s*pre-?delay$"),
            "feedback": _ctrl(r"^delay\s*feedback$"),
            "delay_time": _ctrl(r"^delay\s*time$"),
            "stereo_width": _ctrl(r"\bstereo\s*width\b", r"^engine\s*1\s*unison\s*stereo$"),
            "output_gain": _ctrl(r"^master\s*volume$", r"^main\s*volume$", safe_range=(0.05, 0.95)),
        },
    ),
    "Kontakt": _profile(
        "Kontakt",
        category="synth",
        vendor="Native Instruments",
        aliases=("Kontakt 7", "Kontakt 8", "Native Instruments Kontakt", "Kontakt Player"),
        controls={
            "cutoff": _ctrl(r"^(?:filter\s*)?cutoff$", r"\bfilter\s*(?:cutoff|freq)\b"),
            "resonance": _ctrl(r"^(?:filter\s*)?resonance$", r"\bresonance\b"),
            "env_attack": _ctrl(r"^(?:amp\s*)?attack$", r"\benv\s*attack\b"),
            "env_decay": _ctrl(r"^(?:amp\s*)?decay$", r"\benv\s*decay\b"),
            "env_sustain": _ctrl(r"^(?:amp\s*)?sustain$", r"\benv\s*sustain\b"),
            "env_release": _ctrl(r"^(?:amp\s*)?release$", r"\benv\s*release\b"),
            "pitch_tune": _ctrl(r"^(?:master\s*)?tune$", r"\bpitch\b"),
            "glide": _ctrl(r"^glide$", r"\bportamento\b"),
            "drive": _ctrl(r"^drive$", r"\bsaturation\b"),
            "mix": _ctrl(r"^reverb(?:\s*mix)?$", r"^fx\s*mix$"),
            "wet": _ctrl(r"^reverb\s*wet$", r"^wet$"),
            "decay_time": _ctrl(r"^reverb\s*(?:size|decay|time)$"),
            "feedback": _ctrl(r"^delay\s*feedback$"),
            "delay_time": _ctrl(r"^delay\s*time$"),
            "stereo_width": _ctrl(r"^(?:stereo\s*)?width$"),
            "output_gain": _ctrl(r"^(?:main\s*|master\s*)?volume$", r"^output$", safe_range=(0.05, 0.95)),
        },
    ),
    # ---------------- 3rd-Party FX (10) ----------------
    "FabFilter Pro-Q 3": _profile(
        "FabFilter Pro-Q 3",
        category="fx",
        vendor="FabFilter",
        aliases=("Pro-Q 3", "FabFilter Pro-Q3"),
        controls={
            "highpass_hz": _ctrl(r"\b(?:low\s*cut|high\s*pass|hp)\s*freq", r"^band\s*1\s*frequency$"),
            "lowpass_hz": _ctrl(r"\b(?:high\s*cut|low\s*pass|lp)\s*freq", r"^band\s*2\s*frequency$"),
            "cutoff": _ctrl(r"^band\s*3\s*frequency$", r"^band\s*1\s*frequency$"),
            "resonance": _ctrl(r"^band\s*1\s*q$", r"\bband\s*1\s*q\b"),
            "mix": _ctrl(r"^gain\s*scale$", r"^scale$", r"\bdry/?wet\b"),
            "stereo_width": _ctrl(r"^output\s*pan\s*mode$", r"\bstereo\s*(?:width|placement)\b"),
            "output_gain": _ctrl(r"^output\s*level$", r"^output\s*gain$", safe_range=(0.05, 0.95)),
        },
    ),
    "FabFilter Pro-Q 4": _profile(
        "FabFilter Pro-Q 4",
        category="fx",
        vendor="FabFilter",
        aliases=("Pro-Q 4", "FabFilter Pro-Q4"),
        controls={
            "highpass_hz": _ctrl(r"\b(?:low\s*cut|high\s*pass|hp)\s*freq", r"^band\s*1\s*frequency$"),
            "lowpass_hz": _ctrl(r"\b(?:high\s*cut|low\s*pass|lp)\s*freq", r"^band\s*2\s*frequency$"),
            "cutoff": _ctrl(r"^band\s*3\s*frequency$", r"^band\s*1\s*frequency$"),
            "resonance": _ctrl(r"^band\s*1\s*q$", r"\bband\s*1\s*q\b"),
            "saturation": _ctrl(r"^character\s*(?:amount|drive|mode)$", r"\bwarm(?:th)?\b"),
            "mix": _ctrl(r"^gain\s*scale$", r"^scale$", r"\bdry/?wet\b"),
            "stereo_width": _ctrl(r"\bstereo\s*(?:width|placement)\b"),
            "output_gain": _ctrl(r"^output\s*level$", r"^output\s*gain$", safe_range=(0.05, 0.95)),
        },
    ),
    "FabFilter Pro-C 2": _profile(
        "FabFilter Pro-C 2",
        category="fx",
        vendor="FabFilter",
        aliases=("Pro-C 2", "FabFilter Pro-C2"),
        controls={
            "threshold": _ctrl(r"^threshold$", r"\bthreshold\b"),
            "ratio": _ctrl(r"^ratio$", r"\bratio\b"),
            "attack_ms": _ctrl(r"^attack$", r"\battack\b"),
            "release_ms": _ctrl(r"^release$", r"\brelease\b"),
            "makeup_gain": _ctrl(r"^wet\s*gain$", r"^makeup\s*gain$", r"^gain$"),
            "wet": _ctrl(r"^wet\s*level$", r"^wet\s*gain$"),
            "dry": _ctrl(r"^dry\s*(?:level|gain)$"),
            "mix": _ctrl(r"^mix$", r"\bdry/?wet\b"),
            "highpass_hz": _ctrl(r"^side\s*chain\s*low\s*freq$", r"\b(?:sidechain\s*)?(?:hp|high\s*pass|low\s*cut)\b"),
            "lowpass_hz": _ctrl(r"^side\s*chain\s*high\s*freq$", r"\b(?:sidechain\s*)?(?:lp|low\s*pass|high\s*cut)\b"),
            "output_gain": _ctrl(r"^output\s*level$", r"^output\s*gain$", safe_range=(0.05, 0.95)),
        },
    ),
    "FabFilter Pro-L 2": _profile(
        "FabFilter Pro-L 2",
        category="fx",
        vendor="FabFilter",
        aliases=("Pro-L 2", "FabFilter Pro-L2"),
        controls={
            "drive": _ctrl(r"^gain$", r"^input\s*gain$", r"\bdrive\b"),
            "ceiling": _ctrl(r"^output\s*level$", r"^ceiling$", r"\btrue\s*peak\s*limit"),
            "attack_ms": _ctrl(r"^attack$", r"\battack\b"),
            "release_ms": _ctrl(r"^release$", r"\brelease\b"),
            "stereo_width": _ctrl(r"^channel\s*link(?:ing)?$"),
            "output_gain": _ctrl(r"^output\s*gain$"),
        },
    ),
    "Valhalla VintageVerb": _profile(
        "Valhalla VintageVerb",
        category="fx",
        vendor="Valhalla DSP",
        aliases=("ValhallaVintageVerb", "VintageVerb"),
        controls={
            "mix": _ctrl(r"^mix$", r"\bmix\b"),
            "decay_time": _ctrl(r"^decay$", r"\bdecay\b"),
            "pre_delay": _ctrl(r"^pre\s*-?delay$", r"\bpredelay\b"),
            "highpass_hz": _ctrl(r"^low\s*cut$", r"\blowcut\b"),
            "lowpass_hz": _ctrl(r"^high\s*cut$", r"\bhighcut\b", r"^damping$"),
            "cutoff": _ctrl(r"^high\s*freq$", r"^high\s*cut$"),
            "stereo_width": _ctrl(r"^size$", r"\bwidth\b"),
        },
    ),
    "Valhalla Room": _profile(
        "Valhalla Room",
        category="fx",
        vendor="Valhalla DSP",
        aliases=("ValhallaRoom",),
        controls={
            "mix": _ctrl(r"^mix$", r"\bmix\b"),
            "decay_time": _ctrl(r"^decay$", r"\bdecay\b"),
            "pre_delay": _ctrl(r"^pre\s*-?delay$", r"\bpredelay\b"),
            "lowpass_hz": _ctrl(r"^high\s*cut$", r"\bhighcut\b"),
            "highpass_hz": _ctrl(r"^low\s*cut$", r"\blowcut\b"),
            "stereo_width": _ctrl(r"^early\s*cross$", r"^late\s*cross$", r"\bwidth\b"),
            "wet": _ctrl(r"^depth$", r"^early\s*send$"),
        },
    ),
    "Valhalla Supermassive": _profile(
        "Valhalla Supermassive",
        category="fx",
        vendor="Valhalla DSP",
        aliases=("ValhallaSupermassive", "Supermassive"),
        controls={
            "mix": _ctrl(r"^mix$", r"\bmix\b"),
            "delay_time": _ctrl(r"^delay(?:\s*ms)?$", r"^delay\s*time$"),
            "feedback": _ctrl(r"^feedback$", r"\bfeedback\b"),
            "decay_time": _ctrl(r"^density$", r"\bdecay\b"),
            "stereo_width": _ctrl(r"^width$", r"\bwidth\b"),
            "highpass_hz": _ctrl(r"^eq\s*low\s*cut$", r"^low\s*cut$"),
            "lowpass_hz": _ctrl(r"^eq\s*high\s*cut$", r"^high\s*cut$"),
        },
    ),
    "OTT": _profile(
        "OTT",
        category="fx",
        vendor="Xfer Records",
        aliases=("Xfer OTT",),
        controls={
            "mix": _ctrl(r"^depth$", r"^mix$"),
            "release_ms": _ctrl(r"^time$", r"\brelease\b"),
            "drive": _ctrl(r"^in\s*gain$", r"^input\s*gain$"),
            "output_gain": _ctrl(r"^out\s*gain$", r"^output\s*gain$", safe_range=(0.05, 0.95)),
            "threshold": _ctrl(r"^upwd%$", r"^upward$"),
            "ratio": _ctrl(r"^dnwd%$", r"^downward$"),
        },
    ),
    "Decapitator": _profile(
        "Decapitator",
        category="fx",
        vendor="Soundtoys",
        aliases=("Soundtoys Decapitator",),
        controls={
            "drive": _ctrl(r"^drive$", r"\bdrive\b"),
            "saturation": _ctrl(r"^punish$", r"\bsaturation\b"),
            "cutoff": _ctrl(r"^tone$", r"\btone\b"),
            "highpass_hz": _ctrl(r"^low\s*cut$", r"\bhigh\s*pass\b"),
            "lowpass_hz": _ctrl(r"^high\s*cut$", r"\blow\s*pass\b"),
            "mix": _ctrl(r"^mix$", r"\bmix\b"),
            "output_gain": _ctrl(r"^output$", r"^output\s*gain$", safe_range=(0.05, 0.95)),
        },
    ),
    "EchoBoy": _profile(
        "EchoBoy",
        category="fx",
        vendor="Soundtoys",
        aliases=("Soundtoys EchoBoy", "EchoBoy Jr"),
        controls={
            "mix": _ctrl(r"^mix$", r"\bmix\b"),
            "delay_time": _ctrl(r"^echo\s*time$", r"^time$"),
            "feedback": _ctrl(r"^feedback$", r"\bfeedback\b"),
            "saturation": _ctrl(r"^saturation$", r"\bsaturation\b"),
            "highpass_hz": _ctrl(r"^low\s*cut$", r"\blow\s*cut\b"),
            "lowpass_hz": _ctrl(r"^high\s*cut$", r"\bhigh\s*cut\b"),
            "stereo_width": _ctrl(r"^width$", r"\bstereo\s*width\b"),
            "pre_delay": _ctrl(r"^groove$", r"^feel$"),
            "output_gain": _ctrl(r"^output$", r"^output\s*gain$", safe_range=(0.05, 0.95)),
        },
    ),
    # ---------------- FL Studio Stock Synths (8) ----------------
    "3x Osc": _profile(
        "3x Osc",
        category="synth",
        vendor="Image-Line",
        aliases=("3xOsc", "3x_Osc"),
        controls={
            "osc1_level": _ctrl(r"^osc\s*1\s*-?\s*mix\s*level$", r"\bosc\s*1\s*(?:mix|level|vol)\b"),
            "osc2_level": _ctrl(r"^osc\s*2\s*-?\s*mix\s*level$", r"\bosc\s*2\s*(?:mix|level|vol)\b"),
            "sub_level": _ctrl(r"^osc\s*3\s*-?\s*mix\s*level$", r"\bosc\s*3\s*(?:mix|level|vol)\b"),
            "detune": _ctrl(r"^osc\s*1\s*-?\s*stereo\s*detune$", r"\bstereo\s*detune\b", r"^osc\s*2\s*-?\s*fine$"),
            "pitch_tune": _ctrl(r"^osc\s*1\s*-?\s*coarse$", r"\bosc\s*1\s*coarse\b"),
            "cutoff": _ctrl(r"^filter\s*cutoff$", r"^mod\s*x$", r"\bcutoff\b"),
            "resonance": _ctrl(r"^filter\s*resonance$", r"^mod\s*y$", r"\bresonance\b"),
            "stereo_width": _ctrl(r"^osc\s*1\s*-?\s*stereo\s*phase", r"\bphase\s*rand"),
        },
    ),
    "FLEX": _profile(
        "FLEX",
        category="synth",
        vendor="Image-Line",
        aliases=("FL FLEX",),
        controls={
            "cutoff": _ctrl(r"^master\s*filter\s*cutoff$", r"^filter\s*cutoff$", r"\bcutoff\b"),
            "resonance": _ctrl(r"^master\s*filter\s*resonance$", r"^filter\s*resonance$", r"\bresonance\b"),
            "filter_env_amount": _ctrl(r"^filter\s*env(?:elope)?\s*amount$", r"\bfilter\s*env\s*amt\b"),
            "env_attack": _ctrl(r"^volume\s*env(?:elope)?\s*attack$", r"^amp\s*attack$"),
            "env_decay": _ctrl(r"^volume\s*env(?:elope)?\s*decay$", r"^amp\s*decay$"),
            "env_sustain": _ctrl(r"^volume\s*env(?:elope)?\s*sustain$", r"^amp\s*sustain$"),
            "env_release": _ctrl(r"^volume\s*env(?:elope)?\s*release$", r"^amp\s*release$"),
            "mix": _ctrl(r"^reverb\s*mix$", r"^delay\s*mix$"),
            "wet": _ctrl(r"^reverb\s*wet$", r"^reverb\s*mix$"),
            "decay_time": _ctrl(r"^reverb\s*decay$", r"^reverb\s*size$"),
            "feedback": _ctrl(r"^delay\s*feedback$"),
            "delay_time": _ctrl(r"^delay\s*time$"),
            "ceiling": _ctrl(r"^limiter\s*(?:mix|ceiling)$"),
            "output_gain": _ctrl(r"^master\s*volume$", r"^output\s*volume$", safe_range=(0.05, 0.95)),
        },
    ),
    "Sytrus": _profile(
        "Sytrus",
        category="synth",
        vendor="Image-Line",
        aliases=(),
        controls={
            "cutoff": _ctrl(r"^filter\s*1\s*-?\s*cutoff$", r"^modulation\s*x$", r"\bfilter\s*1.*cutoff\b"),
            "resonance": _ctrl(r"^filter\s*1\s*-?\s*resonance$", r"^modulation\s*y$", r"\bfilter\s*1.*res\b"),
            "filter_drive": _ctrl(r"^filter\s*1\s*-?\s*drive$", r"\bfilter\s*1.*drive\b"),
            "filter_env_amount": _ctrl(r"^filter\s*1\s*-?\s*env", r"\bcutoff\s*env\b"),
            "env_attack": _ctrl(r"^volume\s*env\s*-?\s*attack$", r"^main\s*env\s*attack$"),
            "env_decay": _ctrl(r"^volume\s*env\s*-?\s*decay$", r"^main\s*env\s*decay$"),
            "env_sustain": _ctrl(r"^volume\s*env\s*-?\s*sustain$", r"^main\s*env\s*sustain$"),
            "env_release": _ctrl(r"^volume\s*env\s*-?\s*release$", r"^main\s*env\s*release$"),
            "osc1_level": _ctrl(r"^op(?:erator)?\s*1\s*-?\s*(?:vol|level)$"),
            "osc2_level": _ctrl(r"^op(?:erator)?\s*2\s*-?\s*(?:vol|level)$"),
            "unison_voices": _ctrl(r"^unison\s*-?\s*order$", r"\bunison\s*order\b"),
            "detune": _ctrl(r"^unison\s*-?\s*pitch$", r"\bunison\s*pitch\b"),
            "stereo_width": _ctrl(r"^unison\s*-?\s*panning$", r"\bunison\s*pan\b"),
            "pitch_tune": _ctrl(r"^main\s*pitch$", r"\bmain\s*pitch\b"),
            "glide": _ctrl(r"^porta(?:mento)?(?:\s*time)?$"),
            "mix": _ctrl(r"^fx\s*-?\s*reverb$", r"^reverb\s*(?:wet|mix)$"),
            "wet": _ctrl(r"^reverb\s*wet$", r"^delay\s*1\s*wet$"),
            "decay_time": _ctrl(r"^reverb\s*decay$"),
            "feedback": _ctrl(r"^delay\s*1?\s*feedback$"),
            "delay_time": _ctrl(r"^delay\s*1?\s*time$"),
            "output_gain": _ctrl(r"^main\s*volume$", r"^master\s*volume$", safe_range=(0.05, 0.95)),
        },
    ),
    "Harmor": _profile(
        "Harmor",
        category="synth",
        vendor="Image-Line",
        aliases=(),
        controls={
            "cutoff": _ctrl(r"^filter\s*1\s*frequency$", r"\bfilter\s*1\s*(?:freq|cutoff)\b"),
            "resonance": _ctrl(r"^filter\s*1\s*resonance$", r"\bfilter\s*1\s*res\b"),
            "env_attack": _ctrl(r"^volume\s*-?\s*attack$", r"^env\s*attack$"),
            "env_decay": _ctrl(r"^volume\s*-?\s*decay$", r"^env\s*decay$"),
            "env_sustain": _ctrl(r"^volume\s*-?\s*sustain$", r"^env\s*sustain$"),
            "env_release": _ctrl(r"^volume\s*-?\s*release$", r"^env\s*release$"),
            "sub_level": _ctrl(r"^sub-?harmonic\s*(?:1\s*)?(?:level|vol)?$", r"\bsub-?harmonic\b"),
            "unison_voices": _ctrl(r"^unison\s*order$"),
            "detune": _ctrl(r"^unison\s*pitch$"),
            "stereo_width": _ctrl(r"^unison\s*pan$", r"\bstereo\b"),
            "pitch_tune": _ctrl(r"^pitch$", r"^part\s*a\s*pitch$"),
            "glide": _ctrl(r"^portamento\s*time$", r"^porta$"),
            "drive": _ctrl(r"^distortion\s*amount$", r"\bdistortion\s*amount\b"),
            "mix": _ctrl(r"^distortion\s*mix$", r"^reverb\s*wet$"),
            "wet": _ctrl(r"^reverb\s*wet$"),
            "decay_time": _ctrl(r"^reverb\s*decay$"),
            "feedback": _ctrl(r"^delay\s*feedback$"),
            "delay_time": _ctrl(r"^delay\s*time$"),
            "output_gain": _ctrl(r"^master\s*volume$", r"^volume$", safe_range=(0.05, 0.95)),
        },
    ),
    "Harmless": _profile(
        "Harmless",
        category="synth",
        vendor="Image-Line",
        aliases=(),
        controls={
            "cutoff": _ctrl(r"^(?:filter\s*)?frequency$", r"\bfilter\s*freq\b", r"^cutoff$"),
            "resonance": _ctrl(r"^(?:filter\s*)?resonance$", r"\bresonance\b"),
            "filter_env_amount": _ctrl(r"^envelope\s*amount$", r"\bfilter\s*env\b"),
            "env_attack": _ctrl(r"^attack$", r"\bamp\s*attack\b"),
            "env_decay": _ctrl(r"^pluck$", r"^decay$"),
            "env_release": _ctrl(r"^release$", r"\bamp\s*release\b"),
            "sub_level": _ctrl(r"^sub-?harmonic$", r"\bsub\b"),
            "unison_voices": _ctrl(r"^unison\s*order$"),
            "detune": _ctrl(r"^unison\s*pitch$"),
            "stereo_width": _ctrl(r"^unison\s*pan$"),
            "glide": _ctrl(r"^porta(?:mento)?$"),
            "drive": _ctrl(r"^distortion\s*amount$", r"\bdistort"),
            "mix": _ctrl(r"^reverb(?:\s*amount)?$"),
            "wet": _ctrl(r"^delay(?:\s*amount)?$"),
            "feedback": _ctrl(r"^delay\s*feedback$"),
            "delay_time": _ctrl(r"^delay\s*time$"),
            "output_gain": _ctrl(r"^volume$", r"^master\s*volume$", safe_range=(0.05, 0.95)),
        },
    ),
    "GMS": _profile(
        "GMS",
        category="synth",
        vendor="Image-Line",
        aliases=("Groove Machine Synth",),
        controls={
            "cutoff": _ctrl(r"^(?:filter\s*)?cutoff$", r"\bcutoff\b"),
            "resonance": _ctrl(r"^(?:filter\s*)?resonance$", r"\bresonance\b"),
            "filter_env_amount": _ctrl(r"^filter\s*env(?:elope)?(?:\s*amt)?$", r"^env\s*amount$"),
            "env_attack": _ctrl(r"^(?:amp\s*)?attack$"),
            "env_decay": _ctrl(r"^(?:amp\s*)?decay$"),
            "env_sustain": _ctrl(r"^(?:amp\s*)?sustain$"),
            "env_release": _ctrl(r"^(?:amp\s*)?release$"),
            "osc1_level": _ctrl(r"^osc\s*1(?:\s*level)?$"),
            "osc2_level": _ctrl(r"^osc\s*2(?:\s*level)?$"),
            "noise_level": _ctrl(r"^noise(?:\s*level)?$"),
            "detune": _ctrl(r"^detune$", r"\bunison\s*detune\b"),
            "unison_voices": _ctrl(r"^voices$", r"\bunison\b"),
            "stereo_width": _ctrl(r"^stereo$", r"\bwidth\b"),
            "drive": _ctrl(r"^distortion$", r"\bdrive\b"),
            "mix": _ctrl(r"^reverb$", r"\bfx\s*mix\b"),
            "glide": _ctrl(r"^slide$", r"^glide$"),
            "output_gain": _ctrl(r"^output$", r"^gain$", safe_range=(0.05, 0.95)),
        },
    ),
    "Kepler": _profile(
        "Kepler",
        category="synth",
        vendor="Image-Line",
        aliases=("Kepler Exo",),
        controls={
            "cutoff": _ctrl(r"^vcf\s*freq(?:uency)?$", r"^filter\s*freq(?:uency)?$", r"\bcutoff\b"),
            "resonance": _ctrl(r"^vcf\s*res(?:onance)?$", r"^filter\s*res(?:onance)?$"),
            "filter_env_amount": _ctrl(r"^vcf\s*env$", r"\benv\s*mod\b"),
            "env_attack": _ctrl(r"^env\s*attack$", r"^attack$"),
            "env_decay": _ctrl(r"^env\s*decay$", r"^decay$"),
            "env_sustain": _ctrl(r"^env\s*sustain$", r"^sustain$"),
            "env_release": _ctrl(r"^env\s*release$", r"^release$"),
            "osc1_level": _ctrl(r"^dco\s*(?:saw|pulse|pwm)$"),
            "sub_level": _ctrl(r"^dco\s*sub$", r"\bsub\b"),
            "noise_level": _ctrl(r"^dco\s*noise$", r"\bnoise\b"),
            "highpass_hz": _ctrl(r"^hpf\s*freq(?:uency)?$", r"\bhigh\s*pass\b"),
            "stereo_width": _ctrl(r"^chorus(?:\s*mix)?$", r"\bstereo\b"),
            "pitch_tune": _ctrl(r"^tune$", r"^dco\s*tune$"),
            "glide": _ctrl(r"^porta(?:mento)?$", r"^glide$"),
            "output_gain": _ctrl(r"^vca\s*level$", r"^volume$", safe_range=(0.05, 0.95)),
        },
    ),
    "Transistor Bass": _profile(
        "Transistor Bass",
        category="synth",
        vendor="Image-Line",
        aliases=("TransistorBass",),
        controls={
            "cutoff": _ctrl(r"^cutoff$", r"\bcutoff\b"),
            "resonance": _ctrl(r"^resonance$", r"\bresonance\b"),
            "filter_env_amount": _ctrl(r"^env\s*mod$", r"\benvmod\b"),
            "env_decay": _ctrl(r"^decay$", r"\bdecay\b"),
            "drive": _ctrl(r"^distortion(?:\s*amount)?$", r"\bdrive\b"),
            "pitch_tune": _ctrl(r"^tuning$", r"^tune$"),
            "glide": _ctrl(r"^slide$", r"^glide$"),
            "mix": _ctrl(r"^reverb\s*mix$", r"^delay\s*mix$"),
            "output_gain": _ctrl(r"^volume$", r"^master\s*volume$", safe_range=(0.05, 0.95)),
        },
    ),
    # ---------------- FL Studio Stock FX (7) ----------------
    "Fruity Parametric EQ 2": _profile(
        "Fruity Parametric EQ 2",
        category="fx",
        vendor="Image-Line",
        aliases=("Parametric EQ 2", "PEQ2", "Fruity Parametric EQ2"),
        controls={
            "highpass_hz": _ctrl(r"^band\s*1\s*freq(?:uency)?$", r"\bhigh\s*pass\b"),
            "lowpass_hz": _ctrl(r"^band\s*7\s*freq(?:uency)?$", r"\blow\s*pass\b"),
            "cutoff": _ctrl(r"^band\s*4\s*freq(?:uency)?$", r"^band\s*5\s*freq(?:uency)?$"),
            "resonance": _ctrl(r"^band\s*4\s*(?:band)?width$", r"^band\s*1\s*(?:band)?width$"),
            "output_gain": _ctrl(r"^main\s*level$", r"^output\s*level$", safe_range=(0.05, 0.95)),
        },
    ),
    "Fruity Limiter": _profile(
        "Fruity Limiter",
        category="fx",
        vendor="Image-Line",
        aliases=(),
        controls={
            "threshold": _ctrl(r"^comp\s*threshold$", r"^threshold$"),
            "ratio": _ctrl(r"^comp\s*ratio$", r"^ratio$"),
            "attack_ms": _ctrl(r"^comp\s*attack(?:\s*time)?$", r"^limit(?:er)?\s*attack(?:\s*time)?$"),
            "release_ms": _ctrl(r"^comp\s*release(?:\s*time)?$", r"^limit(?:er)?\s*release(?:\s*time)?$"),
            "ceiling": _ctrl(r"^limit(?:er)?\s*ceiling$", r"^ceiling$"),
            "makeup_gain": _ctrl(r"^gain$", r"^comp\s*gain$"),
            "saturation": _ctrl(r"^saturation\s*threshold$", r"^sat$"),
            "output_gain": _ctrl(r"^output\s*gain$", safe_range=(0.05, 0.95)),
        },
    ),
    "Fruity Reeverb 2": _profile(
        "Fruity Reeverb 2",
        category="fx",
        vendor="Image-Line",
        aliases=("Fruity Reverb 2", "Reeverb 2", "Reverb 2"),
        controls={
            "wet": _ctrl(r"^wet\s*level$", r"^wet$"),
            "dry": _ctrl(r"^dry\s*level$", r"^dry$"),
            "decay_time": _ctrl(r"^decay$", r"^decay\s*time$"),
            "pre_delay": _ctrl(r"^pre\s*-?delay$", r"^predelay$"),
            "highpass_hz": _ctrl(r"^low\s*cut$", r"\blow\s*cut\b"),
            "lowpass_hz": _ctrl(r"^high\s*cut$", r"\bhigh\s*cut\b"),
            "stereo_width": _ctrl(r"^stereo\s*separation$", r"\bstereo\b", polarity=-1),
            "cutoff": _ctrl(r"^high\s*damping$", r"^damping$"),
        },
    ),
    "Fruity Delay 3": _profile(
        "Fruity Delay 3",
        category="fx",
        vendor="Image-Line",
        aliases=("Delay 3",),
        controls={
            "wet": _ctrl(r"^output\s*wet$", r"^wet\s*level$", r"^wet$"),
            "dry": _ctrl(r"^output\s*dry$", r"^dry\s*level$", r"^dry$"),
            "delay_time": _ctrl(r"^delay\s*time$", r"^time$"),
            "feedback": _ctrl(r"^feedback\s*level$", r"^feedback$"),
            "cutoff": _ctrl(r"^filter\s*cutoff$", r"^cutoff$"),
            "resonance": _ctrl(r"^filter\s*resonance$", r"^resonance$"),
            "saturation": _ctrl(r"^saturation$", r"^distortion\s*level$"),
            "stereo_width": _ctrl(r"^stereo\s*offset$", r"^spread$"),
            "output_gain": _ctrl(r"^output\s*level$", r"^level$", safe_range=(0.05, 0.95)),
        },
    ),
    "Fruity Compressor": _profile(
        "Fruity Compressor",
        category="fx",
        vendor="Image-Line",
        aliases=(),
        controls={
            "threshold": _ctrl(r"^threshold$"),
            "ratio": _ctrl(r"^ratio$"),
            "attack_ms": _ctrl(r"^attack$"),
            "release_ms": _ctrl(r"^release$"),
            "makeup_gain": _ctrl(r"^gain$"),
        },
    ),
    "Maximus": _profile(
        "Maximus",
        category="fx",
        vendor="Image-Line",
        aliases=(),
        controls={
            "drive": _ctrl(r"^master\s*pre\s*gain$", r"\bpre\s*gain\b"),
            "output_gain": _ctrl(r"^master\s*post\s*gain$", r"\bpost\s*gain\b", safe_range=(0.05, 0.95)),
            "ceiling": _ctrl(r"^master\s*ceiling$", r"\bceiling\b"),
            "attack_ms": _ctrl(r"^master\s*attack$"),
            "release_ms": _ctrl(r"^master\s*release$"),
            "mix": _ctrl(r"^master\s*lmh\s*mix$", r"\blmh\s*mix\b"),
            "saturation": _ctrl(r"^master\s*saturation\s*threshold$", r"\bsaturation\b"),
            "stereo_width": _ctrl(r"^master\s*stereo\s*separation$", r"\bstereo\s*sep", polarity=-1),
            "highpass_hz": _ctrl(r"^low\s*cut$"),
        },
    ),
    "Fruity Fast Dist": _profile(
        "Fruity Fast Dist",
        category="fx",
        vendor="Image-Line",
        aliases=("Fast Dist",),
        controls={
            "drive": _ctrl(r"^pre(?:amp)?$", r"\bpre\b"),
            "threshold": _ctrl(r"^threshold$", r"^thresh$"),
            "mix": _ctrl(r"^mix$"),
            "output_gain": _ctrl(r"^post$", r"^output$", safe_range=(0.05, 0.95)),
        },
    ),
}


# ---------------------------------------------------------------------------
# Plugin Name Normalization & Profile Lookup
# ---------------------------------------------------------------------------

_PLUGIN_SUFFIX_RE = re.compile(
    r"(?:\s*\((?:x64|x86|64\s*-?\s*bit|32\s*-?\s*bit|vst3?|au|aax)\)|[ _](?:x64|x86|vst3?|au))$",
    re.IGNORECASE,
)
_COMPACT_RE = re.compile(r"[^a-z0-9]+")
_PLUGIN_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_PLUGIN_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _strip_plugin_suffixes(name: str) -> str:
    cleaned = (name or "").strip()
    while True:
        stripped = _PLUGIN_SUFFIX_RE.sub("", cleaned).strip()
        if stripped == cleaned:
            break
        cleaned = stripped
    return cleaned


def _compact_plugin_key(name: str) -> str:
    return _COMPACT_RE.sub("", _strip_plugin_suffixes(name).casefold())


def _plugin_tokens(name: str, *, split_camel: bool = False) -> tuple[str, ...]:
    cleaned = _strip_plugin_suffixes(name)
    if split_camel:
        cleaned = _PLUGIN_CAMEL_RE.sub(r"\1 \2", cleaned)
    return tuple(_PLUGIN_TOKEN_RE.findall(cleaned.casefold()))


def _contains_token_seq(haystack: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    n = len(needle)
    if n == 0 or n > len(haystack):
        return False
    return any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


_PROFILE_LOOKUP: dict[str, str] = {}
_PROFILE_TOKEN_PATTERNS_RAW: list[tuple[tuple[str, ...], str]] = []
_PROFILE_CAMEL_PATTERNS_RAW: list[tuple[tuple[str, ...], str]] = []
_SEEN_TOKEN_PATS: set[tuple[tuple[str, ...], str]] = set()
_SEEN_CAMEL_PATS: set[tuple[tuple[str, ...], str]] = set()

for _pname, _pdef in PLUGIN_PROFILES.items():
    for _raw_alias in (_pname, *_pdef["aliases"]):
        _PROFILE_LOOKUP[_compact_plugin_key(_raw_alias)] = _pname
        _toks = _plugin_tokens(_raw_alias, split_camel=False)
        if _toks and (len(_toks) >= 2 or len(_toks[0]) >= 3):
            _entry = (_toks, _pname)
            if _entry not in _SEEN_TOKEN_PATS:
                _SEEN_TOKEN_PATS.add(_entry)
                _PROFILE_TOKEN_PATTERNS_RAW.append(_entry)
        _ctoks = _plugin_tokens(_raw_alias, split_camel=True)
        if len(_ctoks) >= 2:
            _centry = (_ctoks, _pname)
            if _centry not in _SEEN_CAMEL_PATS:
                _SEEN_CAMEL_PATS.add(_centry)
                _PROFILE_CAMEL_PATTERNS_RAW.append(_centry)

_PROFILE_TOKEN_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = tuple(
    sorted(
        _PROFILE_TOKEN_PATTERNS_RAW,
        key=lambda item: (len(item[0]), sum(len(t) for t in item[0])),
        reverse=True,
    )
)
_PROFILE_CAMEL_PATTERNS: tuple[tuple[tuple[str, ...], str], ...] = tuple(
    sorted(
        _PROFILE_CAMEL_PATTERNS_RAW,
        key=lambda item: (len(item[0]), sum(len(t) for t in item[0])),
        reverse=True,
    )
)


def get_plugin_profile(plugin_name: str) -> dict[str, Any] | None:
    """Resolve a plugin display name to its curated profile dict, or `None` if unknown."""
    key = _compact_plugin_key(plugin_name)
    if not key:
        return None
    canonical = _PROFILE_LOOKUP.get(key)
    if canonical is not None:
        return PLUGIN_PROFILES[canonical]
    # Word/token-boundary fallback for versioned vendor wrappers (e.g. "Xfer Records - Serum v1.36"),
    # avoiding unanchored substring collisions like "Reflex"/"FlexVerb"/"TapeFlex" -> FLEX,
    # "Revitalizer" -> Vital, or "SubMassive" -> Massive X.
    raw_toks = _plugin_tokens(plugin_name, split_camel=False)
    for alias_toks, canon in _PROFILE_TOKEN_PATTERNS:
        if _contains_token_seq(raw_toks, alias_toks):
            return PLUGIN_PROFILES[canon]
    # CamelCase-split fallback strictly for multi-token vendor+plugin aliases (e.g. "XferSerum v1.3").
    camel_toks = _plugin_tokens(plugin_name, split_camel=True)
    if camel_toks != raw_toks:
        for alias_toks, canon in _PROFILE_CAMEL_PATTERNS:
            if _contains_token_seq(camel_toks, alias_toks):
                return PLUGIN_PROFILES[canon]
    return None


# ---------------------------------------------------------------------------
# Wrapper Noise Filtering
# ---------------------------------------------------------------------------

_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*$"),
    re.compile(r"^(?:midi\s*)?cc\s*#?\s*\d+\b", re.IGNORECASE),
    re.compile(r"^(?:channel|poly(?:phonic)?)\s*(?:aftertouch|pressure)\b", re.IGNORECASE),
    re.compile(r"^aftertouch$", re.IGNORECASE),
    re.compile(r"^(?:midi\s*)?pitch\s*bend(?:\s*range)?$", re.IGNORECASE),
    re.compile(r"^(?:param(?:eter)?|ctrl|control|unused|reserved)\s*#?\s*\d+$", re.IGNORECASE),
    re.compile(r"^(?:unused|reserved|empty|not\s*assigned|none|n/?a|-+|_+|<unused>)$", re.IGNORECASE),
)


def is_noise_parameter(name: str) -> bool:
    """Return True when a VST parameter name is unmapped/MIDI wrapper noise."""
    cleaned = (name or "").strip()
    if not cleaned:
        return True
    return any(rx.match(cleaned) for rx in _NOISE_PATTERNS)


# ---------------------------------------------------------------------------
# Fuzzy Auto-Matcher Rules for Unknown VSTs (confidence 0.60..0.90)
# ---------------------------------------------------------------------------
# Each entry: (semantic_key, [(regex, confidence), ...], exclude_regexes, token_keywords)

_FUZZY_SPECS: tuple[tuple[str, tuple[tuple[str, float], ...], tuple[str, ...], tuple[str, ...]], ...] = (
    ("cutoff", (
        (r"\b(?:filter\s*1?|flt\s*1?|vcf|lp)\s*(?:cutoff|freq(?:uency)?)\b", 0.89),
        (r"\bcutoff\b", 0.84),
        (r"\bfilter\s*freq\b", 0.80),
        (r"\btone\b", 0.66),
    ), (r"\blfo\b", r"\bmod\b", r"\benv\b", r"\bkey\b", r"\bvel\b", r"\bfilter\s*[23]\b", r"\bhigh\s*pass\b", r"\blow\s*cut\b", r"\bhigh\s*cut\b"), ("cutoff", "filter", "freq")),
    ("resonance", (
        (r"\b(?:filter\s*1?|flt\s*1?|vcf)\s*(?:res(?:o|onance)?|q)\b", 0.89),
        (r"\bresonance\b", 0.84),
        (r"\breso\b", 0.80),
        (r"\bfilter\s*q\b", 0.76),
    ), (r"\blfo\b", r"\bmod\b", r"\bfilter\s*[23]\b"), ("resonance", "reso", "emphasis")),
    ("filter_drive", (
        (r"\b(?:filter\s*1?|flt\s*1?|vcf)\s*(?:drive|sat(?:uration)?|fat|overload)\b", 0.88),
        (r"\bfilter\s*gain\b", 0.74),
    ), (r"\bfilter\s*[23]\b",), ("filter", "drive")),
    ("filter_env_amount", (
        (r"\b(?:filter|flt|vcf|cutoff)\s*(?:env(?:elope)?|mod)\s*(?:amt|amount|depth)?\b", 0.88),
        (r"\benv\s*(?:mod|to\s*cutoff|amount|depth)\b", 0.78),
    ), (r"\blfo\b", r"\battack\b", r"\bdecay\b", r"\bsustain\b", r"\brelease\b"), ("filter", "env", "amount")),
    ("env_attack", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|vca|main)\s*(?:env\s*)?(?:atk|attack)\b", 0.89),
        (r"^attack(?:\s*time)?$", 0.78),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b", r"\blfo\b", r"\bmod\b", r"\bcomp(?:ressor)?\b", r"\blimit"), ("amp", "env", "attack")),
    ("env_decay", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|vca|main)\s*(?:env\s*)?(?:dec|decay)\b", 0.89),
        (r"^decay(?:\s*time)?$", 0.74),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b", r"\breverb\b", r"\brev\b", r"\bplate\b", r"\broom\b"), ("amp", "env", "decay")),
    ("env_sustain", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|vca|main)\s*(?:env\s*)?(?:sus|sustain)\b", 0.89),
        (r"\bsustain(?:\s*level)?\b", 0.80),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b"), ("sustain",)),
    ("env_release", (
        (r"\b(?:amp|vol(?:ume)?|env\s*1|vca|main)\s*(?:env\s*)?(?:rel|release)\b", 0.89),
        (r"^release(?:\s*time)?$", 0.78),
    ), (r"\bfilter\b", r"\bflt\b", r"\benv\s*[234]\b", r"\bcomp(?:ressor)?\b", r"\blimit"), ("amp", "env", "release")),
    ("osc1_level", (
        (r"\b(?:osc(?:illator)?|engine|vco|op(?:erator)?)\s*[a1]\s*(?:level|vol(?:ume)?|gain|mix)\b", 0.88),
    ), (r"\bsub\b", r"\bnoise\b"), ("osc1", "osc", "level")),
    ("osc2_level", (
        (r"\b(?:osc(?:illator)?|engine|vco|op(?:erator)?)\s*[b2]\s*(?:level|vol(?:ume)?|gain|mix)\b", 0.88),
    ), (r"\bsub\b", r"\bnoise\b"), ("osc2", "level")),
    ("sub_level", (
        (r"\bsub\s*(?:osc(?:illator)?|harmonic)?\s*(?:level|vol(?:ume)?|gain|mix)\b", 0.88),
        (r"\bsub\s*osc\b", 0.76),
    ), (r"\bpan\b", r"\boct\b", r"\btune\b"), ("sub", "level")),
    ("noise_level", (
        (r"\bnoise\s*(?:1\s*)?(?:level|vol(?:ume)?|gain|mix)\b", 0.88),
        (r"^noise$", 0.72),
    ), (r"\bgate\b", r"\bcolor\b", r"\bpitch\b", r"\bpan\b"), ("noise", "level")),
    ("detune", (
        (r"\b(?:osc\s*[a1]?|unison)\s*detune\b", 0.88),
        (r"\bdetune\b", 0.82),
    ), (r"\blfo\b", r"\bdelay\b"), ("detune",)),
    ("unison_voices", (
        (r"\b(?:osc\s*[a1]?\s*)?unison\s*(?:voices|order|count)\b", 0.88),
        (r"\bunison\b", 0.72),
    ), (r"\bdetune\b", r"\bblend\b", r"\bpan\b", r"\bphase\b", r"\bspread\b"), ("unison", "voices")),
    ("pitch_tune", (
        (r"\b(?:master|main|osc\s*[a1]?)\s*(?:coarse|semi(?:tone)?|transpose|pitch|tune)\b", 0.86),
        (r"\b(?:coarse\s*pitch|transpose|tuning)\b", 0.80),
    ), (r"\benv\b", r"\blfo\b", r"\bglide\b", r"\bbend\b", r"\bunison\b"), ("pitch", "tune", "transpose")),
    ("glide", (
        (r"\b(?:porta(?:mento)?|glide)\s*(?:time|speed|rate)?\b", 0.88),
        (r"\bslide\s*time\b", 0.76),
    ), (r"\bmode\b", r"\bon\b", r"\bmono\b", r"\blegato\b"), ("glide", "portamento")),
    ("drive", (
        (r"\b(?:dist(?:ortion)?|overdrive|tube|tape|preamp)\s*(?:drive|amt|amount|gain|level)\b", 0.88),
        (r"\bdrive\b", 0.82),
        (r"\boverdrive\b", 0.78),
    ), (r"\bfilter\b", r"\bflt\b", r"\btype\b", r"\bmode\b"), ("drive", "overdrive", "distortion")),
    ("saturation", (
        (r"\bsat(?:uration)?(?:\s*(?:amt|amount|level|threshold|drive))?\b", 0.88),
        (r"\b(?:warmth|grit|crunch|punish)\b", 0.72),
    ), (r"\btype\b", r"\bmode\b"), ("saturation", "warmth")),
    ("mix", (
        (r"\b(?:dry\s*/?\s*wet|wet\s*/?\s*dry)\b", 0.88),
        (r"^(?:global\s*|master\s*|fx\s*)?mix$", 0.86),
        (r"\b(?:reverb|delay|chorus|dist(?:ortion)?)\s*mix\b", 0.78),
    ), (r"\bosc\b", r"\bsub\b", r"\bnoise\b"), ("mix", "dry/wet")),
    ("wet", (
        (r"\bwet\s*(?:level|gain|signal|mix)?\b", 0.86),
        (r"\b(?:reverb|delay)\s*wet\b", 0.82),
    ), (r"\bdry\b", r"\binput\b"), ("wet",)),
    ("dry", (
        (r"\bdry\s*(?:level|gain|signal)?\b", 0.86),
    ), (r"\bwet\b",), ("dry",)),
    ("decay_time", (
        (r"\b(?:reverb|rev|plate|room|hall|tail)\s*(?:decay|time|size)\b", 0.88),
        (r"\bdecay\s*time\b", 0.82),
    ), (r"\benv\b", r"\bamp\b", r"\bfilter\b"), ("reverb", "decay", "tail")),
    ("pre_delay", (
        (r"\bpre\s*-?\s*delay(?:\s*time)?\b", 0.89),
    ), (), ("predelay",)),
    ("feedback", (
        (r"\b(?:delay|echo)?\s*feedback(?:\s*level)?\b", 0.88),
        (r"\bregen(?:eration)?\b", 0.74),
    ), (r"\bfilter\b", r"\bvcf\b"), ("feedback", "regen")),
    ("delay_time", (
        (r"\b(?:delay|echo)\s*time(?:\s*l)?\b", 0.88),
    ), (r"\bpre\b", r"\bfeedback\b"), ("delay", "time")),
    ("threshold", (
        (r"\b(?:comp(?:ressor)?|limit(?:er)?|dyn(?:amics)?)?\s*thresh(?:old)?\b", 0.88),
    ), (r"\bgate\b", r"\bsat(?:uration)?\b"), ("threshold", "thresh")),
    ("ratio", (
        (r"\b(?:comp(?:ressor)?)?\s*ratio\b", 0.88),
    ), (r"\bpitch\b", r"\bop\b", r"\bfm\b"), ("ratio",)),
    ("attack_ms", (
        (r"\b(?:comp(?:ressor)?|limit(?:er)?|dyn(?:amics)?)\s*attack(?:\s*(?:time|ms))?\b", 0.89),
        (r"\battack\s*\(?\s*ms\s*\)?\b", 0.84),
    ), (r"\benv\b", r"\bamp\b", r"\bfilter\b"), ("compressor", "attack", "ms")),
    ("release_ms", (
        (r"\b(?:comp(?:ressor)?|limit(?:er)?|dyn(?:amics)?)\s*release(?:\s*(?:time|ms))?\b", 0.89),
        (r"\brelease\s*\(?\s*ms\s*\)?\b", 0.84),
    ), (r"\benv\b", r"\bamp\b", r"\bfilter\b"), ("compressor", "release", "ms")),
    ("makeup_gain", (
        (r"\bmake\s*-?\s*up(?:\s*gain)?\b", 0.89),
        (r"\bcomp(?:ressor)?\s*gain\b", 0.82),
    ), (r"\bauto\b",), ("makeup", "gain")),
    ("ceiling", (
        (r"\b(?:limit(?:er)?|output|master)?\s*ceiling\b", 0.89),
        (r"\bout\s*ceil(?:ing)?\b", 0.84),
    ), (), ("ceiling",)),
    ("highpass_hz", (
        (r"\b(?:high\s*-?\s*pass|hp(?:f)?|low\s*-?\s*cut)\s*(?:freq(?:uency)?|hz|cutoff)?\b", 0.88),
    ), (r"\bslope\b", r"\bmode\b", r"\bon\b", r"\benable\b", r"\bq\b"), ("highpass", "hpf", "lowcut")),
    ("lowpass_hz", (
        (r"\b(?:low\s*-?\s*pass|lp(?:f)?|high\s*-?\s*cut)\s*(?:freq(?:uency)?|hz|cutoff)?\b", 0.88),
    ), (r"\bslope\b", r"\bmode\b", r"\bon\b", r"\benable\b", r"\bq\b"), ("lowpass", "lpf", "highcut")),
    ("stereo_width", (
        (r"\b(?:stereo\s*)?(?:width|separation|spread|dimension|imager)\b", 0.88),
    ), (r"\bdetune\b", r"\bband\b", r"\bfilter\b", r"\beq\b"), ("stereo", "width", "separation")),
    ("output_gain", (
        (r"\b(?:master|main|output|out|post)\s*(?:vol(?:ume)?|gain|level)\b", 0.88),
        (r"^(?:output|volume|level)$", 0.72),
    ), (r"\bosc\b", r"\bsub\b", r"\bnoise\b", r"\breverb\b", r"\bdelay\b", r"\bfx\b", r"\bwet\b", r"\bdry\b"), ("output", "master", "volume")),
)


_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_param_label(name: str) -> str:
    spaced = _CAMEL_SPLIT_RE.sub(" ", name.strip())
    spaced = spaced.replace("_", " ")
    return re.sub(r"\s+", " ", spaced).strip().casefold()


def _tokenize_param(name: str) -> set[str]:
    return set(_TOKEN_RE.findall(_normalize_param_label(name)))


def map_plugin_parameters(
    plugin_name: str,
    params: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Filter wrapper noise and map a plugin's raw parameters into canonical semantic controls.

    1. Filters out unmapped VST wrapper noise (`MIDI CC #0..127`, aftertouch, pitch bend,
       blank names, `Param N` placeholders).
    2. Applies curated `PLUGIN_PROFILES` matchers first (confidence `0.95..1.00`).
    3. Applies fuzzy synonym/token scoring for unmapped controls or unknown 3rd-party VSTs
       (confidence `0.60..0.90`).
    4. Resolves candidate assignments globally by descending confidence so every mapped
       semantic control gets a unique parameter index with zero index collisions.
    """
    profile = get_plugin_profile(plugin_name)
    profile_name = profile["canonical_name"] if profile is not None else None

    total_params = len(params)
    filtered_noise = 0
    useful: list[dict[str, Any]] = []

    for raw in params:
        raw_idx = raw.get("idx", raw.get("index"))
        if raw_idx is None or isinstance(raw_idx, bool):
            filtered_noise += 1
            continue
        pname = str(raw.get("name") or "").strip()
        if is_noise_parameter(pname):
            filtered_noise += 1
            continue
        raw_val = raw.get("value", 0.0)
        try:
            val = float(raw_val)
            if not math.isfinite(val):
                val = 0.0
        except (TypeError, ValueError):
            val = 0.0
        display = str(raw.get("display", raw.get("value_string", "")) or "")
        useful.append({
            "index": int(raw_idx),
            "name": pname,
            "norm": _normalize_param_label(pname),
            "tokens": _tokenize_param(pname),
            "value": val,
            "display": display,
        })

    # Collect candidate edges: (confidence, is_profile, -len(name), -index, semantic_key, param_dict)
    candidates: list[tuple[float, int, int, int, str, dict[str, Any]]] = []

    # Pass 1: Curated profile matchers (confidence 0.95..1.00)
    if profile is not None:
        prof_controls: dict[str, dict[str, Any]] = profile["controls"]
        for sem_key, spec in prof_controls.items():
            if sem_key not in SEMANTIC_CONTROLS:
                continue
            patterns: tuple[str, ...] = spec["patterns"]
            excludes: tuple[str, ...] = spec.get("exclude", ())
            for p in useful:
                norm = p["norm"]
                if excludes and any(re.search(ex, norm, re.IGNORECASE) for ex in excludes):
                    continue
                for rank, pat in enumerate(patterns):
                    if re.search(pat, norm, re.IGNORECASE):
                        # Top pattern -> 1.00, secondary -> 0.98, tertiary -> 0.96, etc. (>= 0.95)
                        conf = max(0.95, round(1.0 - 0.02 * rank, 4))
                        candidates.append((conf, 1, -len(p["name"]), -p["index"], sem_key, p))
                        break

    # Pass 2: Fuzzy synonym/token auto-matcher (confidence 0.60..0.90)
    for sem_key, inc_rules, exc_rules, keywords in _FUZZY_SPECS:
        kw_set = set(keywords)
        for p in useful:
            norm = p["norm"]
            if exc_rules and any(re.search(ex, norm, re.IGNORECASE) for ex in exc_rules):
                continue
            best_conf = 0.0
            for pat, conf in inc_rules:
                if re.search(pat, norm, re.IGNORECASE):
                    if conf > best_conf:
                        best_conf = conf
            if best_conf == 0.0 and len(kw_set) >= 2:
                overlap = len(kw_set & p["tokens"])
                if overlap >= 2:
                    ratio = overlap / len(kw_set)
                    best_conf = round(0.60 + 0.20 * ratio, 4)
            if best_conf >= 0.60:
                best_conf = min(0.90, best_conf)
                candidates.append((best_conf, 0, -len(p["name"]), -p["index"], sem_key, p))

    # Global maximum-confidence greedy assignment preventing duplicate parameter indices
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)

    assigned_controls: dict[str, dict[str, Any]] = {}
    used_indices: set[int] = set()

    for conf, is_prof, _neg_len, _neg_idx, sem_key, p in candidates:
        if sem_key in assigned_controls or p["index"] in used_indices:
            continue
        used_indices.add(p["index"])
        ctrl_polarity = int(SEMANTIC_CONTROLS.get(sem_key, {}).get("polarity", 1))
        if is_prof and profile is not None:
            prof_spec = (profile.get("controls") or {}).get(sem_key)
            if prof_spec and "polarity" in prof_spec:
                ctrl_polarity = int(prof_spec["polarity"])
        if sem_key == "stereo_width" and "stereo separation" in p["norm"]:
            ctrl_polarity = -1
        assigned_controls[sem_key] = {
            "index": p["index"],
            "name": p["name"],
            "value": round(p["value"], 6),
            "display": p["display"],
            "confidence": round(conf, 4),
            "polarity": ctrl_polarity,
        }

    return {
        "plugin": str(plugin_name or "").strip(),
        "profile": profile_name,
        "profile_matched": profile is not None,
        "total_params": total_params,
        "filtered_noise_params": filtered_noise,
        "controls": assigned_controls,
        "unmapped_useful_count": max(0, len(useful) - len(assigned_controls)),
    }


# ---------------------------------------------------------------------------
# Musical Sound-Design Macros (12 canonical intents + aliases)
# ---------------------------------------------------------------------------
# mode="relative": target = clamp(current + delta * intensity, safe_lo, safe_hi)
# mode="toward":   target = clamp(current + (goal - current) * intensity, safe_lo, safe_hi)

SOUND_MACROS: dict[str, dict[str, Any]] = {
    "brighter": {
        "mode": "relative",
        "description": "Open cutoff and low-pass frequencies with subtle resonance and harmonic lift.",
        "deltas": {
            "cutoff": +0.28,
            "lowpass_hz": +0.25,
            "resonance": +0.06,
            "drive": +0.08,
            "saturation": +0.06,
        },
    },
    "darker": {
        "mode": "relative",
        "description": "Roll off high frequencies, soften resonance, and tame top-end noise and drive.",
        "deltas": {
            "cutoff": -0.30,
            "lowpass_hz": -0.28,
            "resonance": -0.08,
            "noise_level": -0.20,
            "drive": -0.08,
        },
    },
    "pluck": {
        "mode": "toward",
        "description": "Shape fast attack, snappy short decay, low sustain, short release, and filter transient bite.",
        "targets": {
            "env_attack": 0.02,
            "env_decay": 0.25,
            "env_sustain": 0.10,
            "env_release": 0.16,
            "filter_env_amount": 0.75,
            "cutoff": 0.48,
            "resonance": 0.26,
        },
    },
    "pad_swell": {
        "mode": "toward",
        "description": "Create a slow blooming attack, full sustain, long release, wide detuned space, and warm tone.",
        "targets": {
            "env_attack": 0.62,
            "env_decay": 0.68,
            "env_sustain": 0.88,
            "env_release": 0.76,
            "cutoff": 0.42,
            "detune": 0.55,
            "stereo_width": 0.82,
            "mix": 0.48,
            "wet": 0.50,
            "decay_time": 0.68,
        },
    },
    "punchier": {
        "mode": "relative",
        "description": "Tighten envelope/compressor attack, boost transient filter snap and saturation, and trim mud.",
        "deltas": {
            "env_attack": -0.22,
            "attack_ms": -0.18,
            "filter_env_amount": +0.22,
            "drive": +0.16,
            "saturation": +0.14,
            "ratio": +0.16,
            "threshold": -0.14,
            "makeup_gain": +0.10,
            "wet": -0.12,
        },
    },
    "warmer": {
        "mode": "relative",
        "description": "Add gentle harmonic saturation/drive, mellow harsh highs, and slight analog detune.",
        "deltas": {
            "cutoff": -0.14,
            "lowpass_hz": -0.12,
            "resonance": -0.08,
            "saturation": +0.22,
            "drive": +0.16,
            "filter_drive": +0.18,
            "detune": +0.08,
            "highpass_hz": -0.10,
        },
    },
    "wider": {
        "mode": "relative",
        "description": "Expand stereo field via width, subtle unison detune, and spacious wet ambience.",
        "deltas": {
            "stereo_width": +0.32,
            "detune": +0.16,
            "unison_voices": +0.18,
            "mix": +0.10,
            "wet": +0.10,
        },
    },
    "narrower": {
        "mode": "relative",
        "description": "Focus stereo image toward center, reduce detune spread, and pull back ambience.",
        "deltas": {
            "stereo_width": -0.35,
            "detune": -0.20,
            "mix": -0.12,
            "wet": -0.12,
        },
    },
    "wetter": {
        "mode": "relative",
        "description": "Increase effect mix/wet level, lengthen decay/feedback, and add spacious pre-delay.",
        "deltas": {
            "mix": +0.30,
            "wet": +0.30,
            "dry": -0.10,
            "decay_time": +0.22,
            "feedback": +0.20,
            "pre_delay": +0.10,
        },
    },
    "drier": {
        "mode": "relative",
        "description": "Pull back effect mix/wet level, shorten decay and feedback, and bring dry signal forward.",
        "deltas": {
            "mix": -0.32,
            "wet": -0.32,
            "dry": +0.15,
            "decay_time": -0.22,
            "feedback": -0.22,
        },
    },
    "tighter_bass": {
        "mode": "relative",
        "description": "Center low-end mono focus, tighten tail/release, reduce reverb wash, and reinforce sub weight.",
        "deltas": {
            "sub_level": +0.24,
            "stereo_width": -0.35,
            "env_release": -0.24,
            "env_decay": -0.14,
            "mix": -0.25,
            "wet": -0.28,
            "detune": -0.18,
            "cutoff": -0.10,
            "drive": +0.12,
        },
    },
    "snappier": {
        "mode": "relative",
        "description": "Shorten attack/decay/release envelopes and boost filter envelope bite for crisp transients.",
        "deltas": {
            "env_attack": -0.26,
            "env_decay": -0.20,
            "env_release": -0.22,
            "attack_ms": -0.22,
            "release_ms": -0.18,
            "filter_env_amount": +0.26,
            "wet": -0.14,
            "mix": -0.12,
        },
    },
}

MACRO_ALIASES: dict[str, str] = {
    "sub_heavy": "tighter_bass",
    "tight_bass": "tighter_bass",
    "sub": "tighter_bass",
    "bright": "brighter",
    "dark": "darker",
    "plucky": "pluck",
    "pad": "pad_swell",
    "swell": "pad_swell",
    "punchy": "punchier",
    "warm": "warmer",
    "wide": "wider",
    "narrow": "narrower",
    "mono": "narrower",
    "wet": "wetter",
    "dry": "drier",
    "snappy": "snappier",
}


def resolve_macro_name(macro: str) -> str:
    """Resolve a macro name or alias into its canonical key in `SOUND_MACROS`."""
    norm = re.sub(r"[\s\-]+", "_", (macro or "").strip().casefold()).strip("_")
    if norm in SOUND_MACROS:
        return norm
    if norm in MACRO_ALIASES:
        return MACRO_ALIASES[norm]
    valid = ", ".join(sorted(SOUND_MACROS))
    raise ValueError(f"Unknown sound macro {macro!r}. Choose from: {valid}")


_DISPLAY_RATIO_RE = re.compile(r"^(\d+(?:\.\d*)?|\.\d+)\s*:\s*(\d+(?:\.\d*)?|\.\d+)$")
_DISPLAY_AMOUNT_RE = re.compile(r"^([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*([a-z%]*)$")
_RECOGNIZED_DISPLAY_UNITS: frozenset[str] = frozenset({
    "",
    "hz", "khz",
    "ms", "s", "sec", "secs", "seconds",
    "db", "dbfs",
    "%",
    "st", "semitone", "semitones", "cent", "cents", "ct",
    "ratio", "x",
    "bpm", "voices",
})


def _validate_display_target(ctrl_key: str, text: str) -> str:
    """Validate a real-unit display string (finite number + recognized unit or A:B ratio)."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError(f"Control {ctrl_key!r} display value cannot be empty")
    norm = cleaned.lower().replace("−", "-").replace(",", ".")
    rm = _DISPLAY_RATIO_RE.fullmatch(norm)
    if rm is not None:
        left = float(rm.group(1))
        right = float(rm.group(2))
        if not (math.isfinite(left) and math.isfinite(right)) or right == 0.0:
            raise ValueError(
                f"Control {ctrl_key!r} ratio target {cleaned!r} must have a finite non-zero denominator"
            )
        return cleaned
    am = _DISPLAY_AMOUNT_RE.fullmatch(norm)
    if am is None:
        raise ValueError(
            f"Control {ctrl_key!r} display target {cleaned!r} must be a finite number with an optional "
            "recognized unit (e.g. '80 Hz', '2.4 s', '-6 dB', '35%') or A:B ratio (e.g. '4:1')"
        )
    num = float(am.group(1))
    unit = am.group(2)
    if not math.isfinite(num):
        raise ValueError(f"Control {ctrl_key!r} display target {cleaned!r} must be finite")
    if unit not in _RECOGNIZED_DISPLAY_UNITS:
        raise ValueError(
            f"Control {ctrl_key!r} has unrecognized unit {unit!r} in display target {cleaned!r}"
        )
    return cleaned


def _control_bounds(
    profile: dict[str, Any] | None,
    ctrl_key: str,
    control_info: Mapping[str, Any] | None = None,
) -> tuple[int, float, float]:
    """Return `(polarity, safe_lo, safe_hi)` for a semantic control."""
    base = SEMANTIC_CONTROLS.get(ctrl_key, {})
    polarity = int(base.get("polarity", 1))
    lo, hi = base.get("safe_range", (0.0, 1.0))
    if profile is not None:
        prof_ctrl = (profile.get("controls") or {}).get(ctrl_key)
        if prof_ctrl:
            polarity = int(prof_ctrl.get("polarity", polarity))
            if "safe_range" in prof_ctrl:
                lo, hi = prof_ctrl["safe_range"]
    if control_info is not None:
        raw_pol = control_info.get("polarity")
        if isinstance(raw_pol, int) and not isinstance(raw_pol, bool) and raw_pol in (-1, 1):
            polarity = raw_pol
        elif ctrl_key == "stereo_width" and "stereo separation" in _normalize_param_label(str(control_info.get("name") or "")):
            polarity = -1
    return polarity, max(0.0, float(lo)), min(1.0, float(hi))


def plan_sound_shape(
    semantic_map: Mapping[str, Any],
    *,
    controls: Mapping[str, float | int | str] | None = None,
    macro: str | None = None,
    intensity: float = 0.5,
) -> dict[str, Any]:
    """Compute bounded parameter changes from a semantic `macro` and/or explicit `controls`.

    - `intensity` is clamped to `0.0..1.0` and scales relative macro deltas / toward-goal steps
      from each control's current normalized value.
    - Explicit `controls` accept normalized `float` (`0.0..1.0`, clamped, `mode="normalized"`)
      or real-unit display strings (e.g. `"80 Hz"`, `"2.4 s"`, `"-6 dB"`, `mode="display"`),
      and take precedence over any macro delta targeting the same control.
    - Reports explicit `changes`, `skipped_controls` (valid semantic keys not mapped on this
      plugin), and `unknown_controls` (keys not in `SEMANTIC_CONTROLS`).
    """
    if isinstance(intensity, bool) or not isinstance(intensity, (int, float)) or not math.isfinite(float(intensity)):
        raise ValueError(f"intensity must be a finite number between 0.0 and 1.0, got {intensity!r}")
    eff_intensity = max(0.0, min(1.0, float(intensity)))

    if not macro and not controls:
        raise ValueError("Provide `macro` and/or `controls` to shape sound")

    mapped_controls: Mapping[str, Mapping[str, Any]] = semantic_map.get("controls") or {}
    profile_name = semantic_map.get("profile")
    profile = PLUGIN_PROFILES.get(str(profile_name)) if profile_name else None

    planned_by_control: dict[str, dict[str, Any]] = {}
    skipped: set[str] = set()
    unknown: set[str] = set()

    canonical_macro: str | None = None
    if macro is not None and str(macro).strip():
        canonical_macro = resolve_macro_name(str(macro))
        recipe = SOUND_MACROS[canonical_macro]
        mode = recipe["mode"]
        entries: dict[str, float] = recipe["deltas"] if mode == "relative" else recipe["targets"]

        for ctrl_key, raw_spec in entries.items():
            if ctrl_key not in mapped_controls:
                skipped.add(ctrl_key)
                continue
            info = mapped_controls[ctrl_key]
            cur = max(0.0, min(1.0, float(info.get("value", 0.0))))
            polarity, lo, hi = _control_bounds(profile, ctrl_key, info)
            if mode == "relative":
                raw_target = cur + float(raw_spec) * polarity * eff_intensity
            else:
                goal = float(raw_spec)
                if polarity < 0:
                    goal = 1.0 - goal
                raw_target = cur + (goal - cur) * eff_intensity
            clamped_target = max(lo, min(hi, raw_target))
            was_clamped = not math.isclose(clamped_target, raw_target, abs_tol=1e-9)
            if abs(clamped_target - cur) < 1e-4:
                continue
            planned_by_control[ctrl_key] = {
                "control": ctrl_key,
                "index": int(info["index"]),
                "name": str(info["name"]),
                "mode": "normalized",
                "before": round(cur, 6),
                "before_display": str(info.get("display", "") or ""),
                "target": round(clamped_target, 6),
                "delta": round(clamped_target - cur, 6),
                "clamped": was_clamped,
                "source": f"macro:{canonical_macro}",
            }

    if controls is not None:
        if not isinstance(controls, Mapping):
            raise ValueError("`controls` must be a mapping of semantic control names to target values")
        for raw_key, raw_val in controls.items():
            ctrl_key = re.sub(r"[\s\-]+", "_", str(raw_key).strip().casefold()).strip("_")
            if ctrl_key not in SEMANTIC_CONTROLS:
                unknown.add(str(raw_key).strip() or ctrl_key)
                continue
            if isinstance(raw_val, str):
                validated_text = _validate_display_target(ctrl_key, raw_val)
            elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                fval = float(raw_val)
                if not math.isfinite(fval):
                    raise ValueError(f"Control {ctrl_key!r} value must be finite, got {raw_val!r}")
                validated_text = None
            else:
                raise ValueError(
                    f"Control {ctrl_key!r} value must be a float (0.0..1.0) or unit string (e.g. '80 Hz'), "
                    f"got {type(raw_val).__name__}"
                )
            if ctrl_key not in mapped_controls:
                skipped.add(ctrl_key)
                continue
            info = mapped_controls[ctrl_key]
            cur = max(0.0, min(1.0, float(info.get("value", 0.0))))

            if validated_text is not None:
                planned_by_control[ctrl_key] = {
                    "control": ctrl_key,
                    "index": int(info["index"]),
                    "name": str(info["name"]),
                    "mode": "display",
                    "before": round(cur, 6),
                    "before_display": str(info.get("display", "") or ""),
                    "target": validated_text,
                    "delta": None,
                    "clamped": False,
                    "source": "control",
                }
            else:
                fval = float(raw_val)
                clamped_val = max(0.0, min(1.0, fval))
                planned_by_control[ctrl_key] = {
                    "control": ctrl_key,
                    "index": int(info["index"]),
                    "name": str(info["name"]),
                    "mode": "normalized",
                    "before": round(cur, 6),
                    "before_display": str(info.get("display", "") or ""),
                    "target": round(clamped_val, 6),
                    "delta": round(clamped_val - cur, 6),
                    "clamped": not math.isclose(clamped_val, fval, abs_tol=1e-9),
                    "source": "control",
                }

    changes = list(planned_by_control.values())
    return {
        "ok": True,
        "plugin": str(semantic_map.get("plugin") or ""),
        "profile": profile_name,
        "profile_matched": bool(semantic_map.get("profile_matched")),
        "macro": canonical_macro,
        "intensity": round(eff_intensity, 4),
        "changes": changes,
        "skipped_controls": sorted(skipped),
        "unknown_controls": sorted(unknown),
    }


__all__ = [
    "MACRO_ALIASES",
    "PLUGIN_PROFILES",
    "SEMANTIC_CONTROLS",
    "SOUND_MACROS",
    "get_plugin_profile",
    "is_noise_parameter",
    "map_plugin_parameters",
    "plan_sound_shape",
    "resolve_macro_name",
]
