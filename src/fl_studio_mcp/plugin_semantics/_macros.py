"""Musical sound-design macros (12 core + 7 EDM-native archetypes) and aliases.

Pure stdlib, Python 3.10+. Never prints to stdout.
"""

from __future__ import annotations

from typing import Any


def _macro(mode: str, description: str, values: dict[str, float]) -> dict[str, Any]:
    key = "deltas" if mode == "relative" else "targets"
    return {"mode": mode, "description": description, key: values}


# Musical Sound-Design Macros (19 canonical intents: 12 core + 7 EDM-native)
# mode="relative": target = clamp(current + delta * intensity, safe_lo, safe_hi)
# mode="toward":   target = clamp(current + (goal - current) * intensity, safe_lo, safe_hi)
SOUND_MACROS: dict[str, dict[str, Any]] = {
    "brighter": _macro(
        "relative",
        "Open cutoff and low-pass frequencies with subtle resonance and harmonic lift.",
        {"cutoff": +0.28, "lowpass_hz": +0.25, "resonance": +0.06, "drive": +0.08, "saturation": +0.06},
    ),
    "darker": _macro(
        "relative",
        "Roll off high frequencies, soften resonance, and tame top-end noise and drive.",
        {"cutoff": -0.30, "lowpass_hz": -0.28, "resonance": -0.08, "noise_level": -0.20, "drive": -0.08},
    ),
    "pluck": _macro(
        "toward",
        "Shape fast attack, snappy short decay, low sustain, short release, and filter transient bite.",
        {"env_attack": 0.02, "env_decay": 0.25, "env_sustain": 0.10, "env_release": 0.16, "filter_env_amount": 0.75, "cutoff": 0.48, "resonance": 0.26},
    ),
    "pad_swell": _macro(
        "toward",
        "Create a slow blooming attack, full sustain, long release, wide detuned space, and warm tone.",
        {"env_attack": 0.62, "env_decay": 0.68, "env_sustain": 0.88, "env_release": 0.76, "cutoff": 0.42, "detune": 0.55, "stereo_width": 0.82, "mix": 0.48, "wet": 0.50, "decay_time": 0.68},
    ),
    "punchier": _macro(
        "relative",
        "Tighten envelope/compressor attack, boost transient filter snap and saturation, and trim mud.",
        {"env_attack": -0.22, "attack_ms": -0.18, "filter_env_amount": +0.22, "drive": +0.16, "saturation": +0.14, "ratio": +0.16, "threshold": -0.14, "makeup_gain": +0.10, "wet": -0.12},
    ),
    "warmer": _macro(
        "relative",
        "Add gentle harmonic saturation/drive, mellow harsh highs, and slight analog detune.",
        {"cutoff": -0.14, "lowpass_hz": -0.12, "resonance": -0.08, "saturation": +0.22, "drive": +0.16, "filter_drive": +0.18, "detune": +0.08, "highpass_hz": -0.10},
    ),
    "wider": _macro(
        "relative",
        "Expand stereo field via width, subtle unison detune, and spacious wet ambience.",
        {"stereo_width": +0.32, "detune": +0.16, "unison_voices": +0.18, "mix": +0.10, "wet": +0.10},
    ),
    "narrower": _macro(
        "relative",
        "Focus stereo image toward center, reduce detune spread, and pull back ambience.",
        {"stereo_width": -0.35, "detune": -0.20, "mix": -0.12, "wet": -0.12},
    ),
    "wetter": _macro(
        "relative",
        "Increase effect mix/wet level, lengthen decay/feedback, and add spacious pre-delay.",
        {"mix": +0.30, "wet": +0.30, "dry": -0.10, "decay_time": +0.22, "feedback": +0.20, "pre_delay": +0.10},
    ),
    "drier": _macro(
        "relative",
        "Pull back effect mix/wet level, shorten decay and feedback, and bring dry signal forward.",
        {"mix": -0.32, "wet": -0.32, "dry": +0.15, "decay_time": -0.22, "feedback": -0.22},
    ),
    "tighter_bass": _macro(
        "relative",
        "Center low-end mono focus, tighten tail/release, reduce reverb wash, and reinforce sub weight.",
        {"sub_level": +0.24, "stereo_width": -0.35, "env_release": -0.24, "env_decay": -0.14, "mix": -0.25, "wet": -0.28, "detune": -0.18, "cutoff": -0.10, "drive": +0.12},
    ),
    "snappier": _macro(
        "relative",
        "Shorten attack/decay/release envelopes and boost filter envelope bite for crisp transients.",
        {"env_attack": -0.26, "env_decay": -0.20, "env_release": -0.22, "attack_ms": -0.22, "release_ms": -0.18, "filter_env_amount": +0.26, "wet": -0.14, "mix": -0.12},
    ),
    # ---------------- EDM-Native Electronic Macros (7) ----------------
    "supersaw": _macro(
        "toward",
        "Wide detuned festival supersaw stack with dense unison voices, bright cutoff, crisp attack, and spacious shimmer.",
        {
            "unison_voices": 0.85,
            "detune": 0.62,
            "stereo_width": 0.85,
            "cutoff": 0.82,
            "resonance": 0.14,
            "env_attack": 0.03,
            "env_decay": 0.55,
            "env_sustain": 0.85,
            "env_release": 0.28,
            "sub_level": 0.15,
            "drive": 0.22,
            "mix": 0.30,
        },
    ),
    "reese_mid": _macro(
        "toward",
        "Detuned wide mid-bass Reese layer with high-passed sub clearance, stereo movement, portamento, and warm drive.",
        {
            "cutoff": 0.42,
            "resonance": 0.24,
            "detune": 0.68,
            "unison_voices": 0.55,
            "stereo_width": 0.72,
            "highpass_hz": 0.24,
            "sub_level": 0.10,
            "drive": 0.48,
            "saturation": 0.45,
            "glide": 0.34,
            "mono_legato": 1.0,
            "env_attack": 0.04,
            "env_sustain": 0.90,
            "env_release": 0.22,
            "mix": 0.05,
        },
    ),
    "sub_pure": _macro(
        "toward",
        "Clean phase-locked mono sub-bass foundation with zero detune, zero stereo spread, low cutoff, and dry tight envelope.",
        {
            "sub_level": 0.92,
            "cutoff": 0.18,
            "resonance": 0.05,
            "detune": 0.0,
            "unison_voices": 0.0,
            "stereo_width": 0.0,
            "drive": 0.12,
            "saturation": 0.15,
            "mono_legato": 1.0,
            "glide": 0.15,
            "env_attack": 0.02,
            "env_decay": 0.45,
            "env_sustain": 0.85,
            "env_release": 0.14,
            "mix": 0.0,
            "wet": 0.0,
        },
    ),
    "neuro_growl": _macro(
        "toward",
        "Aggressive DnB/dubstep neuro growl with wavetable/FM grit, LFO filter motion, resonant drive, and heavy saturation.",
        {
            "wt_pos": 0.68,
            "wt_warp": 0.65,
            "fm_amount": 0.62,
            "lfo_rate": 0.45,
            "lfo_depth": 0.78,
            "cutoff": 0.46,
            "resonance": 0.58,
            "filter_drive": 0.75,
            "drive": 0.72,
            "saturation": 0.68,
            "mono_legato": 1.0,
            "glide": 0.28,
            "env_attack": 0.02,
            "env_sustain": 0.88,
            "env_release": 0.18,
        },
    ),
    "acid_303": _macro(
        "toward",
        "Classic squelchy TB-303 acid line with high resonance, deep filter envelope sweep, snappy decay, overdrive, and mono glide.",
        {
            "cutoff": 0.34,
            "resonance": 0.82,
            "filter_env_amount": 0.88,
            "filter_drive": 0.55,
            "drive": 0.58,
            "env_attack": 0.01,
            "env_decay": 0.28,
            "env_sustain": 0.08,
            "env_release": 0.10,
            "mono_legato": 1.0,
            "glide": 0.26,
            "stereo_width": 0.15,
            "mix": 0.12,
        },
    ),
    "fm_pluck": _macro(
        "toward",
        "Percussive glassy FM pluck with instant attack, crisp short decay, metallic FM transient bite, and subtle delay.",
        {
            "fm_amount": 0.58,
            "wt_pos": 0.40,
            "cutoff": 0.58,
            "resonance": 0.20,
            "filter_env_amount": 0.72,
            "env_attack": 0.01,
            "env_decay": 0.22,
            "env_sustain": 0.05,
            "env_release": 0.15,
            "stereo_width": 0.45,
            "mix": 0.22,
            "delay_time": 0.35,
            "feedback": 0.30,
        },
    ),
    "chord_stab": _macro(
        "toward",
        "Punchy house/techno chord stab with snappy filter envelope, tight decay, moderate detune width, and short ambience.",
        {
            "cutoff": 0.44,
            "resonance": 0.28,
            "filter_env_amount": 0.78,
            "env_attack": 0.01,
            "env_decay": 0.26,
            "env_sustain": 0.12,
            "env_release": 0.18,
            "detune": 0.38,
            "stereo_width": 0.62,
            "drive": 0.28,
            "mix": 0.24,
            "decay_time": 0.30,
        },
    ),
}

MACRO_ALIASES: dict[str, str] = {
    "sub_heavy": "tighter_bass", "tight_bass": "tighter_bass", "sub": "tighter_bass",
    "bright": "brighter", "dark": "darker", "plucky": "pluck",
    "pad": "pad_swell", "swell": "pad_swell", "punchy": "punchier",
    "warm": "warmer", "wide": "wider", "narrow": "narrower",
    "mono": "narrower", "wet": "wetter", "dry": "drier", "snappy": "snappier",
    # EDM macro aliases
    "super_saw": "supersaw",
    "reese": "reese_mid",
    "pure_sub": "sub_pure",
    "clean_sub": "sub_pure",
    "mono_sub": "sub_pure",
    "neuro": "neuro_growl",
    "growl": "neuro_growl",
    "303": "acid_303",
    "acid": "acid_303",
    "stab": "chord_stab",
    "house_stab": "chord_stab",
}

__all__ = [
    "MACRO_ALIASES",
    "SOUND_MACROS",
    "_macro",
]
