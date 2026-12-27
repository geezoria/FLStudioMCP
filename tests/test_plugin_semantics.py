"""Tests for semantic plugin sound-design ontology, profiles, macros, and MCP tools."""

from __future__ import annotations

from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import plugin_semantics
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import plugins as plugin_tools

# ---------------------------------------------------------------------------
# Realistic parameter fixtures covering all 33 curated plugin profiles
# ---------------------------------------------------------------------------

_PROFILE_SAMPLE_PARAMS: dict[str, list[tuple[str, str]]] = {
    # 3rd-party synths (8)
    "Serum": [
        ("Fil Cutoff", "cutoff"), ("Fil Reso", "resonance"), ("Fil Drive", "filter_drive"),
        ("Env1 Atk", "env_attack"), ("Env1 Dec", "env_decay"), ("Env1 Sus", "env_sustain"),
        ("Env1 Rel", "env_release"), ("A Vol", "osc1_level"), ("B Vol", "osc2_level"),
        ("Sub Vol", "sub_level"), ("Noise Vol", "noise_level"), ("A UnisonDetune", "detune"),
        ("A Unison", "unison_voices"), ("Dist Drive", "drive"), ("Rev Mix", "mix"),
        ("Rev Size", "decay_time"), ("Del Feedback", "feedback"), ("Portamento", "glide"),
        ("MasterVol", "output_gain"),
    ],
    "Vital": [
        ("Filter 1 Cutoff", "cutoff"), ("Filter 1 Resonance", "resonance"), ("Filter 1 Drive", "filter_drive"),
        ("Env 1 Attack", "env_attack"), ("Env 1 Decay", "env_decay"), ("Env 1 Sustain", "env_sustain"),
        ("Env 1 Release", "env_release"), ("Osc 1 Level", "osc1_level"), ("Osc 2 Level", "osc2_level"),
        ("Osc 1 Unison Detune", "detune"), ("Osc 1 Unison Voices", "unison_voices"),
        ("Distortion Drive", "drive"), ("Reverb Dry Wet", "mix"), ("Reverb Decay Time", "decay_time"),
        ("Delay Feedback", "feedback"), ("Portamento Time", "glide"), ("Volume", "output_gain"),
    ],
    "Diva": [
        ("VCF1: Frequency", "cutoff"), ("VCF1: Resonance", "resonance"), ("VCF1: Env2", "filter_env_amount"),
        ("ENV1: Attack", "env_attack"), ("ENV1: Decay", "env_decay"), ("ENV1: Sustain", "env_sustain"),
        ("ENV1: Release", "env_release"), ("VCO: Detune", "detune"), ("MAIN: Glide", "glide"),
        ("Plate: Decay", "decay_time"), ("MAIN: Output", "output_gain"),
    ],
    "Sylenth1": [
        ("Filter A Cutoff", "cutoff"), ("Filter A Resonance", "resonance"), ("Filter A Drive", "filter_drive"),
        ("Amp Env A Attack", "env_attack"), ("Amp Env A Decay", "env_decay"), ("Amp Env A Sustain", "env_sustain"),
        ("Amp Env A Release", "env_release"), ("Osc A1 Volume", "osc1_level"), ("Osc A2 Volume", "osc2_level"),
        ("Osc A1 Detune", "detune"), ("Osc A1 Voices", "unison_voices"), ("Distort Amount", "drive"),
        ("Reverb Dry/Wet", "mix"), ("Delay Feedback", "feedback"), ("Main Volume", "output_gain"),
    ],
    "Massive X": [
        ("Filter Frequency", "cutoff"), ("Filter Resonance", "resonance"), ("Filter Drive", "filter_drive"),
        ("Env 1 Attack", "env_attack"), ("Env 1 Decay", "env_decay"), ("Env 1 Sustain", "env_sustain"),
        ("Env 1 Release", "env_release"), ("Osc 1 Level", "osc1_level"), ("Osc 2 Level", "osc2_level"),
        ("Unison Detune", "detune"), ("Unison Voices", "unison_voices"), ("Glide Time", "glide"),
        ("Reverb Mix", "mix"), ("Master Volume", "output_gain"),
    ],
    "Omnisphere": [
        ("A Filter Cutoff", "cutoff"), ("A Filter Resonance", "resonance"),
        ("A Filter Env Depth", "filter_env_amount"), ("A Amp Env Attack", "env_attack"),
        ("A Amp Env Decay", "env_decay"), ("A Amp Env Sustain", "env_sustain"),
        ("A Amp Env Release", "env_release"), ("A Unison Detune", "detune"),
        ("A Glide Time", "glide"), ("Reverb Mix", "mix"), ("Main Volume", "output_gain"),
    ],
    "Pigments": [
        ("Filter 1 Cutoff", "cutoff"), ("Filter 1 Resonance", "resonance"), ("Filter 1 Drive", "filter_drive"),
        ("Env VCA Attack", "env_attack"), ("Env VCA Decay", "env_decay"), ("Env VCA Sustain", "env_sustain"),
        ("Env VCA Release", "env_release"), ("Engine 1 Volume", "osc1_level"), ("Engine 2 Volume", "osc2_level"),
        ("Utility Sub Volume", "sub_level"), ("Engine 1 Unison Detune", "detune"),
        ("Glide Time", "glide"), ("Master Volume", "output_gain"),
    ],
    "Kontakt": [
        ("Cutoff", "cutoff"), ("Resonance", "resonance"), ("Attack", "env_attack"),
        ("Decay", "env_decay"), ("Sustain", "env_sustain"), ("Release", "env_release"),
        ("Reverb Mix", "mix"), ("Stereo Width", "stereo_width"), ("Main Volume", "output_gain"),
    ],
    # 3rd-party FX (10)
    "FabFilter Pro-Q 3": [
        ("Band 1 Frequency", "highpass_hz"), ("Band 2 Frequency", "lowpass_hz"),
        ("Band 1 Q", "resonance"), ("Gain Scale", "mix"), ("Output Level", "output_gain"),
    ],
    "FabFilter Pro-Q 4": [
        ("Band 1 Frequency", "highpass_hz"), ("Band 2 Frequency", "lowpass_hz"),
        ("Band 1 Q", "resonance"), ("Character Amount", "saturation"),
        ("Gain Scale", "mix"), ("Output Level", "output_gain"),
    ],
    "FabFilter Pro-C 2": [
        ("Threshold", "threshold"), ("Ratio", "ratio"), ("Attack", "attack_ms"),
        ("Release", "release_ms"), ("Wet Gain", "makeup_gain"), ("Dry Level", "dry"),
        ("Mix", "mix"), ("Output Level", "output_gain"),
    ],
    "FabFilter Pro-L 2": [
        ("Gain", "drive"), ("Output Level", "ceiling"), ("Attack", "attack_ms"),
        ("Release", "release_ms"),
    ],
    "Valhalla VintageVerb": [
        ("Mix", "mix"), ("Decay", "decay_time"), ("PreDelay", "pre_delay"),
        ("LowCut", "highpass_hz"), ("HighCut", "lowpass_hz"),
    ],
    "Valhalla Room": [
        ("Mix", "mix"), ("Decay", "decay_time"), ("PreDelay", "pre_delay"),
        ("HighCut", "lowpass_hz"), ("Early Cross", "stereo_width"),
    ],
    "Valhalla Supermassive": [
        ("Mix", "mix"), ("Delay_ms", "delay_time"), ("Feedback", "feedback"),
        ("Density", "decay_time"), ("Width", "stereo_width"),
        ("EQ Low Cut", "highpass_hz"), ("EQ High Cut", "lowpass_hz"),
    ],
    "OTT": [
        ("Depth", "mix"), ("Time", "release_ms"), ("In Gain", "drive"),
        ("Out Gain", "output_gain"), ("Upwd%", "threshold"), ("Dnwd%", "ratio"),
    ],
    "Decapitator": [
        ("Drive", "drive"), ("Punish", "saturation"), ("Tone", "cutoff"),
        ("Low Cut", "highpass_hz"), ("High Cut", "lowpass_hz"),
        ("Mix", "mix"), ("Output", "output_gain"),
    ],
    "EchoBoy": [
        ("Mix", "mix"), ("Echo Time", "delay_time"), ("Feedback", "feedback"),
        ("Saturation", "saturation"), ("Low Cut", "highpass_hz"),
        ("High Cut", "lowpass_hz"), ("Width", "stereo_width"), ("Output", "output_gain"),
    ],
    # FL stock synths (8)
    "3x Osc": [
        ("Osc 1 - Mix level", "osc1_level"), ("Osc 2 - Mix level", "osc2_level"),
        ("Osc 3 - Mix level", "sub_level"), ("Osc 1 - Stereo detune", "detune"),
        ("Osc 1 - Coarse", "pitch_tune"), ("Filter cutoff", "cutoff"), ("Filter resonance", "resonance"),
    ],
    "FLEX": [
        ("Master Filter Cutoff", "cutoff"), ("Master Filter Resonance", "resonance"),
        ("Filter Env Amount", "filter_env_amount"), ("Volume Env Attack", "env_attack"),
        ("Volume Env Decay", "env_decay"), ("Volume Env Sustain", "env_sustain"),
        ("Volume Env Release", "env_release"), ("Reverb Mix", "mix"),
        ("Reverb Decay", "decay_time"), ("Delay Feedback", "feedback"),
        ("Delay Time", "delay_time"), ("Master Volume", "output_gain"),
    ],
    "Sytrus": [
        ("Filter 1 - Cutoff", "cutoff"), ("Filter 1 - Resonance", "resonance"),
        ("Filter 1 - Drive", "filter_drive"), ("Volume env - Attack", "env_attack"),
        ("Volume env - Decay", "env_decay"), ("Volume env - Sustain", "env_sustain"),
        ("Volume env - Release", "env_release"), ("Unison - Order", "unison_voices"),
        ("Unison - Pitch", "detune"), ("Unison - Panning", "stereo_width"),
        ("Main pitch", "pitch_tune"), ("FX - Reverb", "mix"), ("Main volume", "output_gain"),
    ],
    "Harmor": [
        ("Filter 1 frequency", "cutoff"), ("Filter 1 resonance", "resonance"),
        ("Volume - Attack", "env_attack"), ("Volume - Decay", "env_decay"),
        ("Volume - Sustain", "env_sustain"), ("Volume - Release", "env_release"),
        ("Sub-harmonic", "sub_level"), ("Unison order", "unison_voices"),
        ("Unison pitch", "detune"), ("Unison pan", "stereo_width"),
        ("Distortion amount", "drive"), ("Reverb wet", "wet"), ("Reverb decay", "decay_time"),
        ("Delay feedback", "feedback"), ("Delay time", "delay_time"), ("Master volume", "output_gain"),
    ],
    "Harmless": [
        ("Filter frequency", "cutoff"), ("Resonance", "resonance"),
        ("Envelope amount", "filter_env_amount"), ("Attack", "env_attack"),
        ("Pluck", "env_decay"), ("Release", "env_release"), ("Sub-harmonic", "sub_level"),
        ("Unison order", "unison_voices"), ("Unison pitch", "detune"),
        ("Distortion amount", "drive"), ("Reverb", "mix"), ("Volume", "output_gain"),
    ],
    "GMS": [
        ("Cutoff", "cutoff"), ("Resonance", "resonance"), ("Filter Env", "filter_env_amount"),
        ("Attack", "env_attack"), ("Decay", "env_decay"), ("Sustain", "env_sustain"),
        ("Release", "env_release"), ("Osc 1", "osc1_level"), ("Osc 2", "osc2_level"),
        ("Noise", "noise_level"), ("Detune", "detune"), ("Stereo", "stereo_width"),
        ("Distortion", "drive"), ("Reverb", "mix"), ("Output", "output_gain"),
    ],
    "Kepler": [
        ("VCF Freq", "cutoff"), ("VCF Res", "resonance"), ("VCF Env", "filter_env_amount"),
        ("ENV Attack", "env_attack"), ("ENV Decay", "env_decay"), ("ENV Sustain", "env_sustain"),
        ("ENV Release", "env_release"), ("DCO Sub", "sub_level"), ("DCO Noise", "noise_level"),
        ("HPF Freq", "highpass_hz"), ("Chorus", "stereo_width"), ("VCA Level", "output_gain"),
    ],
    "Transistor Bass": [
        ("Cutoff", "cutoff"), ("Resonance", "resonance"), ("Env Mod", "filter_env_amount"),
        ("Decay", "env_decay"), ("Distortion", "drive"), ("Tuning", "pitch_tune"),
        ("Slide", "glide"), ("Volume", "output_gain"),
    ],
    # FL stock FX (7)
    "Fruity Parametric EQ 2": [
        ("Band 1 freq", "highpass_hz"), ("Band 7 freq", "lowpass_hz"),
        ("Band 4 freq", "cutoff"), ("Band 4 bandwidth", "resonance"), ("Main level", "output_gain"),
    ],
    "Fruity Limiter": [
        ("Comp threshold", "threshold"), ("Comp ratio", "ratio"),
        ("Comp attack", "attack_ms"), ("Comp release", "release_ms"),
        ("Limit ceiling", "ceiling"), ("Gain", "makeup_gain"),
        ("Saturation threshold", "saturation"),
    ],
    "Fruity Reeverb 2": [
        ("Wet level", "wet"), ("Dry level", "dry"), ("Decay", "decay_time"),
        ("Predelay", "pre_delay"), ("Low cut", "highpass_hz"),
        ("High cut", "lowpass_hz"), ("Stereo separation", "stereo_width"),
    ],
    "Fruity Delay 3": [
        ("Wet level", "wet"), ("Dry level", "dry"), ("Delay time", "delay_time"),
        ("Feedback level", "feedback"), ("Filter cutoff", "cutoff"),
        ("Filter resonance", "resonance"), ("Saturation", "saturation"),
        ("Stereo offset", "stereo_width"),
    ],
    "Fruity Compressor": [
        ("Threshold", "threshold"), ("Ratio", "ratio"), ("Attack", "attack_ms"),
        ("Release", "release_ms"), ("Gain", "makeup_gain"),
    ],
    "Maximus": [
        ("Master pre gain", "drive"), ("Master post gain", "output_gain"),
        ("Master ceiling", "ceiling"), ("Master attack", "attack_ms"),
        ("Master release", "release_ms"), ("Master LMH mix", "mix"),
        ("Master stereo separation", "stereo_width"), ("Low cut", "highpass_hz"),
    ],
    "Fruity Fast Dist": [
        ("Pre", "drive"), ("Threshold", "threshold"), ("Mix", "mix"), ("Post", "output_gain"),
    ],
    "Fruity Love Philter": [
        ("Bank 1 - Filter 1 - Cut", "cutoff"), ("Bank 1 - Filter 1 - Res", "resonance"),
        ("Bank 1 - Filter 1 - Mode", "filter_type"), ("Bank 1 - Filter drive", "filter_drive"),
        ("Bank 1 - Filter env amount", "filter_env_amount"), ("Bank 1 - Cut LFO speed", "lfo_rate"),
        ("Bank 1 - Cut LFO amount", "lfo_depth"), ("Bank 1 - Out mix", "mix"),
        ("Bank 1 - Out vol", "output_gain"),
    ],
    "Gross Beat": [
        ("Volume mix level", "mix"), ("Time mix level", "wet"),
        ("Volume attack", "attack_ms"), ("Volume release", "release_ms"),
        ("Main level", "output_gain"),
    ],
    "Fruity Balance": [
        ("Volume", "output_gain"),
    ],
    "Fruity Stereo Shaper": [
        ("Stereo separation", "stereo_width"), ("Stereo delay", "delay_time"),
        ("Mix", "mix"), ("Post gain", "output_gain"),
    ],
    "Fruity WaveShaper": [
        ("Pre-amp", "drive"), ("Tension", "saturation"),
        ("Mix", "mix"), ("Post", "output_gain"),
    ],
    "Distructor": [
        ("Dist - Pre-amp", "drive"), ("Dist - Asymmetry", "saturation"),
        ("Filter - Cutoff", "cutoff"), ("Filter - Resonance", "resonance"),
        ("Filter - Mode", "filter_type"), ("Dist - Mix", "mix"),
        ("Chorus - Width", "stereo_width"), ("Dist - Post gain", "output_gain"),
    ],
    "Fruity Peak Controller": [
        ("Peak: Base", "threshold"),
        ("Peak: Decay", "release_ms"), ("LFO: Speed", "lfo_rate"),
        ("LFO: Vol", "lfo_depth"),
    ],
}


# ---------------------------------------------------------------------------
# 1. Ontology & Curated Profiles (33 profiles >= 26, 35 semantic controls >= 30)
# ---------------------------------------------------------------------------


def test_semantic_controls_and_profile_inventory_complete():
    expected_controls = {
        "cutoff", "resonance", "filter_drive", "filter_env_amount",
        "env_attack", "env_decay", "env_sustain", "env_release",
        "osc1_level", "osc2_level", "sub_level", "noise_level",
        "detune", "unison_voices", "drive", "saturation", "mix", "wet", "dry",
        "decay_time", "pre_delay", "feedback", "delay_time",
        "threshold", "ratio", "attack_ms", "release_ms", "makeup_gain", "ceiling",
        "highpass_hz", "lowpass_hz", "stereo_width", "output_gain", "pitch_tune", "glide",
    }
    assert expected_controls <= set(plugin_semantics.SEMANTIC_CONTROLS)
    assert len(plugin_semantics.SEMANTIC_CONTROLS) >= 35
    assert len(plugin_semantics.PLUGIN_PROFILES) >= 26
    assert set(_PROFILE_SAMPLE_PARAMS) == set(plugin_semantics.PLUGIN_PROFILES)


@pytest.mark.parametrize("plugin_name", sorted(_PROFILE_SAMPLE_PARAMS))
def test_every_curated_profile_maps_with_high_confidence_and_unique_indices(plugin_name: str):
    sample = _PROFILE_SAMPLE_PARAMS[plugin_name]
    raw_params = [
        {"idx": i, "name": label, "value": 0.5, "value_string": "50%"}
        for i, (label, _sem) in enumerate(sample)
    ]
    # Add wrapper noise to make sure profiles stay clean alongside MIDI CC junk.
    raw_params.extend([
        {"idx": 1000, "name": "MIDI CC #1 (Modulation wheel)", "value": 0.0, "value_string": "0"},
        {"idx": 1001, "name": "Channel aftertouch", "value": 0.0, "value_string": "0"},
        {"idx": 1002, "name": "Pitch bend", "value": 0.5, "value_string": "0"},
        {"idx": 1003, "name": "", "value": 0.0, "value_string": ""},
    ])

    mapped = plugin_semantics.map_plugin_parameters(plugin_name, raw_params)
    assert mapped["profile_matched"] is True
    assert mapped["profile"] == plugin_name
    assert mapped["filtered_noise_params"] == 4
    assert mapped["total_params"] == len(raw_params)

    controls = mapped["controls"]
    indices = [info["index"] for info in controls.values()]
    assert len(indices) == len(set(indices)), f"Duplicate index collision in {plugin_name}: {controls}"

    for idx, (_label, expected_key) in enumerate(sample):
        assert expected_key in controls, f"{plugin_name} missed semantic control {expected_key!r}"
        assert controls[expected_key]["index"] == idx
        assert 0.95 <= controls[expected_key]["confidence"] <= 1.0


def test_plugin_profile_alias_and_wrapper_suffix_resolution():
    for raw_name, expected in [
        ("Serum (x64)", "Serum"),
        ("Xfer Serum VST3", "Serum"),
        ("Pro-Q 3", "FabFilter Pro-Q 3"),
        ("Pro-Q 4 (64-bit)", "FabFilter Pro-Q 4"),
        ("ValhallaVintageVerb", "Valhalla VintageVerb"),
        ("3xOsc", "3x Osc"),
        ("PEQ2", "Fruity Parametric EQ 2"),
        ("Reverb 2", "Fruity Reeverb 2"),
        ("Arturia Pigments 5", "Pigments"),
        ("Kontakt 8", "Kontakt"),
        ("Soundtoys Decapitator", "Decapitator"),
    ]:
        prof = plugin_semantics.get_plugin_profile(raw_name)
        assert prof is not None and prof["canonical_name"] == expected


# ---------------------------------------------------------------------------
# 2. Noise Filtering + Fuzzy Auto-Matching on Unknown 3rd-Party VST (500+ noise)
# ---------------------------------------------------------------------------


def test_unknown_vst_filters_500_noise_params_and_fuzzy_matches_cleanly():
    params: list[dict[str, Any]] = []
    # 128 MIDI CC wrapper slots + aftertouch + pitch bend + blank + 380 Param N placeholders = 512 noise!
    for cc in range(128):
        params.append({"idx": cc, "name": f"MIDI CC #{cc}", "value": 0.0, "value_string": "0"})
    params.append({"idx": 128, "name": "Channel aftertouch", "value": 0.0, "value_string": "0"})
    params.append({"idx": 129, "name": "Pitch bend", "value": 0.5, "value_string": "0"})
    params.append({"idx": 130, "name": "   ", "value": 0.0, "value_string": ""})
    params.append({"idx": 131, "name": "<unused>", "value": 0.0, "value_string": ""})
    for n in range(380):
        params.append({"idx": 200 + n, "name": f"Param {n}", "value": 0.0, "value_string": ""})

    # Real synth controls + decoys (LFO Cutoff Mod, Filter Attack)
    real_controls = [
        (700, "LFO Cutoff Mod", 0.2, "20%"),      # decoy: must NOT hijack cutoff
        (701, "Filter Attack", 0.3, "30 ms"),     # decoy: must NOT hijack env_attack
        (702, "Filter 1 Cutoff", 0.52, "1.4 kHz"),
        (703, "Filter 1 Resonance", 0.25, "25%"),
        (704, "Filter Env Depth", 0.40, "40%"),
        (705, "Amp Attack", 0.10, "5 ms"),
        (706, "Amp Decay", 0.45, "280 ms"),
        (707, "Amp Sustain", 0.70, "70%"),
        (708, "Amp Release", 0.30, "180 ms"),
        (709, "Unison Detune", 0.22, "22%"),
        (710, "Sub Osc Level", 0.40, "40%"),
        (711, "Noise Level", 0.15, "15%"),
        (712, "Overdrive Gain", 0.20, "20%"),
        (713, "Reverb Mix", 0.25, "25%"),
        (714, "Reverb Decay Time", 0.50, "2.0 s"),
        (715, "Delay Feedback", 0.30, "30%"),
        (716, "High Pass Freq", 0.12, "60 Hz"),
        (717, "Stereo Width", 0.55, "110%"),
        (718, "Portamento Time", 0.08, "12 ms"),
        (719, "Master Output Volume", 0.78, "-2.0 dB"),
    ]
    for idx, name, val, disp in real_controls:
        params.append({"idx": idx, "name": name, "value": val, "value_string": disp})

    mapped = plugin_semantics.map_plugin_parameters("Acme Nebula Synth 9000", params)
    assert mapped["profile_matched"] is False
    assert mapped["profile"] is None
    assert mapped["total_params"] == len(params)
    assert mapped["filtered_noise_params"] == 512

    controls = mapped["controls"]
    assert controls["cutoff"]["index"] == 702          # NOT 700 (LFO Cutoff Mod)
    assert controls["resonance"]["index"] == 703
    assert controls["filter_env_amount"]["index"] == 704
    assert controls["env_attack"]["index"] == 705      # NOT 701 (Filter Attack)
    assert controls["env_decay"]["index"] == 706
    assert controls["env_sustain"]["index"] == 707
    assert controls["env_release"]["index"] == 708
    assert controls["detune"]["index"] == 709
    assert controls["sub_level"]["index"] == 710
    assert controls["noise_level"]["index"] == 711
    assert controls["drive"]["index"] == 712
    assert controls["mix"]["index"] == 713
    assert controls["decay_time"]["index"] == 714
    assert controls["feedback"]["index"] == 715
    assert controls["highpass_hz"]["index"] == 716
    assert controls["stereo_width"]["index"] == 717
    assert controls["glide"]["index"] == 718
    assert controls["output_gain"]["index"] == 719

    # Fuzzy confidence strictly 0.60..0.90 and all indices unique.
    indices = [c["index"] for c in controls.values()]
    assert len(indices) == len(set(indices))
    for key, info in controls.items():
        assert 0.60 <= info["confidence"] <= 0.90, f"Unexpected fuzzy confidence for {key}: {info}"
    assert mapped["unmapped_useful_count"] == len(real_controls) - len(controls)


def test_unknown_electronic_vst_fuzzy_matches_wt_fm_lfo_and_filter_type():
    raw_params = [
        {"idx": 10, "name": "Osc A Wavetable Position", "value": 0.35, "value_string": "35%"},
        {"idx": 11, "name": "Osc A WT Warp", "value": 0.40, "value_string": "40%"},
        {"idx": 12, "name": "FM Amount", "value": 0.25, "value_string": "25%"},
        {"idx": 13, "name": "LFO 1 Rate", "value": 0.50, "value_string": "1/8"},
        {"idx": 14, "name": "LFO 1 Depth", "value": 0.60, "value_string": "60%"},
        {"idx": 15, "name": "Filter 1 Mode", "value": 0.0, "value_string": "LP 24"},
        {"idx": 16, "name": "Mono / Legato", "value": 1.0, "value_string": "On"},
    ]
    mapped = plugin_semantics.map_plugin_parameters("Acme NeuroBass Pro 3", raw_params)
    assert mapped["profile_matched"] is False
    ctrls = mapped["controls"]
    for key, idx in [
        ("wt_pos", 10), ("wt_warp", 11), ("fm_amount", 12),
        ("lfo_rate", 13), ("lfo_depth", 14), ("filter_type", 15), ("mono_legato", 16),
    ]:
        assert key in ctrls and ctrls[key]["index"] == idx
        assert 0.60 <= ctrls[key]["confidence"] <= 0.90


# ---------------------------------------------------------------------------
# 3. All 12 Musical Macros, Aliases, Clamping, and Real-Unit Planning
# ---------------------------------------------------------------------------


def _full_synth_semantic_map(base_value: float = 0.5) -> dict[str, Any]:
    controls = {
        key: {
            "index": i,
            "name": f"Ctrl {key}",
            "value": base_value,
            "display": f"{int(base_value * 100)}%",
            "confidence": 1.0,
        }
        for i, key in enumerate(sorted(plugin_semantics.SEMANTIC_CONTROLS))
    }
    return {
        "plugin": "Serum",
        "profile": "Serum",
        "profile_matched": True,
        "total_params": len(controls),
        "filtered_noise_params": 0,
        "controls": controls,
        "unmapped_useful_count": 0,
    }


@pytest.mark.parametrize("macro_name", [
    "brighter", "darker", "pluck", "pad_swell", "punchier", "warmer",
    "wider", "narrower", "wetter", "drier", "tighter_bass", "snappier",
])
def test_all_12_macros_produce_bounded_musical_changes(macro_name: str):
    assert len(plugin_semantics.SOUND_MACROS) >= 19
    smap = _full_synth_semantic_map(0.5)
    plan_half = plugin_semantics.plan_sound_shape(smap, macro=macro_name, intensity=0.5)
    plan_full = plugin_semantics.plan_sound_shape(smap, macro=macro_name, intensity=1.0)
    plan_zero = plugin_semantics.plan_sound_shape(smap, macro=macro_name, intensity=0.0)

    assert plan_half["ok"] is True
    assert plan_half["macro"] == macro_name
    assert plan_half["skipped_controls"] == []
    assert plan_half["unknown_controls"] == []
    assert len(plan_half["changes"]) >= 3
    assert plan_zero["changes"] == []

    by_half = {c["control"]: c for c in plan_half["changes"]}
    by_full = {c["control"]: c for c in plan_full["changes"]}
    for ctrl, ch in by_half.items():
        assert ch["mode"] == "normalized"
        assert 0.0 <= ch["target"] <= 1.0
        # Full intensity moves at least as far from 0.5 as half intensity.
        assert abs(by_full[ctrl]["delta"]) >= abs(ch["delta"]) - 1e-6


def test_macro_directionality_aliases_clamping_and_display_units():
    smap = _full_synth_semantic_map(0.5)

    # Directionality sanity checks
    brighter = {c["control"]: c["delta"] for c in plugin_semantics.plan_sound_shape(smap, macro="brighter", intensity=0.5)["changes"]}
    darker = {c["control"]: c["delta"] for c in plugin_semantics.plan_sound_shape(smap, macro="darker", intensity=0.5)["changes"]}
    assert brighter["cutoff"] > 0 and darker["cutoff"] < 0

    wider = {c["control"]: c["delta"] for c in plugin_semantics.plan_sound_shape(smap, macro="wider", intensity=0.6)["changes"]}
    narrower = {c["control"]: c["delta"] for c in plugin_semantics.plan_sound_shape(smap, macro="narrower", intensity=0.6)["changes"]}
    assert wider["stereo_width"] > 0 and narrower["stereo_width"] < 0

    wetter = {c["control"]: c["delta"] for c in plugin_semantics.plan_sound_shape(smap, macro="wetter", intensity=0.6)["changes"]}
    drier = {c["control"]: c["delta"] for c in plugin_semantics.plan_sound_shape(smap, macro="drier", intensity=0.6)["changes"]}
    assert wetter["wet"] > 0 and drier["wet"] < 0

    # Alias "sub_heavy" -> "tighter_bass" boosts sub_level and narrows stereo_width
    sub = plugin_semantics.plan_sound_shape(smap, macro="sub_heavy", intensity=0.8)
    assert sub["macro"] == "tighter_bass"
    sub_deltas = {c["control"]: c["delta"] for c in sub["changes"]}
    assert sub_deltas["sub_level"] > 0 and sub_deltas["stereo_width"] < 0

    # Intensity clamping (>1.0 clamped to 1.0, <0.0 clamped to 0.0)
    hi_int = plugin_semantics.plan_sound_shape(smap, macro="brighter", intensity=5.0)
    assert hi_int["intensity"] == 1.0
    lo_int = plugin_semantics.plan_sound_shape(smap, macro="brighter", intensity=-2.0)
    assert lo_int["intensity"] == 0.0 and lo_int["changes"] == []

    # Value clamping at boundaries (0.95 + brighter stays <= 1.0)
    near_max = _full_synth_semantic_map(0.95)
    clamped_plan = plugin_semantics.plan_sound_shape(near_max, macro="brighter", intensity=1.0)
    by_ctrl = {c["control"]: c for c in clamped_plan["changes"]}
    assert by_ctrl["cutoff"]["target"] == 1.0 and by_ctrl["cutoff"]["clamped"] is True

    # Real-unit display strings + normalized clamping + skipped/unknown reporting
    partial_map = {
        "plugin": "Valhalla VintageVerb",
        "profile": "Valhalla VintageVerb",
        "profile_matched": True,
        "controls": {
            "mix": {"index": 0, "name": "Mix", "value": 0.25, "display": "25%", "confidence": 1.0},
            "decay_time": {"index": 1, "name": "Decay", "value": 0.40, "display": "1.6 s", "confidence": 1.0},
            "highpass_hz": {"index": 2, "name": "LowCut", "value": 0.15, "display": "60 Hz", "confidence": 1.0},
        },
    }
    plan = plugin_semantics.plan_sound_shape(
        partial_map,
        macro="wetter",
        intensity=0.5,
        controls={
            "highpass_hz": "80 Hz",
            "decay_time": "2.4 s",
            "mix": 1.35,             # clamped to 1.0 and overrides macro!
            "cutoff": 0.6,           # valid semantic key, absent on this plugin -> skipped
            "flux_capacitor": 0.9,   # invalid semantic key -> unknown
        },
    )
    by_c = {c["control"]: c for c in plan["changes"]}
    assert by_c["highpass_hz"]["mode"] == "display" and by_c["highpass_hz"]["target"] == "80 Hz"
    assert by_c["decay_time"]["mode"] == "display" and by_c["decay_time"]["target"] == "2.4 s"
    assert by_c["mix"]["mode"] == "normalized" and by_c["mix"]["target"] == 1.0 and by_c["mix"]["clamped"] is True
    assert by_c["mix"]["source"] == "control"
    assert "cutoff" in plan["skipped_controls"]
    assert "feedback" in plan["skipped_controls"]  # macro wanted feedback, absent on reverb
    assert plan["unknown_controls"] == ["flux_capacitor"]

    # Validation errors
    with pytest.raises(ValueError, match="Unknown sound macro"):
        plugin_semantics.plan_sound_shape(smap, macro="nonexistent_macro")
    with pytest.raises(ValueError, match="Provide `macro`"):
        plugin_semantics.plan_sound_shape(smap)
    with pytest.raises(ValueError, match="intensity"):
        plugin_semantics.plan_sound_shape(smap, macro="brighter", intensity=float("nan"))


# ---------------------------------------------------------------------------
# 4. Live Mock Bridge MCP Tool Tests: plugin_semantic_map & plugin_shape_sound
# ---------------------------------------------------------------------------


class _MockPluginBridge:
    def call_batch(self, actions):
        return [{"ok": True, "result": self.call(a, **p)} for a, p in actions]

    def __init__(self, plugins_by_target: dict[tuple[str, int, int], tuple[str, list[dict[str, Any]]]]):
        self.plugins = {
            k: (name, [dict(p) for p in plist])
            for k, (name, plist) in plugins_by_target.items()
        }
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, action: str, **p: Any) -> dict[str, Any]:
        self.calls.append((action, dict(p)))
        if action == "project.saveUndo":
            return {"ok": True}
        loc = p.get("location", "channel")
        idx = int(p.get("index", 0))
        slot = int(p.get("slot", -1))
        key = (loc, idx, slot)
        if key not in self.plugins:
            return {"ok": False, "error": f"No plugin at {key}"}
        name, plist = self.plugins[key]
        if action == "plugins.name":
            return {"ok": True, "name": name}
        if action == "plugins.params":
            off = int(p.get("offset", 0))
            lim = int(p.get("limit", 128))
            return {"total": len(plist), "params": plist[off : off + lim]}
        if action == "plugins.setParam":
            pid = int(p["param"])
            val = float(p["value"])
            row = next(r for r in plist if r["idx"] == pid)
            row["value"] = val
            row["value_string"] = f"{int(round(val * 100))}%"
            return {"value": val, "value_string": row["value_string"]}
        if action == "plugins.setParamValue":
            pid = int(p["param"])
            target_str = str(p["target"])
            row = next(r for r in plist if r["idx"] == pid)
            row["value"] = 0.62
            row["value_string"] = target_str
            return {"value": 0.62, "value_string": target_str, "target": target_str, "verified": True}
        return {"ok": True}


def test_mcp_tools_plugin_semantic_map_and_shape_sound_channel_and_mixer(monkeypatch):
    # Channel 0: Serum with >128 params (tests pagination + noise filtering!)
    serum_params: list[dict[str, Any]] = [
        {"idx": i, "name": f"MIDI CC #{i}", "value": 0.0, "value_string": "0"}
        for i in range(128)
    ]
    serum_params.extend([
        {"idx": 128, "name": "Fil Cutoff", "value": 0.45, "value_string": "900 Hz"},
        {"idx": 129, "name": "Fil Reso", "value": 0.20, "value_string": "20%"},
        {"idx": 130, "name": "Env1 Atk", "value": 0.15, "value_string": "15 ms"},
        {"idx": 131, "name": "Env1 Dec", "value": 0.50, "value_string": "300 ms"},
        {"idx": 132, "name": "Env1 Sus", "value": 0.70, "value_string": "70%"},
        {"idx": 133, "name": "Env1 Rel", "value": 0.30, "value_string": "200 ms"},
        {"idx": 134, "name": "Rev Mix", "value": 0.20, "value_string": "20%"},
        {"idx": 135, "name": "MasterVol", "value": 0.75, "value_string": "-3.0 dB"},
    ])
    # Mixer track 2, slot 0: Valhalla VintageVerb
    verb_params = [
        {"idx": 0, "name": "Mix", "value": 0.20, "value_string": "20%"},
        {"idx": 1, "name": "Decay", "value": 0.35, "value_string": "1.4 s"},
        {"idx": 2, "name": "PreDelay", "value": 0.10, "value_string": "10 ms"},
        {"idx": 3, "name": "LowCut", "value": 0.10, "value_string": "40 Hz"},
        {"idx": 4, "name": "HighCut", "value": 0.80, "value_string": "12 kHz"},
    ]

    bridge = _MockPluginBridge({
        ("channel", 0, -1): ("Serum", serum_params),
        ("mixer", 2, 0): ("Valhalla VintageVerb", verb_params),
    })
    monkeypatch.setattr(plugin_tools, "get_client", lambda: bridge)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert "plugin_semantic_map" in tools
            assert "plugin_shape_sound" in tools
            # Verify schema description & docstring quality invariants!
            for tname in ("plugin_semantic_map", "plugin_shape_sound"):
                t = tools[tname]
                assert len(t.description or "") >= 120
                assert "\n        " not in (t.description or "")
                for pname, pspec in (t.input_schema.get("properties") or {}).items():
                    assert pspec.get("description", "").strip(), f"{tname}.{pname} missing description"

            # 1. Offline profile inspection without touching bridge
            off = (await client.call_tool("plugin_semantic_map", {"plugin_name": "FabFilter Pro-Q 3"})).structured_content
            assert off["ok"] is True and off["offline"] is True
            assert off["profile_matched"] is True and off["profile"] == "FabFilter Pro-Q 3"
            assert "highpass_hz" in off["profile_controls"]
            assert "brighter" in off["available_macros"]
            assert bridge.calls == []

            # 2. Live channel semantic map with pagination past 128 noise params
            live = (await client.call_tool("plugin_semantic_map", {"channel": 0})).structured_content
            assert live["ok"] is True and live["offline"] is False
            assert live["profile"] == "Serum" and live["profile_matched"] is True
            assert live["filtered_noise_params"] == 128
            assert live["controls"]["cutoff"]["index"] == 128
            assert live["controls"]["cutoff"]["display"] == "900 Hz"

            # 3. dry_run=True preview does not write or call saveUndo
            calls_before = len(bridge.calls)
            prev = (await client.call_tool("plugin_shape_sound", {
                "channel": 0,
                "macro": "brighter",
                "intensity": 0.5,
                "controls": {"cutoff": "2.4 kHz", "not_a_real_ctrl": 0.5},
                "dry_run": True,
            })).structured_content
            assert prev["ok"] is True and prev["dry_run"] is True
            assert prev["unknown_controls"] == ["not_a_real_ctrl"]
            assert any(c["control"] == "cutoff" and c["mode"] == "display" and c["target"] == "2.4 kHz" for c in prev["changes"])
            new_actions = [act for act, _ in bridge.calls[calls_before:]]
            assert "project.saveUndo" not in new_actions
            assert "plugins.setParam" not in new_actions
            assert "plugins.setParamValue" not in new_actions

            # 4. Live apply on Mixer FX slot (Valhalla VintageVerb): display string + normalized + single undo
            calls_before = len(bridge.calls)
            applied = (await client.call_tool("plugin_shape_sound", {
                "track": 2,
                "slot": 0,
                "macro": "wetter",
                "intensity": 0.5,
                "controls": {"highpass_hz": "80 Hz", "decay_time": "2.4 s"},
                "dry_run": False,
            })).structured_content
            assert applied["ok"] is True and applied["dry_run"] is False
            assert applied["location"] == "mixer" and applied["track"] == 2 and applied["slot"] == 0
            new_calls = bridge.calls[calls_before:]
            assert [act for act, _ in new_calls].count("project.saveUndo") == 1
            assert any(act == "plugins.setParamValue" and kw["target"] == "80 Hz" and kw["location"] == "mixer" for act, kw in new_calls)
            assert any(act == "plugins.setParamValue" and kw["target"] == "2.4 s" for act, kw in new_calls)
            assert any(act == "plugins.setParam" and kw["param"] == 0 for act, kw in new_calls)
            by_applied = {row["control"]: row for row in applied["applied"]}
            assert by_applied["highpass_hz"]["before_display"] == "40 Hz"
            assert by_applied["highpass_hz"]["after_display"] == "80 Hz"
            assert by_applied["decay_time"]["after_display"] == "2.4 s"
            assert by_applied["mix"]["after"] > 0.20

    run(exercise)


def test_compact_router_exposes_semantic_map_and_shape_sound(monkeypatch):
    bridge = _MockPluginBridge({
        ("channel", 0, -1): ("Sytrus", [
            {"idx": 0, "name": "Filter 1 - Cutoff", "value": 0.4, "value_string": "40%"},
            {"idx": 1, "name": "Filter 1 - Resonance", "value": 0.2, "value_string": "20%"},
        ]),
    })
    monkeypatch.setattr(plugin_tools, "get_client", lambda: bridge)
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            m = (await client.call_tool("fl_plugins", {
                "action": "semantic_map",
                "args": {"channel": 0},
            })).structured_content
            assert m["ok"] is True and m["profile"] == "Sytrus"
            assert m["controls"]["cutoff"]["index"] == 0

            shaped = (await client.call_tool("fl_plugins", {
                "action": "shape_sound",
                "args": {"channel": 0, "macro": "brighter", "intensity": 0.5, "dry_run": False},
            })).structured_content
            assert shaped["ok"] is True
            assert shaped["applied"][0]["control"] == "cutoff"
            assert shaped["applied"][0]["after"] > 0.4

    run(exercise)


# ---------------------------------------------------------------------------
# 5. Wave MF1 Regression Tests (MR1-H2, MR1-H3, MR1-L1, MR1-M4, MR1-L2)
# ---------------------------------------------------------------------------


def test_mr1_h2_inverted_stereo_separation_polarity_profile_and_fuzzy():
    # Fruity Reeverb 2, Maximus, and fuzzy-matched FL "Stereo separation":
    # 0.0 = 100% separated (widest), 0.5 = 0%, 1.0 = 100% merged (mono).
    cases = [
        ("Fruity Reeverb 2", [{"idx": 0, "name": "Stereo separation", "value": 0.5, "value_string": "0%"}]),
        ("Maximus", [{"idx": 0, "name": "Master stereo separation", "value": 0.5, "value_string": "0%"}]),
        ("Unknown FL Spatial FX", [{"idx": 0, "name": "Stereo separation", "value": 0.5, "value_string": "0%"}]),
        ("Unknown FL Multi FX", [{"idx": 0, "name": "Mid StereoSeparation", "value": 0.5, "value_string": "0%"}]),
    ]
    for plugin_name, params in cases:
        smap = plugin_semantics.map_plugin_parameters(plugin_name, params)
        assert smap["controls"]["stereo_width"]["polarity"] == -1, plugin_name

        wider = plugin_semantics.plan_sound_shape(smap, macro="wider", intensity=0.5)
        w_ctrl = {c["control"]: c for c in wider["changes"]}["stereo_width"]
        assert w_ctrl["target"] < 0.5 and w_ctrl["delta"] < 0, f"{plugin_name} wider: {w_ctrl}"

        narrower = plugin_semantics.plan_sound_shape(smap, macro="narrower", intensity=0.5)
        n_ctrl = {c["control"]: c for c in narrower["changes"]}["stereo_width"]
        assert n_ctrl["target"] > 0.5 and n_ctrl["delta"] > 0, f"{plugin_name} narrower: {n_ctrl}"

        tight = plugin_semantics.plan_sound_shape(smap, macro="tighter_bass", intensity=0.5)
        t_ctrl = {c["control"]: c for c in tight["changes"]}["stereo_width"]
        assert t_ctrl["target"] > 0.5 and t_ctrl["delta"] > 0, f"{plugin_name} tighter_bass: {t_ctrl}"

        pad = plugin_semantics.plan_sound_shape(smap, macro="pad_swell", intensity=0.5)
        p_ctrl = {c["control"]: c for c in pad["changes"]}["stereo_width"]
        assert p_ctrl["target"] < 0.5, f"{plugin_name} pad_swell: {p_ctrl}"

    # Hand-crafted semantic_map without explicit polarity still honors "Stereo separation" name.
    manual_map = {
        "plugin": "Custom FX",
        "profile": None,
        "profile_matched": False,
        "controls": {
            "stereo_width": {"index": 0, "name": "Stereo separation", "value": 0.5, "display": "0%", "confidence": 0.88},
        },
    }
    w_manual = plugin_semantics.plan_sound_shape(manual_map, macro="wider", intensity=0.5)["changes"][0]
    assert w_manual["target"] < 0.5

    # Standard VST "Stereo Width" retains normal +1 polarity.
    normal_map = plugin_semantics.map_plugin_parameters(
        "Acme Stereo Synth",
        [{"idx": 0, "name": "Stereo Width", "value": 0.5, "value_string": "100%"}],
    )
    assert normal_map["controls"]["stereo_width"]["polarity"] == 1
    assert plugin_semantics.plan_sound_shape(normal_map, macro="wider", intensity=0.5)["changes"][0]["target"] > 0.5
    assert plugin_semantics.plan_sound_shape(normal_map, macro="narrower", intensity=0.5)["changes"][0]["target"] < 0.5


def test_mr1_h3_real_fl26_parameter_names_for_peq2_delay3_and_limiter():
    # 1. Fruity Parametric EQ 2: real FL 26.1.7 "Band N width" labels must hit curated resonance
    #    and must NEVER be hijacked as fuzzy stereo_width.
    peq2_params = [
        {"idx": 0, "name": "Main level", "value": 0.5, "value_string": "0.0 dB"},
        {"idx": 1, "name": "Band 1 freq", "value": 0.1, "value_string": "40 Hz"},
        {"idx": 2, "name": "Band 1 width", "value": 0.5, "value_string": "50%"},
        {"idx": 3, "name": "Band 4 freq", "value": 0.5, "value_string": "1000 Hz"},
        {"idx": 4, "name": "Band 4 width", "value": 0.4, "value_string": "40%"},
        {"idx": 5, "name": "Band 7 freq", "value": 0.9, "value_string": "14 kHz"},
        {"idx": 6, "name": "Band 7 width", "value": 0.5, "value_string": "50%"},
    ]
    peq2_map = plugin_semantics.map_plugin_parameters("Fruity Parametric EQ 2", peq2_params)
    assert peq2_map["controls"]["resonance"]["index"] == 4
    assert peq2_map["controls"]["resonance"]["confidence"] >= 0.95
    assert "stereo_width" not in peq2_map["controls"]

    # Band 1 width fallback when Band 4 is absent, plus fuzzy exclusion for band/filter/eq width.
    peq2_b1 = plugin_semantics.map_plugin_parameters("Fruity Parametric EQ 2", [
        {"idx": 1, "name": "Band 1 width", "value": 0.5, "value_string": "50%"},
    ])
    assert peq2_b1["controls"]["resonance"]["index"] == 1
    assert peq2_b1["controls"]["resonance"]["confidence"] >= 0.95
    assert "stereo_width" not in peq2_b1["controls"]

    unknown_eq = plugin_semantics.map_plugin_parameters("Acme Parametric EQ", [
        {"idx": 0, "name": "Band 1 width", "value": 0.5, "value_string": "50%"},
        {"idx": 1, "name": "Filter width", "value": 0.5, "value_string": "50%"},
        {"idx": 2, "name": "EQ width", "value": 0.5, "value_string": "50%"},
    ])
    assert "stereo_width" not in unknown_eq["controls"]

    # 2. Fruity Delay 3: real FL 26.1.7 "Output wet"/"Output dry" beat "Input wet" (curated & fuzzy).
    d3_params = [
        {"idx": 0, "name": "Input wet", "value": 0.8, "value_string": "80%"},
        {"idx": 1, "name": "Output wet", "value": 0.35, "value_string": "35%"},
        {"idx": 2, "name": "Output dry", "value": 1.0, "value_string": "100%"},
        {"idx": 3, "name": "Delay time", "value": 0.5, "value_string": "250 ms"},
    ]
    d3_map = plugin_semantics.map_plugin_parameters("Fruity Delay 3", d3_params)
    assert d3_map["controls"]["wet"]["index"] == 1 and d3_map["controls"]["wet"]["confidence"] == 1.0
    assert d3_map["controls"]["dry"]["index"] == 2 and d3_map["controls"]["dry"]["confidence"] == 1.0

    unknown_delay = plugin_semantics.map_plugin_parameters("Acme Tape Echo", [
        {"idx": 0, "name": "Input wet", "value": 0.8, "value_string": "80%"},
        {"idx": 1, "name": "Output wet", "value": 0.3, "value_string": "30%"},
    ])
    assert unknown_delay["controls"]["wet"]["index"] == 1

    # 3. Fruity Limiter: real FL 26.1.7 labels hit curated confidence >= 0.95.
    lim_params = [
        {"idx": 0, "name": "Gain", "value": 0.5, "value_string": "0.0 dB"},
        {"idx": 1, "name": "Saturation threshold", "value": 1.0, "value_string": "0.0 dB"},
        {"idx": 2, "name": "Limiter ceiling", "value": 0.8, "value_string": "-0.3 dB"},
        {"idx": 3, "name": "Limiter attack time", "value": 0.1, "value_string": "2.0 ms"},
        {"idx": 4, "name": "Limiter release time", "value": 0.3, "value_string": "60.0 ms"},
        {"idx": 5, "name": "Comp threshold", "value": 0.6, "value_string": "-12.0 dB"},
        {"idx": 6, "name": "Comp ratio", "value": 0.65, "value_string": "4.0:1"},
        {"idx": 7, "name": "Comp attack time", "value": 0.2, "value_string": "10.0 ms"},
        {"idx": 8, "name": "Comp release time", "value": 0.4, "value_string": "120.0 ms"},
    ]
    lim_map = plugin_semantics.map_plugin_parameters("Fruity Limiter", lim_params)
    assert lim_map["controls"]["ceiling"]["index"] == 2 and lim_map["controls"]["ceiling"]["confidence"] >= 0.95
    assert lim_map["controls"]["attack_ms"]["index"] == 7 and lim_map["controls"]["attack_ms"]["confidence"] >= 0.95
    assert lim_map["controls"]["release_ms"]["index"] == 8 and lim_map["controls"]["release_ms"]["confidence"] >= 0.95

    lim_only_map = plugin_semantics.map_plugin_parameters("Fruity Limiter", lim_params[:5])
    assert lim_only_map["controls"]["attack_ms"]["index"] == 3 and lim_only_map["controls"]["attack_ms"]["confidence"] >= 0.95
    assert lim_only_map["controls"]["release_ms"]["index"] == 4 and lim_only_map["controls"]["release_ms"]["confidence"] >= 0.95


def test_mr1_l1_profile_lookup_rejects_unanchored_substring_collisions():
    # Unrelated plugins containing alias substrings must NOT match curated profiles.
    for unrelated in (
        "Reflex",
        "FlexVerb",
        "TapeFlex",
        "Revitalizer",
        "SubMassive",
        "SubMassive (x64)",
        "HyperFlex VST3",
    ):
        assert plugin_semantics.get_plugin_profile(unrelated) is None, f"{unrelated!r} falsely matched"

    # Legitimate versioned / vendor-wrapped plugins still resolve accurately.
    for raw_name, expected in [
        ("Xfer Records - Serum v1.36", "Serum"),
        ("XferSerum v1.36", "Serum"),
        ("Image-Line FLEX", "FLEX"),
        ("FLEX (x64)", "FLEX"),
        ("Vital v1.5.5", "Vital"),
        ("Native Instruments Massive X v1.4", "Massive X"),
        ("ValhallaVintageVerb 3.0", "Valhalla VintageVerb"),
        ("Xfer Records OTT v1.37", "OTT"),
    ]:
        prof = plugin_semantics.get_plugin_profile(raw_name)
        assert prof is not None and prof["canonical_name"] == expected, f"{raw_name!r} -> {prof}"


def test_mr1_m4_plan_sound_shape_validates_display_targets_upfront():
    smap = _full_synth_semantic_map(0.5)

    # Valid finite numbers with recognized units and A:B ratios succeed.
    plan = plugin_semantics.plan_sound_shape(
        smap,
        controls={
            "cutoff": "2.4 kHz",
            "ratio": "4:1",
            "threshold": "-6.5 dB",
            "mix": "35%",
            "decay_time": "1.8 s",
            "pre_delay": "25 ms",
            "output_gain": "0.75",
        },
    )
    by_ctrl = {c["control"]: c for c in plan["changes"]}
    assert by_ctrl["ratio"]["mode"] == "display" and by_ctrl["ratio"]["target"] == "4:1"
    assert by_ctrl["cutoff"]["target"] == "2.4 kHz"

    # Non-numeric junk, inf/nan, zero-denominator ratios, and unknown units raise ValueError upfront.
    for bad in ("", "   ", "off", "Off", "nan", "NaN", "inf", "-inf", "-inf dB", "∞", "loud", "1:0", "4:0.0", "50 bananas"):
        with pytest.raises(ValueError):
            plugin_semantics.plan_sound_shape(smap, controls={"cutoff": bad})


def test_mr1_l2_resolve_semantic_target_and_fetch_live_params_edge_cases():
    # Channel targets always normalize slot to -1 (including legacy location='channel' + slot=0).
    assert plugin_tools._resolve_semantic_target(channel=0) == ("channel", 0, -1)
    assert plugin_tools._resolve_semantic_target(channel=0, slot=0) == ("channel", 0, -1)
    assert plugin_tools._resolve_semantic_target(index=0, slot=0, location="channel") == ("channel", 0, -1)
    assert plugin_tools._resolve_semantic_target(track=2, slot=1) == ("mixer", 2, 1)
    assert plugin_tools._resolve_semantic_target(index=2, slot=1, location="mixer") == ("mixer", 2, 1)

    # Reject bools for channel, track, slot, and index.
    for bad_kwargs in (
        {"channel": True},
        {"track": False, "slot": 0},
        {"track": 1, "slot": True},
        {"channel": 0, "slot": False},
        {"index": True},
        {"index": 0, "slot": True, "location": "channel"},
        {"index": 1, "slot": False, "location": "mixer"},
    ):
        with pytest.raises(ValueError, match="not bool"):
            plugin_tools._resolve_semantic_target(**bad_kwargs)

    # Reject conflicting index alongside explicit channel or track.
    for conflict_kwargs in (
        {"channel": 0, "index": 0},
        {"channel": 0, "index": 1},
        {"track": 2, "slot": 0, "index": 2},
        {"track": 2, "slot": 0, "index": 3},
    ):
        with pytest.raises(ValueError, match="not both"):
            plugin_tools._resolve_semantic_target(**conflict_kwargs)

    # _fetch_live_plugin_params rejects bool/bad raw_idx and guards None/non-numeric/non-finite values.
    class _WeirdParamsBridge:
        def call(self, action: str, **kw: Any) -> dict[str, Any]:
            if action == "plugins.name":
                return {"ok": True, "name": "Serum"}
            if action == "plugins.params":
                return {
                    "total": 6,
                    "params": [
                        {"idx": True, "name": "BoolIdx", "value": 0.5},
                        {"idx": "bad", "name": "StrIdx", "value": 0.5},
                        {"idx": 0, "name": "Fil Cutoff", "value": None, "value_string": ""},
                        {"idx": 1, "name": "Fil Reso", "value": "not-a-float", "value_string": ""},
                        {"idx": 2, "name": "Dist Drive", "value": True, "value_string": ""},
                        {"idx": 3, "name": "Rev Mix", "value": float("nan"), "value_string": ""},
                    ],
                }
            return {"ok": True}

    name, params = plugin_tools._fetch_live_plugin_params(
        _WeirdParamsBridge(), location="channel", index=0, slot=-1,
    )
    assert name == "Serum"
    assert [p["index"] for p in params] == [0, 1, 2, 3]
    assert all(p["value"] == 0.0 for p in params)


def test_mr1_m4_and_l2_plugin_shape_sound_errors_clamped_verified_and_empty_controls(monkeypatch, tmp_path):
    class _PartialFailBridge(_MockPluginBridge):
        def call(self, action: str, **p: Any) -> dict[str, Any]:
            self.calls.append((action, dict(p)))
            if action == "project.saveUndo":
                return {"ok": True}
            if action == "plugins.name":
                return {"ok": True, "name": "Fruity Limiter"}
            if action == "plugins.params":
                return {
                    "total": 3,
                    "params": [
                        {"idx": 0, "name": "Comp threshold", "value": 0.5, "value_string": "-12.0 dB"},
                        {"idx": 1, "name": "Limiter ceiling", "value": 0.8, "value_string": "-0.3 dB"},
                        {"idx": 2, "name": "Comp ratio", "value": 0.5, "value_string": "1:1.0"},
                    ],
                }
            if action == "plugins.setParamValue":
                pid = int(p["param"])
                if pid == 1:
                    raise ValueError("Bridge rejected parameter 1")
                if pid == 2:
                    return {
                        "value": 1.0,
                        "value_string": "20.0:1",
                        "target": str(p["target"]),
                        "clamped": True,
                        "verified": False,
                        "range": ["1:10.0", "20.0:1"],
                    }
                return {
                    "value": 0.4,
                    "value_string": "-18.0 dB",
                    "target": str(p["target"]),
                    "clamped": False,
                    "verified": True,
                    "range": ["-60.0 dB", "0.0 dB"],
                }
            return {"ok": True}

    bridge = _PartialFailBridge({})
    monkeypatch.setattr(plugin_tools, "get_client", lambda: bridge)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "plugin_map_cache.json"))
    monkeypatch.setenv("FLMCP_STATE_DIR", str(tmp_path / "state"))

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            # 1. Invalid display target rejected upfront during dry_run=True (no writes!).
            err_res = await client.call_tool("plugin_shape_sound", {
                "track": 1,
                "slot": 0,
                "controls": {"threshold": "off"},
                "dry_run": True,
            })
            assert err_res.is_error is True

            # 2. Empty controls={} without macro/intent does not falsely enter semantic mode.
            empty_res = await client.call_tool("plugin_shape_sound", {
                "channel": 0,
                "controls": {},
            })
            assert empty_res.is_error is True

            # 2b. Empty controls={} alongside legacy intent does NOT raise semantic/intent conflict.
            legacy_preview = (await client.call_tool("plugin_shape_sound", {
                "index": 0,
                "location": "channel",
                "intent": "brighter",
                "controls": {},
                "dry_run": True,
            })).structured_content
            assert legacy_preview["ok"] is True and legacy_preview["dry_run"] is True

            # 3. Mid-batch RPC ValueError + clamped/unverified propagation:
            #    Does NOT crash; reports earlier success, middle error, and later clamped/unverified!
            res = (await client.call_tool("plugin_shape_sound", {
                "track": 1,
                "slot": 0,
                "controls": {
                    "threshold": "-18 dB",
                    "ceiling": "-1 dB",
                    "ratio": "50:1",
                },
                "dry_run": False,
            })).structured_content
            assert res["ok"] is False
            assert res["all_verified"] is False
            assert len(res["errors"]) == 1
            assert res["errors"][0]["control"] == "ceiling"
            assert "Bridge rejected parameter 1" in res["errors"][0]["error"]

            by_app = {row["control"]: row for row in res["applied"]}
            assert by_app["threshold"]["ok"] is True
            assert by_app["threshold"]["verified"] is True
            assert by_app["threshold"]["clamped"] is False
            assert by_app["threshold"]["range"] == ["-60.0 dB", "0.0 dB"]

            assert by_app["ceiling"]["ok"] is False
            assert by_app["ceiling"]["verified"] is False
            assert "Bridge rejected parameter 1" in by_app["ceiling"]["error"]

            assert by_app["ratio"]["ok"] is False
            assert by_app["ratio"]["verified"] is False
            assert by_app["ratio"]["clamped"] is True
            assert by_app["ratio"]["range"] == ["1:10.0", "20.0:1"]

            by_ch = {row["control"]: row for row in res["changes"]}
            assert by_ch["ceiling"]["ok"] is False and "error" in by_ch["ceiling"]
            assert by_ch["ratio"]["clamped"] is True and by_ch["ratio"]["verified"] is False

            # 4. Unverified-only case (no RPC exceptions, just clamped verified=False) still sets ok=False & all_verified=False!
            clamped_only = (await client.call_tool("plugin_shape_sound", {
                "track": 1,
                "slot": 0,
                "controls": {"ratio": "50:1"},
                "dry_run": False,
            })).structured_content
            assert clamped_only["ok"] is False
            assert clamped_only["all_verified"] is False
            assert clamped_only["errors"] == []
            assert clamped_only["applied"][0]["clamped"] is True
            assert clamped_only["applied"][0]["range"] == ["1:10.0", "20.0:1"]

    run(exercise)


# ---------------------------------------------------------------------------
# 6. Honest Verification Metadata, Live Learned Profile Cache & Verify CLI
# ---------------------------------------------------------------------------


def _snapshot_dir(path: Any) -> dict[str, tuple[int, int]]:
    from pathlib import Path

    p = Path(path)
    if not p.exists():
        return {}
    return {
        str(f.relative_to(p)): (f.stat().st_size, f.stat().st_mtime_ns)
        for f in p.rglob("*")
        if f.is_file()
    }


def test_profile_verification_honest_classification(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_STATE_DIR", str(tmp_path / "empty_state"))
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)

    expected_verified = frozenset({
        "Sytrus",
        "3x Osc",
        "FLEX",
        "Fruity Parametric EQ 2",
        "Fruity Limiter",
        "Fruity Reeverb 2",
        "Fruity Delay 3",
    })
    assert plugin_semantics.VERIFIED_LIVE_PLUGINS == expected_verified

    for plugin_name in sorted(_PROFILE_SAMPLE_PARAMS):
        raw_params = [
            {"idx": i, "name": label, "value": 0.5, "value_string": "50%"}
            for i, (label, _sem) in enumerate(_PROFILE_SAMPLE_PARAMS[plugin_name])
        ]
        mapped = plugin_semantics.map_plugin_parameters(plugin_name, raw_params)
        expected_ver = "verified_live" if plugin_name in expected_verified else "curated_unverified_vst"
        assert mapped["profile_matched"] is True
        assert mapped["profile_verification"] == expected_ver, f"{plugin_name}: {mapped}"

    unknown = plugin_semantics.map_plugin_parameters(
        "Acme Nebula Synth 9000",
        [{"idx": 0, "name": "Filter 1 Cutoff", "value": 0.5, "value_string": "1.2 kHz"}],
    )
    assert unknown["profile_matched"] is False
    assert unknown["profile_verification"] == "heuristic_fuzzy"


def test_live_learned_profile_roundtrip_and_priority_override(monkeypatch, tmp_path):
    from pathlib import Path

    home_state = Path.home() / ".flmcp" / "state"
    before_home = _snapshot_dir(home_state)
    state_dir = tmp_path / "learned_state"
    monkeypatch.setenv("FLMCP_STATE_DIR", str(state_dir))
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    custom_params = [
        {"idx": 0, "name": "MIDI CC #1", "value": 0.0, "value_string": "0"},
        {"idx": 1, "name": "Filter 1 Cutoff", "value": 0.55, "value_string": "1.8 kHz"},
        {"idx": 2, "name": "Filter 1 Resonance", "value": 0.30, "value_string": "30%"},
        {"idx": 3, "name": "Stereo separation", "value": 0.50, "value_string": "0%"},
        {"idx": 4, "name": "Master Volume", "value": 0.80, "value_string": "-2.0 dB"},
    ]
    verb_params = [
        {"idx": 0, "name": "Mix", "value": 0.25, "value_string": "25%"},
        {"idx": 1, "name": "Decay", "value": 0.40, "value_string": "1.8 s"},
        {"idx": 2, "name": "LowCut", "value": 0.15, "value_string": "80 Hz"},
    ]
    bridge = _MockPluginBridge({
        ("channel", 0, -1): ("Acme Custom Synth", custom_params),
        ("mixer", 1, 0): ("Valhalla VintageVerb", verb_params),
    })
    monkeypatch.setattr(plugin_tools, "get_client", lambda: bridge)

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            # 1. Before learning: unknown VST is heuristic_fuzzy, curated 3rd-party is curated_unverified_vst.
            m0 = (await client.call_tool("plugin_semantic_map", {"channel": 0})).structured_content
            assert m0["ok"] is True and m0["profile_matched"] is False
            assert m0["profile_verification"] == "heuristic_fuzzy"
            assert m0["profile_learned"] is False

            v0 = (await client.call_tool("plugin_semantic_map", {"track": 1, "slot": 0})).structured_content
            assert v0["profile_matched"] is True
            assert v0["profile_verification"] == "curated_unverified_vst"
            assert v0["profile_learned"] is False

            # 2. Offline lookup with learn_profile=True must NEVER persist to cache.
            off_try = (await client.call_tool("plugin_semantic_map", {
                "plugin_name": "Acme Custom Synth",
                "learn_profile": True,
            })).structured_content
            assert off_try["offline"] is True
            assert off_try["profile_learned"] is False
            assert plugin_semantics.get_learned_profile("Acme Custom Synth") is None

            # 3. Live channel learning persists verified_live profile and returns profile_learned=True.
            m1 = (await client.call_tool("plugin_semantic_map", {
                "channel": 0,
                "learn_profile": True,
            })).structured_content
            assert m1["profile_learned"] is True
            assert m1["profile_matched"] is True
            assert m1["profile_verification"] == "verified_live"
            assert m1["profile"] == "Acme Custom Synth"
            assert (state_dir / "plugin_profiles.json").is_file()

            cached = plugin_semantics.get_learned_profile("Acme Custom Synth")
            assert cached is not None
            assert cached["verified_live"] is True
            assert isinstance(cached["verified_at"], str) and cached["verified_at"].endswith("Z")
            assert cached["param_count"] == len(custom_params)
            assert cached["controls"]["cutoff"]["param_name"] == "Filter 1 Cutoff"
            assert cached["controls"]["cutoff"]["display_sample"] == "1.8 kHz"
            assert cached["controls"]["stereo_width"]["polarity"] == -1

            # 4. Subsequent live read without learn_profile=True uses learned cache (verified_live, conf 1.0).
            m2 = (await client.call_tool("plugin_semantic_map", {"channel": 0})).structured_content
            assert m2["profile_learned"] is False
            assert m2["profile_matched"] is True
            assert m2["profile_verification"] == "verified_live"
            assert m2["controls"]["cutoff"]["confidence"] == 1.0
            assert m2["controls"]["stereo_width"]["polarity"] == -1

            # 5. Mixer FX live learning upgrades curated_unverified_vst -> verified_live.
            v1 = (await client.call_tool("plugin_semantic_map", {
                "track": 1,
                "slot": 0,
                "learn_profile": True,
            })).structured_content
            assert v1["profile_learned"] is True
            assert v1["profile_verification"] == "verified_live"

    run(exercise)

    # 6. User live-learned profile takes priority OVER static curated PLUGIN_PROFILES!
    serum_params = [
        {"idx": 0, "name": "Fil Cutoff", "value": 0.40, "value_string": "800 Hz"},
        {"idx": 1, "name": "Serum2 Main Cutoff", "value": 0.65, "value_string": "2.4 kHz"},
        {"idx": 2, "name": "Stereo separation", "value": 0.50, "value_string": "0%"},
    ]
    before_override = plugin_semantics.map_plugin_parameters("Serum", serum_params)
    assert before_override["profile_verification"] == "curated_unverified_vst"
    assert before_override["controls"]["cutoff"]["index"] == 0

    plugin_semantics.save_learned_profile(
        "Serum",
        {
            "total_params": 3,
            "controls": {
                "cutoff": {"index": 1, "name": "Serum2 Main Cutoff", "display": "2.4 kHz", "polarity": 1},
                "stereo_width": {"index": 2, "name": "Stereo separation", "display": "0%", "polarity": -1},
            },
        },
        param_count=3,
    )
    after_override = plugin_semantics.map_plugin_parameters("Xfer Serum VST3", serum_params)
    assert after_override["profile_verification"] == "verified_live"
    assert after_override["profile_matched"] is True
    assert after_override["controls"]["cutoff"]["index"] == 1
    assert after_override["controls"]["cutoff"]["name"] == "Serum2 Main Cutoff"
    assert after_override["controls"]["cutoff"]["confidence"] == 1.0
    assert after_override["controls"]["stereo_width"]["polarity"] == -1

    # 7. clear_learned_profiles removes cache and restores static curated behavior.
    assert plugin_semantics.clear_learned_profiles() is True
    assert plugin_semantics.load_learned_profiles() == {}
    reverted = plugin_semantics.map_plugin_parameters("Serum", serum_params)
    assert reverted["profile_verification"] == "curated_unverified_vst"
    assert reverted["controls"]["cutoff"]["index"] == 0
    assert _snapshot_dir(home_state) == before_home


def test_learned_profile_respects_persist_state_disabled(monkeypatch, tmp_path):
    from pathlib import Path

    home_state = Path.home() / ".flmcp" / "state"
    before_home = _snapshot_dir(home_state)
    disabled_dir = tmp_path / "disabled_state"
    monkeypatch.setenv("FLMCP_STATE_DIR", str(disabled_dir))
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    res = plugin_semantics.save_learned_profile(
        "Serum",
        {"controls": {"cutoff": {"index": 0, "name": "Fil Cutoff", "display": "1 kHz", "polarity": 1}}},
        param_count=1,
    )
    assert res["verified_live"] is True
    assert res["persisted"] is False
    assert not disabled_dir.exists()
    assert plugin_semantics.load_learned_profiles() == {}
    assert plugin_semantics.get_learned_profile("Serum") is None
    assert plugin_semantics.clear_learned_profiles() is False

    bridge = _MockPluginBridge({
        ("channel", 0, -1): ("Serum", [{"idx": 0, "name": "Fil Cutoff", "value": 0.5, "value_string": "1 kHz"}]),
    })
    monkeypatch.setattr(plugin_tools, "get_client", lambda: bridge)

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            live = (await client.call_tool("plugin_semantic_map", {
                "channel": 0,
                "learn_profile": True,
            })).structured_content
            assert live["ok"] is True
            assert live["profile_learned"] is False
            assert live["profile_verification"] == "curated_unverified_vst"

    run(exercise)
    assert not disabled_dir.exists()
    assert _snapshot_dir(home_state) == before_home


def test_verify_vst_profiles_cli_offline_mocked_and_unreachable(monkeypatch, tmp_path, capsys):
    import importlib.util
    import json
    from pathlib import Path

    from fl_studio_mcp.protocol import RPCError

    home_state = Path.home() / ".flmcp" / "state"
    before_home = _snapshot_dir(home_state)
    state_dir = tmp_path / "cli_state"
    monkeypatch.setenv("FLMCP_STATE_DIR", str(state_dir))
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)

    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_vst_profiles.py"
    spec = importlib.util.spec_from_file_location("_test_verify_vst_cli", script)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    # 1. Unreachable FL Studio exits cleanly with code 2.
    class _DeadBridge:
        def ping(self) -> dict[str, Any]:
            raise RPCError("meta.ping", "bridge unavailable: FL Studio not running")

    assert cli_mod.main([], client=_DeadBridge()) == 2
    dead_cap = capsys.readouterr()
    assert "unreachable" in dead_cap.err.lower()

    assert cli_mod.main(["--json"], client=_DeadBridge()) == 2
    dead_json = capsys.readouterr()
    parsed_err = json.loads(dead_json.out)
    assert parsed_err["ok"] is False and "unreachable" in parsed_err["error"].lower()

    # 2. Mocked live FL Studio with channels (stock, empty sampler, 3rd-party) + mixer FX (unknown VST).
    class _LiveScanBridge:
        def __init__(self) -> None:
            self._plugins: dict[tuple[str, int, int], tuple[str, list[dict[str, Any]]]] = {
                ("channel", 0, -1): ("Sytrus", [
                    {"idx": 0, "name": "Filter 1 - Cutoff", "value": 0.5, "value_string": "50%"},
                    {"idx": 1, "name": "Filter 1 - Resonance", "value": 0.2, "value_string": "20%"},
                    {"idx": 2, "name": "MIDI CC #1", "value": 0.0, "value_string": "0"},
                ]),
                ("channel", 2, -1): ("Serum", [
                    {"idx": 0, "name": "Fil Cutoff", "value": 0.6, "value_string": "2.0 kHz"},
                    {"idx": 1, "name": "Fil Reso", "value": 0.25, "value_string": "25%"},
                    {"idx": 2, "name": "MasterVol", "value": 0.75, "value_string": "-3 dB"},
                    {"idx": 100, "name": "MIDI CC #0", "value": 0.0, "value_string": "0"},
                    {"idx": 101, "name": "MIDI CC #1", "value": 0.0, "value_string": "0"},
                ]),
                ("mixer", 1, 0): ("Acme Custom Reverb", [
                    {"idx": 0, "name": "Mix", "value": 0.30, "value_string": "30%"},
                    {"idx": 1, "name": "Reverb Decay", "value": 0.50, "value_string": "2.2 s"},
                    {"idx": 2, "name": "Low Cut", "value": 0.15, "value_string": "80 Hz"},
                    {"idx": 3, "name": "Pitch bend", "value": 0.5, "value_string": "0"},
                    {"idx": 4, "name": "Unmapped Widget", "value": 0.1, "value_string": "1"},
                ]),
            }

        def ping(self) -> dict[str, Any]:
            return {"ok": True, "fl_version": "26.2.0 (mock)", "bridge_version": "1.2.0"}

        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "channels.all":
                return {
                    "channels": [
                        {"index": 0, "name": "Sytrus Lead"},
                        {"index": 1, "name": "Kick Sampler"},
                        {"index": 2, "name": "Serum Bass"},
                    ]
                }
            if action == "mixer.allTracks":
                return {"tracks": [{"index": 0, "name": "Master"}, {"index": 1, "name": "Lead"}]}
            if action == "plugins.listMixerTrack":
                tr = int(p["track"])
                if tr == 1:
                    return {"slots": [{"slot": 0, "valid": True, "name": "Acme Custom Reverb"}]}
                return {"slots": [{"slot": 0, "valid": False, "name": None}]}
            key = (str(p.get("location", "channel")), int(p.get("index", 0)), int(p.get("slot", -1)))
            if action == "plugins.isValid":
                return {"valid": key in self._plugins}
            if key not in self._plugins:
                return {"ok": False, "error": f"No plugin at {key}"}
            name, plist = self._plugins[key]
            if action == "plugins.name":
                return {"ok": True, "name": name}
            if action == "plugins.params":
                off = int(p.get("offset", 0))
                lim = int(p.get("limit", 128))
                return {"total": len(plist), "params": plist[off : off + lim]}
            return {"ok": True}

    live_bridge = _LiveScanBridge()
    out_json = tmp_path / "vst_report.json"

    # Read-only scan writing JSON report + table.
    rc = cli_mod.main(["--json", str(out_json), "--state-dir", str(state_dir)], client=live_bridge)
    assert rc == 0
    table_out = capsys.readouterr().out
    assert "Sytrus" in table_out and "Serum" in table_out and "Acme Custom Reverb" in table_out
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["ok"] is True
    assert report["plugin_count"] == 3
    assert report["learned_count"] == 0
    assert report["by_verification"] == {
        "verified_live": 1,
        "curated_unverified_vst": 1,
        "heuristic_fuzzy": 1,
    }
    by_name = {row["plugin_name"]: row for row in report["plugins"]}
    assert by_name["Sytrus"]["profile_verification"] == "verified_live"
    assert by_name["Serum"]["profile_verification"] == "curated_unverified_vst"
    assert by_name["Serum"]["filtered_noise_params"] == 2
    assert by_name["Acme Custom Reverb"]["profile_verification"] == "heuristic_fuzzy"
    assert by_name["Acme Custom Reverb"]["location"] == "mixer"
    assert by_name["Acme Custom Reverb"]["track"] == 1 and by_name["Acme Custom Reverb"]["slot"] == 0
    assert by_name["Acme Custom Reverb"]["mapped_controls_count"] == 3
    assert by_name["Acme Custom Reverb"]["filtered_noise_params"] == 1

    # Learn scan persists all 3 plugins and upgrades every row to verified_live.
    rc_learn = cli_mod.main(["--learn", "--json", "--state-dir", str(state_dir)], client=live_bridge)
    assert rc_learn == 0
    learned_report = json.loads(capsys.readouterr().out)
    assert learned_report["ok"] is True
    assert learned_report["learned_count"] == 3
    assert learned_report["by_verification"] == {
        "verified_live": 3,
        "curated_unverified_vst": 0,
        "heuristic_fuzzy": 0,
    }
    cached_all = plugin_semantics.load_learned_profiles(base_dir=state_dir)
    assert {"Sytrus", "Serum", "Acme Custom Reverb"} <= set(cached_all)

    # Subsequent non-learn run sees all 3 plugins as verified_live.
    rc_verify = cli_mod.main(["--state-dir", str(state_dir)], client=live_bridge)
    assert rc_verify == 0
    after_table = capsys.readouterr().out
    assert "verified_live=3, curated_unverified_vst=0, heuristic_fuzzy=0" in after_table
    assert _snapshot_dir(home_state) == before_home


# ---------------------------------------------------------------------------
# 7. Wave WF-4 Regression Tests (WR2-H2, WR2-H4, WR2-H5, WR2-M1, WR2-M2, WR2-L3)
# ---------------------------------------------------------------------------


@pytest.mark.timing
def test_wr2_h2_learned_cache_exact_label_match_blocks_redos_and_guards_re_error(monkeypatch, tmp_path):
    import json
    import time

    state_dir = tmp_path / "redos_state"
    monkeypatch.setenv("FLMCP_STATE_DIR", str(state_dir))
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)

    # Plant a tampered plugin_profiles.json with a catastrophic ReDoS regex in patterns/exclude.
    state_dir.mkdir(parents=True, exist_ok=True)
    poisoned = {
        "schema_version": 1,
        "generation": 1,
        "saved_at": time.time(),
        "data": {
            "profiles": {
                "Poison Synth": {
                    "canonical_name": "Poison Synth",
                    "plugin": "Poison Synth",
                    "compact_key": "poisonsynth",
                    "aliases": [],
                    "verified_live": True,
                    "verified_at": "2026-01-01T00:00:00Z",
                    "param_count": 2,
                    "controls": {
                        "cutoff": {
                            "param_name": "Main Cutoff",
                            "patterns": ["^(a+)+$", "[unclosed"],
                            "exclude": ["^(a+)+$"],
                            "polarity": 1,
                            "safe_range": [0.1, 0.9],
                        },
                    },
                },
            },
        },
    }
    (state_dir / "plugin_profiles.json").write_text(json.dumps(poisoned), encoding="utf-8")

    adversarial_params = [
        {"idx": 0, "name": "a" * 35 + "!", "value": 0.5, "value_string": "50%"},
        {"idx": 1, "name": "Main_Cutoff", "value": 0.6, "value_string": "2.0 kHz"},
    ]
    t0 = time.perf_counter()
    mapped = plugin_semantics.map_plugin_parameters("Poison Synth", adversarial_params)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2, f"Potential ReDoS took {elapsed:.3f}s"
    assert mapped["profile_verification"] == "verified_live"
    assert mapped["controls"]["cutoff"]["index"] == 1
    assert mapped["controls"]["cutoff"]["confidence"] == 1.0

    # Invalid regex inside a curated profile is safely skipped via re.error guard.
    bad_profiles = dict(plugin_semantics.PLUGIN_PROFILES)
    bad_profiles["Serum"] = {
        **plugin_semantics.PLUGIN_PROFILES["Serum"],
        "controls": {
            "cutoff": {"patterns": ["[unclosed", r"^fil cutoff$"], "exclude": ["[broken"]},
        },
    }
    monkeypatch.setattr(plugin_semantics, "PLUGIN_PROFILES", bad_profiles)
    safe_map = plugin_semantics.map_plugin_parameters(
        "Serum", [{"idx": 0, "name": "Fil Cutoff", "value": 0.5, "value_string": "1 kHz"}],
        use_learned_cache=False,
    )
    assert safe_map["controls"]["cutoff"]["index"] == 0


def test_wr2_h5_live_cache_clear_respects_persist_disabled_with_base_dir_and_handles_oserror(monkeypatch, tmp_path):
    from fl_studio_mcp import state_store

    state_dir = tmp_path / "h5_state"
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)
    saved = plugin_semantics.save_learned_profile(
        "Acme Synth",
        {"controls": {"cutoff": {"index": 0, "name": "Cutoff", "display": "1 kHz", "polarity": 1}}},
        param_count=1,
        base_dir=state_dir,
    )
    assert saved["persisted"] is True
    cache_file = state_dir / "plugin_profiles.json"
    assert cache_file.is_file()

    # Even with explicit base_dir, clear_learned_profiles must refuse when persistence is disabled.
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    assert plugin_semantics.clear_learned_profiles(base_dir=state_dir) is False
    assert cache_file.is_file()

    # OSError / TimeoutError during update_state must warn and return persisted=False (never crash).
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)
    monkeypatch.setattr(state_store, "update_state", lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("lock busy")))
    failed = plugin_semantics.save_learned_profile(
        "Acme Synth",
        {"controls": {"cutoff": {"index": 0, "name": "Cutoff", "display": "1 kHz", "polarity": 1}}},
        param_count=1,
        base_dir=state_dir,
    )
    assert failed["persisted"] is False
    assert failed["canonical_name"] == "Acme Synth"


def test_wr2_m2_partial_relearn_honest_verified_live_learned_safe_range_and_no_override_poisoning(monkeypatch, tmp_path):
    state_dir = tmp_path / "m2_state"
    monkeypatch.setenv("FLMCP_STATE_DIR", str(state_dir))
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    # 1. Partial re-learn preserves previously learned controls not present in a simpler patch.
    first = plugin_semantics.save_learned_profile(
        "Acme Modular",
        {
            "total_params": 3,
            "controls": {
                "cutoff": {"index": 0, "name": "Main Cutoff", "display": "1 kHz", "polarity": 1},
                "resonance": {"index": 1, "name": "Main Reso", "display": "25%", "polarity": 1},
                "env_attack": {"index": 2, "name": "Amp Attack", "display": "10 ms", "polarity": 1},
            },
        },
        param_count=3,
    )
    assert first["persisted"] is True
    second = plugin_semantics.save_learned_profile(
        "Acme Modular",
        {
            "total_params": 1,
            "controls": {
                "cutoff": {"index": 0, "name": "Filter Cutoff", "display": "2 kHz", "polarity": 1},
            },
        },
        param_count=1,
    )
    assert second["persisted"] is True
    cached = plugin_semantics.get_learned_profile("Acme Modular")
    assert cached is not None
    assert cached["controls"]["cutoff"]["param_name"] == "Filter Cutoff"
    assert cached["controls"]["resonance"]["param_name"] == "Main Reso"
    assert cached["controls"]["env_attack"]["param_name"] == "Amp Attack"

    # 2. Honest verified_live: 0 learned matches must NOT claim verified_live.
    empty_unknown = plugin_semantics.map_plugin_parameters("Acme Modular", [])
    assert empty_unknown["controls"] == {}
    assert empty_unknown["profile_verification"] == "heuristic_fuzzy"
    assert empty_unknown["profile_matched"] is False

    unmatched_unknown = plugin_semantics.map_plugin_parameters(
        "Acme Modular", [{"idx": 0, "name": "Mystery Widget", "value": 0.5, "value_string": "50%"}],
    )
    assert unmatched_unknown["controls"] == {}
    assert unmatched_unknown["profile_verification"] == "heuristic_fuzzy"

    # Curated VST with learned profile whose learned controls don't match falls back to curated_unverified_vst.
    plugin_semantics.save_learned_profile(
        "Serum",
        {"controls": {"cutoff": {"index": 9, "name": "Serum2 Special Cutoff", "display": "1 kHz", "polarity": 1}}},
        param_count=10,
    )
    empty_serum = plugin_semantics.map_plugin_parameters("Serum", [])
    assert empty_serum["controls"] == {}
    assert empty_serum["profile_verification"] == "curated_unverified_vst"
    assert empty_serum["profile_matched"] is True

    curated_only_serum = plugin_semantics.map_plugin_parameters(
        "Serum", [{"idx": 0, "name": "Fil Cutoff", "value": 0.5, "value_string": "1 kHz"}],
    )
    assert curated_only_serum["controls"]["cutoff"]["index"] == 0
    assert curated_only_serum["profile_verification"] == "curated_unverified_vst"

    # 3. Planner honors learned safe_range & polarity from get_learned_profile.
    with monkeypatch.context() as mp:
        mp.setattr(
            plugin_semantics,
            "get_learned_profile",
            lambda _name, **_kw: {
                "canonical_name": "Acme Modular",
                "controls": {
                    "cutoff": {"param_name": "Filter Cutoff", "safe_range": [0.2, 0.65], "polarity": -1},
                },
            },
        )
        smap = {
            "plugin": "Acme Modular",
            "profile": "Acme Modular",
            "profile_matched": True,
            "controls": {
                "cutoff": {"index": 0, "name": "Filter Cutoff", "value": 0.5, "display": "50%", "confidence": 1.0},
            },
        }
        # brighter has positive cutoff delta, inverted by learned polarity=-1 -> moves downward, clamped >= 0.2.
        plan = plugin_semantics.plan_sound_shape(smap, macro="brighter", intensity=1.0)
        ch = plan["changes"][0]
        assert ch["target"] < 0.5 and ch["target"] >= 0.2
        # darker moves upward when polarity=-1, clamped at learned safe_range max 0.65!
        plan_dark = plugin_semantics.plan_sound_shape(smap, macro="darker", intensity=1.0)
        ch_d = plan_dark["changes"][0]
        assert ch_d["target"] == pytest.approx(0.65) and ch_d["clamped"] is True

    # 4. Prevent override poisoning: learn_profile=True ALWAYS keys cache by live_name, not plugin_name override.
    plugin_semantics.clear_learned_profiles()
    bridge = _MockPluginBridge({
        ("channel", 0, -1): ("Acme Unrelated Synth", [
            {"idx": 0, "name": "Fil Cutoff", "value": 0.5, "value_string": "1 kHz"},
        ]),
    })
    monkeypatch.setattr(plugin_tools, "get_client", lambda: bridge)

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert tools["plugin_semantic_map"].annotations.read_only_hint is True
            res = (await client.call_tool("plugin_semantic_map", {
                "channel": 0,
                "plugin_name": "Serum",
                "learn_profile": True,
            })).structured_content
            assert res["ok"] is True and res["profile_learned"] is True
            assert res["live_plugin"] == "Acme Unrelated Synth"
            assert res["profile"] == "Acme Unrelated Synth"

    run(exercise)
    assert plugin_semantics.get_learned_profile("Serum") is None
    assert plugin_semantics.get_learned_profile("Acme Unrelated Synth") is not None


def test_wr2_m1_plugin_semantics_facade_monkeypatch_parity(monkeypatch):
    # 1. load_learned_profiles patched on plugin_semantics takes effect in get_learned_profile.
    with monkeypatch.context() as mp:
        mp.setattr(
            plugin_semantics,
            "load_learned_profiles",
            lambda **_kw: {"Custom": {"canonical_name": "Custom", "compact_key": "custom", "controls": {}}},
        )
        assert plugin_semantics.get_learned_profile("Custom") is not None

    # 2. get_learned_profile, is_noise_parameter, and VERIFIED_LIVE_PLUGINS patched on plugin_semantics.
    with monkeypatch.context() as mp:
        mp.setattr(plugin_semantics, "get_learned_profile", lambda *_a, **_kw: None)
        mp.setattr(plugin_semantics, "VERIFIED_LIVE_PLUGINS", frozenset())
        mp.setattr(plugin_semantics, "is_noise_parameter", lambda name: name == "SkipMe")
        mapped = plugin_semantics.map_plugin_parameters(
            "Sytrus",
            [
                {"idx": 0, "name": "SkipMe", "value": 0.5, "value_string": ""},
                {"idx": 1, "name": "Filter 1 - Cutoff", "value": 0.5, "value_string": "50%"},
            ],
        )
        assert mapped["filtered_noise_params"] == 1
        assert mapped["profile_verification"] == "curated_unverified_vst"

    # 3. resolve_macro_name patched on plugin_semantics takes effect in plan_sound_shape.
    with monkeypatch.context() as mp:
        mp.setattr(plugin_semantics, "resolve_macro_name", lambda _m: "darker")
        plan = plugin_semantics.plan_sound_shape(_full_synth_semantic_map(0.5), macro="custom_alias", intensity=0.5)
        assert plan["macro"] == "darker"


def test_wr2_h4_l3_verify_vst_profiles_errors_layout_slots_punctuation_and_persist_warning(
    monkeypatch, tmp_path, capsys,
):
    import importlib.util
    import json
    from pathlib import Path

    from fl_studio_mcp import state_store

    script = Path(__file__).resolve().parents[1] / "scripts" / "verify_vst_profiles.py"
    spec = importlib.util.spec_from_file_location("_test_verify_vst_wf4", script)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    # 1. Mid-scan TimeoutError / ok=False on channels.all or mixer.allTracks exits 2 with JSON error (never plugin_count=0!).
    class _MidFailBridge:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def ping(self) -> dict[str, Any]:
            return {"ok": True, "fl_version": "26.2.0", "bridge_version": "1.2.0"}

        def call(self, action: str, **_p: Any) -> dict[str, Any]:
            if self.mode == "timeout" and action == "channels.all":
                raise TimeoutError("FL stopped responding")
            if self.mode == "ok_false" and action == "channels.all":
                return {"ok": False, "error": "bridge lost"}
            if self.mode == "mixer_fail" and action == "mixer.allTracks":
                return {"ok": False, "error": "mixer failed"}
            if self.mode == "params_fail":
                if action == "channels.all":
                    return {"channels": [{"index": 0, "name": "Synth"}]}
                if action == "plugins.isValid":
                    return {"valid": True}
                if action == "plugins.name":
                    return {"ok": True, "name": "Serum"}
                if action == "plugins.params":
                    return {"ok": False, "error": "Operation unsafe at current time"}
            return {"channels": [], "tracks": []}

    for fail_mode in ("timeout", "ok_false", "mixer_fail", "params_fail"):
        rc = cli_mod.main(["--json"], client=_MidFailBridge(fail_mode))
        assert rc == 2, fail_mode
        captured = capsys.readouterr()
        err_doc = json.loads(captured.out)
        assert err_doc["ok"] is False and err_doc["error"]

    # 2. Layout slots from mixer.allTracks(include_empty=True, layout=True) avoid plugins.listMixerTrack calls,
    #    and punctuation-only plugin names ("---") do not crash --learn.
    class _LayoutAndPunctBridge:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def ping(self) -> dict[str, Any]:
            return {"ok": True, "fl_version": "26.2.0", "bridge_version": "1.2.0"}

        def call(self, action: str, **p: Any) -> dict[str, Any]:
            self.calls.append((action, dict(p)))
            if action == "channels.all":
                return {"channels": [{"index": 0, "name": "Weird"}]}
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master", "slots": []},
                        {"index": 1, "name": "FX", "slots": [{"slot": 0, "name": "Acme Reverb", "enabled": True}]},
                    ]
                }
            if action == "plugins.isValid":
                return {"valid": True}
            if action == "plugins.name":
                if p.get("location") == "channel":
                    return {"ok": True, "name": "---"}
                return {"ok": True, "name": "Acme Reverb"}
            if action == "plugins.params":
                return {"total": 1, "params": [{"idx": 0, "name": "Filter 1 Cutoff", "value": 0.5, "value_string": "1 kHz"}]}
            raise AssertionError(f"Unexpected bridge call: {action} {p}")

    state_dir = tmp_path / "wf4_cli_state"
    monkeypatch.setenv("FLMCP_STATE_DIR", str(state_dir))
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)
    layout_bridge = _LayoutAndPunctBridge()
    rc_ok = cli_mod.main(["--learn", "--json", "--state-dir", str(state_dir)], client=layout_bridge)
    assert rc_ok == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["plugin_count"] == 2
    assert doc["learned_count"] == 1  # "---" skipped cleanly, "Acme Reverb" persisted
    assert ("mixer.allTracks", {"include_empty": True, "layout": True}) in layout_bridge.calls
    assert not any(act == "plugins.listMixerTrack" for act, _ in layout_bridge.calls)

    # 3. --learn with FLMCP_PERSIST_STATE=0 emits a clear warning to stderr and JSON.
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    rc_warn = cli_mod.main(["--learn", "--json", "--state-dir", str(tmp_path / "no_persist")], client=layout_bridge)
    assert rc_warn == 0
    warn_cap = capsys.readouterr()
    assert "FLMCP_PERSIST_STATE" in warn_cap.err
    warn_doc = json.loads(warn_cap.out)
    assert warn_doc["learned_count"] == 0
    assert warn_doc.get("warnings")

    # 4. --json PATH uses state_store.atomic_write_text and handles OSError cleanly.
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)
    monkeypatch.setattr(state_store, "atomic_write_text", lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("denied")))
    rc_io = cli_mod.main(["--json", str(tmp_path / "blocked.json")], client=layout_bridge)
    assert rc_io == 1
    io_cap = capsys.readouterr()
    assert "Could not write JSON report" in io_cap.err


# ---------------------------------------------------------------------------
# 8. Wave MP2-4 EDM Profile Cleanup, Fruity Stereo Shaper & Unified Macros
# ---------------------------------------------------------------------------


def test_mp2_4_fruity_balance_never_pans_hard_left_under_sub_pure():
    """EDM P0-3: Fruity Balance Panning must NEVER map to stereo_width or slam hard-left."""
    bal_params = [
        {"idx": 0, "name": "Panning", "value": 0.5, "value_string": "Centered"},
        {"idx": 1, "name": "Volume", "value": 0.8, "value_string": "0.0 dB"},
    ]
    mapped = plugin_semantics.map_plugin_parameters("Fruity Balance", bal_params, use_learned_cache=False)
    assert mapped["profile"] == "Fruity Balance"
    assert "output_gain" in mapped["controls"] and mapped["controls"]["output_gain"]["index"] == 1
    assert "stereo_width" not in mapped["controls"]

    for macro_name in ("sub_pure", "narrower", "tighter_bass", "wobble_sub", "sub_drop"):
        plan = plugin_semantics.plan_sound_shape(mapped, macro=macro_name, intensity=1.0)
        assert plan["ok"] is True
        assert all(c["index"] != 0 for c in plan["changes"]), (macro_name, plan["changes"])
        assert all(c["control"] != "stereo_width" for c in plan["changes"])
        assert "stereo_width" in plan["skipped_controls"]


def test_mp2_4_fruity_stereo_shaper_and_removed_false_mappings():
    """EDM P0-3 + P1-2 + P2-4: Fruity Stereo Shaper, cleaned Gross Beat/Peak Controller/Harmor, Phase Plant warp."""
    assert len(plugin_semantics.PLUGIN_PROFILES) == 40
    assert plugin_semantics.get_plugin_profile("Stereo Shaper", include_learned=False)["canonical_name"] == "Fruity Stereo Shaper"

    shaper = plugin_semantics.map_plugin_parameters(
        "Fruity Stereo Shaper",
        [
            {"idx": 0, "name": "Stereo separation", "value": 0.5, "value_string": "0%"},
            {"idx": 1, "name": "Delay", "value": 0.5, "value_string": "0 ms"},
            {"idx": 2, "name": "Phase", "value": 0.5, "value_string": "0 deg"},
            {"idx": 3, "name": "Mix", "value": 1.0, "value_string": "100%"},
            {"idx": 4, "name": "Post gain", "value": 0.8, "value_string": "0.0 dB"},
        ],
        use_learned_cache=False,
    )
    assert shaper["profile"] == "Fruity Stereo Shaper"
    assert shaper["controls"]["stereo_width"]["index"] == 0
    assert shaper["controls"]["stereo_width"]["polarity"] == -1
    assert shaper["controls"]["delay_time"]["index"] == 1
    assert "pre_delay" not in shaper["controls"]

    # EDM P1-2: 4 false mappings removed
    gb = plugin_semantics.map_plugin_parameters(
        "Gross Beat",
        [
            {"idx": 0, "name": "Volume mix level", "value": 1.0},
            {"idx": 1, "name": "Time mix level", "value": 1.0},
            {"idx": 2, "name": "Time slot", "value": 0.0},
            {"idx": 3, "name": "Volume slot", "value": 0.0},
            {"idx": 4, "name": "Tension", "value": 0.5},
            {"idx": 5, "name": "Declick", "value": 0.2},
        ],
        use_learned_cache=False,
    )
    assert "lfo_rate" not in gb["controls"]
    assert "lfo_depth" not in gb["controls"]
    assert gb["controls"]["mix"]["index"] == 0
    assert gb["controls"]["wet"]["index"] == 1

    pk = plugin_semantics.map_plugin_parameters(
        "Fruity Peak Controller",
        [
            {"idx": 0, "name": "Peak: Base", "value": 0.5},
            {"idx": 1, "name": "Peak: Volume", "value": 0.5},
            {"idx": 2, "name": "Peak: Tension", "value": 0.5},
            {"idx": 3, "name": "Peak: Decay", "value": 0.3},
            {"idx": 4, "name": "LFO: Speed", "value": 0.4},
            {"idx": 5, "name": "LFO: Volume", "value": 0.5},
        ],
        use_learned_cache=False,
    )
    assert "saturation" not in pk["controls"]
    assert "makeup_gain" not in pk["controls"]
    assert "output_gain" not in pk["controls"]
    assert pk["controls"]["threshold"]["index"] == 0
    assert pk["controls"]["release_ms"]["index"] == 3
    assert pk["controls"]["lfo_rate"]["index"] == 4
    assert pk["controls"]["lfo_depth"]["index"] == 5

    hm = plugin_semantics.map_plugin_parameters(
        "Harmor",
        [
            {"idx": 0, "name": "Filter 1 frequency", "value": 0.5},
            {"idx": 1, "name": "Harmonic blur amount", "value": 0.2},
            {"idx": 2, "name": "Prism amount", "value": 0.3},
        ],
        use_learned_cache=False,
    )
    assert "fm_amount" not in hm["controls"]
    assert hm["controls"]["cutoff"]["index"] == 0
    assert hm["controls"]["wt_warp"]["index"] == 2

    # EDM P2-4: Phase Plant "Phase Distortion" maps cleanly to wt_warp (not drive!)
    pp = plugin_semantics.map_plugin_parameters(
        "Phase Plant",
        [
            {"idx": 0, "name": "Phase Distortion", "value": 0.35},
            {"idx": 1, "name": "Osc 1 Phase Distortion Amount", "value": 0.40},
        ],
        use_learned_cache=False,
    )
    assert "wt_warp" in pp["controls"]
    assert pp["controls"]["wt_warp"]["index"] in (0, 1)
    assert 0.60 <= pp["controls"]["wt_warp"]["confidence"] <= 0.90


def test_mp2_4_plugin_shape_sound_schema_and_unified_edm_aliases(monkeypatch):
    """Verify plugin_shape_sound advertises all 21 macros and accepts unified EDM aliases."""
    assert len(plugin_semantics.SOUND_MACROS) == 21
    bridge = _MockPluginBridge({
        ("channel", 0, -1): ("Serum", [
            {"idx": 0, "name": "Fil Cutoff", "value": 0.5, "value_string": "1 kHz"},
            {"idx": 1, "name": "Fil Reso", "value": 0.2, "value_string": "20%"},
            {"idx": 2, "name": "A UnisonDetune", "value": 0.3, "value_string": "30%"},
            {"idx": 3, "name": "Sub Vol", "value": 0.3, "value_string": "30%"},
            {"idx": 4, "name": "LFO 1 Rate", "value": 0.3, "value_string": "1/4"},
            {"idx": 5, "name": "LFO 1 Amp", "value": 0.2, "value_string": "20%"},
            {"idx": 6, "name": "Dist Drive", "value": 0.2, "value_string": "20%"},
            {"idx": 7, "name": "Rev Width", "value": 0.5, "value_string": "100%"},
        ]),
    })
    monkeypatch.setattr(plugin_tools, "get_client", lambda: bridge)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            macro_desc = tools["plugin_shape_sound"].input_schema["properties"]["macro"]["description"]
            for m_name in (
                "supersaw", "reese_mid", "sub_pure", "neuro_growl", "acid_303",
                "fm_pluck", "chord_stab", "wobble_sub", "sub_drop",
            ):
                assert m_name in macro_desc, f"macro Field description missing {m_name!r}"

            for alias, expected_canon in [
                ("reese_bass", "reese_mid"),
                ("supersaw_lead", "supersaw"),
                ("pluck_arp", "fm_pluck"),
                ("acid", "acid_303"),
                ("neuro", "neuro_growl"),
                ("growl", "neuro_growl"),
                ("wobble", "wobble_sub"),
                ("sub_drop", "sub_drop"),
            ]:
                res = (await client.call_tool("plugin_shape_sound", {
                    "channel": 0,
                    "macro": alias,
                    "intensity": 0.8,
                    "dry_run": True,
                })).structured_content
                assert res["ok"] is True, (alias, res)
                assert res["macro"] == expected_canon, (alias, res["macro"])
                assert len(res["changes"]) >= 1

    run(exercise)
