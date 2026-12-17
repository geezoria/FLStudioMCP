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
        ("Release", "release_ms"), ("Channel Linking", "stereo_width"),
    ],
    "Valhalla VintageVerb": [
        ("Mix", "mix"), ("Decay", "decay_time"), ("PreDelay", "pre_delay"),
        ("LowCut", "highpass_hz"), ("HighCut", "lowpass_hz"), ("Size", "stereo_width"),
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
    assert len(plugin_semantics.SOUND_MACROS) == 12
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
