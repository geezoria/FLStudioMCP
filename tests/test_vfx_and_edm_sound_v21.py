"""Tests for Wave MP1-4: FL Studio 2026 flvfx VFX Script Studio (18 templates +
controller trajectories), 6 missing stock FL EDM plugin profiles, electronic
synthesis controls/macros, and closed-loop mono-sub safety.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from fl_studio_mcp import closed_loop_sound as cls
from fl_studio_mcp import fl_script_studio as studio
from fl_studio_mcp import plugin_semantics
from fl_studio_mcp.plugin_semantics import _controls, _macros


# ---------------------------------------------------------------------------
# 1. FL Studio 2026 flvfx VFX Script Studio (18 Templates + Controller Sim)
# ---------------------------------------------------------------------------


def test_all_18_templates_present_and_all_vfx_emit_flvfx() -> None:
    all_tpls = studio.list_script_templates()
    vfx_tpls = studio.list_script_templates(kind="vfx")
    pr_tpls = studio.list_script_templates(kind="piano_roll")

    assert len(all_tpls) == 18
    assert len(vfx_tpls) == 10
    assert len(pr_tpls) == 8

    expected_new_vfx = {
        "vfx_sidechain_lfo",
        "vfx_trance_gate_ctrl",
        "vfx_macro_morph",
        "vfx_wobble_lfo",
    }
    expected_new_pr = {
        "pr_buildup_snare_roll",
        "pr_chord_arp_progression",
    }
    assert expected_new_vfx <= {t["id"] for t in vfx_tpls}
    assert expected_new_pr <= {t["id"] for t in pr_tpls}

    for tpl in vfx_tpls:
        gen = studio.generate_fl_script(tpl["id"])
        assert gen["ok"] is True
        # Real FL Studio 2026 requires `import flvfx as vfx`, NEVER bare `import vfx`.
        assert "import flvfx as vfx" in gen["code"], tpl["id"]
        assert re.search(r"^\s*import\s+vfx\b", gen["code"], re.MULTILINE) is None, tpl["id"]

        val = studio.validate_fl_script(gen["code"], kind="vfx")
        assert val["ok"] is True, (tpl["id"], val)
        sim = studio.simulate_vfx_script(gen["code"], ticks=32)
        assert sim["ok"] is True, (tpl["id"], sim)
        assert "controllers" in sim

    for tpl in pr_tpls:
        gen = studio.generate_fl_script(tpl["id"])
        assert gen["ok"] is True
        val = studio.validate_fl_script(gen["code"], kind="piano_roll")
        assert val["ok"] is True, (tpl["id"], val)
        sim = studio.simulate_piano_roll_script(gen["code"])
        assert sim["ok"] is True, (tpl["id"], sim)
        assert sim["output_count"] > 0


def test_backwards_compatible_vfx_and_flfx_custom_scripts() -> None:
    for imp in ("import vfx", "import flfx as vfx", "import flvfx as vfx"):
        code = (
            f"{imp}\n"
            "def createDialog():\n"
            "    form = vfx.ScriptDialog('Compat', 'Test')\n"
            "    form.addInputKnob('Gain', 0.8, 0.0, 1.0, hint='Velocity gain')\n"
            "    vfx.addOutputController('Env', 0.0)\n"
            "    return form\n"
            "def onTriggerVoice(v):\n"
            "    out = vfx.Voice(v)\n"
            "    out.velocity = v.velocity * float(vfx.context.form.getInputValue('Gain'))\n"
            "    out.trigger()\n"
            "def onTick():\n"
            "    vfx.setOutputController('Env', 0.75)\n"
        )
        val = studio.validate_fl_script(code, kind="vfx")
        assert val["ok"] is True, (imp, val)
        sim = studio.simulate_vfx_script(code, ticks=8)
        assert sim["ok"] is True, (imp, sim)
        assert sim["emitted_count"] == 3
        assert sim["controllers"]["Env"]["max"] == pytest.approx(0.75)


def test_mock_dialog_hint_groups_surface_and_combo_string_labels() -> None:
    # 1. Custom script with addGroup / endGroup / addInputSurface / hint kwargs on all controls
    code = (
        "import flvfx as vfx\n"
        "def createDialog():\n"
        "    form = vfx.ScriptDialog('Grouped', 'FL 2026 controls')\n"
        "    form.addGroup('Mod')\n"
        "    form.addInputKnob('Depth', 0.5, 0.0, 1.0, hint='Mod depth')\n"
        "    form.addInputKnobInt('Steps', 4, 1, 16, hint='Step count')\n"
        "    form.addInputCombo('Curve', ['Linear', 'Exponential', 'S-Curve'], 0, hint='Curve mode')\n"
        "    form.addInputCheckbox('Invert', 0, hint='Invert output')\n"
        "    form.addInputSurface('XY Pad', hint='Surface control')\n"
        "    form.endGroup()\n"
        "    vfx.addOutputController('Out', 0.0)\n"
        "    return form\n"
        "def onTick():\n"
        "    f = vfx.context.form\n"
        "    d = float(f.getInputValue('Mod: Depth'))\n"
        "    c = int(f.getInputValue('Curve'))\n"
        "    inv = bool(f.getInputValue('Mod: Invert'))\n"
        "    val = (d * (c + 1) / 3.0)\n"
        "    vfx.setOutputController('Out', 1.0 - val if inv else val)\n"
    )
    val = studio.validate_fl_script(code, kind="vfx")
    assert val["ok"] is True, val
    assert any(c["type"] == "surface" for c in val["controls_detected"])

    sim = studio.simulate_vfx_script(
        code,
        form_values={"curve": "exp", "Depth": 0.9, "Invert": False},
        ticks=6,
    )
    assert sim["ok"] is True, sim
    by_name = {c["name"]: c for c in sim["dialog_controls"]}
    assert by_name["Depth"]["group"] == "Mod"
    assert by_name["Depth"]["hint"] == "Mod depth"
    assert by_name["Curve"]["value"] == 1  # "exp" -> "Exponential" (index 1)
    assert by_name["XY Pad"]["type"] == "surface"
    # d=0.9, c=1 -> 0.9 * 2 / 3 = 0.6
    assert sim["controllers"]["Out"]["max"] == pytest.approx(0.6, abs=1e-4)

    # 2. String combo labels in generate_fl_script (e.g. params={"curve": "exp"})
    gen_cresc = studio.generate_fl_script("pr_velocity_crescendo", params={"curve": "exp"})
    assert gen_cresc["params"]["curve"] == 1

    gen_sc = studio.generate_fl_script("vfx_sidechain_lfo", params={"curve": "s_curve", "rate": "1/8"})
    assert gen_sc["params"]["curve"] == 2
    assert gen_sc["params"]["rate"] == 2

    gen_wob = studio.generate_fl_script("vfx_wobble_lfo", params={"shape": "tri", "rate": "1/16T"})
    assert gen_wob["params"]["shape"] == 1
    assert gen_wob["params"]["rate"] == 8

    # 3. String combo labels in simulate_piano_roll_script form_values
    sim_cresc = studio.simulate_piano_roll_script(
        gen_cresc["code"],
        input_notes=[
            {"midi": 60, "time": 0, "length": 48, "velocity": 0.5},
            {"midi": 62, "time": 96, "length": 48, "velocity": 0.5},
            {"midi": 64, "time": 192, "length": 48, "velocity": 0.5},
        ],
        form_values={"curve": "exp", "Start Vel": 0.2, "End Vel": 1.0, "Accent Downbeats": False},
    )
    assert sim_cresc["ok"] is True
    # Exponential at midpoint (t=0.5): 0.2 + 0.8 * 0.25 = 0.40 (strictly below linear 0.60)
    assert sim_cresc["output_notes"][1]["velocity"] == pytest.approx(0.4, abs=0.01)

    with pytest.raises(ValueError, match="did not match"):
        studio.generate_fl_script("pr_velocity_crescendo", params={"curve": "not_a_curve"})


def test_vfx_default_voice_hold_scales_with_ticks_for_rate_ticks_24() -> None:
    gen = studio.generate_fl_script(
        "vfx_euclidean_arp",
        params={"steps": 8, "pulses": 8, "rate_ticks": 24},
    )
    sim = studio.simulate_vfx_script(gen["code"], ticks=96)
    assert sim["ok"] is True, sim
    # Voices stay held for max(24, 96-4)=92 ticks, so ticks 0, 24, 48, 72 all emit notes!
    emitted_ticks = [v["tick"] for v in sim["emitted_voices"]]
    assert emitted_ticks == [0, 24, 48, 72]

    # Even when trigger_voices omits explicit length and triggers at tick 1, default hold scales with ticks
    sim_delayed = studio.simulate_vfx_script(
        gen["code"],
        trigger_voices=[{"note": 60, "tick": 1}],
        ticks=96,
    )
    assert sim_delayed["ok"] is True
    assert [v["tick"] for v in sim_delayed["emitted_voices"]] == [24, 48, 72]


def test_vfx_sidechain_lfo_beat_locked_duck_out_curve() -> None:
    gen = studio.generate_fl_script("vfx_sidechain_lfo", params={"curve": "exp", "depth": 1.0, "release": 0.55})
    sim = studio.simulate_vfx_script(gen["code"], ticks=192)
    assert sim["ok"] is True, sim
    assert "Duck Out" in sim["controllers"]

    duck = sim["controllers"]["Duck Out"]
    assert set(duck) == {"default", "min", "max", "samples_count", "duty_cycle", "waveform_preview"}
    assert duck["default"] == pytest.approx(1.0)
    assert duck["samples_count"] == 192
    assert len(duck["waveform_preview"]) == 192
    assert 0.0 < duck["duty_cycle"] < 1.0

    # PPQ=96: downbeats at tick 0 and tick 96 must duck < 0.1; 0.75 * PPQ (72, 168) must recover > 0.9
    wf = duck["waveform_preview"]
    assert wf[0] < 0.1
    assert wf[96] < 0.1
    assert wf[72] > 0.9
    assert wf[168] > 0.9
    assert duck["min"] < 0.1
    assert duck["max"] > 0.9

    # Depth=0.5 override caps ducking floor at 0.5
    sim_half = studio.simulate_vfx_script(gen["code"], form_values={"Depth": 0.5}, ticks=96)
    assert sim_half["ok"] is True
    assert sim_half["controllers"]["Duck Out"]["min"] == pytest.approx(0.5, abs=0.01)


def test_vfx_trance_gate_ctrl_16_step_modulation_and_smoothing() -> None:
    gen = studio.generate_fl_script(
        "vfx_trance_gate_ctrl",
        params={"steps_pattern": "1011011010111010", "depth": 0.95, "smoothing": 0.15},
    )
    sim = studio.simulate_vfx_script(gen["code"], ticks=384)
    assert sim["ok"] is True, sim
    assert "Gate Out" in sim["controllers"]
    gate = sim["controllers"]["Gate Out"]
    assert gate["samples_count"] == 384
    assert gate["min"] < 0.15
    assert gate["max"] > 0.95
    assert 0.25 < gate["duty_cycle"] < 0.80

    # Sparse pattern has strictly lower duty cycle than dense pattern
    sparse_sim = studio.simulate_vfx_script(
        gen["code"],
        form_values={"Step Pattern": "1000100010001000", "Smoothing": 0.0},
        ticks=384,
    )
    dense_sim = studio.simulate_vfx_script(
        gen["code"],
        form_values={"Step Pattern": "1111111111111110", "Smoothing": 0.0},
        ticks=384,
    )
    assert sparse_sim["ok"] is True and dense_sim["ok"] is True
    assert sparse_sim["controllers"]["Gate Out"]["duty_cycle"] < dense_sim["controllers"]["Gate Out"]["duty_cycle"]


def test_vfx_macro_morph_four_scaled_and_inverted_outputs() -> None:
    gen = studio.generate_fl_script("vfx_macro_morph", params={"curve": "linear"})
    sim_lo = studio.simulate_vfx_script(gen["code"], form_values={"Macro": 0.1}, ticks=16)
    sim_hi = studio.simulate_vfx_script(gen["code"], form_values={"Macro": 0.9}, ticks=16)
    assert sim_lo["ok"] is True and sim_hi["ok"] is True

    expected_ctrls = {"Cutoff", "FM", "Detune", "Reverb"}
    assert expected_ctrls <= set(sim_lo["controllers"])
    assert expected_ctrls <= set(sim_hi["controllers"])

    # Positive-scaled outputs rise with Macro; inverted Reverb drops as Macro rises!
    for pos_ctrl in ("Cutoff", "FM", "Detune"):
        assert sim_hi["controllers"][pos_ctrl]["max"] > sim_lo["controllers"][pos_ctrl]["max"] + 0.3
    assert sim_hi["controllers"]["Reverb"]["max"] < sim_lo["controllers"]["Reverb"]["max"] - 0.25


def test_vfx_wobble_lfo_all_shapes_and_rates() -> None:
    for shape in ("Sine", "Tri", "Saw", "Square"):
        gen = studio.generate_fl_script("vfx_wobble_lfo", params={"shape": shape, "rate": "1/8", "depth": 0.85})
        sim = studio.simulate_vfx_script(gen["code"], ticks=192)
        assert sim["ok"] is True, (shape, sim)
        lfo = sim["controllers"]["LFO Out"]
        assert lfo["samples_count"] == 192
        assert lfo["max"] - lfo["min"] >= 0.70, (shape, lfo)
        assert 0.0 <= lfo["min"] <= lfo["max"] <= 1.0

    # Extreme rate selector values 1/1 and 1/32T resolve via string labels cleanly
    for rate_lbl in ("1/1", "1/4T", "1/16", "1/32T"):
        gen_r = studio.generate_fl_script("vfx_wobble_lfo", params={"shape": "square", "rate": rate_lbl})
        sim_r = studio.simulate_vfx_script(gen_r["code"], ticks=96)
        assert sim_r["ok"] is True, (rate_lbl, sim_r)
        assert sim_r["controllers"]["LFO Out"]["samples_count"] == 96


def test_pr_buildup_snare_roll_acceleration_ramp_and_cutout() -> None:
    gen = studio.generate_fl_script(
        "pr_buildup_snare_roll",
        params={"bars": 4, "midi_note": 38, "start_vel": 0.3, "end_vel": 0.98, "pre_drop_cutout_beats": 1.0, "curve": "exp"},
    )
    sim = studio.simulate_piano_roll_script(gen["code"], ppq=96)
    assert sim["ok"] is True, sim
    notes = sim["output_notes"]
    assert all(n["midi"] == 38 for n in notes)

    # Bar 1..4 ticks = 0..1536; last beat cutout = 1440..1536 must be silent!
    assert max(n["time"] for n in notes) < 1440
    times = [n["time"] for n in notes]
    # Stage 1 (bar 1): quarter notes (spacing 96); Stage 2: 48; Stage 3: 24; Stage 4: 12
    bar1_gaps = [times[i + 1] - times[i] for i in range(3)]
    assert bar1_gaps == [96, 96, 96]
    stage4_notes = [n for n in notes if n["time"] >= 1152]
    assert len(stage4_notes) == 24  # 3 beats * 8 thirty-second hits per beat
    assert stage4_notes[1]["time"] - stage4_notes[0]["time"] == 12

    # Monotonically rising exponential velocity ramp
    vels = [n["velocity"] for n in notes]
    assert vels[0] == pytest.approx(0.3, abs=0.02)
    assert vels[-1] > 0.93
    assert all(vels[i] <= vels[i + 1] + 1e-6 for i in range(len(vels) - 1))

    # Pre-drop cutout=0.0 fills through final beat up to 1536
    sim_full = studio.simulate_piano_roll_script(
        gen["code"],
        form_values={"Pre-Drop Cutout Beats": 0.0},
        ppq=96,
    )
    assert sim_full["ok"] is True
    assert max(n["time"] for n in sim_full["output_notes"]) >= 1500


def test_pr_chord_arp_progression_multibar_octave_bounce_and_accents() -> None:
    gen = studio.generate_fl_script(
        "pr_chord_arp_progression",
        params={"rate": "1/16", "pattern": "Octave Bounce", "gate": 0.7, "octave_span": 2, "accent_boost": 0.15, "accent_every": 3},
    )
    held_chords = [
        # Bar 1: C minor triad
        {"midi": 60, "time": 0, "length": 384, "velocity": 0.72},
        {"midi": 63, "time": 0, "length": 384, "velocity": 0.72},
        {"midi": 67, "time": 0, "length": 384, "velocity": 0.72},
        # Bar 2: F minor triad
        {"midi": 65, "time": 384, "length": 384, "velocity": 0.72},
        {"midi": 68, "time": 384, "length": 384, "velocity": 0.72},
        {"midi": 72, "time": 384, "length": 384, "velocity": 0.72},
    ]
    sim = studio.simulate_piano_roll_script(gen["code"], input_notes=held_chords, ppq=96)
    assert sim["ok"] is True, sim
    assert sim["output_count"] == 32  # 2 bars * 16 sixteenth notes

    # Octave Bounce interleaves root and +12 octave: [60, 72, 63, 75, 67, 79, ...]
    first_six = [n["midi"] for n in sim["output_notes"][:6]]
    assert first_six == [60, 72, 63, 75, 67, 79]
    # Accent every 3 steps boosts step 0 and 3 above steps 1 and 2
    assert sim["output_notes"][0]["velocity"] > sim["output_notes"][1]["velocity"] + 0.1
    assert sim["output_notes"][3]["velocity"] > sim["output_notes"][2]["velocity"] + 0.1

    # Empty score falls back cleanly to a 4-bar minor chord progression
    sim_empty = studio.simulate_piano_roll_script(gen["code"], input_notes=[], ppq=96)
    assert sim_empty["ok"] is True
    assert sim_empty["output_count"] == 64


def test_flvfx_sandbox_security_and_nonfinite_controller_rejected() -> None:
    bad_scripts = [
        "import flvfx as vfx\nimport os\ndef onTick(): pass\n",
        "import flvfx as vfx\ndef onTick():\n    g = (x for x in [1])\n    _ = g.gi_frame\n",
        "import flvfx as vfx\ndef onTick():\n    _ = eval('1+1')\n",
        "import flvfx as vfx\ndef onTick():\n    _ = ().__class__.__subclasses__()\n",
    ]
    for code in bad_scripts:
        res = studio.validate_fl_script(code, kind="vfx")
        assert res["ok"] is False and res["errors"]

    nan_ctrl = (
        "import flvfx as vfx\n"
        "def onTick():\n"
        "    vfx.setOutputController('Broken', float('nan'))\n"
    )
    sim_nan = studio.simulate_vfx_script(nan_ctrl, ticks=4)
    assert sim_nan["ok"] is False
    assert "finite" in sim_nan["error"].lower()


# ---------------------------------------------------------------------------
# 2. Electronic Synthesis Ontology, 6 FL EDM Profiles & 7 EDM Macros
# ---------------------------------------------------------------------------


def test_electronic_controls_and_fuzzy_specs_defined_cleanly() -> None:
    new_controls = {
        "wt_pos",
        "wt_warp",
        "fm_amount",
        "lfo_rate",
        "lfo_depth",
        "filter_type",
        "mono_legato",
    }
    assert new_controls <= set(plugin_semantics.SEMANTIC_CONTROLS)
    assert len(plugin_semantics.SEMANTIC_CONTROLS) == 42

    for key in new_controls:
        meta = plugin_semantics.SEMANTIC_CONTROLS[key]
        lo, hi = meta["safe_range"]
        assert 0.0 <= lo < hi <= 1.0
        assert meta["group"] in {"osc", "mod", "filter", "pitch"}

    # Verify ELECTRONIC_FUZZY_SPECS covers all 7 new controls with clean regexes
    fuzzy_by_key = {entry[0]: entry for entry in _controls.ELECTRONIC_FUZZY_SPECS}
    assert set(fuzzy_by_key) == new_controls
    probe_labels = {
        "wt_pos": "Osc 1 Wavetable Position",
        "wt_warp": "Osc A Warp Amount",
        "fm_amount": "FM Depth",
        "lfo_rate": "LFO 1 Rate",
        "lfo_depth": "LFO 1 Depth",
        "filter_type": "Filter 1 Type",
        "mono_legato": "Mono/Legato",
    }
    for sem_key, label in probe_labels.items():
        _k, inc_rules, exc_rules, _kws = fuzzy_by_key[sem_key]
        norm = plugin_semantics._normalize_param_label(label)
        assert not any(re.search(ex, norm, re.IGNORECASE) for ex in exc_rules)
        assert any(re.search(pat, norm, re.IGNORECASE) for pat, _conf in inc_rules), (sem_key, label)


def test_six_new_fl_edm_plugin_profiles_and_aliases() -> None:
    assert len(plugin_semantics.PLUGIN_PROFILES) == 39

    new_fl_edm_fixtures: dict[str, list[tuple[str, str]]] = {
        "Fruity Love Philter": [
            ("Bank 1 - Filter cutoff", "cutoff"),
            ("Bank 1 - Filter resonance", "resonance"),
            ("Bank 1 - Filter mode", "filter_type"),
            ("Bank 1 - Waveshaper pre-amp", "filter_drive"),
            ("Bank 1 - Filter env amount", "filter_env_amount"),
            ("Bank 1 - Cut LFO speed", "lfo_rate"),
            ("Bank 1 - Cut LFO amount", "lfo_depth"),
            ("Bank 1 - Out mix", "mix"),
            ("Master volume", "output_gain"),
        ],
        "Gross Beat": [
            ("Volume mix", "mix"),
            ("Time mix", "wet"),
            ("Attack", "attack_ms"),
            ("Release", "release_ms"),
            ("Time slot", "lfo_rate"),
            ("Tension", "lfo_depth"),
        ],
        "Fruity Balance": [
            ("Volume", "output_gain"),
            ("Panning", "stereo_width"),
        ],
        "Fruity WaveShaper": [
            ("Pre amp", "drive"),
            ("Tension", "saturation"),
            ("Mix", "mix"),
            ("Post gain", "output_gain"),
        ],
        "Distructor": [
            ("Distortion - Preamp", "drive"),
            ("Distortion - Bias", "saturation"),
            ("Filter - Cutoff", "cutoff"),
            ("Filter - Resonance", "resonance"),
            ("Filter - Mode", "filter_type"),
            ("Distortion - Mix", "mix"),
            ("Chorus - Width", "stereo_width"),
            ("Distortion - Post gain", "output_gain"),
        ],
        "Fruity Peak Controller": [
            ("Peak: Base", "threshold"),
            ("Peak: Volume", "makeup_gain"),
            ("Peak: Decay", "release_ms"),
            ("LFO: Speed", "lfo_rate"),
            ("LFO: Volume", "lfo_depth"),
            ("Peak: Tension", "saturation"),
        ],
    }

    for plugin_name, sample in new_fl_edm_fixtures.items():
        raw_params = [
            {"idx": idx, "name": label, "value": 0.5, "value_string": "50%"}
            for idx, (label, _sem) in enumerate(sample)
        ]
        mapped = plugin_semantics.map_plugin_parameters(plugin_name, raw_params, use_learned_cache=False)
        assert mapped["profile_matched"] is True, plugin_name
        assert mapped["profile"] == plugin_name
        assert mapped["profile_verification"] == "curated_unverified_vst"
        indices = [c["index"] for c in mapped["controls"].values()]
        assert len(indices) == len(set(indices))
        for idx, (_label, sem_key) in enumerate(sample):
            assert sem_key in mapped["controls"], f"{plugin_name} missed {sem_key}"
            assert mapped["controls"][sem_key]["index"] == idx
            assert 0.95 <= mapped["controls"][sem_key]["confidence"] <= 1.0

    for alias, canonical in [
        ("Love Philter", "Fruity Love Philter"),
        ("GrossBeat", "Gross Beat"),
        ("FL Balance", "Fruity Balance"),
        ("WaveShaper", "Fruity WaveShaper"),
        ("FL Distructor", "Distructor"),
        ("Peak Controller", "Fruity Peak Controller"),
    ]:
        prof = plugin_semantics.get_plugin_profile(alias, include_learned=False)
        assert prof is not None and prof["canonical_name"] == canonical


def test_wavetable_fm_lfo_controls_wired_into_serum_vital_sytrus_harmor() -> None:
    synth_fixtures: dict[str, list[tuple[str, str]]] = {
        "Serum": [
            ("A WTPos", "wt_pos"),
            ("A Warp", "wt_warp"),
            ("A FM from B", "fm_amount"),
            ("LFO 1 Rate", "lfo_rate"),
            ("LFO 1 Amp", "lfo_depth"),
            ("Fil Type", "filter_type"),
            ("Mono", "mono_legato"),
        ],
        "Vital": [
            ("Osc 1 Wave Frame", "wt_pos"),
            ("Osc 1 Spectral Morph Amount", "wt_warp"),
            ("Osc 1 FM Amount", "fm_amount"),
            ("LFO 1 Frequency", "lfo_rate"),
            ("LFO 1 Depth", "lfo_depth"),
            ("Filter 1 Style", "filter_type"),
            ("Legato", "mono_legato"),
        ],
        "Sytrus": [
            ("Op 1 - Shape", "wt_pos"),
            ("Op 1 - Tension", "wt_warp"),
            ("Op 1 - Op 2 Mod", "fm_amount"),
            ("Main LFO Speed", "lfo_rate"),
            ("Main LFO Amount", "lfo_depth"),
            ("Filter 1 - Mode", "filter_type"),
            ("Mono key", "mono_legato"),
        ],
        "Harmor": [
            ("Timbre 1 & 2 mix", "wt_pos"),
            ("Prism amount", "wt_warp"),
            ("Harmonic blur amount", "fm_amount"),
            ("Filter 1 LFO speed", "lfo_rate"),
            ("Filter 1 LFO amount", "lfo_depth"),
            ("Filter 1 shape", "filter_type"),
            ("Legato", "mono_legato"),
        ],
    }

    for synth, rows in synth_fixtures.items():
        params = [{"idx": i, "name": lbl, "value": 0.5, "value_string": "50%"} for i, (lbl, _) in enumerate(rows)]
        mapped = plugin_semantics.map_plugin_parameters(synth, params, use_learned_cache=False)
        assert mapped["profile"] == synth
        for i, (_lbl, sem_key) in enumerate(rows):
            assert sem_key in mapped["controls"], f"{synth} missed {sem_key}"
            assert mapped["controls"][sem_key]["index"] == i
            assert mapped["controls"][sem_key]["confidence"] >= 0.95


def test_seven_edm_macros_plan_bounded_musical_shapes() -> None:
    edm_macros = ("supersaw", "reese_mid", "sub_pure", "neuro_growl", "acid_303", "fm_pluck", "chord_stab")
    assert len(plugin_semantics.SOUND_MACROS) == 19
    assert set(edm_macros) <= set(_macros.SOUND_MACROS)

    full_map: dict[str, Any] = {
        "plugin": "Serum",
        "profile": "Serum",
        "profile_matched": True,
        "controls": {
            key: {"index": idx, "name": key, "value": 0.5, "display": "50%", "confidence": 1.0}
            for idx, key in enumerate(sorted(plugin_semantics.SEMANTIC_CONTROLS))
        },
    }

    for m_name in edm_macros:
        plan = plugin_semantics.plan_sound_shape(full_map, macro=m_name, intensity=1.0)
        assert plan["ok"] is True
        assert plan["macro"] == m_name
        assert len(plan["changes"]) >= 6
        for ch in plan["changes"]:
            assert 0.0 <= ch["target"] <= 1.0

    # Musical invariants on key EDM macros
    sub_plan = {c["control"]: c["target"] for c in plugin_semantics.plan_sound_shape(full_map, macro="sub_pure", intensity=1.0)["changes"]}
    assert sub_plan["stereo_width"] == 0.0
    assert sub_plan["detune"] == 0.0
    assert sub_plan["sub_level"] >= 0.90

    reese_plan = {c["control"]: c["target"] for c in plugin_semantics.plan_sound_shape(full_map, macro="reese_mid", intensity=1.0)["changes"]}
    assert reese_plan["stereo_width"] >= 0.70
    assert reese_plan["detune"] >= 0.65
    assert reese_plan["sub_level"] <= 0.15

    neuro_plan = {c["control"]: c["target"] for c in plugin_semantics.plan_sound_shape(full_map, macro="neuro_growl", intensity=1.0)["changes"]}
    assert neuro_plan["wt_pos"] > 0.5
    assert neuro_plan["wt_warp"] > 0.5
    assert neuro_plan["fm_amount"] > 0.5
    assert neuro_plan["lfo_depth"] > 0.7

    # Aliases resolve cleanly
    for alias, canon in [("super_saw", "supersaw"), ("reese", "reese_mid"), ("pure_sub", "sub_pure"), ("neuro", "neuro_growl"), ("303", "acid_303"), ("stab", "chord_stab")]:
        assert plugin_semantics.resolve_macro_name(alias) == canon


# ---------------------------------------------------------------------------
# 3. Closed-Loop Sound Design: reese_mid, sub_pure & Mono-Sub Safety Hint
# ---------------------------------------------------------------------------


def test_reese_mid_sub_pure_and_reese_bass_profiles_and_convergence() -> None:
    assert "reese_mid" in cls.SOUND_TARGET_PROFILES
    assert "sub_pure" in cls.SOUND_TARGET_PROFILES
    assert cls.SOUND_TARGET_PROFILES["reese_bass"]["recommended_layers"] == ["reese_mid", "sub_pure"]
    # Single-layer reese_bass is mono-safe by default (stereo_width <= 0.5)
    assert cls.SOUND_TARGET_PROFILES["reese_bass"]["stereo_width"] <= 0.5

    start = {
        "filter_cutoff": 0.55,
        "filter_resonance": 0.45,
        "amp_attack": 0.45,
        "amp_decay": 0.45,
        "amp_sustain": 0.45,
        "sub_level": 0.45,
        "drive": 0.45,
        "stereo_width": 0.45,
    }
    for archetype in ("reese_bass", "reese_mid", "sub_pure"):
        eng = cls.SimulatedSynthEngine(start)
        tgt = cls.resolve_sound_target(intent=archetype)
        assert tgt["ok"] is True
        assert tgt["safety_hints"] == []
        assert tgt["mono_sub_warning"] is None

        res = cls.converge_sound_design(
            controls=eng.controls_map(),
            target=tgt,
            apply_fn=eng.apply,
            audition_fn=eng.audition,
            max_iterations=8,
        )
        assert res["ok"] is True, (archetype, res)
        assert res["reduction_pct"] >= 85.0, (archetype, res["reduction_pct"])


def test_mono_sub_safety_hint_fires_only_when_sub_and_width_exceed_thresholds() -> None:
    # Triggers when sub_ratio > 0.45 AND stereo_width > 0.5
    risky = {"sub_ratio": 0.60, "stereo_width": 0.65, "centroid_hz": 850.0}
    hint = cls.mono_sub_safety_hint(risky)
    assert hint is not None
    assert "sub_pure" in hint and "reese_mid" in hint

    resolved = cls.resolve_sound_target(target_features=risky)
    assert len(resolved["safety_hints"]) == 1
    assert resolved["mono_sub_warning"] == hint

    eng = cls.SimulatedSynthEngine({"sub_level": 0.85, "stereo_width": 0.85, "filter_cutoff": 0.25})
    res = cls.converge_sound_design(
        controls=eng.controls_map(),
        target=resolved,
        apply_fn=eng.apply,
        audition_fn=eng.audition,
        max_iterations=4,
    )
    assert res["ok"] is True
    assert res["safety_hints"]
    assert res["mono_sub_warning"] is not None

    # Exact threshold boundary (<= 0.45 or <= 0.50) does NOT trigger
    assert cls.mono_sub_safety_hint({"sub_ratio": 0.45, "stereo_width": 0.80}) is None
    assert cls.mono_sub_safety_hint({"sub_ratio": 0.80, "stereo_width": 0.50}) is None
    assert cls.mono_sub_safety_hint(cls.SOUND_TARGET_PROFILES["sub_pure"]) is None
    assert cls.mono_sub_safety_hint(cls.SOUND_TARGET_PROFILES["reese_mid"]) is None
