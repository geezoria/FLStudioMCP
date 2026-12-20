"""Comprehensive tests for Producer Masterpiece Wave MP2-4:
- True FL Studio 2026 flvfx Voice subclass fidelity & sandboxed __build_class__
- Early-release chord strummer cancellation & zero-id() VFX templates
- Transport isPlaying=False bypass on sidechain & trance-gate controllers
- PPQ-relative Euclidean arp divisions & 384-tick controller default window
- Exact 1-arg AddInputSurface(preset_name) signature (outer + -I worker)
- Real FL Studio 2026 `.fst` VFX preset binary codec & installation
- Meter-aware (tsnum/tsden) & odd-bar Piano Roll scripts + snare pitch/filter ramps
- MP1-SEC-9 NaN/Inf validation, dialog caps, O(ticks+voices) bucketing & RLIMIT_AS
- Clean EDM plugin profiles, Fruity Stereo Shaper, Phase Plant warp, 21 unified
  macros/aliases, 7-D spectral_peakiness Acid 303 Q convergence & deduped hints.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import closed_loop_sound as cls
from fl_studio_mcp import fl_script_studio as studio
from fl_studio_mcp import path_guard, plugin_semantics
from fl_studio_mcp.plugin_semantics import _controls, _macros


# ---------------------------------------------------------------------------
# 1. Authentic FL Studio 2026 flvfx.Voice Subclass & __build_class__ Sandbox
# ---------------------------------------------------------------------------


def test_flvfx_plain_voice_has_no_auto_parent_voice_and_official_subclass_works() -> None:
    # 1. Plain vfx.Voice(incomingVoice) does NOT auto-attach parentVoice (matches real FL 2026!).
    broken_script = (
        "import flvfx as vfx\n"
        "def onTriggerVoice(incomingVoice):\n"
        "    v = vfx.Voice(incomingVoice)\n"
        "    v.trigger()\n"
        "def onReleaseVoice(incomingVoice):\n"
        "    for v in vfx.context.voices:\n"
        "        if v.parentVoice == incomingVoice:\n"
        "            v.release()\n"
    )
    bad_sim = studio.simulate_vfx_script(broken_script, ticks=16)
    assert bad_sim["ok"] is False
    assert "AttributeError" in bad_sim["error"]
    assert "parentVoice" in bad_sim["error"]

    # 2. Official FL Studio 2026 Default.fst idiom: class ModifiedVoice(vfx.Voice): parentVoice = None
    official_default = (
        "import flvfx as vfx\n"
        "\n"
        "class ModifiedVoice(vfx.Voice):\n"
        "    parentVoice = None\n"
        "\n"
        "def onTriggerVoice(incomingVoice):\n"
        "    v = ModifiedVoice(incomingVoice)\n"
        "    v.parentVoice = incomingVoice\n"
        "    v.trigger()\n"
        "\n"
        "def onTick():\n"
        "    for v in vfx.context.voices:\n"
        "        v.copyFrom(v.parentVoice)\n"
        "\n"
        "def onReleaseVoice(incomingVoice):\n"
        "    for v in vfx.context.voices:\n"
        "        if v.parentVoice == incomingVoice:\n"
        "            v.release()\n"
        "\n"
        "def createDialog():\n"
        "    return vfx.ScriptDialog('Default', 'Official FL 2026 passthrough')\n"
    )
    val = studio.validate_fl_script(official_default, kind="vfx")
    assert val["ok"] is True, val
    sim = studio.simulate_vfx_script(official_default, ticks=16)
    assert sim["ok"] is True, sim
    assert sim["emitted_count"] == 3
    assert sim["active_voices_remaining"] == 0


def test_guarded_build_class_blocks_sandbox_escapes_ast_and_runtime() -> None:
    # AST validator blocks metaclasses and dunder method definitions upfront
    ast_blocked = [
        "import flvfx as vfx\nclass Evil(vfx.Voice, metaclass=int):\n    pass\ndef onTick(): pass\n",
        "import flvfx as vfx\nclass Evil(vfx.Voice):\n    def __del__(self): pass\ndef onTick(): pass\n",
        "import flvfx as vfx\nclass Evil(vfx.Voice):\n    def __getattribute__(self, k): pass\ndef onTick(): pass\n",
        "import flvfx as vfx\nclass Evil(vfx.Voice):\n    __slots__ = ()\ndef onTick(): pass\n",
    ]
    for code in ast_blocked:
        res = studio.validate_fl_script(code, kind="vfx")
        assert res["ok"] is False and res["errors"], code

    # Runtime guarded __build_class__ blocks disallowed bases (e.g. Exception, int, list)
    for bad_base in ("int", "list", "dict", "Exception"):
        code = (
            f"import flvfx as vfx\n"
            f"class Sneaky({bad_base}):\n"
            f"    x = 1\n"
            f"def onTick():\n"
            f"    pass\n"
        )
        sim = studio.simulate_vfx_script(code, ticks=4)
        assert sim["ok"] is False, bad_base
        assert "not allowed" in sim["error"].lower()

    # Direct unit test of outer _make_safe_build_class defense-in-depth
    class _SafeBase:
        pass

    safe_bc = studio._make_safe_build_class((object, _SafeBase))
    env = {"__name__": "<test>", "__builtins__": {"__build_class__": safe_bc, "None": None, "int": int, "type": type}, "SafeBase": _SafeBase}
    exec("class OkSub(SafeBase):\n    parentVoice = None\n", env, env)
    assert issubclass(env["OkSub"], _SafeBase)

    with pytest.raises(TypeError, match="forbidden"):
        exec("class BadMeta(SafeBase, metaclass=type):\n    pass\n", env, env)
    with pytest.raises(TypeError, match="dunder"):
        exec("class BadDel(SafeBase):\n    def __del__(self): pass\n", env, env)
    with pytest.raises(TypeError, match="dunder"):
        exec("class BadGetAttr(SafeBase):\n    def __getattribute__(self, k): pass\n", env, env)
    with pytest.raises(TypeError, match="not allowed"):
        exec("class BadBase(int):\n    pass\n", env, env)


def test_all_10_vfx_templates_use_voice_subclasses_without_id_keys() -> None:
    vfx_tpls = studio.list_script_templates(kind="vfx")
    assert len(vfx_tpls) == 10
    for tpl in vfx_tpls:
        gen = studio.generate_fl_script(tpl["id"])
        code = gen["code"]
        assert "import flvfx as vfx" in code, tpl["id"]
        assert "(vfx.Voice):" in code, f"{tpl['id']} should subclass vfx.Voice"
        assert "parentVoice" in code, f"{tpl['id']} should track parentVoice"
        assert "id(" not in code, f"{tpl['id']} must not use fragile id() keys"
        assert "copyFrom" in code, f"{tpl['id']} should copy updates via copyFrom"
        assert studio.validate_fl_script(code, kind="vfx")["ok"] is True

        sim = studio.simulate_vfx_script(code)
        assert sim["ok"] is True, (tpl["id"], sim)
        assert sim["active_voices_remaining"] == 0, f"Hanging voices in {tpl['id']}: {sim}"


def test_vfx_chord_strummer_clean_release_and_early_strum_cancellation() -> None:
    gen = studio.generate_fl_script(
        "vfx_chord_strummer",
        params={"strum_ticks": 6, "direction": 0, "vel_curve": 0.1, "humanize": 0.0},
    )
    # 1. Normal full hold: all 3 chord tones strum at ticks 0, 6, 12 and release cleanly.
    sim_full = studio.simulate_vfx_script(
        gen["code"],
        trigger_voices=[
            {"note": 60, "tick": 0, "length": 20, "velocity": 0.8},
            {"note": 64, "tick": 0, "length": 20, "velocity": 0.8},
            {"note": 67, "tick": 0, "length": 20, "velocity": 0.8},
        ],
        ticks=24,
    )
    assert sim_full["ok"] is True, sim_full
    assert [v["tick"] for v in sim_full["emitted_voices"]] == [0, 6, 12]
    assert [v["note"] for v in sim_full["emitted_voices"]] == [60, 64, 67]
    assert sim_full["active_voices_remaining"] == 0

    # 2. Early parent release (length=3 < strum due ticks 6 & 12): un-triggered scheduled strums MUST be cancelled!
    sim_early = studio.simulate_vfx_script(
        gen["code"],
        trigger_voices=[
            {"note": 60, "tick": 0, "length": 3, "velocity": 0.8},
            {"note": 64, "tick": 0, "length": 3, "velocity": 0.8},
            {"note": 67, "tick": 0, "length": 3, "velocity": 0.8},
        ],
        ticks=20,
    )
    assert sim_early["ok"] is True, sim_early
    # Only note 60 (due at tick 0) fires; notes 64 (due 6) & 67 (due 12) were released at tick 3 and cancelled!
    assert [v["note"] for v in sim_early["emitted_voices"]] == [60]
    assert sim_early["active_voices_remaining"] == 0


def test_add_input_surface_enforces_exact_one_argument_fl26_signature() -> None:
    # Outer _MockScriptDialog: 1 arg works, 2+ args or hint kwarg raises TypeError.
    dlg = studio._MockScriptDialog("SurfaceTest", "")
    dlg.AddInputSurface("LFO_XY")
    dlg.addInputSurface("")
    assert [c["name"] for c in dlg.snapshot_controls()] == ["LFO_XY", ""]
    with pytest.raises(TypeError):
        dlg.AddInputSurface("XY", 0.5)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        dlg.addInputSurface("XY", hint="bad")  # type: ignore[call-arg]

    # Isolated -I worker: exact 1-arg AddInputSurface succeeds
    good_code = (
        "import flvfx as vfx\n"
        "def createDialog():\n"
        "    form = vfx.ScriptDialog('Surf', 'Test')\n"
        "    form.addInputSurface('LFO_XY')\n"
        "    return form\n"
        "def onTick():\n"
        "    pass\n"
    )
    ok_sim = studio.simulate_vfx_script(good_code, ticks=4)
    assert ok_sim["ok"] is True, ok_sim
    assert ok_sim["dialog_controls"][0]["type"] == "surface"
    assert ok_sim["dialog_controls"][0]["name"] == "LFO_XY"

    # Passing extra positional or hint keyword fails in -I worker just like real FL 2026!
    bad_code = (
        "import flvfx as vfx\n"
        "def createDialog():\n"
        "    form = vfx.ScriptDialog('Surf', 'Test')\n"
        "    form.addInputSurface('XY Pad', hint='Not supported in FL 2026')\n"
        "    return form\n"
        "def onTick():\n"
        "    pass\n"
    )
    bad_sim = studio.simulate_vfx_script(bad_code, ticks=4)
    assert bad_sim["ok"] is False
    assert "TypeError" in bad_sim["error"]


# ---------------------------------------------------------------------------
# 2. Musical & Runtime Fixes: isPlaying Bypass, Arp Rate, 384-Tick Default, Meter
# ---------------------------------------------------------------------------


def test_sidechain_and_trance_gate_bypass_at_1_0_when_transport_stopped() -> None:
    for tpl_id, ctrl_name in [
        ("vfx_sidechain_lfo", "Duck Out"),
        ("vfx_trance_gate_ctrl", "Gate Out"),
    ]:
        gen = studio.generate_fl_script(tpl_id)
        # Default simulation window for controller VFX scripts (ticks omitted) = 384 ticks (1 full bar)!
        sim_play = studio.simulate_vfx_script(gen["code"])
        assert sim_play["ok"] is True, (tpl_id, sim_play)
        assert sim_play["ticks"] == 384
        assert sim_play["is_playing"] is True
        ctrl_play = sim_play["controllers"][ctrl_name]
        assert ctrl_play["min"] < 0.2
        assert ctrl_play["max"] > 0.9

        # Transport stopped (is_playing=False): full 1.0 bypass so keyboard auditioning NEVER loses audio!
        sim_stop = studio.simulate_vfx_script(gen["code"], is_playing=False, ticks=96)
        assert sim_stop["ok"] is True, (tpl_id, sim_stop)
        assert sim_stop["is_playing"] is False
        ctrl_stop = sim_stop["controllers"][ctrl_name]
        assert ctrl_stop["min"] == pytest.approx(1.0)
        assert ctrl_stop["max"] == pytest.approx(1.0)
        assert all(v == pytest.approx(1.0) for v in ctrl_stop["waveform_preview"])

        # Explicit ticks arg is still honored cleanly
        sim_short = studio.simulate_vfx_script(gen["code"], ticks=48)
        assert sim_short["ok"] is True
        assert sim_short["ticks"] == 48


def test_vfx_euclidean_arp_ppq_relative_rhythmic_divisions() -> None:
    # Default rate is 1/16 = ppq // 4 = 24 ticks at PPQ 96 (NOT 2-tick 102 Hz buzz!)
    gen_16 = studio.generate_fl_script("vfx_euclidean_arp", params={"steps": 8, "pulses": 8})
    assert gen_16["params"]["rate"] == 0
    assert gen_16["params"]["rate_ticks"] == 0
    sim_16 = studio.simulate_vfx_script(gen_16["code"], ticks=96)
    assert sim_16["ok"] is True, sim_16
    assert [v["tick"] for v in sim_16["emitted_voices"]] == [0, 24, 48, 72]

    # 1/8 division = 48 ticks at PPQ 96
    gen_8 = studio.generate_fl_script("vfx_euclidean_arp", params={"steps": 8, "pulses": 8, "rate": "1/8"})
    sim_8 = studio.simulate_vfx_script(gen_8["code"], ticks=96)
    assert sim_8["ok"] is True, sim_8
    assert [v["tick"] for v in sim_8["emitted_voices"]] == [0, 48]

    # 1/8T division = 32 ticks at PPQ 96
    gen_8t = studio.generate_fl_script("vfx_euclidean_arp", params={"steps": 8, "pulses": 8, "rate": "1/8T"})
    sim_8t = studio.simulate_vfx_script(gen_8t["code"], ticks=96)
    assert sim_8t["ok"] is True, sim_8t
    assert [v["tick"] for v in sim_8t["emitted_voices"]] == [0, 32, 64]


def test_piano_roll_time_signature_meter_odd_bars_and_snare_pitch_filter_ramps() -> None:
    # 1. Odd bar count (bars=3) in 4/4 AND in 3/4 stays 100% strictly on-grid!
    gen_odd = studio.generate_fl_script(
        "pr_buildup_snare_roll",
        params={"bars": 3, "midi_note": 38, "pre_drop_cutout_beats": 0.0, "pitch_ramp": 120, "filter_ramp": 0.8},
    )
    sim_44 = studio.simulate_piano_roll_script(gen_odd["code"], ppq=96, tsnum=4, tsden=4)
    assert sim_44["ok"] is True, sim_44
    notes_44 = sim_44["output_notes"]
    assert all(n["time"] % 12 == 0 for n in notes_44)  # 1/32 grid at PPQ 96 = 12 ticks
    # Verify pitch_ramp (note.pitchofs) and filter_ramp (note.fcut) rise monotonically!
    pitch_vals = [n["pitchofs"] for n in notes_44]
    fcut_vals = [n["fcut"] for n in notes_44]
    assert pitch_vals[0] == 0 and pitch_vals[-1] >= 100
    assert all(pitch_vals[i] <= pitch_vals[i + 1] for i in range(len(pitch_vals) - 1))
    assert fcut_vals[0] < 0.30 and fcut_vals[-1] > 0.80
    assert all(fcut_vals[i] <= fcut_vals[i + 1] + 1e-6 for i in range(len(fcut_vals) - 1))

    # 3/4 time signature: 3 bars * 3 beats * 96 ticks = 864 ticks (NOT 1152!)
    sim_34 = studio.simulate_piano_roll_script(gen_odd["code"], ppq=96, tsnum=3, tsden=4)
    assert sim_34["ok"] is True, sim_34
    notes_34 = sim_34["output_notes"]
    assert max(n["time"] for n in notes_34) < 864
    assert all(n["time"] % 12 == 0 for n in notes_34)

    # 2. Euclidean rhythm honors 3/4 meter (bar_ticks = 288 -> 2 bars fit within 576 ticks)
    gen_euc = studio.generate_fl_script("pr_euclidean_rhythm", params={"steps": 12, "pulses": 5, "bars": 2})
    sim_euc_34 = studio.simulate_piano_roll_script(gen_euc["code"], ppq=96, tsnum=3, tsden=4)
    assert sim_euc_34["ok"] is True, sim_euc_34
    assert sim_euc_34["output_count"] == 10
    assert max(n["time"] for n in sim_euc_34["output_notes"]) < 576

    # 3. 6/8 meter (FL tsnum=6, tsden=2 -> beat_ticks=48, bar_ticks=288) on chord arp fallback
    gen_arp = studio.generate_fl_script("pr_chord_arp_progression", params={"rate": "1/8"})
    sim_arp_68 = studio.simulate_piano_roll_script(gen_arp["code"], input_notes=[], ppq=96, tsnum=6, tsden=2)
    assert sim_arp_68["ok"] is True, sim_arp_68
    # 4 fallback bars * 288 ticks = 1152 total span; step_ticks = 48 * 0.5 = 24 -> 48 notes!
    assert sim_arp_68["output_count"] == 48
    assert max(n["time"] for n in sim_arp_68["output_notes"]) < 1152


# ---------------------------------------------------------------------------
# 3. Real FL Studio 2026 `.fst` VFX Preset Codec & Installation
# ---------------------------------------------------------------------------


def test_vfx_fst_codec_roundtrip_and_factory_default_parity() -> None:
    gen = studio.generate_fl_script("vfx_sidechain_lfo")
    fst_bytes = studio.build_vfx_fst_bytes(gen["code"])
    assert fst_bytes.startswith(b"FLhd")
    assert b"FLdt" in fst_bytes
    assert "VFX Script\x00".encode("utf-16-le") in fst_bytes
    assert b"\xef\xbb\xbf[Script]\r\nSource=" in fst_bytes
    assert b"<linebreak>" in fst_bytes

    recovered = studio.extract_vfx_fst_source(fst_bytes)
    assert recovered == gen["code"].replace("\r\n", "\n")

    # If FL Studio 2026 is installed locally, verify exact byte-for-byte parity with factory Default.fst!
    factory_default = Path(
        r"C:\Program Files\Image-Line\FL Studio 2026\Data\Patches\Plugin presets\Effects\VFX Script\Default.fst"
    )
    if factory_default.is_file():
        ref_bytes = factory_default.read_bytes()
        extracted = studio.extract_vfx_fst_source(ref_bytes)
        assert "class ModifiedVoice(vfx.Voice):" in extracted
        assert studio.build_vfx_fst_bytes(extracted) == ref_bytes


def test_install_fl_script_vfx_writes_real_fst_and_keeps_piano_roll_pyscript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)

    gen_vfx = studio.generate_fl_script("vfx_sidechain_lfo", custom_name="EDM Sidechain")
    assert gen_vfx["filename_suggestion"] == "EDM_Sidechain.fst"

    # Dry-run previews real .fst path (NEVER .pyscript for VFX!)
    prev_vfx = studio.install_fl_script(gen_vfx["code"], name="EDM Sidechain.pyscript", kind="vfx", dry_run=True)
    assert prev_vfx["ok"] is True
    assert prev_vfx["install_format"] == "fl_vfx_fst"
    assert prev_vfx["filename"] == "EDM Sidechain.fst"
    assert not prev_vfx["filename"].endswith(".pyscript")

    # Actual write emits loadable binary .fst preset
    inst_vfx = studio.install_fl_script(gen_vfx["code"], name="EDM Sidechain", kind="vfx", dry_run=False)
    assert inst_vfx["ok"] is True and inst_vfx["installed"] is True
    assert inst_vfx["install_format"] == "fl_vfx_fst"
    vfx_path = Path(inst_vfx["path"])
    assert vfx_path.suffix == ".fst" and vfx_path.is_file()
    raw_fst = vfx_path.read_bytes()
    assert raw_fst.startswith(b"FLhd")
    assert studio.extract_vfx_fst_source(raw_fst) == gen_vfx["code"]

    # Piano Roll installation remains untouched (.pyscript UTF-8)
    gen_pr = studio.generate_fl_script("pr_buildup_snare_roll")
    assert gen_pr["filename_suggestion"].endswith(".pyscript")
    inst_pr = studio.install_fl_script(gen_pr["code"], name="SnareBuild", kind="piano_roll", dry_run=False)
    assert inst_pr["ok"] is True and inst_pr["installed"] is True
    assert inst_pr["install_format"] == "piano_roll_pyscript"
    assert inst_pr["filename"] == "SnareBuild.pyscript"
    assert Path(inst_pr["path"]).read_text(encoding="utf-8") == gen_pr["code"]

    # Listing discovers both .pyscript (piano_roll) and .fst (vfx)
    listed = studio.list_installed_fl_scripts()
    assert listed["ok"] is True
    assert {(s["name"], s["kind"]) for s in listed["scripts"]} == {
        ("SnareBuild.pyscript", "piano_roll"),
        ("EDM Sidechain.fst", "vfx"),
    }


# ---------------------------------------------------------------------------
# 4. MP1-SEC-9 Security & Robustness: NaN/Inf, Dialog Caps, Bucketing, RLIMIT_AS
# ---------------------------------------------------------------------------


def test_mp1_sec9_rejects_nan_inf_across_voice_note_dialog_and_json() -> None:
    # 1. NaN / Inf in _MockVoice.trigger()
    for bad_expr in ("float('nan')", "float('inf')", "float('-inf')"):
        vfx_nan = (
            "import flvfx as vfx\n"
            "def onTriggerVoice(v):\n"
            "    out = vfx.Voice(v)\n"
            f"    out.velocity = {bad_expr}\n"
            "    out.trigger()\n"
        )
        sim = studio.simulate_vfx_script(vfx_nan, ticks=4)
        assert sim["ok"] is False, bad_expr
        assert "finite" in sim["error"].lower()

    # 2. NaN / Inf in _MockPRNote.to_dict()
    for field in ("velocity", "pan", "fcut"):
        pr_nan = (
            "import flpianoroll as flp\n"
            "def apply(form):\n"
            "    n = flp.Note()\n"
            f"    n.{field} = float('nan')\n"
            "    flp.score.addNote(n)\n"
        )
        sim = studio.simulate_piano_roll_script(pr_nan)
        assert sim["ok"] is False, field
        assert "finite" in sim["error"].lower()

    # 3. NaN / Inf in _MockScriptDialog._register() (outer + worker)
    dlg = studio._MockScriptDialog("Bad", "")
    with pytest.raises(ValueError, match="finite"):
        dlg.AddInputKnob("Gain", float("nan"), 0.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        dlg.AddInputKnob("Gain", 0.5, 0.0, float("inf"))

    dlg_nan_script = (
        "import flvfx as vfx\n"
        "def createDialog():\n"
        "    form = vfx.ScriptDialog('Bad', 'NaN')\n"
        "    form.addInputKnob('Gain', float('nan'), 0.0, 1.0)\n"
        "    return form\n"
        "def onTick():\n"
        "    pass\n"
    )
    sim_dlg = studio.simulate_vfx_script(dlg_nan_script, ticks=4)
    assert sim_dlg["ok"] is False
    assert "finite" in sim_dlg["error"].lower()

    # 4. Worker enforces allow_nan=False and POSIX RLIMIT_AS safeguard
    assert "allow_nan=False" in studio._SIM_WORKER_CODE
    assert "RLIMIT_AS" in studio._SIM_WORKER_CODE


def test_mp1_sec9_dialog_caps_and_bucketed_vfx_performance() -> None:
    # 1. Dialog caps: choices <= 64, choice/text strings <= 256, len(_values) <= 512
    dlg = studio._MockScriptDialog("Caps", "")
    dlg.AddInputCombo("Huge", [f"Item_{i}_" + ("x" * 400) for i in range(120)], 0)
    dlg.AddInputText("LongText", "A" * 500)
    ctrls = dlg.snapshot_controls()
    assert len(ctrls[0]["choices"]) == 64
    assert all(len(c) <= 256 for c in ctrls[0]["choices"])
    assert len(ctrls[1]["value"]) == 256

    dlg_many = studio._MockScriptDialog("CapValues", "")
    for i in range(512):
        dlg_many.AddInput(f"k_{i}", 0.5)
    assert len(dlg_many._values) == 512
    with pytest.raises(RuntimeError, match="512"):
        dlg_many.AddInput("k_512", 0.5)

    # Worker enforces 512-value cap too
    spam_script = (
        "import flvfx as vfx\n"
        "def createDialog():\n"
        "    form = vfx.ScriptDialog('Spam', 'Cap')\n"
        "    for i in range(600):\n"
        "        form.addInput(f'k_{i}', 0.5)\n"
        "    return form\n"
        "def onTick():\n"
        "    pass\n"
    )
    sim_spam = studio.simulate_vfx_script(spam_script, ticks=2)
    assert sim_spam["ok"] is False
    assert "512" in sim_spam["error"]

    # 2. Bucketed triggers_by_tick / releases_by_tick handles 400 voices x 512 ticks cleanly
    voices = [{"note": 36 + (i % 48), "tick": i, "length": 16, "velocity": 0.8} for i in range(400)]
    gen = studio.generate_fl_script("vfx_velocity_humanizer")
    sim_many = studio.simulate_vfx_script(gen["code"], trigger_voices=voices, ticks=512)
    assert sim_many["ok"] is True, sim_many
    assert sim_many["emitted_count"] == 400
    assert sim_many["active_voices_remaining"] == 0


# ---------------------------------------------------------------------------
# 5. Clean EDM Profiles, Unified 21 Macros & 7-D Acid 303 Q Convergence
# ---------------------------------------------------------------------------


def test_unified_21_macros_and_aliases_across_semantics_and_closed_loop() -> None:
    assert len(plugin_semantics.SOUND_MACROS) == 21
    assert {"wobble_sub", "sub_drop"} <= set(_macros.SOUND_MACROS)

    for alias, canon in [
        ("reese_bass", "reese_mid"),
        ("supersaw_lead", "supersaw"),
        ("pluck_arp", "fm_pluck"),
        ("acid", "acid_303"),
        ("neuro", "neuro_growl"),
        ("growl", "neuro_growl"),
        ("wobble", "wobble_sub"),
    ]:
        assert plugin_semantics.resolve_macro_name(alias) == canon

    # Verify wobble_sub and sub_drop plan bounded mono-safe controls
    full_map: dict[str, Any] = {
        "plugin": "Serum",
        "profile": "Serum",
        "profile_matched": True,
        "controls": {
            key: {"index": idx, "name": key, "value": 0.5, "display": "50%", "confidence": 1.0}
            for idx, key in enumerate(sorted(plugin_semantics.SEMANTIC_CONTROLS))
        },
    }
    wob_plan = {c["control"]: c["target"] for c in plugin_semantics.plan_sound_shape(full_map, macro="wobble_sub", intensity=1.0)["changes"]}
    assert wob_plan["sub_level"] >= 0.85
    assert wob_plan["lfo_depth"] >= 0.80
    assert wob_plan["stereo_width"] <= 0.10

    drop_plan = {c["control"]: c["target"] for c in plugin_semantics.plan_sound_shape(full_map, macro="sub_drop", intensity=1.0)["changes"]}
    assert drop_plan["sub_level"] >= 0.90
    assert drop_plan["stereo_width"] == 0.0
    assert drop_plan["env_decay"] >= 0.80

    # Phase Plant "phase distortion" in ELECTRONIC_FUZZY_SPECS
    wt_warp_spec = next(spec for spec in _controls.ELECTRONIC_FUZZY_SPECS if spec[0] == "wt_warp")
    assert any(re.search(pat, "phase distortion", re.IGNORECASE) for pat, _ in wt_warp_spec[1])


def test_closed_loop_edm_archetypes_acid_303_resonance_q_and_deduped_safety_hints() -> None:
    assert "spectral_peakiness" in cls.TIMBRAL_METRICS
    for key in ("supersaw", "acid_303", "neuro_growl", "wobble_sub", "sub_drop"):
        assert key in cls.SOUND_TARGET_PROFILES

    # Aliases resolve cleanly in closed_loop_sound too
    assert cls.resolve_sound_target(intent="supersaw_lead")["intent"] == "supersaw"
    assert cls.resolve_sound_target(intent="pluck_arp")["intent"] == "plucky_lead"
    assert cls.resolve_sound_target(intent="reese_bass")["intent"] == "reese_bass"
    assert cls.resolve_sound_target(intent="acid")["intent"] == "acid_303"
    assert cls.resolve_sound_target(intent="neuro")["intent"] == "neuro_growl"
    assert cls.resolve_sound_target(intent="wobble")["intent"] == "wobble_sub"

    # Acid 303 converges from low resonance (0.10) to genuine high resonant filter Q (>= 0.55!)
    start_low_q = {
        "filter_cutoff": 0.55,
        "filter_resonance": 0.10,
        "amp_attack": 0.40,
        "amp_decay": 0.50,
        "amp_sustain": 0.65,
        "sub_level": 0.55,
        "drive": 0.15,
        "stereo_width": 0.65,
    }
    eng_303 = cls.SimulatedSynthEngine(start_low_q)
    res_303 = cls.converge_sound_design(
        controls=eng_303.controls_map(),
        target=cls.resolve_sound_target(intent="acid_303"),
        apply_fn=eng_303.apply,
        audition_fn=eng_303.audition,
        max_iterations=8,
    )
    assert res_303["ok"] is True, res_303
    assert res_303["reduction_pct"] >= 85.0
    assert eng_303.params["filter_resonance"] >= 0.55, f"Expected resonant Q >= 0.55, got {eng_303.params}"
    assert res_303["final_features"]["spectral_peakiness"] >= 0.60

    # All other new EDM archetypes converge >= 85%
    for arch in ("supersaw", "neuro_growl", "wobble_sub", "sub_drop"):
        eng = cls.SimulatedSynthEngine(start_low_q)
        res = cls.converge_sound_design(
            controls=eng.controls_map(),
            target=cls.resolve_sound_target(intent=arch),
            apply_fn=eng.apply,
            audition_fn=eng.audition,
            max_iterations=8,
        )
        assert res["ok"] is True, (arch, res)
        assert res["reduction_pct"] >= 85.0, (arch, res["reduction_pct"])
        assert res["safety_hints"] == []

    # _collect_safety_hints deduplicates by category ("mono_sub") even when numbers differ slightly!
    deduped = cls._collect_safety_hints(
        {"sub_ratio": 0.60, "stereo_width": 0.65},
        {"sub_ratio": 0.62, "stereo_width": 0.63},
    )
    assert len(deduped) == 1

    # End-to-end converge_sound_design with risky target + risky final state emits at most 1 mono_sub hint!
    risky_target = cls.resolve_sound_target(target_features={"sub_ratio": 0.72, "stereo_width": 0.80, "centroid_hz": 500.0})
    eng_risky = cls.SimulatedSynthEngine({"sub_level": 0.85, "stereo_width": 0.85, "filter_cutoff": 0.25})
    res_risky = cls.converge_sound_design(
        controls=eng_risky.controls_map(),
        target=risky_target,
        apply_fn=eng_risky.apply,
        audition_fn=eng_risky.audition,
        max_iterations=4,
    )
    assert res_risky["ok"] is True
    assert len(res_risky["safety_hints"]) == 1
    assert res_risky["mono_sub_warning"] == res_risky["safety_hints"][0]
    assert math.isfinite(res_risky["final_distance"])
