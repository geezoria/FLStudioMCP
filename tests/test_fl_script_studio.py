"""Comprehensive tests for FL Studio 2026 VFX & Piano-Roll Script Studio."""

from __future__ import annotations

from pathlib import Path

import pytest

from fl_studio_mcp import fl_script_studio as studio
from fl_studio_mcp import path_guard


# ---------------------------------------------------------------------------
# Template catalog & generation
# ---------------------------------------------------------------------------


def test_list_script_templates_covers_vfx_and_piano_roll():
    all_tpls = studio.list_script_templates()
    assert len(all_tpls) >= 12
    vfx_tpls = studio.list_script_templates(kind="vfx")
    pr_tpls = studio.list_script_templates(kind="piano_roll")
    assert len(vfx_tpls) >= 6
    assert len(pr_tpls) >= 6
    assert len(vfx_tpls) + len(pr_tpls) == len(all_tpls)

    vfx_ids = {t["id"] for t in vfx_tpls}
    pr_ids = {t["id"] for t in pr_tpls}
    assert {
        "vfx_euclidean_arp",
        "vfx_chord_strummer",
        "vfx_scale_harmonizer",
        "vfx_velocity_humanizer",
        "vfx_probability_gate",
        "vfx_octave_doubler",
    } <= vfx_ids
    assert {
        "pr_euclidean_rhythm",
        "pr_chord_strum",
        "pr_scale_quantize_humanize",
        "pr_bass_slide_generator",
        "pr_velocity_crescendo",
        "pr_call_response_echo",
    } <= pr_ids

    for tpl in all_tpls:
        assert tpl["name"] and tpl["description"] and tpl["category"]
        assert isinstance(tpl["parameters"], list) and len(tpl["parameters"]) >= 3
        assert isinstance(tpl["entrypoints"], list) and len(tpl["entrypoints"]) >= 2

    with pytest.raises(ValueError, match="kind"):
        studio.list_script_templates(kind="invalid")


def test_generate_fl_script_all_templates_and_param_overrides():
    for tpl in studio.list_script_templates():
        gen = studio.generate_fl_script(tpl["id"], custom_name=f'Custom "{tpl["id"]}"\nScript')
        assert gen["ok"] is True
        assert gen["template_id"] == tpl["id"]
        assert gen["kind"] == tpl["kind"]
        expected_ext = ".fst" if tpl["kind"] == "vfx" else ".pyscript"
        assert gen["filename_suggestion"].endswith(expected_ext)
        val = studio.validate_fl_script(gen["code"], kind=gen["kind"])
        assert val["ok"] is True, (tpl["id"], val)
        assert val["errors"] == []
        assert len(val["controls_detected"]) >= 3

    custom = studio.generate_fl_script(
        "pr_euclidean_rhythm",
        params={"steps": 16, "pulses": 7, "bars": 3, "midi_note": 48, "velocity": 0.9},
        custom_name="Trap Hat Euclid",
    )
    assert custom["params"]["pulses"] == 7
    assert custom["params"]["bars"] == 3
    assert custom["filename_suggestion"] == "Trap Hat Euclid.pyscript"

    # Clamping & error cases
    clamped = studio.generate_fl_script("pr_euclidean_rhythm", params={"steps": 999, "velocity": 5.0})
    assert clamped["params"]["steps"] == 32
    assert clamped["params"]["velocity"] == 1.0

    with pytest.raises(ValueError, match="Unknown template_id"):
        studio.generate_fl_script("does_not_exist")
    with pytest.raises(ValueError, match="Unknown parameter"):
        studio.generate_fl_script("pr_euclidean_rhythm", params={"bogus": 1})
    with pytest.raises(ValueError, match="integer"):
        studio.generate_fl_script("pr_euclidean_rhythm", params={"steps": True})
    with pytest.raises(ValueError, match="finite"):
        studio.generate_fl_script("pr_euclidean_rhythm", params={"velocity": float("nan")})


# ---------------------------------------------------------------------------
# Strict AST sandbox validator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_import",
    [
        "import os",
        "import sys",
        "import subprocess",
        "import socket",
        "import urllib.request",
        "import http.client",
        "import pathlib",
        "import ctypes",
        "import shutil",
        "import importlib",
        "import builtins",
        "import pickle",
        "import tempfile",
        "from os import system",
        "from pathlib import Path",
        "from . import helper",
        "import requests",
    ],
)
def test_validate_fl_script_blocks_dangerous_imports(bad_import):
    code = f"{bad_import}\ndef apply(form):\n    pass\n"
    res = studio.validate_fl_script(code, kind="piano_roll")
    assert res["ok"] is False
    assert res["errors"]


@pytest.mark.parametrize(
    "malicious_stmt",
    [
        "open('/etc/passwd')",
        "eval('1+1')",
        "exec('x=1')",
        "compile('1', 'x', 'eval')",
        "__import__('os')",
        "getattr(object, '__subclasses__')()",
        "getattr(apply, '__globals__')",
        "getattr(apply, '__builtins__')",
        "name = '__subclasses__'\n    getattr(object, name)",
        "().__class__.__bases__[0].__subclasses__()",
        "x = __builtins__",
        "d = {}\n    d['__builtins__']",
        "globals()",
        "locals()",
        "vars()",
        "setattr(form, 'x', 1)",
        "type('Evil', (), {})",
    ],
)
def test_validate_fl_script_blocks_dangerous_calls_and_dunder_escapes(malicious_stmt):
    code = f"import flpianoroll as flp\ndef apply(form):\n    {malicious_stmt}\n"
    res = studio.validate_fl_script(code, kind="piano_roll")
    assert res["ok"] is False, malicious_stmt
    assert res["errors"]


def test_validate_fl_script_checks_syntax_and_entrypoints():
    syn = studio.validate_fl_script("def apply(:\n  pass", kind="piano_roll")
    assert syn["ok"] is False and "SyntaxError" in syn["errors"][0]

    missing_pr = studio.validate_fl_script("import flpianoroll as flp\ndef helper(): pass\n", kind="piano_roll")
    assert missing_pr["ok"] is False
    assert any("apply" in e for e in missing_pr["errors"])
    assert any("createDialog" in w for w in missing_pr["warnings"])

    missing_vfx = studio.validate_fl_script("import vfx\ndef helper(): pass\n", kind="vfx")
    assert missing_vfx["ok"] is False
    assert any("onTriggerVoice" in e for e in missing_vfx["errors"])

    valid_minimal_vfx = studio.validate_fl_script("import flfx\ndef onTick():\n    pass\n", kind="vfx")
    assert valid_minimal_vfx["ok"] is True
    assert "onTick" in valid_minimal_vfx["entrypoints"]
    assert any("createDialog" in w for w in valid_minimal_vfx["warnings"])


# ---------------------------------------------------------------------------
# Deterministic offline simulators
# ---------------------------------------------------------------------------


def test_simulate_all_piano_roll_templates_and_overrides(capsys):
    for tpl in studio.list_script_templates(kind="piano_roll"):
        gen = studio.generate_fl_script(tpl["id"])
        sim = studio.simulate_piano_roll_script(gen["code"])
        assert sim["ok"] is True, (tpl["id"], sim)
        assert sim["output_count"] > 0
        assert len(sim["dialog_controls"]) >= 3
        for note in sim["output_notes"]:
            assert 0 <= note["midi"] <= 127
            assert note["time"] >= 0
            assert note["length"] >= 1
            assert 0.0 <= note["velocity"] <= 1.0

    # Euclidean rhythm form override: 3 pulses x 2 bars = 6 notes on MIDI 42
    euc = studio.generate_fl_script("pr_euclidean_rhythm")["code"]
    sim_euc = studio.simulate_piano_roll_script(
        euc,
        form_values={"Steps": 8, "Pulses": 3, "Bars": 2, "MIDI Note": 42},
    )
    assert sim_euc["ok"] is True
    assert sim_euc["output_count"] == 6
    assert all(n["midi"] == 42 for n in sim_euc["output_notes"])

    # Chord strum spreads simultaneous notes cleanly
    strum = studio.generate_fl_script("pr_chord_strum")["code"]
    sim_strum = studio.simulate_piano_roll_script(
        strum,
        input_notes=[
            {"midi": 60, "time": 0, "length": 192, "velocity": 0.8},
            {"midi": 64, "time": 0, "length": 192, "velocity": 0.8},
            {"midi": 67, "time": 0, "length": 192, "velocity": 0.8},
        ],
        form_values={"Strum Ticks": 12, "Direction": 0},
    )
    assert sim_strum["ok"] is True
    assert [n["time"] for n in sim_strum["output_notes"]] == [0, 12, 24]

    # Bass slide generator creates native FL slide=True notes
    slide = studio.generate_fl_script("pr_bass_slide_generator")["code"]
    sim_slide = studio.simulate_piano_roll_script(
        slide,
        input_notes=[
            {"midi": 36, "time": 0, "length": 96, "velocity": 0.9},
            {"midi": 41, "time": 96, "length": 96, "velocity": 0.9},
        ],
    )
    assert sim_slide["ok"] is True
    assert any(n["slide"] is True for n in sim_slide["output_notes"])

    # Velocity crescendo produces rising velocities
    cresc = studio.generate_fl_script("pr_velocity_crescendo")["code"]
    sim_cresc = studio.simulate_piano_roll_script(
        cresc,
        input_notes=[
            {"midi": 60, "time": 48, "length": 48, "velocity": 0.5},
            {"midi": 62, "time": 96, "length": 48, "velocity": 0.5},
            {"midi": 64, "time": 192, "length": 48, "velocity": 0.5},
        ],
        form_values={"Start Vel": 0.2, "End Vel": 0.95, "Curve": 0, "Accent Downbeats": False},
    )
    assert sim_cresc["ok"] is True
    vels = [n["velocity"] for n in sim_cresc["output_notes"]]
    assert vels[0] < vels[1] < vels[2]

    # Call-response echo adds repeats * input_count notes
    echo = studio.generate_fl_script("pr_call_response_echo")["code"]
    sim_echo = studio.simulate_piano_roll_script(
        echo,
        input_notes=[{"midi": 60, "time": 0, "length": 48, "velocity": 0.9}],
        form_values={"Repeats": 3, "Delay Beats": 0.5, "Transpose": 2},
    )
    assert sim_echo["ok"] is True
    assert sim_echo["output_count"] == 4
    assert [n["midi"] for n in sim_echo["output_notes"]] == [60, 62, 64, 66]

    # Print inside simulated script must NEVER leak to stdout
    noisy = "import flpianoroll as flp\ndef apply(form):\n    print('SHOULD_NOT_APPEAR')\n"
    assert studio.simulate_piano_roll_script(noisy)["ok"] is True
    assert capsys.readouterr().out == ""

    # Unsafe script rejected before execution
    unsafe = studio.simulate_piano_roll_script("import os\ndef apply(form):\n    os.system('echo hi')\n")
    assert unsafe["ok"] is False and "validation" in unsafe

    # Runtime exception caught cleanly
    boom = studio.simulate_piano_roll_script("import flpianoroll as flp\ndef apply(form):\n    return 1 / 0\n")
    assert boom["ok"] is False and "ZeroDivisionError" in boom["error"]


def test_simulate_all_vfx_templates_and_overrides():
    for tpl in studio.list_script_templates(kind="vfx"):
        gen = studio.generate_fl_script(tpl["id"])
        sim = studio.simulate_vfx_script(gen["code"], ticks=16)
        assert sim["ok"] is True, (tpl["id"], sim)
        assert sim["emitted_count"] > 0, tpl["id"]
        assert len(sim["dialog_controls"]) >= 3
        for v in sim["emitted_voices"]:
            assert 0 <= v["note"] <= 127
            assert 0.0 <= v["velocity"] <= 1.0

    # Harmonizer adds 3rd (+3 semitones in C minor) and 5th (+7) for C4=60 -> 60, 63, 67
    harm = studio.generate_fl_script("vfx_scale_harmonizer")["code"]
    sim_h = studio.simulate_vfx_script(
        harm,
        trigger_voices=[{"note": 60, "velocity": 0.85, "length": 8}],
        form_values={"Root": 0, "Scale": 0, "Interval 1 (deg)": 2, "Interval 2 (deg)": 4},
        ticks=10,
    )
    assert sim_h["ok"] is True
    assert sorted(v["note"] for v in sim_h["emitted_voices"]) == [60, 63, 67]

    # Octave doubler with Sub Enable=False emits 2 voices per note >= Split Note
    dbl = studio.generate_fl_script("vfx_octave_doubler")["code"]
    sim_d = studio.simulate_vfx_script(
        dbl,
        trigger_voices=[{"note": 60, "velocity": 0.8, "length": 6}],
        form_values={"Octave Shift": 1, "Sub Enable": False, "Split Note": 48},
        ticks=8,
    )
    assert sim_d["ok"] is True
    assert sorted(v["note"] for v in sim_d["emitted_voices"]) == [60, 72]

    # Chord strummer emits voices staggered across ticks
    strum = studio.generate_fl_script("vfx_chord_strummer")["code"]
    sim_s = studio.simulate_vfx_script(
        strum,
        trigger_voices=[
            {"note": 60, "velocity": 0.8, "length": 12},
            {"note": 64, "velocity": 0.8, "length": 12},
            {"note": 67, "velocity": 0.8, "length": 12},
        ],
        form_values={"Strum Ticks": 3, "Direction": 0},
        ticks=12,
    )
    assert sim_s["ok"] is True
    assert [v["tick"] for v in sim_s["emitted_voices"]] == [0, 3, 6]

    # flfx alias works cleanly in custom VFX script
    custom_flfx = (
        "import flfx as fx\n"
        "def onTriggerVoice(v):\n"
        "    out = fx.Voice(v)\n"
        "    out.note = v.note + 5\n"
        "    out.trigger()\n"
    )
    sim_fx = studio.simulate_vfx_script(custom_flfx, trigger_voices=[{"note": 60, "length": 4}], ticks=6)
    assert sim_fx["ok"] is True
    assert [v["note"] for v in sim_fx["emitted_voices"]] == [65]

    # Unsafe VFX script rejected before execution
    unsafe = studio.simulate_vfx_script("import subprocess\ndef onTick():\n    subprocess.run(['ls'])\n")
    assert unsafe["ok"] is False and "validation" in unsafe


# ---------------------------------------------------------------------------
# Safe installation & inventory
# ---------------------------------------------------------------------------


def test_install_and_list_fl_scripts_with_security_guards(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)

    gen_pr = studio.generate_fl_script("pr_euclidean_rhythm")
    gen_vfx = studio.generate_fl_script("vfx_scale_harmonizer")

    # 1. Default dry_run=True previews path without writing
    preview = studio.install_fl_script(gen_pr["code"], name="My Euclid", kind="piano_roll")
    assert preview["ok"] is True
    assert preview["dry_run"] is True
    assert preview["installed"] is False
    assert preview["filename"] == "My Euclid.pyscript"
    assert not Path(preview["path"]).exists()
    assert "Piano roll scripts" in preview["path"]

    # 2. dry_run=False writes atomically into resolved FL directories
    inst_pr = studio.install_fl_script(gen_pr["code"], name="My Euclid", kind="piano_roll", dry_run=False)
    assert inst_pr["ok"] is True and inst_pr["installed"] is True
    assert Path(inst_pr["path"]).read_text(encoding="utf-8") == gen_pr["code"]

    inst_vfx = studio.install_fl_script(gen_vfx["code"], name="ScaleHarmony.py", kind="vfx", dry_run=False)
    assert inst_vfx["ok"] is True and inst_vfx["installed"] is True
    assert inst_vfx["filename"] == "ScaleHarmony.fst"
    assert "VFX Script" in inst_vfx["path"]

    # 3. Overwrite protection
    with pytest.raises(ValueError, match="already exists"):
        studio.install_fl_script(gen_pr["code"], name="My Euclid", kind="piano_roll", overwrite=False, dry_run=False)
    replaced = studio.install_fl_script(
        gen_pr["code"], name="My Euclid", kind="piano_roll", overwrite=True, dry_run=False
    )
    assert replaced["ok"] is True and replaced["overwritten"] is True

    # 4. Listing finds both installed scripts
    listed = studio.list_installed_fl_scripts()
    assert listed["ok"] is True
    assert listed["count"] == 2
    assert {(s["name"], s["kind"]) for s in listed["scripts"]} == {
        ("My Euclid.pyscript", "piano_roll"),
        ("ScaleHarmony.fst", "vfx"),
    }

    # 5. Refuses unsafe script even with dry_run=False
    bad = studio.install_fl_script(
        "import os\ndef apply(form):\n    os.remove('x')\n",
        name="Unsafe",
        kind="piano_roll",
        dry_run=False,
    )
    assert bad["ok"] is False and bad["installed"] is False
    assert not (studio.default_scripts_dir("piano_roll") / "Unsafe.pyscript").exists()

    # 6. Refuses overwriting ComposeWithLLM.pyscript (case-insensitive)
    for protected in ("ComposeWithLLM", "ComposeWithLLM.pyscript", "composewithllm.pyscript"):
        with pytest.raises(ValueError, match=r"(?i)ComposeWithLLM"):
            studio.install_fl_script(gen_pr["code"], name=protected, kind="piano_roll", overwrite=True, dry_run=False)

    # 7. Refuses path traversal, separators, control chars, and reserved device names
    for bad_name in ("../escape", "sub/script", r"sub\script", "C:evil", "CON", "NUL.pyscript", "bad\x00name", ""):
        with pytest.raises(ValueError):
            studio.install_fl_script(gen_pr["code"], name=bad_name, kind="piano_roll", dry_run=False)

    # 8. Honors path_guard (rejects sensitive dirs & outside FLMCP_ALLOWED_DIRS)
    with pytest.raises(ValueError, match="sensitive"):
        studio.install_fl_script(
            gen_pr["code"],
            name="SafeName",
            kind="piano_roll",
            target_dir=Path.home() / ".ssh",
            dry_run=False,
        )

    allowed = tmp_path / "allowed_scripts"
    allowed.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
    outside = tmp_path / "outside_scripts"
    with pytest.raises(ValueError, match="outside"):
        studio.install_fl_script(gen_pr["code"], name="SafeName", kind="piano_roll", target_dir=outside, dry_run=False)
    ok_inside = studio.install_fl_script(
        gen_pr["code"], name="AllowedOne", kind="piano_roll", target_dir=allowed, dry_run=False
    )
    assert ok_inside["ok"] is True and Path(ok_inside["path"]).is_file()


# ---------------------------------------------------------------------------
# Wave 1 Audit Adversarial Security & Isolation Regression Tests (WF-P4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "snippet",
    [
        # [SEC-C1] Frame / code / generator / coroutine / traceback / cell / func introspection & private attrs
        "g = (x for x in [1])\n    _ = g.gi_frame",
        "g = (x for x in [1])\n    _ = g.gi_code",
        "g = (x for x in [1])\n    _ = g.gi_yieldfrom",
        "x.cr_frame",
        "x.ag_frame",
        "x.tb_frame",
        "x.tb_next",
        "x.f_globals",
        "x.f_builtins",
        "x.f_locals",
        "x.f_back",
        "x.co_code",
        "x.co_consts",
        "x.func_globals",
        "x.im_func",
        "x.cell_contents",
        "import random\n    _ = random._os",
        "x._private",
        # [SEC-C1] Generator / async syntax
        "yield 1",
        "yield from [1, 2]",
        # [SEC-H1] format / format_map attribute & builtin
        "'{0.__class__.__mro__}'.format(1)",
        "'{x.__globals__}'.format_map({'x': apply})",
        "f = str.format",
        "f = str.format_map",
        "format(1)",
        "f = format",
        # [SEC-H2] Bare Name aliasing (not just direct Call!)
        "f = eval",
        "f = exec",
        "f = open",
        "g = getattr",
        "s = setattr",
        "d = delattr",
        "h = hasattr",
        "t = type",
        "o = object",
        "d = dir",
        "v = vars",
        "gl = globals",
        "lo = locals",
        "sp = super",
        "cm = classmethod",
        "sm = staticmethod",
        "pr = property",
        "bp = breakpoint",
        "inp = input",
        "mv = memoryview",
        "x = __loader__",
        "x = __spec__",
        "x = __name__",
        "x = __hidden",
    ],
)
def test_adversarial_ast_blocks_c1_h1_h2_escapes(snippet):
    code = f"import flpianoroll as flp\ndef apply(form):\n    {snippet}\n"
    res = studio.validate_fl_script(code, kind="piano_roll")
    assert res["ok"] is False, f"Expected AST rejection for: {snippet}"
    assert res["errors"]


@pytest.mark.parametrize(
    "code",
    [
        # [SEC-C1] Async function / await
        "import flpianoroll as flp\nasync def helper():\n    return 1\ndef apply(form):\n    pass\n",
        "import flpianoroll as flp\nasync def apply(form):\n    await form\n",
        # [SEC-C2] ImportFrom star / dunder / private symbol / private alias
        "from math import *\ndef apply(form):\n    pass\n",
        "from math import __spec__\ndef apply(form):\n    pass\n",
        "from math import __loader__\ndef apply(form):\n    pass\n",
        "from random import _os\ndef apply(form):\n    pass\n",
        "from math import sin as _sin\ndef apply(form):\n    pass\n",
        "import math as _m\ndef apply(form):\n    pass\n",
        "import math.sub\ndef apply(form):\n    pass\n",
        "from math.sub import sin\ndef apply(form):\n    pass\n",
        # [SEC-C3] Structural pattern matching (match/case MatchClass attribute extraction)
        (
            "import flpianoroll as flp\n"
            "def apply(form):\n"
            "    try:\n"
            "        1 / 0\n"
            "    except ZeroDivisionError as e:\n"
            "        match e:\n"
            "            case ZeroDivisionError(__traceback__=tb):\n"
            "                pass\n"
        ),
        (
            "import flpianoroll as flp\n"
            "def apply(form):\n"
            "    match '':\n"
            "        case str(__class__=c):\n"
            "            pass\n"
        ),
    ],
)
def test_adversarial_ast_blocks_c1_async_c2_importfrom_c3_match(code):
    res = studio.validate_fl_script(code, kind="piano_roll")
    assert res["ok"] is False, f"Expected AST rejection for:\n{code}"
    assert res["errors"]


def test_safe_wrappers_input_caps_and_isolated_subprocess_timeout_and_env(monkeypatch):
    import random as stdlib_random
    import time as stdlib_time

    # [SEC-H3] Clean math & random wrappers do not expose raw stdlib internals
    safe_math = studio._make_safe_math_module()
    assert safe_math.__loader__ is None
    assert safe_math.__spec__ is None
    assert safe_math.sin(0.0) == 0.0
    assert not hasattr(safe_math, "_private")

    safe_rand = studio._make_safe_random_module(seed=7)
    assert safe_rand.Random is not stdlib_random.Random
    assert not hasattr(safe_rand, "_os")
    rng_a = safe_rand.Random(42)
    rng_b = safe_rand.Random(42)
    assert rng_a.random() == rng_b.random()

    # [SEC-H3] Clean worker env excludes host secrets like FLMCP_HTTP_TOKEN
    monkeypatch.setenv("FLMCP_HTTP_TOKEN", "top-secret-bearer-token-9999")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    worker_env = studio._clean_worker_env()
    assert "FLMCP_HTTP_TOKEN" not in worker_env
    assert "OPENAI_API_KEY" not in worker_env

    # [SEC-H3] Input note / trigger voice caps enforced before subprocess launch
    with pytest.raises(ValueError, match="input_notes"):
        studio.simulate_piano_roll_script(
            "import flpianoroll as flp\ndef apply(form):\n    pass\n",
            input_notes=[{"midi": 60}] * (studio._MAX_SIM_NOTES + 1),
        )
    with pytest.raises(ValueError, match="trigger_voices"):
        studio.simulate_vfx_script(
            "import vfx\ndef onTick():\n    pass\n",
            trigger_voices=[{"note": 60}] * (studio._MAX_SIM_VOICES + 1),
        )

    # [SEC-H3] Real isolated subprocess enforces wall-clock timeout on infinite loops & giant exponentiation
    t0 = stdlib_time.perf_counter()
    inf_pr = studio.simulate_piano_roll_script(
        "import flpianoroll as flp\ndef apply(form):\n    while True:\n        pass\n",
        timeout_sec=0.5,
    )
    elapsed_pr = stdlib_time.perf_counter() - t0
    assert inf_pr["ok"] is False
    assert inf_pr.get("timed_out") is True
    assert "timed out" in inf_pr["error"].lower()
    assert elapsed_pr < 3.0

    t1 = stdlib_time.perf_counter()
    inf_vfx = studio.simulate_vfx_script(
        "import vfx\ndef onTick():\n    while True:\n        pass\n",
        ticks=4,
        timeout_sec=0.5,
    )
    elapsed_vfx = stdlib_time.perf_counter() - t1
    assert inf_vfx["ok"] is False
    assert inf_vfx.get("timed_out") is True
    assert elapsed_vfx < 3.0

    # [SEC-H3] Giant exponentiation DoS never hangs or crashes parent server
    big_pow = studio.simulate_piano_roll_script(
        "import flpianoroll as flp\ndef apply(form):\n    x = 2 ** 100_000_000\n    return len(str(x))\n",
        timeout_sec=0.5,
    )
    assert big_pow["ok"] is False


def test_l2_windows_dotted_reserved_stems_and_list_deduplication(tmp_path, monkeypatch):
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    gen_pr = studio.generate_fl_script("pr_euclidean_rhythm")

    # [SEC-L2] Dotted Windows reserved device stems like CON.foo.pyscript must be rejected
    for bad_name in ("CON.foo.pyscript", "nul.bar.py", "PRN.anything", "COM1.test.pyscript", "lpt9.evil"):
        with pytest.raises(ValueError, match="reserved"):
            studio.install_fl_script(gen_pr["code"], name=bad_name, kind="piano_roll", target_dir=tmp_path, dry_run=False)

    # [SEC-L2] list_installed_fl_scripts(kind=None, target_dir=...) must not scan target_dir twice
    target = tmp_path / "custom_scripts"
    studio.install_fl_script(gen_pr["code"], name="SingleScript", kind="piano_roll", target_dir=target, dry_run=False)
    listed = studio.list_installed_fl_scripts(kind=None, target_dir=target)
    assert listed["ok"] is True
    assert listed["count"] == 1
    assert [s["name"] for s in listed["scripts"]] == ["SingleScript.pyscript"]
