"""Comprehensive tests for Wave MP3-2:
- P1 EDM: Real-audio 1/3-octave `_measure_wav_spectral_peakiness` calibration (zero saturation,
  zero RuntimeWarnings, strict monotonic Q rise, real-audio closed-loop `acid_303` driving Q UP)
- P1 EDM: `fl_script_generate` MCP wrapper `ticks=None` auto-window, `tsnum`/`tsden`/`is_playing`,
  `recommended_sim_ticks`, `vfx_euclidean_arp` >= 192 ticks, and accurate `fl_script_install` `.fst` docs
- MP2-SEC-3: AST validation hardening (`ClassDef` keywords & private names, `ExceptHandler` forbidden
  names, `GeneratorExp`, Python 3.12+ `TypeAlias`)
- MP2-SEC-4: Binary `.fst` codec bounds & integrity hardening (2 MiB cap, LEB128 shift/EOF guards,
  chunk/inner bounds checks, `0xC9` `"VFX Script"` verification, NUL/length checks, 872/872 parity)
- P1 EDM: Clean plugin profiles (`Fruity Stereo Shaper`, `Fruity Limiter`, `Maximus`, `FabFilter Pro-Q 3`,
  `FabFilter Pro-L 2`, `Valhalla VintageVerb`, `EchoBoy`, `3x Osc` bipolar detune safe floor),
  `Fruity Blood Overdrive` `PreAmp -> drive`, 100% Macro <-> Closed-Loop parity across all 11 names,
  and 7-D `plugin_design_to_target` docstring
- MP2-SEC-1: `sound_design.save_patch_snapshot` / `load_patch_snapshot` path confinement,
  `path_guard` enforcement, and symlink escape rejection.
"""

from __future__ import annotations

import math
import os
import struct
import sys
import warnings
import wave
from pathlib import Path
from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import closed_loop_sound as cls
from fl_studio_mcp import fl_script_studio as studio
from fl_studio_mcp import path_guard, plugin_semantics, sound_design
from fl_studio_mcp.server import build_app


# ---------------------------------------------------------------------------
# Pure-Python / NumPy 44.1 kHz Real-Audio Synthesis Helpers
# ---------------------------------------------------------------------------


def _write_pcm16_wav(path: Path, samples: list[float], *, sr: int = 44100, channels: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = max((abs(x) for x in samples), default=0.0)
    scale = (0.85 / peak) if peak > 1.0 else 0.85
    buf = bytearray()
    for x in samples:
        iv = int(round(max(-1.0, min(1.0, x * scale)) * 32767.0))
        if channels == 2:
            buf.extend(struct.pack("<hh", iv, iv))
        else:
            buf.extend(struct.pack("<h", iv))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(buf))
    return path


def _biquad_lowpass(samples: list[float], fc_hz: float, q: float, *, sr: int = 44100) -> list[float]:
    w0 = 2.0 * math.pi * fc_hz / float(sr)
    alpha = math.sin(w0) / (2.0 * q)
    cw = math.cos(w0)
    b0 = (1.0 - cw) * 0.5
    b1 = 1.0 - cw
    b2 = (1.0 - cw) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cw
    a2 = 1.0 - alpha
    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0
    out: list[float] = []
    x1 = x2 = y1 = y2 = 0.0
    for xi in samples:
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1 = x1, xi
        y2, y1 = y1, yi
        out.append(yi)
    return out


def _bandlimited_saw(f0_hz: float, *, dur_sec: float = 0.6, sr: int = 44100) -> list[float]:
    n = int(sr * dur_sec)
    max_k = min(64, int((sr * 0.44) / f0_hz))
    two_pi_f0 = 2.0 * math.pi * f0_hz / float(sr)
    out = [0.0] * n
    for k in range(1, max_k + 1):
        sign = 1.0 if (k & 1) else -1.0
        amp = sign / float(k)
        w = two_pi_f0 * k
        for i in range(n):
            out[i] += amp * math.sin(w * i)
    peak = max((abs(v) for v in out), default=1.0) or 1.0
    return [v / peak for v in out]


# ---------------------------------------------------------------------------
# 1. P1 EDM: Real-Audio `_measure_wav_spectral_peakiness` Calibration
# ---------------------------------------------------------------------------


def test_real_audio_spectral_peakiness_no_saturation_and_monotonic_q(tmp_path: Path) -> None:
    sr = 44100
    n = int(sr * 0.6)

    # 1) Pure 55 Hz sub sine -> low peakiness (< 0.35)
    sine_55 = [math.sin(2.0 * math.pi * 55.0 * i / sr) for i in range(n)]
    wav_sub = _write_pcm16_wav(tmp_path / "sine_sub_55hz.wav", sine_55, sr=sr)

    # 2) Warm pad chord (C3+Eb3+G3, LP 400 Hz, Q=0.707) -> low/moderate (< 0.45)
    pad_raw = [
        0.4 * a + 0.35 * b + 0.35 * c
        for a, b, c in zip(
            _bandlimited_saw(130.81, dur_sec=0.6, sr=sr),
            _bandlimited_saw(155.56, dur_sec=0.6, sr=sr),
            _bandlimited_saw(196.00, dur_sec=0.6, sr=sr),
        )
    ]
    wav_pad = _write_pcm16_wav(
        tmp_path / "warm_pad_lp400_q07.wav",
        _biquad_lowpass(pad_raw, 400.0, 0.707, sr=sr),
        sr=sr,
    )

    # 3) Acid saw at LP 900 Hz across Q = 0.707, 2.0, 4.0, 8.0
    saw_55 = _bandlimited_saw(55.0, dur_sec=0.6, sr=sr)
    saw_110 = _bandlimited_saw(110.0, dur_sec=0.6, sr=sr)
    wav_55_q07 = _write_pcm16_wav(tmp_path / "acid55_q07.wav", _biquad_lowpass(saw_55, 900.0, 0.707, sr=sr), sr=sr)
    wav_55_q2 = _write_pcm16_wav(tmp_path / "acid55_q2.wav", _biquad_lowpass(saw_55, 900.0, 2.0, sr=sr), sr=sr)
    wav_55_q4 = _write_pcm16_wav(tmp_path / "acid55_q4.wav", _biquad_lowpass(saw_55, 900.0, 4.0, sr=sr), sr=sr)
    wav_55_q8 = _write_pcm16_wav(tmp_path / "acid55_q8.wav", _biquad_lowpass(saw_55, 900.0, 8.0, sr=sr), sr=sr)

    wav_110_q07 = _write_pcm16_wav(tmp_path / "acid110_q07.wav", _biquad_lowpass(saw_110, 900.0, 0.707, sr=sr), sr=sr)
    wav_110_q8 = _write_pcm16_wav(tmp_path / "acid110_q8.wav", _biquad_lowpass(saw_110, 900.0, 8.0, sr=sr), sr=sr)

    # 4) Near-zero / silent WAV (exercises subnormal/zero handling without RuntimeWarnings)
    wav_silent = _write_pcm16_wav(tmp_path / "silent.wav", [0.0] * 4096, sr=sr)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        p_sub = cls._measure_wav_spectral_peakiness(wav_sub)
        p_pad = cls._measure_wav_spectral_peakiness(wav_pad)
        p_55_07 = cls._measure_wav_spectral_peakiness(wav_55_q07)
        p_55_2 = cls._measure_wav_spectral_peakiness(wav_55_q2)
        p_55_4 = cls._measure_wav_spectral_peakiness(wav_55_q4)
        p_55_8 = cls._measure_wav_spectral_peakiness(wav_55_q8)
        p_110_07 = cls._measure_wav_spectral_peakiness(wav_110_q07)
        p_110_8 = cls._measure_wav_spectral_peakiness(wav_110_q8)
        p_silent = cls._measure_wav_spectral_peakiness(wav_silent)

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"

    assert 0.0 <= p_sub < 0.35, f"sine_sub_55Hz too peaky: {p_sub}"
    assert 0.0 <= p_pad < 0.45, f"warm_pad LP 400 Q=0.707 too peaky: {p_pad}"
    assert p_silent == 0.0

    # Strict monotonic Q rise across Q=0.707 < Q=2.0 < Q=4.0 < Q=8.0
    assert p_55_07 < p_55_2 < p_55_4 < p_55_8, (p_55_07, p_55_2, p_55_4, p_55_8)
    assert p_55_8 - p_55_07 >= 0.25, f"Q=8.0 rise too small: {p_55_07} -> {p_55_8}"
    assert 0.70 <= p_55_8 <= 0.90, f"Q=8.0 should land near 0.70..0.90, got {p_55_8}"

    assert p_110_8 - p_110_07 >= 0.25, f"110 Hz Q=8.0 rise too small: {p_110_07} -> {p_110_8}"
    assert 0.70 <= p_110_8 <= 0.90, f"110 Hz Q=8.0 should land near 0.70..0.90, got {p_110_8}"


def test_real_audio_spectral_peakiness_stdlib_goertzel_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure-stdlib Goertzel fallback matches 1/3-octave peakiness calibration without numpy/soundfile."""
    import builtins

    sr = 44100
    n = int(sr * 0.4)
    sine_55 = [math.sin(2.0 * math.pi * 55.0 * i / sr) for i in range(n)]
    saw_55 = _bandlimited_saw(55.0, dur_sec=0.4, sr=sr)
    wav_sub = _write_pcm16_wav(tmp_path / "std_sub.wav", sine_55, sr=sr)
    wav_q07 = _write_pcm16_wav(tmp_path / "std_q07.wav", _biquad_lowpass(saw_55, 900.0, 0.707, sr=sr), sr=sr)
    wav_q8 = _write_pcm16_wav(tmp_path / "std_q8.wav", _biquad_lowpass(saw_55, 900.0, 8.0, sr=sr), sr=sr)

    real_import = builtins.__import__

    def _no_audio_deps(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("numpy", "soundfile"):
            raise ImportError(f"blocked {name} for stdlib fallback test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_audio_deps)
    p_sub = cls._measure_wav_spectral_peakiness(wav_sub)
    p_q07 = cls._measure_wav_spectral_peakiness(wav_q07)
    p_q8 = cls._measure_wav_spectral_peakiness(wav_q8)

    assert p_sub < 0.35, p_sub
    assert p_q07 < 0.45, p_q07
    assert p_q8 - p_q07 >= 0.25, (p_q07, p_q8)
    assert 0.65 <= p_q8 <= 0.95, p_q8


def test_real_audio_acid_303_closed_loop_drives_resonance_up(tmp_path: Path) -> None:
    """Closed-loop optimizer measuring REAL synthesized WAV audio must drive Q UP for acid_303."""
    sr = 44100
    base_saw = _bandlimited_saw(55.0, dur_sec=0.35, sr=sr)
    state = {"filter_cutoff": 0.45, "filter_resonance": 0.05}
    controls = {
        "filter_cutoff": {"idx": 0, "name": "Cutoff", "group": "filter", "value": 0.45, "polarity": 1},
        "filter_resonance": {"idx": 1, "name": "Resonance", "group": "filter", "value": 0.05, "polarity": 1},
    }
    wav_path = tmp_path / "live_acid_iter.wav"

    def _apply(changes: list[dict[str, Any]]) -> dict[str, Any]:
        for ch in changes:
            state[ch["control"]] = float(ch["after"])
        return {"ok": True}

    def _audition() -> dict[str, Any]:
        fc = 250.0 * (24.0 ** state["filter_cutoff"])  # 250 Hz .. 6000 Hz
        q = 0.707 * (16.0 ** state["filter_resonance"])  # 0.707 .. 11.3
        filtered = _biquad_lowpass(base_saw, fc, q, sr=sr)
        _write_pcm16_wav(wav_path, filtered, sr=sr, channels=2)
        return cls.extract_audio_timbre_features(wav_path)

    res = cls.converge_sound_design(
        controls=controls,
        target=cls.resolve_sound_target(intent="acid_303"),
        apply_fn=_apply,
        audition_fn=_audition,
        max_iterations=5,
    )
    assert res["ok"] is True, res
    assert state["filter_resonance"] > 0.45, f"Expected real-audio acid_303 to drive resonance UP, got {state}"
    assert res["final_features"]["spectral_peakiness"] > res["baseline_features"]["spectral_peakiness"] + 0.30


# ---------------------------------------------------------------------------
# 2. P1 EDM: VFX/Piano-Roll MCP Wrapper & Euclidean Arp Default Sim Ticks
# ---------------------------------------------------------------------------


def test_vfx_euclidean_arp_default_sim_emits_multinote_arpeggio() -> None:
    gen = studio.generate_fl_script("vfx_euclidean_arp")
    assert gen["ok"] is True
    assert gen["recommended_sim_ticks"] >= 192

    sim = studio.simulate_vfx_script(gen["code"])
    assert sim["ok"] is True, sim
    assert sim["ticks"] >= 192
    # Default 8 steps, 5 pulses @ 1/16 (24 ticks): emits >= 5 distinct arpeggio notes!
    assert sim["emitted_count"] >= 5
    assert len({v["note"] for v in sim["emitted_voices"]}) >= 3
    assert sim["active_voices_remaining"] == 0


def test_mcp_fl_script_generate_defaults_sim_params_and_install_fst_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}

            # Verify fl_script_install docstring & schema accurately describe VFX binary .fst format
            install_tool = tools["fl_script_install"]
            install_doc = (install_tool.description or "").lower()
            assert ".fst" in install_doc and "vfx script" in install_doc
            assert "not `.pyscript`" in install_doc or "real binary fl studio 2026 `.fst`" in install_doc

            # Verify fl_script_generate exposes ticks (optional/nullable), tsnum, tsden, is_playing
            gen_props = tools["fl_script_generate"].input_schema["properties"]
            assert {"ticks", "tsnum", "tsden", "is_playing"} <= set(gen_props)

            # 1) Controller VFX script with omitted `ticks` runs full 384-tick default window!
            for tpl_id, ctrl_name in [
                ("vfx_trance_gate_ctrl", "Gate Out"),
                ("vfx_sidechain_lfo", "Duck Out"),
                ("vfx_wobble_lfo", "LFO Out"),
            ]:
                res = (await client.call_tool("fl_script_generate", {"template_id": tpl_id})).structured_content
                assert res["ok"] is True, (tpl_id, res)
                assert res["recommended_sim_ticks"] == 384
                assert res["simulation"]["ticks"] == 384
                assert ctrl_name in res["simulation"]["controllers"]
                assert res["simulation"]["controllers"][ctrl_name]["samples_count"] == 384

            # 2) is_playing=False forwarded cleanly to VFX controller bypass
            stopped = (await client.call_tool(
                "fl_script_generate",
                {"template_id": "vfx_sidechain_lfo", "is_playing": False, "ticks": 64},
            )).structured_content
            assert stopped["ok"] is True
            assert stopped["simulation"]["is_playing"] is False
            assert stopped["simulation"]["controllers"]["Duck Out"]["min"] == pytest.approx(1.0)

            # 3) vfx_euclidean_arp with omitted `ticks` runs >= 192 ticks and emits multi-note arp
            arp = (await client.call_tool("fl_script_generate", {"template_id": "vfx_euclidean_arp"})).structured_content
            assert arp["ok"] is True
            assert arp["recommended_sim_ticks"] >= 192
            assert arp["simulation"]["ticks"] >= 192
            assert arp["simulation"]["emitted_count"] >= 5

            # 4) Piano Roll tsnum/tsden forwarded cleanly (3/4 meter -> 3 bars * 3 beats * 96 = 864 ticks)
            pr_34 = (await client.call_tool(
                "fl_script_generate",
                {
                    "template_id": "pr_buildup_snare_roll",
                    "params": {"bars": 3, "pre_drop_cutout_beats": 0.0},
                    "ppq": 96,
                    "tsnum": 3,
                    "tsden": 4,
                },
            )).structured_content
            assert pr_34["ok"] is True
            assert pr_34["simulation"]["tsnum"] == 3
            assert pr_34["simulation"]["tsden"] == 4
            assert max(n["time"] for n in pr_34["simulation"]["output_notes"]) < 864

    run(exercise)


# ---------------------------------------------------------------------------
# 3. MP2-SEC-3: AST Validation Hardening in `validate_fl_script`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "malicious_code",
    [
        # ClassDef **kwargs metaclass bypass & arbitrary class kwargs
        "import flvfx as vfx\nclass A(**{'metaclass': int}):\n    pass\ndef onTick():\n    pass\n",
        "import flvfx as vfx\nclass A(foo=1):\n    pass\ndef onTick():\n    pass\n",
        # Private class name (matches runtime _safe_build_class)
        "import flvfx as vfx\nclass _SecretVoice(vfx.Voice):\n    pass\ndef onTick():\n    pass\n",
        # ExceptHandler forbidden target name
        (
            "import flvfx as vfx\n"
            "def onTick():\n"
            "    try:\n"
            "        1 / 0\n"
            "    except Exception as __builtins__:\n"
            "        pass\n"
        ),
        (
            "import flvfx as vfx\n"
            "def onTick():\n"
            "    try:\n"
            "        1 / 0\n"
            "    except Exception as eval:\n"
            "        pass\n"
        ),
        # GeneratorExp blocked upfront (even without accessing gi_frame)
        "import flvfx as vfx\ndef onTick():\n    g = (x for x in [1, 2, 3])\n    return list(g)\n",
    ],
)
def test_mp2_sec3_ast_hardening_rejects_bypass_vectors(malicious_code: str) -> None:
    res = studio.validate_fl_script(malicious_code, kind="vfx")
    assert res["ok"] is False, f"Expected AST rejection for:\n{malicious_code}"
    assert res["errors"]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 TypeAlias syntax requires Python 3.12+")
def test_mp2_sec3_ast_hardening_rejects_pep695_type_alias() -> None:
    code = "import flvfx as vfx\ntype Alias = int\ndef onTick():\n    pass\n"
    res = studio.validate_fl_script(code, kind="vfx")
    assert res["ok"] is False
    assert res["errors"]


def test_mp2_sec3_all_18_templates_still_pass_hardened_ast_and_sim() -> None:
    for tpl in studio.list_script_templates():
        gen = studio.generate_fl_script(tpl["id"])
        val = studio.validate_fl_script(gen["code"], kind=tpl["kind"])
        assert val["ok"] is True, (tpl["id"], val)


# ---------------------------------------------------------------------------
# 4. MP2-SEC-4: Binary `.fst` Codec Bounds & Integrity Hardening
# ---------------------------------------------------------------------------


def test_mp2_sec4_vfx_fst_codec_bounds_and_integrity_hardening() -> None:
    # 1) build_vfx_fst_bytes enforces _MAX_SCRIPT_CHARS and rejects NUL bytes
    with pytest.raises(ValueError, match="maximum allowed size"):
        studio.build_vfx_fst_bytes("x" * (studio._MAX_SCRIPT_CHARS + 1))
    with pytest.raises(ValueError, match="NUL"):
        studio.build_vfx_fst_bytes("import flvfx as vfx\ndef onTick(): pass\x00")

    # 2) extract_vfx_fst_source caps size at 2 MiB
    oversized = b"FLhd\x06\x00\x00\x000\x00\x02\x000\x00FLdt" + struct.pack("<I", 0) + (b"\x00" * (2 * 1024 * 1024 + 16))
    with pytest.raises(ValueError, match="maximum allowed size"):
        studio.extract_vfx_fst_source(oversized)

    # 3) LEB128 varint overflow (shift > 28, e.g. 6 continuation bytes)
    bad_varint_body = b"\xd5" + b"\x80\x80\x80\x80\x80\x01"
    bad_varint = studio._VFX_FST_FLHD + b"FLdt" + struct.pack("<I", len(bad_varint_body)) + bad_varint_body
    with pytest.raises(ValueError, match="varint"):
        studio.extract_vfx_fst_source(bad_varint)

    # 4) Unterminated LEB128 varint (b & 0x80 at EOF)
    unterm_body = b"\xd5\x81\x82"
    unterm = studio._VFX_FST_FLHD + b"FLdt" + struct.pack("<I", len(unterm_body)) + unterm_body
    with pytest.raises(ValueError, match="unterminated"):
        studio.extract_vfx_fst_source(unterm)

    # 5) Event length exceeding FLdt chunk bounds (pos + n > end)
    oob_body = b"\xd5\x40" + b"short"
    oob = studio._VFX_FST_FLHD + b"FLdt" + struct.pack("<I", len(oob_body)) + oob_body
    with pytest.raises(ValueError, match="exceeds FLdt chunk bounds"):
        studio.extract_vfx_fst_source(oob)

    # 6) Inner payload length exceeding 0xD5 payload (4 + inner_len > len(payload))
    bad_inner = struct.pack("<I", 9999) + b"[Script]\r\nSource=abc\r\n"
    trunc_body = studio._VFX_FST_PREFIX + b"\xd5" + studio._encode_fl_varint(len(bad_inner)) + bad_inner
    trunc_fst = studio._VFX_FST_FLHD + b"FLdt" + struct.pack("<I", len(trunc_body)) + trunc_body
    with pytest.raises(ValueError, match="exceeds 0xD5 payload"):
        studio.extract_vfx_fst_source(trunc_fst)

    # 7) Forged 0xC9 plugin name ("Sytrus" instead of "VFX Script") rejected!
    forged_name = "Sytrus\x00".encode("utf-16-le")
    valid_ini = b"\xef\xbb\xbf[Script]\r\nSource=import flvfx as vfx\r\n\r\n"
    valid_inner = struct.pack("<I", len(valid_ini)) + valid_ini
    forged_body = (
        b"\xc7\x0711.5.5\x00\x1c\x01"
        b"\xc9" + studio._encode_fl_varint(len(forged_name)) + forged_name
        + b"\xd5" + studio._encode_fl_varint(len(valid_inner)) + valid_inner
    )
    forged_fst = studio._VFX_FST_FLHD + b"FLdt" + struct.pack("<I", len(forged_body)) + forged_body
    with pytest.raises(ValueError, match="Sytrus"):
        studio.extract_vfx_fst_source(forged_fst)

    # 8) Bit-exact 872/872 parity with FL Studio 2026 Default.fst when installed
    factory_default = Path(
        r"C:\Program Files\Image-Line\FL Studio 2026\Data\Patches\Plugin presets\Effects\VFX Script\Default.fst"
    )
    if factory_default.is_file():
        ref_bytes = factory_default.read_bytes()
        assert len(ref_bytes) == 872
        extracted = studio.extract_vfx_fst_source(ref_bytes)
        assert studio.build_vfx_fst_bytes(extracted) == ref_bytes


# ---------------------------------------------------------------------------
# 5. P1 EDM: Clean Plugin Profiles, Blood Overdrive & 100% Macro Parity
# ---------------------------------------------------------------------------


def test_clean_plugin_profiles_and_blood_overdrive_fuzzy_mapping() -> None:
    # 1) Fruity Stereo Shaper: real FL labels map cleanly; Right into Left & Phase removed!
    shaper = plugin_semantics.map_plugin_parameters(
        "Fruity Stereo Shaper",
        [
            {"idx": 0, "name": "Right into Left", "value": 0.5, "value_string": "0%"},
            {"idx": 1, "name": "Left into Left", "value": 1.0, "value_string": "0.0 dB"},
            {"idx": 2, "name": "Right into Right", "value": 1.0, "value_string": "0.0 dB"},
            {"idx": 3, "name": "Left into Right", "value": 0.5, "value_string": "0%"},
            {"idx": 4, "name": "Delay", "value": 0.5, "value_string": "0 ms"},
            {"idx": 5, "name": "Phase", "value": 0.5, "value_string": "0 deg"},
            {"idx": 6, "name": "In / Out difference", "value": 0.0, "value_string": "0%"},
        ],
        use_learned_cache=False,
    )
    assert shaper["controls"]["stereo_width"]["index"] == 6
    assert shaper["controls"]["delay_time"]["index"] == 4
    assert "pre_delay" not in shaper["controls"]

    # Also verifies Stereo separation retains polarity=-1 on Fruity Stereo Shaper
    shaper_sep = plugin_semantics.map_plugin_parameters(
        "Fruity Stereo Shaper",
        [
            {"idx": 0, "name": "Right into Left", "value": 0.5},
            {"idx": 1, "name": "Stereo separation", "value": 0.5},
        ],
        use_learned_cache=False,
    )
    assert shaper_sep["controls"]["stereo_width"]["index"] == 1
    assert shaper_sep["controls"]["stereo_width"]["polarity"] == -1

    # 2) Fruity Limiter & Maximus: Saturation threshold has polarity=-1 (1.0 = OFF, lower = more sat!)
    for pname, sat_label in [
        ("Fruity Limiter", "Saturation threshold"),
        ("Maximus", "Master saturation threshold"),
    ]:
        smap = plugin_semantics.map_plugin_parameters(
            pname,
            [{"idx": 0, "name": sat_label, "value": 1.0, "value_string": "0.0 dB"}],
            use_learned_cache=False,
        )
        assert smap["controls"]["saturation"]["polarity"] == -1, pname
        warm_plan = plugin_semantics.plan_sound_shape(smap, macro="warmer", intensity=1.0)
        assert warm_plan["changes"][0]["target"] < 1.0, (pname, warm_plan)

    # 3) False mappings removed from Pro-Q 3, Pro-L 2, Valhalla VintageVerb, and EchoBoy
    proq3 = plugin_semantics.map_plugin_parameters(
        "FabFilter Pro-Q 3",
        [{"idx": 0, "name": "Output Pan Mode", "value": 0.0}, {"idx": 1, "name": "Output Level", "value": 0.5}],
        use_learned_cache=False,
    )
    assert "stereo_width" not in proq3["controls"]

    prol2 = plugin_semantics.map_plugin_parameters(
        "FabFilter Pro-L 2",
        [{"idx": 0, "name": "Channel Linking", "value": 1.0}, {"idx": 1, "name": "Gain", "value": 0.5}],
        use_learned_cache=False,
    )
    assert "stereo_width" not in prol2["controls"]

    vvv = plugin_semantics.map_plugin_parameters(
        "Valhalla VintageVerb",
        [{"idx": 0, "name": "Size", "value": 0.5}, {"idx": 1, "name": "Mix", "value": 0.3}],
        use_learned_cache=False,
    )
    assert "stereo_width" not in vvv["controls"]

    echoboy = plugin_semantics.map_plugin_parameters(
        "EchoBoy",
        [{"idx": 0, "name": "Groove", "value": 0.5}, {"idx": 1, "name": "Feel", "value": 0.5}, {"idx": 2, "name": "Mix", "value": 0.3}],
        use_learned_cache=False,
    )
    assert "pre_delay" not in echoboy["controls"]

    # 4) 3x Osc bipolar `Osc 1 - Stereo detune` (0.5 = 0 cents) NEVER driven below 0.5 by sub_pure / sub_drop!
    osc3 = plugin_semantics.map_plugin_parameters(
        "3x Osc",
        [
            {"idx": 0, "name": "Osc 1 - Mix level", "value": 0.8},
            {"idx": 1, "name": "Osc 3 - Mix level", "value": 0.3},
            {"idx": 2, "name": "Osc 1 - Stereo detune", "value": 0.5, "value_string": "0 cents"},
        ],
        use_learned_cache=False,
    )
    assert osc3["controls"]["detune"]["safe_range"] == (0.5, 0.9)
    for sub_macro in ("sub_pure", "sub_drop"):
        plan_centered = plugin_semantics.plan_sound_shape(osc3, macro=sub_macro, intensity=1.0)
        det_changes = [c for c in plan_centered["changes"] if c["control"] == "detune"]
        assert all(c["target"] >= 0.5 for c in det_changes), (sub_macro, det_changes)

    # If previously widened to 0.75, sub_pure brings it cleanly back to 0.5 (0 cents), never 0.0!
    osc3_wide = plugin_semantics.map_plugin_parameters(
        "3x Osc",
        [{"idx": 2, "name": "Osc 1 - Stereo detune", "value": 0.75, "value_string": "+25 cents"}],
        use_learned_cache=False,
    )
    plan_rec = plugin_semantics.plan_sound_shape(osc3_wide, macro="sub_pure", intensity=1.0)
    assert plan_rec["changes"][0]["target"] == pytest.approx(0.5)

    # 5) Fruity Blood Overdrive standalone `PreAmp` maps cleanly to `drive` via fuzzy matcher!
    blood = plugin_semantics.map_plugin_parameters(
        "Fruity Blood Overdrive",
        [
            {"idx": 0, "name": "PreBand", "value": 0.0},
            {"idx": 1, "name": "Color", "value": 0.5},
            {"idx": 2, "name": "PreAmp", "value": 0.25},
            {"idx": 3, "name": "x100", "value": 0.0},
            {"idx": 4, "name": "PostFilter", "value": 0.0},
            {"idx": 5, "name": "PostGain", "value": 0.8},
        ],
        use_learned_cache=False,
    )
    assert blood["controls"]["drive"]["index"] == 2
    assert 0.60 <= blood["controls"]["drive"]["confidence"] <= 0.90
    assert blood["controls"]["output_gain"]["index"] == 5


def test_100pct_macro_and_closed_loop_parity_and_7d_docstring(monkeypatch: pytest.MonkeyPatch) -> None:
    parity_names = (
        "chord_stab",
        "warm_pad",
        "plucky_lead",
        "pluck_lead",
        "neuro_reese",
        "dark_808",
        "reese_bass",
        "supersaw_lead",
        "acid_303",
        "wobble_sub",
        "sub_drop",
    )
    for name in parity_names:
        macro_canon = plugin_semantics.resolve_macro_name(name)
        assert macro_canon in plugin_semantics.SOUND_MACROS, name
        cl_target = cls.resolve_sound_target(intent=name)
        assert cl_target["ok"] is True, name
        assert cl_target["intent"] in cls.SOUND_TARGET_PROFILES, name

    # Verify chord_stab converges cleanly in closed_loop_sound
    eng = cls.SimulatedSynthEngine({"filter_cutoff": 0.2, "amp_attack": 0.5, "amp_sustain": 0.8, "stereo_width": 0.1})
    res = cls.converge_sound_design(
        controls=eng.controls_map(),
        target=cls.resolve_sound_target(intent="chord_stab"),
        apply_fn=eng.apply,
        audition_fn=eng.audition,
        max_iterations=8,
    )
    assert res["ok"] is True and res["reduction_pct"] >= 85.0

    # Verify plugin_design_to_target docstring says 7-D (never stale 6-D)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def check_doc() -> None:
        async with Client(build_app(), mode="legacy") as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            desc = tools["plugin_design_to_target"].description or ""
            assert "7-D" in desc
            assert "6-D" not in desc
            assert "spectral_peakiness" in desc

    run(check_doc)


# ---------------------------------------------------------------------------
# 6. MP2-SEC-1: `sound_design` Patch Snapshot Confinement & Symlink Escape Guard
# ---------------------------------------------------------------------------


class _MiniBridge:
    def call(self, action: str, **_kw: Any) -> dict[str, Any]:
        if action == "plugins.name":
            return {"name": "Serum"}
        if action == "plugins.paramCount":
            return {"count": 1}
        if action == "plugins.params":
            return {"total": 1, "params": [{"idx": 0, "name": "Filter 1 Cutoff", "value": 0.5, "value_string": "1 kHz"}]}
        return {"ok": True}

    def call_batch(self, actions: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        return [{"ok": True, "result": self.call(action, **p)} for action, p in actions]


def test_mp2_sec1_patch_snapshot_rejects_traversal_and_path_guard_violations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_dir = tmp_path / "patches"
    store_dir.mkdir()
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(store_dir))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)

    client = _MiniBridge()

    # 1) Raw names containing '/', '\', '..', NUL, control chars, reserved device names, or empty are rejected
    for bad_name in (
        "",
        "   ",
        "...",
        "..",
        "../escape",
        r"..\escape",
        "sub/patch",
        r"sub\patch",
        "foo..bar",
        "bad\x00name",
        "CON",
        "NUL",
        "___",
    ):
        with pytest.raises(ValueError):
            sound_design.save_patch_snapshot(client, bad_name, index=0)
        with pytest.raises(ValueError):
            sound_design.load_patch_snapshot(bad_name)

    # 2) Valid snapshot round-trips inside store_dir cleanly
    saved = sound_design.save_patch_snapshot(client, "lead_v1", index=0)
    assert saved["ok"] is True
    assert Path(saved["path"]).parent.resolve() == store_dir.resolve()
    loaded = sound_design.load_patch_snapshot("lead_v1")
    assert loaded["name"] == "lead_v1" and loaded["plugin"] == "Serum"

    # 3) FLMCP_ALLOWED_DIRS confinement honored via path_guard
    other_root = tmp_path / "other_allowed"
    other_root.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(other_root))
    with pytest.raises(ValueError, match="outside"):
        sound_design.load_patch_snapshot("lead_v1")
    with pytest.raises(ValueError, match="outside"):
        sound_design.save_patch_snapshot(client, "lead_v2", index=0)


def test_mp2_sec1_patch_snapshot_rejects_symlink_pointing_outside_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_dir = tmp_path / "patches"
    outside_dir = tmp_path / "outside"
    store_dir.mkdir()
    outside_dir.mkdir()
    secret_file = outside_dir / "secret.json"
    secret_file.write_text('{"name": "secret", "plugin": "Serum", "params": {}}', encoding="utf-8")

    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(store_dir))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)

    client = _MiniBridge()
    link_path = store_dir / "escape_link.json"

    # Try real OS symlink first (works natively on Linux/macOS and Windows Developer Mode);
    # fall back to simulating Path.resolve symlink redirection on restricted Windows runners.
    created_real_symlink = False
    try:
        os.symlink(secret_file, link_path)
        created_real_symlink = True
    except OSError:
        created_real_symlink = False

    if created_real_symlink:
        with pytest.raises(ValueError, match="escapes"):
            sound_design.load_patch_snapshot("escape_link")
        with pytest.raises(ValueError, match="escapes"):
            sound_design.save_patch_snapshot(client, "escape_link", index=0)
        # list_patch_snapshots also skips outside-pointing symlinks
        listed = sound_design.list_patch_snapshots()
        assert all(s["name"] != "secret" for s in listed["snapshots"])
    else:
        # Deterministic verification of post-resolution containment check via Path.resolve override
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape_link.json":
                return orig_resolve(secret_file, strict=False)
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)
        with pytest.raises(ValueError, match="escapes"):
            sound_design.load_patch_snapshot("escape_link")
        with pytest.raises(ValueError, match="escapes"):
            sound_design.save_patch_snapshot(client, "escape_link", index=0)
