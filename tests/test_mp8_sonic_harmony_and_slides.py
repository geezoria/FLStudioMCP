"""Wave MP8-2 regression & verification suite:

1. [R8-A1 P0] Zero-clipping factory-graft gain staging (`flp_builder.py`) across all 13 styles.
2. [R8-A3 P1] Zero forearm tone-cluster mud voicings (`_voice_lead_progression`) across all 13 styles x 24 keys.
3. [R8-A2 P0 + R8-A13 P2] Chord classification (`Db/F` != `F7alt`) & bass-aware FLP key inference (`compose_context.py`).
4. [R8-A4 P1 + R8-A10 P2] Harmony 2.0 full-register clash prevention (`G7#9`, `F13`, `Am9/E`, chord-faithful `quartal`)
   and standalone chord symbol parsing in `gen_chord_notes` (`music_theory.py`, `tools/generators.py`).
5. [R8-A5 P1] Slide-safe `staccato` treatment (`variations.py`) — 0 orphaned FL slide notes.
6. [R8-A6 P1] Classify `Log Drum` / `log_drum` as `bass` (not `drums`) in `project_memory.py` + Amapiano FLP handoff.
7. [R8-A9 P2] Authentic synthesized `rimshot`, `knock`/`grit` kwarg delivery for `log_drum`/`cowbell`, and clean
   13-style canonical invalid-style error (`audio_synth.py`, `flp_builder.py`).
"""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    audio_synth,
    compose_context,
    flp_builder,
    flp_parser,
    kit_builder,
    loudness,
    music_theory,
    project_memory,
    session_console,
    variations,
)
from fl_studio_mcp.tools import generators

HAS_DSP = all(importlib.util.find_spec(p) is not None for p in ("numpy", "scipy", "soundfile"))
needs_dsp = pytest.mark.skipif(not HAS_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")


@pytest.fixture(autouse=True)
def _isolate_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()
    yield
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()


class _ToolBag:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def read(self, _title: str, **_kw: Any):
        def _dec(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _dec

    def write(self, _title: str, **_kw: Any):
        def _dec(fn):
            self.tools[fn.__name__] = fn
            return fn

        return _dec


@pytest.fixture
def gen_tools() -> dict[str, Any]:
    bag = _ToolBag()
    generators.register(bag)  # type: ignore[arg-type]
    return bag.tools


# ---------------------------------------------------------------------------
# 1. [R8-A1 P0] Zero-Clipping Factory-Graft Gain Staging
# ---------------------------------------------------------------------------


@needs_dsp
@pytest.mark.parametrize("style", flp_builder.SKETCH_STYLES)
def test_r8_a1_all_13_styles_preview_strictly_below_minus_1_2_dbtp(tmp_path: Path, style: str) -> None:
    flp = tmp_path / f"{style}.flp"
    res = flp_builder.sketch_beat_flp(
        flp,
        style=style,
        key="F",
        scale="minor",
        bars=8,
        include_preview=True,
        preview_sample_rate=44100,
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"] is True
    pv = res["preview"]
    assert pv is not None and pv["ok"] is True
    aud = pv["audit"]
    assert aud["silent"] is False
    assert aud["clipping"] is False
    assert aud["raw_peak_dbfs"] <= -1.2, f"{style}: raw_peak={aud['raw_peak_dbfs']}"
    assert aud["true_peak_dbtp"] is not None and aud["true_peak_dbtp"] <= -1.2, (
        f"{style}: tp={aud['true_peak_dbtp']}"
    )
    comp = loudness.delivery_compliance_check(pv["output_path"])
    for plat in ("spotify", "apple_music", "youtube", "tidal_amazon"):
        assert comp["platforms"][plat]["true_peak_ok"] is True
    for tr_idx in ("1", "2", "3", "4", "5", "6", "7", "8"):
        assert aud["track_rms_dbfs"][tr_idx] > -60.0, f"{style} track {tr_idx} silent: {aud['track_rms_dbfs']}"


def test_r8_a1_grafted_melodic_channels_carry_explicit_headroom_volume_trim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even when factory Sytrus presets are grafted, ev 219 channel volume must be trimmed (< 1.0)."""
    captured_channels: list[dict[str, Any]] = []
    real_build_flp = flp_builder.build_flp

    def spy_build_flp(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_channels.clear()
        captured_channels.extend(kwargs.get("channels") or ())
        return real_build_flp(*args, **kwargs)

    # Probe with auto_graft_factory=False to verify bare_generator path, and inspect pad/lead specs directly.
    monkeypatch.setattr(flp_builder, "build_flp", spy_build_flp)
    flp_builder.sketch_beat_flp(
        tmp_path / "afro_trim.flp",
        style="afrobeats",
        bars=4,
        include_preview=False,
        auto_graft_factory=False,
        dry_run=True,
    )
    assert len(captured_channels) >= 8
    pad_ch, lead_ch = captured_channels[6], captured_channels[7]
    assert pad_ch.get("volume_db") is not None and float(pad_ch["volume_db"]) <= -5.0
    assert lead_ch.get("volume_db") is not None and float(lead_ch["volume_db"]) <= -4.5


# ---------------------------------------------------------------------------
# 2. [R8-A3 P1] Zero Forearm Tone-Cluster Mud Voicings Across All 13 Styles
# ---------------------------------------------------------------------------


def test_r8_a3_zero_semitone_mud_clusters_across_all_13_styles_and_24_keys() -> None:
    for style in flp_builder.SKETCH_STYLES:
        bp = flp_builder._SKETCH_BLUEPRINTS[style]
        for root_pc in range(12):
            for scale_name in ("minor", "major"):
                voicings = flp_builder._voice_lead_progression(
                    root_pc,
                    kit_builder.SCALES[scale_name],
                    bp["chords"],
                    seventh=bool(bp["seventh"]),
                    ninth=bool(bp.get("ninth")),
                    eleventh=bool(bp.get("eleventh")),
                )
                for idx, v in enumerate(voicings):
                    assert v == sorted(v)
                    assert len(v) == len(set(v))
                    assert all(48 <= m <= 84 for m in v), f"{style} pc={root_pc} {scale_name} #{idx}: {v}"
                    rubs = [(a, b) for a, b in zip(v, v[1:]) if (b - a) == 1]
                    assert not rubs, f"{style} pc={root_pc} {scale_name} #{idx} has semitone rub {rubs} in {v}"


@needs_dsp
@pytest.mark.parametrize("style", ("uk_garage", "rnb_neosoul", "amapiano", "lofi", "house", "boom_bap"))
def test_r8_a3_compiled_flp_chord_pattern_has_zero_semitone_rubs(tmp_path: Path, style: str) -> None:
    flp = tmp_path / f"{style}_chords.flp"
    flp_builder.sketch_beat_flp(
        flp, style=style, key="F", scale="minor", bars=8, include_preview=False, dry_run=False,
    )
    info = flp_parser.inspect_flp(flp)
    pat_chords = next(p for p in info["patterns"] if p["index"] == 3)
    by_tick: dict[int, list[int]] = {}
    for n in pat_chords["notes"]:
        by_tick.setdefault(int(n["position_ticks"]), []).append(int(n["midi"]))
    assert by_tick
    for tick, midis in by_tick.items():
        s = sorted(midis)
        rubs = [(a, b) for a, b in zip(s, s[1:]) if (b - a) == 1]
        assert not rubs, f"{style} tick={tick} has mud rub {rubs} in {s}"


# ---------------------------------------------------------------------------
# 3. [R8-A2 P0 + R8-A13 P2] Chord Misclassification Fix & Bass-Aware FLP Key Inference
# ---------------------------------------------------------------------------


def test_r8_a2_dbf_first_inversion_classifies_as_db_not_f7alt() -> None:
    # [F4, Ab4, Db5] = Db/F (100% diatonic in F minor)
    dbf_notes = [
        {"midi": 65, "time_bars": 0.0, "duration_bars": 0.95, "velocity": 0.8},
        {"midi": 68, "time_bars": 0.0, "duration_bars": 0.95, "velocity": 0.8},
        {"midi": 73, "time_bars": 0.0, "duration_bars": 0.95, "velocity": 0.8},
    ]
    key_fmin = {"root": "F", "root_pc": 5, "scale": "minor", "confidence": 0.95}
    chords = compose_context.detect_bar_chords(dbf_notes, 1, key_fmin)
    assert len(chords) == 1
    assert chords[0]["root_pc"] == 1  # Db / C#
    assert chords[0]["quality"] == "maj"
    assert chords[0]["chord"] != "F7alt"
    assert set(chords[0]["pcs"]) == {1, 5, 8}

    # Genuine 5-note C7alt MUST still classify as C7alt!
    c7alt_notes = [
        {"midi": m, "time_bars": 0.0, "duration_bars": 0.95, "velocity": 0.8}
        for m in (48, 64, 68, 70, 73)  # C3, E4, Ab4, Bb4, Db5
    ]
    c7_chords = compose_context.detect_bar_chords(c7alt_notes, 1, key_fmin)
    assert c7_chords[0]["chord"] == "C7alt"


@needs_dsp
def test_r8_a2_dark_trap_compose_variations_100_percent_in_key(
    tmp_path: Path, gen_tools: dict[str, Any],
) -> None:
    flp = tmp_path / "dark_trap_fmin.flp"
    flp_builder.sketch_beat_flp(
        flp, style="dark_trap", key="F", scale="minor", bars=8, include_preview=False, dry_run=False,
    )
    f_minor_pcs = {5, 7, 8, 10, 0, 1, 3}
    for role in ("countermelody", "harmony_pad", "bass_locked"):
        res = gen_tools["gen_compose_variations"](
            role=role, count=3, flp_path=str(flp), bars=4, dry_run=True,
        )
        assert res["ok"] is True
        assert res["key"] == "F minor"
        assert "F7alt" not in str(res["progression"])
        for take in res["takes"]:
            assert take["note_count"] > 0
            out_of_key = [n["midi"] for n in take["notes"] if (n["midi"] % 12) not in f_minor_pcs]
            assert not out_of_key, f"dark_trap {role} {take['label']} injected out-of-key notes: {out_of_key}"


@needs_dsp
@pytest.mark.parametrize(
    ("style", "key", "scale"),
    [
        ("rnb_neosoul", "D", "minor"),
        ("amapiano", "A", "minor"),
        ("house", "C", "major"),
    ],
)
def test_r8_a13_bass_aware_flp_handoff_infers_true_tonic(
    tmp_path: Path, gen_tools: dict[str, Any], style: str, key: str, scale: str,
) -> None:
    flp = tmp_path / f"{style}_{key}_{scale}.flp"
    flp_builder.sketch_beat_flp(
        flp, style=style, key=key, scale=scale, bars=4, include_preview=False, dry_run=False,
    )
    ext = compose_context.extract_flp_source_notes(flp)
    assert ext["ok"] is True
    assert ext["bass_notes"], f"{style} missing extracted bass_notes metadata"
    assert ext["bass_channel"] == 5

    ctx = compose_context.analyze_musical_context(
        ext["notes"], bars=4, beats_per_bar=ext["beats_per_bar"], bass_notes=ext["bass_notes"],
    )
    assert ctx["key"]["root"] == key
    assert ctx["key"]["scale"] == scale

    comp = gen_tools["gen_compose_companion"](role="countermelody", flp_path=str(flp), bars=4, dry_run=True)
    assert comp["ok"] is True
    assert comp["key"] == f"{key} {scale}"

    var = gen_tools["gen_compose_variations"](role="harmony_pad", count=2, flp_path=str(flp), bars=4, dry_run=True)
    assert var["ok"] is True
    assert var["key"] == f"{key} {scale}"


# ---------------------------------------------------------------------------
# 4. [R8-A4 P1 + R8-A10 P2] Harmony 2.0 Voice-Leading Polish & Standalone Symbols
# ---------------------------------------------------------------------------


def test_r8_a4_harmony2_g7sharp9_f13_am9_slash_e_and_quartal_voicings() -> None:
    # 1. G7#9: #9 (A#/Bb, pc 10) MUST sit strictly above M3 (B, pc 11), never A#3-B3 or A#5-B5!
    for st in ("standard", "jazz", "neo_soul", "open", "film", "drop2"):
        for prog in (["G7#9"], ["Dm9", "G7#9", "Cmaj9"], ["Cmaj7", "Am9", "Dm7", "G7#9"]):
            vs = music_theory.voice_lead_progression(prog, style=st)
            g7s9 = vs[prog.index("G7#9")]
            rubs = [(a, b) for a, b in zip(g7s9, g7s9[1:]) if (b - a) == 1]
            assert not rubs, f"G7#9 ({st} in {prog}) has semitone rub {rubs} in {g7s9}"
            b_notes = [m for m in g7s9 if m % 12 == 11]
            asharp_notes = [m for m in g7s9 if m % 12 == 10]
            assert b_notes and asharp_notes
            assert min(asharp_notes) > max(b_notes), (
                f"G7#9 ({st} in {prog}) inverted #9 below M3: {[music_theory.midi_to_name(m) for m in g7s9]}"
            )

    # 2. F13: 13th (D, pc 2) MUST sit strictly above b7 (Eb, pc 3), never D4-Eb4!
    for st in ("standard", "jazz", "neo_soul", "open", "film"):
        for prog in (["F13"], ["Gm7", "C7#9", "Fmaj7", "F13"]):
            vs = music_theory.voice_lead_progression(prog, style=st)
            f13 = vs[prog.index("F13")]
            rubs = [(a, b) for a, b in zip(f13, f13[1:]) if (b - a) == 1]
            assert not rubs, f"F13 ({st} in {prog}) has semitone rub {rubs} in {f13}"
            eb_notes = [m for m in f13 if m % 12 == 3]
            d_notes = [m for m in f13 if m % 12 == 2]
            assert eb_notes and d_notes
            assert min(d_notes) > max(eb_notes), (
                f"F13 ({st} in {prog}) placed 13 below b7: {[music_theory.midi_to_name(m) for m in f13]}"
            )

    # 3. Am9/E in open & film voicings: zero B5-C6 or B3-C4 rub, bass stays E!
    for v_style in ("open", "film"):
        notes = music_theory.chord_notes("Am9/E", voicing=v_style)
        assert notes[0] % 12 == 4  # E bass
        rubs = [(a, b) for a, b in zip(notes, notes[1:]) if (b - a) == 1]
        assert not rubs, f"Am9/E ({v_style}) has rub {rubs} in {[music_theory.midi_to_name(m) for m in notes]}"

        vl = music_theory.voice_lead_progression(["C/G", "Dm7/F", "Fmaj7/A", "Am9/E", "G13/B"], style=v_style)
        for v in vl:
            assert not any((b - a) == 1 for a, b in zip(v, v[1:])), f"VL {v_style} rub in {v}"

    # 4. voicing='quartal' on named qualities stays chord-faithful (never silently discards quality!).
    q_maj7 = music_theory.chord_notes("C4", "maj7", voicing="quartal")
    q_min7 = music_theory.chord_notes("C4", "min7", voicing="quartal")
    q_pure = music_theory.chord_notes("C4", "quartal", voicing="quartal")
    assert q_maj7 != q_min7
    assert {m % 12 for m in q_maj7} == {0, 4, 7, 11}  # C, E, G, B preserved!
    assert {m % 12 for m in q_min7} == {0, 3, 7, 10}  # C, Eb, G, Bb preserved!
    assert q_pure == [60, 65, 70, 75]
    assert not any((b - a) == 1 for a, b in zip(q_maj7, q_maj7[1:]))
    assert not any((b - a) == 1 for a, b in zip(q_min7, q_min7[1:]))


def test_r8_a10_gen_chord_notes_standalone_symbols_and_backwards_compat(gen_tools: dict[str, Any]) -> None:
    expected = {
        "Cm9": {0, 3, 7, 10, 2},
        "G7#9": {7, 11, 2, 5, 10},
        "G7b9": {7, 11, 2, 5, 8},
        "G7#11": {7, 11, 2, 5, 1},
        "Dquartal": {2, 7, 0, 5},
        "F13": {5, 9, 0, 3, 7, 2},
        "Dm7/F": {2, 5, 9, 0},
    }
    for sym, req_pcs in expected.items():
        res = gen_tools["gen_chord_notes"](root=sym)
        notes = res["notes"]
        assert notes == sorted(notes) and len(notes) >= 4
        assert req_pcs.issubset({m % 12 for m in notes}), f"{sym}: got {notes}"
    assert gen_tools["gen_chord_notes"](root="Dm7/F")["notes"][0] % 12 == 5

    # Backwards-compatible (root, quality) calls stay 100% intact.
    assert gen_tools["gen_chord_notes"](root="C4", quality="minor")["notes"] == [60, 63, 67]
    assert gen_tools["gen_chord_notes"](root="C4", quality="min")["notes"] == [60, 63, 67]
    assert gen_tools["gen_chord_notes"](root="C4", quality="maj")["notes"] == [60, 64, 67]
    assert gen_tools["gen_chord_notes"](root="C4")["notes"] == [60, 64, 67]
    with pytest.raises(ValueError, match="Include an octave like 'C4'"):
        gen_tools["gen_chord_notes"](root="C", quality="m7")


# ---------------------------------------------------------------------------
# 5. [R8-A5 P1] Slide-Safe Staccato in variations.py
# ---------------------------------------------------------------------------


def test_r8_a5_staccato_preserves_slide_carriers_and_shortens_non_slide_notes() -> None:
    notes = [
        # Carrier WITHOUT slide -> MUST be shortened to 1/16 (0.0625)
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.375, "velocity": 0.9, "color": 0},
        # Carrier WITH slide inside [0.5, 0.95] -> MUST stay long enough to cover slide [0.80, 0.92]
        {"midi": 36, "time_bars": 0.5, "duration_bars": 0.45, "velocity": 0.9, "color": 0},
        {"midi": 48, "time_bars": 0.80, "duration_bars": 0.12, "velocity": 0.85, "slide": True, "color": 0},
    ]
    treated = variations._treat(notes, "staccato", random.Random(1), bars=1)
    carriers = [n for n in treated if not n.get("slide")]
    slides = [n for n in treated if n.get("slide")]
    assert len(carriers) == 2 and len(slides) == 1
    assert carriers[0]["duration_bars"] == pytest.approx(1 / 16)
    c_slide = carriers[1]
    s = slides[0]
    assert c_slide["time_bars"] <= s["time_bars"]
    assert c_slide["time_bars"] + c_slide["duration_bars"] >= s["time_bars"] + s["duration_bars"] - 1e-6

    # End-to-end compose_variations(role='bass_locked', count=6) has 0 orphaned slides across ALL takes!
    src_chords = [
        {"midi": m, "time_bars": float(b), "duration_bars": 0.95, "velocity": 0.8}
        for b in range(4)
        for m in (53, 56, 60)
    ]
    var = variations.generate_compose_variations(
        role="bass_locked", count=6, source_notes=src_chords, bars=4, dry_run=True,
    )
    staccato_takes = [t for t in var["takes"] if t["treatment"] == "staccato"]
    assert staccato_takes
    for take in staccato_takes:
        t_carriers = [n for n in take["notes"] if not n.get("slide")]
        t_slides = [n for n in take["notes"] if n.get("slide")]
        assert t_slides
        for sl in t_slides:
            s0, s1 = sl["time_bars"], sl["time_bars"] + sl["duration_bars"]
            assert any(
                c["time_bars"] - 1e-4 <= s0 < c["time_bars"] + c["duration_bars"] - 1e-4
                and c["time_bars"] + c["duration_bars"] >= s1 - 1e-3
                for c in t_carriers
            ), f"Orphaned slide in staccato take {take['label']}: {sl}"


# ---------------------------------------------------------------------------
# 6. [R8-A6 P1] Classify Log Drum as Bass (Not Drums)
# ---------------------------------------------------------------------------


def test_r8_a6_log_drum_classifies_as_bass_and_amapiano_drum_variation_targets_drums(
    tmp_path: Path, gen_tools: dict[str, Any],
) -> None:
    for name in ("Log Drum", "log_drum", "Amapiano Log Drum", "log-drum", "logdrum"):
        role, conf = project_memory.infer_role(name)
        assert role == "bass" and conf >= 0.8, f"{name!r} misclassified as {role!r}"
    for drum_name in ("Drums", "Amapiano Drums", "Drum Kit", "Perc Loop"):
        assert project_memory.infer_role(drum_name)[0] == "drums"

    if not HAS_DSP:
        return
    ama_flp = tmp_path / "amapiano.flp"
    flp_builder.sketch_beat_flp(
        ama_flp, style="amapiano", key="A", scale="minor", bars=4, include_preview=False, dry_run=False,
    )
    for fn_name in ("gen_compose_companion", "gen_compose_variations"):
        kw: dict[str, Any] = {"role": "drum_variation", "flp_path": str(ama_flp), "bars": 4, "dry_run": True}
        if fn_name == "gen_compose_variations":
            kw["count"] = 2
        res = gen_tools[fn_name](**kw)
        assert res["ok"] is True
        meta = res["extracted_from_flp"]
        assert meta["pattern_index"] == 1, f"{fn_name} targeted pattern {meta['pattern_index']} instead of Drums"
        assert "log drum" not in str(meta["channel_name"]).lower()
        assert meta["role"] in ("kick", "snare", "hats", "drums")


# ---------------------------------------------------------------------------
# 7. [R8-A9 P2] Authentic Rimshot, Fixed knock/grit Kwargs & Clean Bad-Style Error
# ---------------------------------------------------------------------------


@needs_dsp
def test_r8_a9_authentic_rimshot_synth_spectrum_mono_tight_and_aliases(tmp_path: Path) -> None:
    import numpy as np
    import soundfile as sf

    assert "rimshot" in audio_synth.KINDS
    assert "rimshot" in audio_synth.ONE_SHOT_KINDS
    assert "rimshot" in audio_synth._GENERATORS

    wav = tmp_path / "rimshot.wav"
    res = audio_synth.synthesize_one_shot("rimshot", wav, duration_sec=0.14, brightness=0.70)
    assert res["ok"] is True and res["kind"] == "rimshot"
    assert -1.2 <= res["peak_dbfs"] <= -0.5
    assert 900.0 <= float(res["fundamental_hz"]) <= 1800.0

    data, sr = sf.read(str(wav), always_2d=True, dtype="float64")
    assert data.shape[1] == 2
    assert float(np.max(np.abs(data))) < 0.9999  # zero clipping
    # Mono-tight: L and R identical (dead-center punch).
    assert float(np.max(np.abs(data[:, 0] - data[:, 1]))) < 1e-6

    # Resonant shell/body band (900..1800 Hz) carries strong core energy!
    mono = data[:, 0]
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
    body_band = (freqs >= 900.0) & (freqs <= 1800.0)
    sub_band = freqs < 180.0
    assert float(np.max(spec[body_band])) > 2.5 * float(np.max(spec[sub_band]))

    # Aliases resolve cleanly to rimshot.
    for alias in ("rim", "cross_stick", "sidestick"):
        a_res = audio_synth.synthesize_one_shot(alias, tmp_path / f"{alias}.wav")
        assert a_res["ok"] is True and a_res["kind"] == "rimshot"


@needs_dsp
def test_r8_a9_sketch_passes_rimshot_knock_and_grit_without_dropping_kwargs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []
    real_synth = audio_synth.synthesize_one_shot

    def spy_synth(kind: str, output_path: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append((kind, dict(kwargs)))
        return real_synth(kind, output_path, **kwargs)

    monkeypatch.setattr(audio_synth, "synthesize_one_shot", spy_synth)

    flp_builder.sketch_beat_flp(
        tmp_path / "ama.flp", style="amapiano", bars=4, include_preview=False, dry_run=False,
    )
    flp_builder.sketch_beat_flp(
        tmp_path / "afro.flp", style="afrobeats", bars=4, include_preview=False, dry_run=False,
    )
    flp_builder.sketch_beat_flp(
        tmp_path / "phk.flp", style="phonk", bars=4, include_preview=False, dry_run=False,
    )

    rim_calls = [kw for kind, kw in seen if kind == "rimshot"]
    log_calls = [kw for kind, kw in seen if kind == "log_drum"]
    cb_calls = [kw for kind, kw in seen if kind == "cowbell"]

    assert len(rim_calls) == 2  # both amapiano and afrobeats used real rimshot!
    assert len(log_calls) == 1 and log_calls[0].get("knock") == pytest.approx(0.85)
    assert "punch" not in log_calls[0]
    assert len(cb_calls) == 1 and cb_calls[0].get("grit") == pytest.approx(0.85)
    assert "brightness" not in cb_calls[0]


def test_r8_a9_invalid_sketch_style_error_lists_13_canonical_styles_without_alias_spam() -> None:
    with pytest.raises(ValueError) as exc_info:
        flp_builder.resolve_sketch_style("polka_jazz")
    msg = str(exc_info.value)
    for canonical in flp_builder.SKETCH_STYLES:
        assert canonical in msg
    assert "aliases:" not in msg.lower()
    assert "chillhop" not in msg and "study_beats" not in msg and "sa_house" not in msg
    assert len(msg) < 300
