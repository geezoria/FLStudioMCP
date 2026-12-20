"""Comprehensive tests for Wave MP3-1: Songwriter / Vocal / Mix & Mastering Studio Masterpiece.

Covers:
1. [P0] `stem_transcription.py`: 22.05 / 44.1 / 48 kHz low-frequency FFT decimation + n_fft=8192
   Blackman peak-picking + overtone suppression (F#m9|Dmaj7|Bm9|C#7 sine & rich piano/pad,
   melody-topped Cmaj7|Am7|Dm7|G7 w/ octave-2 bass, 0 RuntimeWarnings).
2. [P1] `mix_balance.py`: `fx_return_mode` (`printed_with_source`, `isolated_wet`, `all`)
   operating independently of `group_by_bus`, verified with `< -120 dB` null tests vs Master,
   `0.0` dry leak RMS in isolated wet returns, and unconditional restore on error.
3. [P1] `ears_pro/__init__.py`: LUFS / `gain_change_db` wired into `converge_eq2_master`
   objective and convergence gate (no early exit on -16.5 -> -11.0 LUFS; pure loudness
   improvements accepted without `'no_improvement'` rollback).
4. [P1] `vocal_engine.py` & `tools/mixer/_vocal.py`: `intimate_acoustic` and `rock` studio styles,
   natural style aliases across engine + MCP tools, and live `current_vocal_db` / `current_beat_db`
   forwarding in `mixer_vocal_balance`.
5. [P2] `loudness.py` (`vinyl` delivery target + streaming severe low-end phase escalation),
   `tools/mixer/_fx_eq.py` (`band=True/False` bool rejection before Pydantic coercion), and
   `compose_context.py` (4th `7alt` permutation `[1, 3, b5, b7, #9]` -> `C7alt`).
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, get_type_hints

import anyio
import pytest
from mcp.client import Client
from pydantic import TypeAdapter, ValidationError

from fl_studio_mcp import (
    compose_context,
    ears_pro,
    live_audio,
    loudness,
    mix_balance,
    stem_transcription,
    vocal_engine,
)
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import mixer as mixer_tools


def _audio():
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("scipy")
    return np, sf


class _Registrar:
    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def _dec(self, *_a: Any, **_kw: Any):
        def wrap(fn: Any) -> Any:
            self.tools[fn.__name__] = fn
            return fn

        return wrap

    read = write = _dec


def _mixer_tools() -> dict[str, Any]:
    reg = _Registrar()
    mixer_tools.register(reg)
    return reg.tools


def _midi_hz(midi_num: int) -> float:
    return 440.0 * (2.0 ** ((midi_num - 69) / 12.0))


def _write_stereo_float(sf: Any, path: Path, arr: Any, sr: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), arr.astype("float32"), sr, subtype="FLOAT")
    return path


def _synth_chord_prog(
    np: Any,
    prog: list[tuple[int, ...]],
    sr: int,
    *,
    harmonics: tuple[float, ...] = (1.0,),
    melody: list[tuple[int, ...]] | None = None,
    phase_invert: bool = False,
) -> Any:
    bar_n = int(round(2.0 * sr))  # 1 bar at 120 BPM
    beat_n = bar_n // 4
    left = np.zeros(len(prog) * bar_n, dtype=np.float64)
    right = np.zeros(len(prog) * bar_n, dtype=np.float64)
    for bi, midis in enumerate(prog):
        s0, s1 = bi * bar_n, (bi + 1) * bar_n
        tb = np.arange(s1 - s0, dtype=np.float64) / sr
        for idx_m, m in enumerate(midis):
            amp = 0.25 if idx_m == 0 else 0.16
            f0 = _midi_hz(m)
            for h, ha in enumerate(harmonics, 1):
                if f0 * h < 0.45 * sr:
                    tone = amp * ha * np.sin(2.0 * math.pi * f0 * h * tb)
                    left[s0:s1] += tone
                    right[s0:s1] += -tone if phase_invert else tone
        if melody is not None:
            for q, mm in enumerate(melody[bi]):
                q0, q1 = s0 + q * beat_n, s0 + (q + 1) * beat_n
                tq = np.arange(q1 - q0, dtype=np.float64) / sr
                f0 = _midi_hz(mm)
                for h, ha in enumerate(harmonics[:4], 1):
                    if f0 * h < 0.45 * sr:
                        tone = 0.28 * ha * np.sin(2.0 * math.pi * f0 * h * tq)
                        left[q0:q1] += tone
                        right[q0:q1] += tone
    peak = max(float(np.max(np.abs(left))), float(np.max(np.abs(right))), 1e-9) * 1.2
    return np.column_stack([left / peak, right / peak])


# ---------------------------------------------------------------------------
# 1. [P0] High-Resolution Low-Frequency Chord Transcription (22.05 / 44.1 / 48 kHz)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
@pytest.mark.parametrize(
    ("timbre", "harmonics"),
    [
        ("pure_sine", (1.0,)),
        ("rich_piano", (1.0, 0.55, 0.35, 0.22, 0.14, 0.08)),
        ("saw_pad", tuple(1.0 / h for h in range(1, 8))),
    ],
)
def test_stem_transcription_9th_chords_exact_across_sample_rates_and_harmonics(
    tmp_path: Path, sr: int, timbre: str, harmonics: tuple[float, ...],
):
    """F#m9 | Dmaj7 | Bm9 | C#7 with low bass (F#2, D2, B1, C#2) transcribes 4/4 exact with 0 RuntimeWarnings."""
    np, sf = _audio()
    # Bass notes in octave 1/2: F#2 (92.5 Hz), D2 (73.4 Hz), B1 (61.7 Hz), C#2 (69.3 Hz)
    prog = [
        (42, 57, 61, 64, 68),  # F#m9
        (38, 57, 61, 66),      # Dmaj7
        (35, 50, 54, 57, 61),  # Bm9
        (37, 53, 56, 59),      # C#7 (F3 3rd harmonic = C5 must NOT turn C#7 into C#maj7!)
    ]
    wav = _write_stereo_float(sf, tmp_path / f"prog9_{timbre}_{sr}.wav", _synth_chord_prog(np, prog, sr, harmonics=harmonics), sr)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res = stem_transcription.transcribe_harmonic_stem(wav, bpm=120.0, beats_per_chord=4.0, extract_melody=False)

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in runtime_warns]}"
    assert res["ok"] is True
    assert [(c["root"], c["quality"]) for c in res["chords"]] == [
        ("F#", "min9"), ("D", "maj7"), ("B", "min9"), ("C#", "dom7"),
    ]
    assert res["progression_summary"] == "F#m9 | Dmaj7 | Bm9 | C#7"


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
@pytest.mark.parametrize(
    ("mel_label", "melody"),
    [
        ("oct6_melody", [(84, 86, 88, 89), (88, 86, 84, 83), (86, 88, 89, 91), (91, 89, 88, 86)]),
        ("oct5_melody", [(72, 74, 76, 77), (76, 74, 72, 71), (74, 76, 77, 79), (79, 77, 76, 74)]),
    ],
)
def test_stem_transcription_melody_topped_pop_chords_oct2_bass(
    tmp_path: Path, sr: int, mel_label: str, melody: list[tuple[int, ...]],
):
    """Melody-topped Cmaj7 | Am7 | Dm7 | G7 with octave-2 bass transcribes 4/4 exact at 22/44.1/48 kHz."""
    np, sf = _audio()
    piano_h = (1.0, 0.55, 0.35, 0.22, 0.14)
    # Octave-2 bass: C2 (65.4 Hz), A2 (110 Hz), D2 (73.4 Hz), G2 (98 Hz)
    prog = [
        (36, 52, 55, 59),  # Cmaj7
        (45, 52, 55, 60),  # Am7
        (38, 53, 57, 60),  # Dm7 (D2 bass must NOT leak into C and become Csus4!)
        (43, 50, 53, 59),  # G7
    ]
    wav = _write_stereo_float(
        sf,
        tmp_path / f"pop_mel_{mel_label}_{sr}.wav",
        _synth_chord_prog(np, prog, sr, harmonics=piano_h, melody=melody),
        sr,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        res = stem_transcription.transcribe_harmonic_stem(wav, bpm=120.0, beats_per_chord=4.0, extract_melody=False)

    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warns == []
    assert res["ok"] is True
    assert [(c["root"], c["quality"]) for c in res["chords"]] == [
        ("C", "maj7"), ("A", "min7"), ("D", "min7"), ("G", "dom7"),
    ]
    assert res["progression_summary"] == "Cmaj7 | Am7 | Dm7 | G7"


def test_window_chroma_stereo_48khz_resolves_low_bass_without_adjacent_leakage():
    """Standalone `_window_chroma_stereo` at 48 kHz isolates F#2 (92.5 Hz), B1 (61.7 Hz), and D2 (73.4 Hz)."""
    np, _sf = _audio()
    sr = 48000
    t = np.arange(int(1.5 * sr), dtype=np.float64) / sr
    for midi_num, expected_pc in ((42, 6), (35, 11), (38, 2)):
        tone = 0.5 * np.sin(2.0 * math.pi * _midi_hz(midi_num) * t)
        seg = np.column_stack([tone, tone])
        chord_c, bass_c = stem_transcription._window_chroma_stereo(seg, sr)
        assert int(np.argmax(bass_c)) == expected_pc
        assert int(np.argmax(chord_c)) == expected_pc
        # Adjacent semitones receive virtually zero energy (< 1% of peak).
        peak_b = float(bass_c[expected_pc])
        assert float(bass_c[(expected_pc - 1) % 12]) < 0.01 * peak_b
        assert float(bass_c[(expected_pc + 1) % 12]) < 0.01 * peak_b


# ---------------------------------------------------------------------------
# 2. [P1] Parallel `fx_return_mode` Independent of `group_by_bus` + Null Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_by_bus", [False, True])
def test_bounce_live_stems_fx_return_modes_independent_of_group_by_bus_null_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, group_by_bus: bool,
):
    """Exact < -120 dB null reconstruction and 0.0 dry leak RMS for BOTH group_by_bus=False and True."""
    np, sf = _audio()
    monkeypatch.setattr(mix_balance, "_PLAY_SETTLE_SEC", 0.0)
    sr = 22050
    t = np.arange(int(sr * 0.5), dtype=np.float64) / sr

    sig_kick = 0.22 * np.sin(2.0 * math.pi * 65.0 * t)
    sig_snare = 0.16 * np.sin(2.0 * math.pi * 210.0 * t)
    sig_vox_dry = 0.30 * np.sin(2.0 * math.pi * 440.0 * t)
    sig_vox_wet = 0.14 * np.sin(2.0 * math.pi * 1320.0 * t)

    class _SimBridge:
        def __init__(self, use_drum_bus: bool) -> None:
            self.use_drum_bus = use_drum_bus
            if use_drum_bus:
                self.tracks: dict[int, dict[str, Any]] = {
                    0: {"index": 0, "name": "Master", "is_muted": False, "is_solo": False, "sends": []},
                    1: {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False, "sends": [5], "master_send_level": 0.0},
                    2: {"index": 2, "name": "Snare", "is_muted": False, "is_solo": False, "sends": [5], "master_send_level": 0.0},
                    3: {"index": 3, "name": "Lead Vocal", "is_muted": False, "is_solo": False, "sends": [0, 10], "master_send_level": 0.8, "send_levels": {0: 0.8, 10: 0.35}},
                    5: {"index": 5, "name": "Drum Bus", "is_muted": False, "is_solo": False, "sends": [0], "master_send_level": 0.8},
                    10: {"index": 10, "name": "Vocal_Reverb", "is_muted": False, "is_solo": False, "sends": [0], "master_send_level": 0.8},
                }
            else:
                self.tracks = {
                    0: {"index": 0, "name": "Master", "is_muted": False, "is_solo": False, "sends": []},
                    1: {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False, "sends": [0], "master_send_level": 0.8},
                    2: {"index": 2, "name": "Snare", "is_muted": False, "is_solo": False, "sends": [0], "master_send_level": 0.8},
                    3: {"index": 3, "name": "Lead Vocal", "is_muted": False, "is_solo": False, "sends": [0, 10], "master_send_level": 0.8, "send_levels": {0: 0.8, 10: 0.35}},
                    10: {"index": 10, "name": "Vocal_Reverb", "is_muted": False, "is_solo": False, "sends": [0], "master_send_level": 0.8},
                }
            self.channels = [
                {"index": 0, "name": "Kick", "fx_track": 1},
                {"index": 1, "name": "Snare", "fx_track": 2},
                {"index": 2, "name": "Lead Vocal", "fx_track": 3},
            ]
            self.send_level_calls: list[dict[str, Any]] = []

        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {"tracks": [dict(self.tracks[i]) for i in sorted(self.tracks)]}
            if action == "channels.all":
                return {"channels": list(self.channels)}
            if action == "mixer.mute":
                self.tracks[int(p["track"])]["is_muted"] = bool(p["muted"])
                return {"ok": True}
            if action == "mixer.solo":
                tr = int(p["track"])
                want = bool(p["solo"])
                self.tracks[tr]["is_solo"] = want
                if want:
                    for idx, row in self.tracks.items():
                        if idx != 0:
                            row["is_muted"] = idx != tr
                else:
                    for idx, row in self.tracks.items():
                        row["is_muted"] = False
                        row["is_solo"] = False
                return {"ok": True}
            if action == "mixer.setSendLevel":
                src, dst, lvl = int(p["src_track"]), int(p["dst_track"]), float(p["level"])
                self.send_level_calls.append({"src": src, "dst": dst, "level": lvl})
                self.tracks[src].setdefault("send_levels", {})[dst] = lvl
                if dst == 0:
                    self.tracks[src]["master_send_level"] = lvl
                return {"ok": True}
            if action == "transport.status":
                return {"is_playing": False, "is_recording": False, "position_ticks": 0, "loop_mode": "song"}
            return {"ok": True}

    def _capture_for(bridge: _SimBridge):
        def _cap(seconds: float, *, output_path: Path | str | None = None, **_kw: Any) -> dict[str, Any]:
            out = np.zeros_like(t)
            drum_open = (not bridge.tracks[5]["is_muted"]) if bridge.use_drum_bus else True
            if drum_open and not bridge.tracks[1]["is_muted"]:
                out += sig_kick
            if drum_open and not bridge.tracks[2]["is_muted"]:
                out += sig_snare
            if not bridge.tracks[3]["is_muted"]:
                m_lvl = float(bridge.tracks[3].get("master_send_level", 0.8))
                if m_lvl > 1e-6:
                    out += sig_vox_dry * (m_lvl / 0.8)
                if not bridge.tracks[10]["is_muted"]:
                    out += sig_vox_wet
            p = Path(output_path) if output_path is not None else tmp_path / "cap.wav"
            # Use DOUBLE subtype for exact < -120 dB mathematical null verification!
            sf.write(str(p), np.column_stack([out, out]), sr, subtype="DOUBLE")
            return {
                "ok": True,
                "path": str(p),
                "sample_rate": sr,
                "channels": 2,
                "seconds": 0.5,
                "silent_capture": False,
                "capture_provenance": {"isolated_to_fl": True},
            }

        return _cap

    def _null_db(summed: Any, master: Any) -> float:
        diff = summed - master
        rms_diff = math.sqrt(float(np.mean(diff * diff)))
        rms_ref = math.sqrt(float(np.mean(master * master)))
        if rms_diff <= 1e-15:
            return -300.0
        return 20.0 * math.log10(rms_diff / max(rms_ref, 1e-15))

    tag = "bus" if group_by_bus else "flat"

    # 1. printed_with_source: skips duplicate Vocal_Reverb (10) AND nulls < -120 dB vs Master!
    b_pws = _SimBridge(use_drum_bus=group_by_bus)
    r_pws = mix_balance.bounce_live_stems(
        b_pws,
        _capture_for(b_pws),
        output_dir=tmp_path / f"pws_{tag}",
        seconds=1.0,
        group_by_bus=group_by_bus,
        fx_return_mode="printed_with_source",
        include_master=True,
        normalize_mode="none",
    )
    assert r_pws["ok"] is True
    assert [sp["track"] for sp in r_pws["skipped_parallel_returns"]] == [10]
    assert 10 not in [s["track"] for s in r_pws["stems"]]
    expected_tracks = [0, 3, 5] if group_by_bus else [0, 1, 2, 3]
    assert [s["track"] for s in r_pws["stems"]] == expected_tracks

    master_pws, _ = sf.read(str(tmp_path / f"pws_{tag}" / "0_Master.wav"), dtype="float64")
    stem_sum_pws = sum(
        sf.read(s["path"], dtype="float64")[0]
        for s in r_pws["stems"]
        if not s["is_master"]
    )
    assert _null_db(stem_sum_pws, master_pws) < -120.0
    assert all(not row["is_muted"] and not row["is_solo"] for row in b_pws.tracks.values())

    # 2. isolated_wet: zero dry vocal leak in Vocal_Reverb (RMS == 0.0), zero wet leak in Lead Vocal,
    #    exact < -120 dB null vs Master, AND sends/mutes restored!
    b_wet = _SimBridge(use_drum_bus=group_by_bus)
    r_wet = mix_balance.bounce_live_stems(
        b_wet,
        _capture_for(b_wet),
        output_dir=tmp_path / f"wet_{tag}",
        seconds=1.0,
        group_by_bus=group_by_bus,
        fx_return_mode="isolated_wet",
        include_master=True,
        normalize_mode="none",
    )
    assert r_wet["ok"] is True
    expected_wet_tracks = [0, 3, 5, 10] if group_by_bus else [0, 1, 2, 3, 10]
    assert [s["track"] for s in r_wet["stems"]] == expected_wet_tracks
    assert b_wet.tracks[3]["master_send_level"] == pytest.approx(0.8)
    assert all(not row["is_muted"] and not row["is_solo"] for row in b_wet.tracks.values())
    assert any(c["src"] == 3 and c["dst"] == 0 and c["level"] == 0.0 for c in b_wet.send_level_calls)
    assert any(c["src"] == 3 and c["dst"] == 0 and c["level"] == pytest.approx(0.8) for c in b_wet.send_level_calls)

    master_wet, _ = sf.read(str(tmp_path / f"wet_{tag}" / "0_Master.wav"), dtype="float64")
    vox_dry_stem, _ = sf.read(str(tmp_path / f"wet_{tag}" / "3_Lead_Vocal.wav"), dtype="float64")
    rev_wet_stem, _ = sf.read(str(tmp_path / f"wet_{tag}" / "10_Vocal_Reverb.wav"), dtype="float64")
    # Dry leak into Vocal_Reverb must be mathematically 0.0 RMS!
    dry_leak_rms = math.sqrt(float(np.mean((rev_wet_stem[:, 0] - sig_vox_wet) ** 2)))
    assert dry_leak_rms == pytest.approx(0.0, abs=1e-12)
    wet_leak_rms = math.sqrt(float(np.mean((vox_dry_stem[:, 0] - sig_vox_dry) ** 2)))
    assert wet_leak_rms == pytest.approx(0.0, abs=1e-12)

    stem_sum_wet = sum(
        sf.read(s["path"], dtype="float64")[0]
        for s in r_wet["stems"]
        if not s["is_master"]
    )
    assert _null_db(stem_sum_wet, master_wet) < -120.0

    # 3. Error during isolated_wet still restores direct->Master send & mutes in finally!
    b_err = _SimBridge(use_drum_bus=group_by_bus)

    def _boom_on_wet(*a: Any, **kw: Any) -> dict[str, Any]:
        if b_err.tracks[3]["master_send_level"] == 0.0:
            raise RuntimeError("wet capture boom")
        return _capture_for(b_err)(*a, **kw)

    with pytest.raises(RuntimeError, match="wet capture boom"):
        mix_balance.bounce_live_stems(
            b_err,
            _boom_on_wet,
            output_dir=tmp_path / f"err_{tag}",
            seconds=1.0,
            group_by_bus=group_by_bus,
            fx_return_mode="isolated_wet",
            include_master=False,
        )
    assert b_err.tracks[3]["master_send_level"] == pytest.approx(0.8)
    assert all(not row["is_muted"] and not row["is_solo"] for row in b_err.tracks.values())

    # 4. fx_return_mode="all": legacy dump does not modify sends or skip track 10.
    b_all = _SimBridge(use_drum_bus=group_by_bus)
    r_all = mix_balance.bounce_live_stems(
        b_all,
        _capture_for(b_all),
        output_dir=tmp_path / f"all_{tag}",
        seconds=1.0,
        group_by_bus=group_by_bus,
        fx_return_mode="all",
        include_master=False,
        normalize_mode="none",
    )
    assert 10 in [s["track"] for s in r_all["stems"]]
    assert b_all.send_level_calls == []


# ---------------------------------------------------------------------------
# 3. [P1] LUFS / `gain_change_db` in `converge_eq2_master`
# ---------------------------------------------------------------------------


class _GainAwareMasterChain:
    """Simulated Master EQ2 + Fruity Limiter supporting Gain readback and writes."""

    PARAMS = {
        "Fruity Parametric EQ 2": [f"Band {b} {k}" for b in range(1, 8) for k in ("level", "freq", "width", "type")],
        "Fruity Limiter": ["Limiter ceiling", "Gain"],
    }
    SHAPES = {round(5 / 7, 6): "Low shelf", round(6 / 7, 6): "Peaking", 1.0: "High shelf"}

    def __init__(self, *, initial_ceiling: str = "-1.2 dB", initial_gain: str = "0 dB") -> None:
        self.slots = ["Fruity Parametric EQ 2", "Fruity Limiter"]
        self.shown: dict[tuple[int, int], str] = {
            (1, 0): initial_ceiling,
            (1, 1): initial_gain,
        }
        self.norm: dict[tuple[int, int], float] = {}
        self.gain_writes: list[str] = []

    def call(self, action: str, **p: Any) -> dict[str, Any]:
        if action == "mixer.fxSlots":
            return {
                "slots": [
                    {"slot": i, "plugin_id": i, "valid": True, "name": n}
                    for i, n in enumerate(self.slots)
                ]
            }
        if action == "project.saveUndo":
            return {"ok": True}
        names = self.PARAMS[self.slots[p["slot"]]]
        if action == "plugins.findParam":
            needle = p["name_contains"].casefold()
            return {
                "matches": [
                    {"idx": i, "name": n, "value": self.norm.get((p["slot"], i), 0.5)}
                    for i, n in enumerate(names)
                    if needle in n.casefold()
                ]
            }
        key = (p["slot"], p["param"])
        pname = names[p["param"]]
        if action == "plugins.setParamValue":
            self.shown[key] = str(p["target"])
            if pname == "Gain":
                self.gain_writes.append(str(p["target"]))
            return {"ok": True, "value_string": str(p["target"])}
        if action == "plugins.setParam":
            val = float(p["value"])
            self.norm[key] = val
            self.shown[key] = self.SHAPES.get(round(val, 6), f"{round(val * 100)}%")
            return {"ok": True, "value_string": self.shown[key]}
        if action == "plugins.getParam":
            shown = self.shown.get(key)
            return {
                "value": self.norm.get(key, 0.5),
                "value_string": shown,
                "verified": p.get("target") == shown if "target" in p else True,
            }
        raise AssertionError(action)


def test_converge_eq2_master_does_not_exit_early_and_converges_pure_lufs_gap(tmp_path: Path):
    """A -16.5 LUFS mix matching target EQ targeting -11.0 LUFS drives Limiter Gain and converges."""
    np, sf = _audio()
    sr = 48000
    rng = np.random.default_rng(101)
    ref = rng.standard_normal((sr * 2, 2)).astype(np.float32) * 0.15
    ref_wav = _write_stereo_float(sf, tmp_path / "ref.wav", ref, sr)
    # Identical spectral tilt as ref (rms_error == 0.0!) so ONLY Limiter Gain / LUFS differs!
    mix_wav = _write_stereo_float(sf, tmp_path / "mix.wav", ref * 0.6, sr)

    chain = _GainAwareMasterChain(initial_ceiling="-1.3 dB", initial_gain="0 dB")
    saved_cps: list[str] = []
    restored_cps: list[str] = []

    # Simulate realistic loudness response across steps:
    # Step 0 (baseline): -16.5 LUFS (gap +5.5 LU -> Gain driven!)
    # Step 1 (after Gain boost): -13.5 LUFS (pure loudness improvement of 3.0 dB, rms_err flat 0.0, TP safe -> ACCEPTED!)
    # Step 2 (after 2nd Gain boost): -11.1 LUFS (within 0.75 dB of -11.0 -> CONVERGED!)
    reps = iter([
        {"true_peak_dbtp": -6.5, "sample_peak_dbfs": -6.7, "integrated_lufs": -16.5, "flags": []},
        {"true_peak_dbtp": -3.5, "sample_peak_dbfs": -3.7, "integrated_lufs": -13.5, "flags": []},
        {"true_peak_dbtp": -1.2, "sample_peak_dbfs": -1.4, "integrated_lufs": -11.1, "flags": []},
    ])

    res = ears_pro.converge_eq2_master(
        chain,
        lambda: str(mix_wav),
        str(ref_wav),
        max_iterations=3,
        ceiling_dbtp=-1.0,
        target_lufs=-11.0,
        save_checkpoint_fn=saved_cps.append,
        restore_checkpoint_fn=restored_cps.append,
        report_fn=lambda _p, _t: next(reps),
    )

    assert res["ok"] is True
    assert res["rolled_back"] is False
    assert res["rollback_reason"] is None
    assert res["converged"] is True
    assert len(res["iterations"]) == 2
    assert res["best_iteration"] == 2
    assert restored_cps == []
    # Iteration 1 was a PURE loudness improvement (spectral rms_err flat == 0.0) and MUST be accepted!
    iter1 = res["iterations"][0]
    assert iter1["improved"] is True
    assert iter1["rms_error_before_db"] == pytest.approx(iter1["rms_error_after_db"], abs=0.01)
    assert iter1["score_after"] < iter1["score_before"] - 1.5
    assert res["baseline_integrated_lufs"] == pytest.approx(-16.5)
    assert res["final_integrated_lufs"] == pytest.approx(-11.1)
    # Limiter Gain was actively written on both iterations and stepped monotonically upward!
    assert len(chain.gain_writes) == 2
    g1 = float(chain.gain_writes[0].split()[0])
    g2 = float(chain.gain_writes[1].split()[0])
    assert g2 > g1 > 0.0


def test_converge_eq2_master_rolls_back_lufs_push_on_true_peak_overshoot(tmp_path: Path):
    """If a loudness push overshoots true peak ceiling, it rolls back cleanly."""
    np, sf = _audio()
    sr = 48000
    rng = np.random.default_rng(102)
    ref = rng.standard_normal((sr * 2, 2)).astype(np.float32) * 0.15
    ref_wav = _write_stereo_float(sf, tmp_path / "ref_tp.wav", ref, sr)
    mix_wav = _write_stereo_float(sf, tmp_path / "mix_tp.wav", ref, sr)

    chain = _GainAwareMasterChain(initial_ceiling="-1.3 dB", initial_gain="0 dB")
    saved: list[str] = []
    restored: list[str] = []
    reps = iter([
        {"true_peak_dbtp": -3.0, "sample_peak_dbfs": -3.2, "integrated_lufs": -16.5, "flags": []},
        {"true_peak_dbtp": +0.5, "sample_peak_dbfs": -0.2, "integrated_lufs": -11.5, "flags": []},
    ])

    res = ears_pro.converge_eq2_master(
        chain,
        lambda: str(mix_wav),
        str(ref_wav),
        max_iterations=2,
        ceiling_dbtp=-1.0,
        target_lufs=-11.0,
        save_checkpoint_fn=saved.append,
        restore_checkpoint_fn=restored.append,
        report_fn=lambda _p, _t: next(reps),
    )
    assert res["ok"] is True
    assert res["rolled_back"] is True
    assert res["rollback_reason"] == "true_peak_overshoot"
    assert restored == [saved[0]]


# ---------------------------------------------------------------------------
# 4. [P1] Vocal Styles (`intimate_acoustic`, `rock`), Aliases & Live dB Forwarding
# ---------------------------------------------------------------------------


def test_vocal_chain_intimate_acoustic_and_rock_styles_and_aliases():
    # 1. intimate_acoustic: 80 Hz HPF, warm low-mid control, light 2:1 comp, silky 10 kHz air, <= 3/4 slots
    ac_no_p = vocal_engine.plan_vocal_chain(style="intimate_acoustic", pitch_correction=False)
    ac_with_p = vocal_engine.plan_vocal_chain(style="intimate_acoustic", pitch_correction=True)
    assert ac_no_p["ok"] is True and ac_no_p["style"] == "intimate_acoustic"
    assert ac_no_p["slot_count"] <= 3 and ac_with_p["slot_count"] <= 4
    ac_by_role = {st["role"]: st for st in ac_no_p["chain"]}
    assert ac_by_role["cleanup_eq"]["params"]["Band 1 freq"] == "80 Hz"
    assert float(ac_by_role["cleanup_eq"]["params"]["Band 3 level"].split()[0]) < 0.0
    assert ac_by_role["compressor"]["settings"]["ratio"] == pytest.approx(2.0)
    assert ac_by_role["de_esser"]["params"]["Band 7 freq"] == "10000 Hz"
    assert float(ac_by_role["de_esser"]["params"]["Band 7 level"].split()[0]) > 0.0

    # 2. rock: 100 Hz HPF, 300 Hz mud cut, punchy 4:1 comp, 3 kHz bite, controlled de-ess, <= 3/4 slots
    rk_no_p = vocal_engine.plan_vocal_chain(style="rock", pitch_correction=False)
    rk_with_p = vocal_engine.plan_vocal_chain(style="rock", pitch_correction=True)
    assert rk_no_p["ok"] is True and rk_no_p["style"] == "rock"
    assert rk_no_p["slot_count"] <= 3 and rk_with_p["slot_count"] <= 4
    rk_by_role = {st["role"]: st for st in rk_no_p["chain"]}
    assert rk_by_role["cleanup_eq"]["params"]["Band 1 freq"] == "100 Hz"
    assert rk_by_role["cleanup_eq"]["params"]["Band 3 freq"] == "300 Hz"
    assert float(rk_by_role["cleanup_eq"]["params"]["Band 3 level"].split()[0]) <= -2.5
    assert rk_by_role["compressor"]["settings"]["ratio"] == pytest.approx(4.0)
    assert rk_by_role["de_esser"]["params"]["Band 5 freq"] == "3000 Hz"
    assert float(rk_by_role["de_esser"]["params"]["Band 5 level"].split()[0]) >= 2.0
    assert rk_by_role["de_esser"]["cut_db"] < 0.0

    # 3. Natural aliases resolve identically across engine & MCP tool!
    alias_map = {
        "rap": "rap_dry",
        "rnb": "airy_rnb",
        "r&b": "airy_rnb",
        "R&B": "airy_rnb",
        "pop": "modern_pop",
        "acoustic": "intimate_acoustic",
        "indie": "intimate_acoustic",
        "folk": "intimate_acoustic",
        "podcast": "radio_podcast",
        "trap": "aggressive_trap",
        "rock_vocal": "rock",
    }
    tools = _mixer_tools()
    for alias, canonical in alias_map.items():
        eng_plan = vocal_engine.plan_vocal_chain(style=alias, pitch_correction=False)
        assert eng_plan["style"] == canonical
        tool_plan = tools["mixer_vocal_chain"](track=3, style=alias, pitch_correction=False, dry_run=True)
        assert tool_plan["ok"] is True and tool_plan["style"] == canonical


def test_vocal_aliases_and_live_db_forwarding_through_mcp_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """MCP `mixer_vocal_chain` & `mixer_vocal_balance` accept aliases and forward live current_vocal/beat_db."""
    np, sf = _audio()
    sr = 44100
    t = np.arange(int(sr * 1.5), dtype=np.float64) / sr

    # Clipping vocal (+0.8 dBFS peak) vs loud beat -> BOTH vocal_track AND beat_bus volume actions emitted!
    vox_raw = 0.55 * np.sin(2.0 * math.pi * 280.0 * t) + 0.35 * np.sin(2.0 * math.pi * 2400.0 * t)
    vox_sig = vox_raw * ((10.0 ** (0.8 / 20.0)) / float(np.max(np.abs(vox_raw))))
    beat_sig = 0.65 * np.sin(2.0 * math.pi * 110.0 * t) + 0.55 * np.sin(2.0 * math.pi * 2400.0 * t)
    vox_wav = _write_stereo_float(sf, tmp_path / "vox_live.wav", np.column_stack([vox_sig, vox_sig]), sr)
    beat_wav = _write_stereo_float(sf, tmp_path / "beat_live.wav", np.column_stack([beat_sig, beat_sig]), sr)

    class _LiveVocalBridge:
        def __init__(self) -> None:
            self.active_solo: int | None = None
            self.tracks: dict[int, dict[str, Any]] = {
                0: {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
                3: {"index": 3, "name": "Lead Vox", "volume_db": -3.5, "is_muted": False, "is_solo": False},
                4: {"index": 4, "name": "Beat Bus", "volume_db": -2.0, "is_muted": False, "is_solo": False},
            }

        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {"tracks": [dict(self.tracks[i]) for i in sorted(self.tracks)]}
            if action == "mixer.solo":
                tr = int(p["track"])
                self.active_solo = tr if p.get("solo") else None
                return {"ok": True}
            if action in ("mixer.mute", "transport.start", "transport.stop"):
                return {"ok": True}
            if action == "transport.status":
                return {"is_playing": False, "is_recording": False, "position_ticks": 0, "loop_mode": "song"}
            return {"ok": True}

        def call_batch(self, items: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
            return [self.call(a, **kw) for a, kw in items]

    bridge = _LiveVocalBridge()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)

    def _fake_cap(seconds: float, output_path: Path | str | None = None, **_kw: Any) -> dict[str, Any]:
        src = vox_wav if bridge.active_solo == 3 else beat_wav
        dest = tmp_path / f"cap_solo_{bridge.active_solo}.wav"
        dest.write_bytes(src.read_bytes())
        return {
            "ok": True,
            "path": str(dest),
            "silent_capture": False,
            "temporary": True,
            "capture_provenance": {"isolated_to_fl": True},
        }

    monkeypatch.setattr(live_audio, "capture_live", _fake_cap)
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # 1. Alias via compact router fl_mixer -> vocal_chain
            ch = await client.call_tool(
                "fl_mixer",
                {"action": "vocal_chain", "args": {"track": 3, "style": "r&b", "dry_run": True}},
            )
            assert not ch.is_error
            assert ch.structured_content["style"] == "airy_rnb"

            ch2 = await client.call_tool(
                "fl_mixer",
                {"action": "vocal_chain", "args": {"track": 3, "style": "folk", "pitch_correction": False, "dry_run": True}},
            )
            assert not ch2.is_error
            assert ch2.structured_content["style"] == "intimate_acoustic"

            # 2. Live mixer_vocal_balance forwards current_vocal_db (-3.5) and current_beat_db (-2.0)!
            bal = await client.call_tool(
                "fl_mixer",
                {
                    "action": "vocal_balance",
                    "args": {"vocal_track": 3, "beat_tracks": [4], "style": "rock_vocal", "seconds": 1.0},
                },
            )
            assert not bal.is_error
            sc = bal.structured_content
            assert sc["ok"] is True
            assert sc["style"] == "rock"
            vox_act = next(a for a in sc["recommended_actions"] if a["target"] == "vocal_track")
            beat_act = next(
                a for a in sc["recommended_actions"]
                if a["target"] == "beat_bus" and a["tool"] == "mixer_set_volume_db"
            )
            assert vox_act["args"]["track"] == 3
            assert vox_act["args"]["db"] == pytest.approx(
                -3.5 + sc["recommended_vocal_fader_shift_db"], abs=0.05,
            )
            assert "note" not in vox_act
            assert beat_act["args"]["track"] == 4
            assert beat_act["args"]["db"] == pytest.approx(
                -2.0 + sc["recommended_beat_fader_shift_db"], abs=0.05,
            )
            assert "note" not in beat_act

    anyio.run(exercise)


# ---------------------------------------------------------------------------
# 5. [P2] Loudness Vinyl Target + Streaming Severe Phase Escalation, Bool Band, 4th 7alt
# ---------------------------------------------------------------------------


def test_loudness_vinyl_target_and_streaming_severe_low_end_phase_escalation():
    assert "vinyl" in loudness.DELIVERY_TARGETS
    v_spec = loudness.DELIVERY_TARGETS["vinyl"]
    assert v_spec["max_true_peak_dbtp"] == pytest.approx(-1.5)
    assert v_spec["lufs_range"] == (-16.0, -12.0)

    # 1. Clean vinyl-ready master (-14.0 LUFS, -1.6 dBTP, mono-safe low end) passes vinyl with sibilance note!
    clean_vinyl = {
        "integrated_lufs": -14.0,
        "true_peak_dbtp": -1.6,
        "lra_lu": 7.5,
        "low_end_correlation": 0.98,
        "low_end_mono_loss_db": -0.05,
        "mono_loss_db": -0.2,
        "dc_offset": 0.0,
    }
    c_clean = loudness.delivery_compliance_check(clean_vinyl)
    assert c_clean["platforms"]["vinyl"]["status"] == "pass"
    assert "vinyl" in c_clean["overall_ready_for"]
    assert any("sibilance" in n.lower() for n in c_clean["platforms"]["vinyl"]["notes"])

    # 2. True peak -1.2 dBTP passes Spotify (-1.0) but FAILS vinyl (-1.5)!
    c_tp = loudness.delivery_compliance_check({**clean_vinyl, "true_peak_dbtp": -1.2})
    assert c_tp["platforms"]["spotify"]["status"] == "pass"
    assert c_tp["platforms"]["vinyl"]["status"] == "fail"
    assert c_tp["platforms"]["vinyl"]["true_peak_ok"] is False

    # 3. Hot -8.0 LUFS master fails vinyl cutting window!
    c_hot = loudness.delivery_compliance_check({**clean_vinyl, "integrated_lufs": -8.0})
    assert c_hot["platforms"]["vinyl"]["status"] == "fail"

    # 4. Moderate low-end phase loss (-8.0 dB, low_corr=-0.2) stays "warn" on streaming, fails vinyl & club!
    c_mod = loudness.delivery_compliance_check({
        **clean_vinyl,
        "low_end_mono_loss_db": -8.0,
        "low_end_correlation": -0.2,
    })
    for plat in ("spotify", "apple_music", "youtube", "tidal_amazon"):
        assert c_mod["platforms"][plat]["status"] == "warn", (plat, c_mod["platforms"][plat])
    assert c_mod["platforms"]["vinyl"]["status"] == "fail"
    assert c_mod["platforms"]["club_dj"]["status"] == "fail"

    # 5. Severe low-end phase cancellation (low_end_mono_loss_db <= -12.0) escalates to "fail" on streaming!
    c_sev_loss = loudness.delivery_compliance_check({
        **clean_vinyl,
        "low_end_mono_loss_db": -12.0,
        "low_end_correlation": -0.1,
    })
    for plat in ("spotify", "apple_music", "youtube", "tidal_amazon", "vinyl"):
        assert c_sev_loss["platforms"][plat]["status"] == "fail", (plat, c_sev_loss["platforms"][plat])

    # 6. Severe negative low-end correlation (low_corr <= -0.5) also escalates to "fail" on streaming!
    c_sev_corr = loudness.delivery_compliance_check({
        **clean_vinyl,
        "low_end_mono_loss_db": -5.0,
        "low_end_correlation": -0.5,
    })
    for plat in ("spotify", "apple_music", "youtube", "tidal_amazon", "vinyl"):
        assert c_sev_corr["platforms"][plat]["status"] == "fail", (plat, c_sev_corr["platforms"][plat])
    json.dumps(c_sev_corr, allow_nan=False)


def test_mixer_set_eq_band_rejects_bool_before_pydantic_coercion(monkeypatch: pytest.MonkeyPatch):
    """band=True / band=False must be rejected cleanly before Pydantic coerces bool to 1/0."""
    tools = _mixer_tools()
    fn = tools["mixer_set_eq_band"]
    monkeypatch.setattr(mixer_tools, "get_client", lambda: pytest.fail("Bridge must never be called for bool band"))

    # 1. Direct Python call rejects bool.
    for bad in (True, False):
        with pytest.raises(ValueError, match="not bool"):
            fn(track=0, band=bad, gain_db=1.0)

    # 2. Pydantic TypeAdapter rejects bool before int coercion while allowing 0, 1, 2.
    band_ann = get_type_hints(fn, include_extras=True)["band"]
    adapter = TypeAdapter(band_ann)
    assert [adapter.validate_python(v) for v in (0, 1, 2)] == [0, 1, 2]
    for bad in (True, False):
        with pytest.raises(ValidationError, match="not bool"):
            adapter.validate_python(bad)

    # 3. Full MCP client (both direct tool & compact fl_mixer router) rejects bool cleanly!
    async def exercise() -> None:
        monkeypatch.setenv("FLMCP_TOOLSETS", "all")
        async with Client(build_app()) as client:
            for bad in (True, False):
                res = await client.call_tool("mixer_set_eq_band", {"track": 0, "band": bad, "gain_db": 1.0})
                assert res.is_error
                assert "bool" in res.content[0].text.lower()

        monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
        async with Client(build_app()) as client:
            for bad in (True, False):
                res = await client.call_tool(
                    "fl_mixer",
                    {"action": "set_eq_band", "args": {"track": 0, "band": bad, "gain_db": 1.0}},
                )
                assert res.is_error
                assert "bool" in res.content[0].text.lower()

    anyio.run(exercise)


def test_compose_context_classifies_all_four_7alt_permutations_including_b5_sharp9():
    """[C, E, Gb, Bb, D#] ([1, 3, b5, b7, #9]) and all 3 other 7alt voicings classify as C7alt."""
    voicings = {
        "b5_sharp9": [48, 52, 54, 58, 63],  # C, E, Gb, Bb, D#  -> (0, 4, 6, 10, 3)
        "b5_flat9": [48, 52, 54, 58, 61],   # C, E, Gb, Bb, Db  -> (0, 4, 6, 10, 1)
        "sharp5_sharp9": [48, 52, 56, 58, 63],  # C, E, G#, Bb, D# -> (0, 4, 8, 10, 3)
        "sharp5_flat9": [48, 52, 56, 58, 61],   # C, E, G#, Bb, Db -> (0, 4, 8, 10, 1)
    }
    for label, midis in voicings.items():
        notes = [
            {"midi": m, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.85}
            for m in midis
        ]
        ctx = compose_context.analyze_musical_context(notes, bars=1)
        assert ctx["ok"] is True
        ch = ctx["chords"][0]
        assert ch["chord"] == "C7alt", f"{label}: expected C7alt, got {ch}"
        assert ch["root"] == "C" and ch["quality"] == "7alt"
