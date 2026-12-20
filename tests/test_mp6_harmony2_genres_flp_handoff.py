"""Wave MP6-2 tests: 1-Call FLP Handoff, Harmony & Voicing 2.0, Odd-Meter compose_context,
6 Modern Production Genres (Amapiano, Afrobeats, UK Garage, Melodic Techno, R&B/Neo-Soul, Phonk),
R4-3 m9 Transcription Fix & Strict Lazy Imports.
"""

from __future__ import annotations

import os
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fl_studio_mcp import (
    audio_synth,
    bench_suite,
    compose_context,
    flp_builder,
    flp_parser,
    fx_chains,
    kit_builder,
    music_theory,
    path_guard,
    session_console,
    song_arranger,
    stem_transcription,
    variations,
)
from fl_studio_mcp.tools import generators


@pytest.fixture(autouse=True)
def _isolate_env_and_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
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


def _write_test_wav(path: Path, samples: np.ndarray, sr: int = 44100) -> Path:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.95:
        arr = arr * (0.90 / peak)
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _synth_chord_sequence_wav(
    path: Path,
    bar_specs: list[tuple[list[int], list[int]]],
    *,
    bar_sec: float = 1.6,
    sr: int = 44100,
) -> Path:
    """Synthesize clean stereo chords with explicit (bass_midis, upper_midis) per bar."""
    chunks: list[np.ndarray] = []
    n = int(round(bar_sec * sr))
    t = np.arange(n, dtype=np.float64) / sr
    env = np.minimum(1.0, t / 0.02) * np.exp(-0.7 * t)
    for bass_midis, upper_midis in bar_specs:
        sig = np.zeros(n, dtype=np.float64)
        for m in bass_midis:
            f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
            sig += 1.35 * np.sin(2.0 * np.pi * f0 * t) + 0.25 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        for m in upper_midis:
            f0 = 440.0 * (2.0 ** ((m - 69) / 12.0))
            sig += 0.90 * np.sin(2.0 * np.pi * f0 * t) + 0.12 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        sig *= env
        chunks.append(np.stack([sig, sig], axis=1))
    return _write_test_wav(path, np.vstack(chunks), sr=sr)


def _build_multi_channel_sketch_flp(
    out_path: Path,
    *,
    tempo: float = 114.0,
    beats_per_bar: float = 4.0,
    time_sig_num: int | None = None,
    time_sig_den: int | None = None,
    bars: int = 4,
) -> Path:
    """Create a realistic offline multi-channel `.flp` sketch (Kick, Drums, Rhodes Chords, Bass)."""
    chords = [
        (53, 56, 60, 63),  # Fm7
        (58, 61, 65, 68),  # Bbm7
        (49, 53, 56, 60),  # Dbmaj7
        (53, 56, 60, 63),  # Fm7
    ]
    pat1_notes: list[dict[str, Any]] = []
    for b in range(bars):
        # Channel 0: Kick
        pat1_notes.append({"channel": 0, "midi": 36, "time_bars": float(b), "duration_bars": 0.125, "velocity": 0.92})
        pat1_notes.append({"channel": 0, "midi": 36, "time_bars": b + 0.5, "duration_bars": 0.125, "velocity": 0.88})
        # Channel 1: Drums (Snare + Closed Hat)
        pat1_notes.append({"channel": 1, "midi": 38, "time_bars": b + 0.25, "duration_bars": 0.125, "velocity": 0.85})
        pat1_notes.append({"channel": 1, "midi": 42, "time_bars": b + 0.125, "duration_bars": 0.0625, "velocity": 0.7})
        pat1_notes.append({"channel": 1, "midi": 42, "time_bars": b + 0.375, "duration_bars": 0.0625, "velocity": 0.7})
        # Channel 2: Rhodes Chords (richest harmonic channel)
        for m in chords[b % len(chords)]:
            pat1_notes.append({
                "channel": 2,
                "midi": m,
                "time_bars": float(b),
                "duration_bars": 0.92,
                "velocity": 0.80,
            })
        # Channel 3: Bass
        pat1_notes.append({
            "channel": 3,
            "midi": chords[b % len(chords)][0] - 12,
            "time_bars": float(b),
            "duration_bars": 0.45,
            "velocity": 0.86,
        })

    pat2_notes = [
        {"channel": 2, "midi": m, "time_bars": 0.0, "duration_bars": 0.9, "velocity": 0.78}
        for m in (60, 64, 67, 71)
    ]

    flp_builder.build_flp(
        out_path,
        tempo=tempo,
        beats_per_bar=beats_per_bar,
        time_sig_num=time_sig_num,
        time_sig_den=time_sig_den,
        channels=[
            {"name": "Kick", "kind": "sampler"},
            {"name": "Drums", "kind": "sampler"},
            {"name": "Rhodes Chords", "kind": "generator", "plugin": "FLEX"},
            {"name": "Sub Bass", "kind": "generator", "plugin": "3x Osc"},
        ],
        patterns=[
            {"index": 1, "name": "Main Sketch", "notes": pat1_notes},
            {"index": 2, "name": "Bridge Chords", "notes": pat2_notes},
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": float(bars)},
        ],
        dry_run=False,
    )
    return out_path


# ---------------------------------------------------------------------------
# 1. 1-Call Sketch -> Variations Handoff (extract_flp_source_notes + flp_path)
# ---------------------------------------------------------------------------


def test_extract_flp_source_notes_skips_drums_picks_chords_and_respects_overrides(tmp_path: Path) -> None:
    flp = _build_multi_channel_sketch_flp(tmp_path / "sketch.flp", tempo=114.0, bars=4)

    ext = compose_context.extract_flp_source_notes(flp)
    assert ext["ok"] is True
    assert ext["channel"] == 2  # skipped Kick (0) and Drums (1), picked Rhodes Chords (2)
    assert ext["pattern_index"] == 1
    assert ext["beats_per_bar"] == 4.0
    assert ext["tempo"] == pytest.approx(114.0, abs=0.05)
    assert ext["ppq"] == 96
    assert ext["note_count"] == 16
    assert ext["truncated"] is False
    first = ext["notes"][0]
    for key in ("midi", "time_bars", "length_bars", "duration_bars", "velocity", "channel"):
        assert key in first
    assert first["channel"] == 2
    assert first["time_bars"] == pytest.approx(0.0, abs=1e-4)

    # Explicit channel override allows selecting a drum channel intentionally
    ext_kick = compose_context.extract_flp_source_notes(flp, channel=0)
    assert ext_kick["channel"] == 0
    assert all(n["midi"] == 36 for n in ext_kick["notes"])

    # Explicit pattern_index override picks Pattern 2
    ext_pat2 = compose_context.extract_flp_source_notes(flp, pattern_index=2)
    assert ext_pat2["pattern_index"] == 2
    assert sorted(n["midi"] for n in ext_pat2["notes"]) == [60, 64, 67, 71]

    # max_notes cap works cleanly
    ext_cap = compose_context.extract_flp_source_notes(flp, max_notes=5)
    assert ext_cap["note_count"] == 5
    assert ext_cap["total_source_notes"] == 16
    assert ext_cap["truncated"] is True

    # Missing pattern raises ValueError
    with pytest.raises(ValueError, match="Pattern 99"):
        compose_context.extract_flp_source_notes(flp, pattern_index=99)


def test_extract_flp_source_notes_odd_meter_7_8_and_5_4(tmp_path: Path) -> None:
    flp_78 = _build_multi_channel_sketch_flp(
        tmp_path / "sketch_78.flp",
        tempo=128.0,
        beats_per_bar=3.5,
        time_sig_num=7,
        time_sig_den=8,
        bars=4,
    )
    ext_78 = compose_context.extract_flp_source_notes(flp_78)
    assert ext_78["beats_per_bar"] == pytest.approx(3.5, abs=1e-4)
    bar_starts = sorted({round(n["time_bars"], 3) for n in ext_78["notes"]})
    assert bar_starts == [0.0, 1.0, 2.0, 3.0]

    flp_54 = _build_multi_channel_sketch_flp(
        tmp_path / "sketch_54.flp",
        tempo=110.0,
        beats_per_bar=5.0,
        time_sig_num=5,
        time_sig_den=4,
        bars=4,
    )
    ext_54 = compose_context.extract_flp_source_notes(flp_54)
    assert ext_54["beats_per_bar"] == pytest.approx(5.0, abs=1e-4)
    bar_starts_54 = sorted({round(n["time_bars"], 3) for n in ext_54["notes"]})
    assert bar_starts_54 == [0.0, 1.0, 2.0, 3.0]


def test_extract_flp_source_notes_enforces_path_guard_and_max_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    flp = _build_multi_channel_sketch_flp(tmp_path / "allowed.flp", bars=2)

    # 1. Missing file rejected
    with pytest.raises(ValueError):
        compose_context.extract_flp_source_notes(tmp_path / "nonexistent.flp")

    # 2. Sensitive path rejected
    with pytest.raises(ValueError):
        compose_context.extract_flp_source_notes(Path.home() / ".ssh" / "id_rsa")

    # 3. FLMCP_ALLOWED_DIRS enforced
    other_dir = tmp_path / "sandbox"
    other_dir.mkdir()
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(other_dir))
    with pytest.raises(ValueError):
        compose_context.extract_flp_source_notes(flp)
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)

    # 4. flp_parser._MAX_BYTES enforced BEFORE parsing
    monkeypatch.setattr(flp_parser, "_MAX_BYTES", 64)
    with pytest.raises(ValueError, match="inspection limit"):
        compose_context.extract_flp_source_notes(flp)


def test_one_call_sketch_flp_to_compose_variations_with_audition(
    gen_tools: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Blind Copilot #1 P1: flp_sketch_beat -> compose_variations(flp_path=..., key='D', scale='minor', audition=True) in 1 call."""
    flp = _build_multi_channel_sketch_flp(tmp_path / "f_minor_sketch.flp", tempo=114.0, bars=4)
    aud_dir = tmp_path / "auditions"

    res = gen_tools["gen_compose_variations"](
        role="countermelody",
        count=3,
        flp_path=str(flp),
        key="D",
        scale="minor",
        bars=4,
        audition=True,
        output_dir=str(aud_dir),
        dry_run=False,
    )
    assert res["ok"] is True
    assert res["key_source"] == "explicit"
    assert res["beats_per_bar"] == 4.0
    assert res["audition_mode"] == "offline_synth"

    ext_meta = res.get("extracted_from_flp")
    assert isinstance(ext_meta, dict)
    assert ext_meta["channel"] == 2
    assert ext_meta["pattern_index"] == 1
    assert ext_meta["beats_per_bar"] == 4.0
    assert ext_meta["tempo"] == pytest.approx(114.0, abs=0.05)

    d_minor_pcs = {2, 4, 5, 7, 9, 10, 0}
    assert len(res["takes"]) == 3
    for take in res["takes"]:
        assert take["note_count"] > 0
        for n in take["notes"]:
            assert (n["midi"] % 12) in d_minor_pcs
        ap = Path(take["audio_path"])
        assert ap.is_file() and ap.stat().st_size > 1000
    assert len(res.get("_media") or []) == 3


def test_flp_path_on_compose_companion_and_transfer_groove_auto_derives_odd_meter(
    gen_tools: dict[str, Any],
    tmp_path: Path,
) -> None:
    flp_78 = _build_multi_channel_sketch_flp(
        tmp_path / "odd_78.flp",
        tempo=126.0,
        beats_per_bar=3.5,
        time_sig_num=7,
        time_sig_den=8,
        bars=4,
    )

    comp = gen_tools["gen_compose_companion"](
        role="countermelody",
        flp_path=str(flp_78),
        dry_run=True,
    )
    assert comp["ok"] is True
    assert comp["beats_per_bar"] == pytest.approx(3.5, abs=1e-4)
    assert comp["steps_per_bar"] == 14
    assert comp["extracted_from_flp"]["channel"] == 2
    assert comp["note_count"] > 0

    # role="drum_variation" auto-prefers drum channel when source_channel is omitted
    drum_comp = gen_tools["gen_compose_companion"](
        role="drum_variation",
        flp_path=str(flp_78),
        dry_run=True,
    )
    assert drum_comp["ok"] is True
    assert drum_comp["extracted_from_flp"]["channel"] in (0, 1)
    assert drum_comp["steps_per_bar"] == 14

    # transfer_groove with flp_path auto-derives 7/8 (14 slots)
    target_notes = [
        {"midi": 60, "time_bars": 0.0, "duration_bars": 0.125, "velocity": 0.75},
        {"midi": 64, "time_bars": 0.5, "duration_bars": 0.125, "velocity": 0.75},
        {"midi": 67, "time_bars": 1.0, "duration_bars": 0.125, "velocity": 0.75},
    ]
    grv = gen_tools["gen_transfer_groove"](
        flp_path=str(flp_78),
        source_channel=1,
        target_notes=target_notes,
        dry_run=True,
    )
    assert grv["ok"] is True
    assert grv["beats_per_bar"] == pytest.approx(3.5, abs=1e-4)
    assert grv["steps_per_bar"] == 14
    assert grv["extracted_from_flp"]["channel"] == 1


# ---------------------------------------------------------------------------
# 2. Harmony & Voicing 2.0 (music_theory.py, generators.py, stem_transcription.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("symbol", "expected_root_pc", "expected_bass_pc"),
    [
        ("C/G", 0, 7),
        ("Dm7/F", 2, 5),
        ("Fmaj7/A", 5, 9),
        ("Am9/E", 9, 4),
        ("G13/B", 7, 11),
        ("C6/9/G", 0, 7),
    ],
)
def test_music_theory_slash_chords_place_bass_cleanly_below_upper_structure(
    symbol: str,
    expected_root_pc: int,
    expected_bass_pc: int,
) -> None:
    parsed = music_theory.parse_chord(symbol)
    assert parsed["root_pc"] == expected_root_pc
    assert parsed["bass_pc"] == expected_bass_pc
    assert parsed["is_slash"] is True

    built = music_theory.build_chord(symbol, octave=4)
    voicing = built["notes"]
    assert voicing == sorted(voicing)
    assert voicing[0] % 12 == expected_bass_pc
    assert voicing[0] < voicing[1]
    assert voicing[0] <= 55  # placed cleanly in left-hand bass register (C2..G3) below upper structure

    # chord_notes wrapper matches build_chord
    assert music_theory.chord_notes(symbol, octave=4) == voicing


@pytest.mark.parametrize(
    ("quality", "required_pcs"),
    [
        ("add9", {0, 4, 7, 2}),
        ("sus2", {0, 2, 7}),
        ("sus4", {0, 5, 7}),
        ("7sus4", {0, 5, 7, 10}),
        ("m9", {0, 3, 7, 10, 2}),
        ("maj9", {0, 4, 7, 11, 2}),
        ("9", {0, 4, 7, 10, 2}),
        ("m11", {0, 3, 7, 10, 2, 5}),
        ("11", {0, 7, 10, 2, 5}),
        ("maj13", {0, 4, 7, 11, 2, 9}),
        ("13", {0, 4, 7, 10, 2, 9}),
        ("m13", {0, 3, 7, 10, 2, 9}),
        ("7#9", {0, 4, 7, 10, 3}),
        ("7b9", {0, 4, 7, 10, 1}),
        ("7#11", {0, 4, 7, 10, 6}),
        ("6/9", {0, 4, 7, 9, 2}),
        ("quartal", {0, 5, 10, 3}),
    ],
)
def test_music_theory_extended_altered_and_quartal_voicings(
    quality: str,
    required_pcs: set[int],
) -> None:
    symbol = f"C{quality}"
    voicing = music_theory.chord_notes(symbol, octave=4)
    assert music_theory.build_chord(symbol, octave=4)["notes"] == voicing
    assert len(voicing) >= 3
    pcs = {m % 12 for m in voicing}
    assert required_pcs.issubset(pcs), f"{symbol} produced {pcs}, missing {required_pcs - pcs}"


def test_voice_lead_progression_preserves_common_tones_and_slash_bass_independence() -> None:
    prog = ["C/G", "Dm7/F", "Fmaj7/A", "Am9/E", "G13/B"]
    voicings = music_theory.voice_lead_progression(prog, style="neo_soul")
    assert len(voicings) == len(prog)
    expected_bass = [7, 5, 9, 4, 11]
    for v, bpc in zip(voicings, expected_bass, strict=True):
        assert v[0] % 12 == bpc
        assert v[0] < v[1]

    # Upper structures stay compact and smooth
    upper_moves = [
        music_theory.voice_distance(voicings[i][1:], voicings[i + 1][1:])
        for i in range(len(voicings) - 1)
    ]
    assert sum(upper_moves) / len(upper_moves) < 4.0

    # Common tones between Cmaj7 and Am9 (C, E, G, B -> 4 common tones) are preserved cleanly
    vl_common = music_theory.voice_lead_progression(["Cmaj7", "Am9", "Dm9", "G13"], style="jazz")
    assert music_theory.common_tone_count(vl_common[0], vl_common[1]) >= 2


def test_generators_harmony2_slash_chords_voicing_styles_and_bassline(
    gen_tools: dict[str, Any],
) -> None:
    slash_prog = ["C/G", "Dm7/F", "Fmaj7/A", "Am9/E", "G13/B"]
    expected_bass = [7, 5, 9, 4, 11]

    for style in ("neo_soul", "jazz", "film", "quartal"):
        ch = gen_tools["gen_emit_chord_progression"](
            progression=slash_prog,
            voicing_style=style,
            voice_lead=True,
            dry_run=True,
        )
        assert ch["ok"] is True
        assert ch["voicing_style"] == style
        assert len(ch["voicings"]) == len(slash_prog)
        for v, bpc in zip(ch["voicings"], expected_bass, strict=True):
            assert v[0] % 12 == bpc

    for bass_style in ("root", "walking", "rnb_neosoul"):
        bs = gen_tools["gen_emit_bassline"](
            progression=slash_prog,
            pattern_style=bass_style,
            bar_length=1.0,
            dry_run=True,
        )
        assert bs["ok"] is True
        for bar_i, bpc in enumerate(expected_bass):
            bar_notes = [n for n in bs["notes"] if bar_i - 1e-4 <= n["time_bars"] < bar_i + 1.0 - 1e-4]
            assert bar_notes
            first_note = min(bar_notes, key=lambda n: n["time_bars"])
            assert first_note["midi"] % 12 == bpc, f"{bass_style} bar {bar_i} missed slash bass pc {bpc}"


def test_stem_transcription_r43_octave_doubled_m9_above_520hz_preserved(tmp_path: Path) -> None:
    """R4-3 regression: octave-doubled root m9 with 9th > 520 Hz MUST transcribe as m9 (not m7)."""
    # Bar 0: F#m9 with doubled root F#2(42)+F#3(54) and 9th G#5(80 = 830.6 Hz > 520 Hz)
    # Bar 1: Dm9 with doubled root D2(38)+D3(50) and 9th E5(76 = 659.3 Hz > 520 Hz)
    # Bar 2: Am9 with doubled root A2(45)+A3(57) and 9th B5(83 = 987.8 Hz > 520 Hz)
    wav = _synth_chord_sequence_wav(
        tmp_path / "r43_m9_high9.wav",
        [
            ([42], [54, 57, 61, 64, 80]),
            ([38], [50, 53, 57, 60, 76]),
            ([45], [57, 60, 64, 67, 83]),
        ],
        bar_sec=1.6,
    )
    res = stem_transcription.transcribe_harmonic_stem(wav, bpm=150.0, beats_per_bar=4.0)
    assert res["ok"] is True
    qualities = [c["quality"] for c in res["chords"]]
    labels = [c["label"] for c in res["chords"]]
    assert len(res["chords"]) == 3
    assert qualities == ["min9", "min9", "min9"], f"Expected min9 preservation, got {labels}"
    assert labels == ["F#m9", "Dm9", "Am9"]


def test_stem_transcription_extended_templates_and_slash_bass_notation(tmp_path: Path) -> None:
    # Extended templates: Cadd9, Dsus2, Gsus4, G11, G13
    ext_wav = _synth_chord_sequence_wav(
        tmp_path / "extended_chords.wav",
        [
            ([48], [60, 62, 64, 67]),         # Cadd9
            ([50], [62, 64, 69]),             # Dsus2
            ([43], [55, 60, 62]),             # Gsus4
            ([43], [55, 60, 62, 65, 69]),     # G11
            ([43], [55, 59, 62, 64, 65, 69]), # G13
        ],
        bar_sec=1.6,
    )
    ext_res = stem_transcription.transcribe_harmonic_stem(ext_wav, bpm=150.0, beats_per_bar=4.0)
    assert ext_res["ok"] is True
    ext_labels = [c["label"] for c in ext_res["chords"]]
    assert ext_labels[0] == "Cadd9"
    assert ext_labels[1] == "Dsus2"
    assert ext_labels[2] == "Gsus4"
    assert ext_labels[3] in ("G11", "G9sus4", "G7sus4")
    assert ext_labels[4] == "G13"

    # Slash-bass transcription: C/G, Dm7/F, Fmaj7/A, plus root-position C
    slash_wav = _synth_chord_sequence_wav(
        tmp_path / "slash_chords.wav",
        [
            ([43], [60, 64, 67]),       # C/G (G2 bass)
            ([41], [62, 65, 69, 72]),   # Dm7/F (F2 bass)
            ([45], [65, 69, 72, 76]),   # Fmaj7/A (A2 bass)
            ([48], [60, 64, 67]),       # C (root position -> NOT slash)
        ],
        bar_sec=1.6,
    )
    sl_res = stem_transcription.transcribe_harmonic_stem(slash_wav, bpm=150.0, beats_per_bar=4.0)
    assert sl_res["ok"] is True
    chords = sl_res["chords"]
    assert [c["label"] for c in chords[:3]] == ["C/G", "Dm7/F", "Fmaj7/A"]
    assert all(c["is_slash"] is True for c in chords[:3])
    assert [c["bass"] for c in chords[:3]] == ["G", "F", "A"]
    assert chords[3]["label"] == "C"
    assert chords[3]["is_slash"] is False


def test_audio_ai_benchmark_chord_accuracy_stays_1_0() -> None:
    report = bench_suite.bench_audio_ai()
    assert report["pillar"] == "audio_ai"
    assert report["chord_frame_accuracy"] == pytest.approx(1.0, abs=1e-6)
    assert report["drum_onset_f1"] == pytest.approx(1.0, abs=1e-6)
    assert report["bass_note_f1"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Odd-Meter compose_context.py (R7-1 P2 #2) & GM Hat Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("bpb", "expected_steps"), [(3.5, 14), (5.0, 20), (4.0, 16)])
def test_compose_context_odd_meter_steps_per_bar_for_groove_countermelody_and_drums(
    bpb: float,
    expected_steps: int,
) -> None:
    step = 1.0 / float(expected_steps)
    src_chords = [
        {"midi": m, "time_bars": float(b), "duration_bars": 0.9, "velocity": 0.8}
        for b in range(4)
        for m in (62, 65, 69, 72)
    ]
    groove = compose_context.extract_groove(src_chords, beats_per_bar=bpb)
    assert groove["steps_per_bar"] == expected_steps
    assert len(groove["offsets_bars"]) == expected_steps
    assert len(groove["velocities"]) == expected_steps

    # transfer_groove respects exact meter grid
    pushed_src = [
        {"midi": 36, "time_bars": b + k * step + (0.008 if k % 2 == 1 else 0.0), "duration_bars": step, "velocity": 0.85}
        for b in range(2)
        for k in range(expected_steps)
    ]
    rigid_tgt = [
        {"midi": 62, "time_bars": b + k * step, "duration_bars": step * 0.8, "velocity": 0.70}
        for b in range(2)
        for k in range(0, expected_steps, 2)
    ]
    tr = compose_context.transfer_groove(pushed_src, rigid_tgt, beats_per_bar=bpb)
    assert tr["steps_per_bar"] == expected_steps
    assert tr["beats_per_bar"] == pytest.approx(bpb)

    # countermelody & bass_locked stay within meter steps and bar boundaries
    ctx = compose_context.analyze_musical_context(src_chords, bars=4, beats_per_bar=bpb)
    assert ctx["steps_per_bar"] == expected_steps

    cm = compose_context.compose_companion(ctx, role="countermelody", bars=4, beats_per_bar=bpb)
    assert cm["steps_per_bar"] == expected_steps
    assert cm["note_count"] > 0
    for n in cm["notes"]:
        assert 0.0 <= n["time_bars"] < 4.0
        pos = (n["time_bars"] % 1.0) * expected_steps
        assert abs(pos - round(pos)) < 0.15  # quantized to meter steps (plus subtle groove)

    # drum_variation aligns fills & rolls cleanly inside odd-meter bar boundaries
    base_drums = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": step, "velocity": 0.92},
        {"midi": 38, "time_bars": (expected_steps // 2) * step, "duration_bars": step, "velocity": 0.88},
        *[
            {"midi": 42, "time_bars": k * step, "duration_bars": step * 0.5, "velocity": 0.72}
            for k in range(0, expected_steps, 2)
        ],
    ]
    dv = compose_context.compose_companion(
        ctx,
        role="drum_variation",
        drum_notes=base_drums,
        bars=4,
        beats_per_bar=bpb,
    )
    assert dv["steps_per_bar"] == expected_steps
    assert dv["note_count"] > len(base_drums) * 4
    for n in dv["notes"]:
        assert 0.0 <= n["time_bars"] < 4.0


def test_drum_variation_never_pitch_drops_gm_closed_hat_42() -> None:
    ctx = compose_context.analyze_musical_context(
        [{"midi": m, "time_bars": float(b), "duration_bars": 0.9, "velocity": 0.8} for b in range(4) for m in (60, 63, 67)],
        bars=4,
    )
    gm_drums = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.0625, "velocity": 0.95},
        {"midi": 38, "time_bars": 0.25, "duration_bars": 0.0625, "velocity": 0.88},
        {"midi": 36, "time_bars": 0.5, "duration_bars": 0.0625, "velocity": 0.90},
        {"midi": 38, "time_bars": 0.75, "duration_bars": 0.0625, "velocity": 0.88},
        *[
            {"midi": 42, "time_bars": i * 0.125, "duration_bars": 0.0625, "velocity": 0.72}
            for i in range(8)
        ],
    ]
    res = compose_context.compose_companion(ctx, role="drum_variation", drum_notes=gm_drums, bars=4, seed=7)
    pitches = {n["midi"] for n in res["notes"]}
    assert 41 not in pitches, "GM/FPC closed hat 42 must NEVER pitch-drop to Floor Tom 41!"
    assert 40 not in pitches, "GM/FPC closed hat 42 must NEVER pitch-drop to Electric Snare 40!"
    assert pitches == {36, 38, 42}

    # Verify triplet roll in bar 1 (2nd bar) keeps MIDI 42 and uses ascending velocity ramp + fine pitch
    bar1_roll = [n for n in res["notes"] if n["midi"] == 42 and 1.62 <= n["time_bars"] < 1.75]
    assert len(bar1_roll) == 3
    assert all(n["midi"] == 42 for n in bar1_roll)
    assert bar1_roll[0]["velocity"] < bar1_roll[-1]["velocity"]
    assert any("pitch" in n and n["pitch"] < 0 for n in bar1_roll)

    # Non-GM Sampler C5 hat (MIDI 60) still allows chromatic pitch-drop safely
    sampler_drums = [
        {**n, "midi": 60 if n["midi"] == 42 else n["midi"]}
        for n in gm_drums
    ]
    res_sampler = compose_context.compose_companion(ctx, role="drum_variation", drum_notes=sampler_drums, bars=4, seed=7)
    bar1_sampler_roll = [n for n in res_sampler["notes"] if n["midi"] >= 50 and 1.62 <= n["time_bars"] < 1.75]
    assert len(bar1_sampler_roll) == 3
    assert bar1_sampler_roll[0]["midi"] > bar1_sampler_roll[-1]["midi"]


# ---------------------------------------------------------------------------
# 4. 6 Modern Production Genres End-to-End
# ---------------------------------------------------------------------------


def _wav_dominant_freq(path: Path, *, fmin: float = 30.0, fmax: float = 2000.0) -> float:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        vals = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        vals = np.where(vals >= 0x800000, vals - 0x1000000, vals)
        data = vals.astype(np.float64) / 8388608.0
    else:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    # Skip initial 25 ms transient knock to inspect sustained body pitch
    start = min(len(data) // 4, int(sr * 0.025))
    seg = data[start:]
    if len(seg) < 256:
        seg = data
    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sr)
    mask = (freqs >= fmin) & (freqs <= fmax)
    idx = int(np.argmax(spec[mask]))
    return float(freqs[mask][idx])


def test_audio_synth_log_drum_shaker_cowbell_and_aliases(tmp_path: Path) -> None:
    # 1. Amapiano Log Drum tuned by note & pitch_hz
    ld_f2 = audio_synth.synthesize_one_shot("log_drum", tmp_path / "log_f2.wav", note="F2")
    ld_c3 = audio_synth.synthesize_one_shot("log_drum", tmp_path / "log_c3.wav", note="C3")
    ld_hz = audio_synth.synthesize_one_shot("amapiano_log", tmp_path / "log_110.wav", pitch_hz=110.0)

    assert ld_f2["ok"] is True and ld_f2["kind"] == "log_drum"
    assert ld_c3["ok"] is True and ld_hz["kind"] == "log_drum"
    assert Path(ld_f2["path"]).read_bytes().find(b"smpl") != -1

    f_f2 = _wav_dominant_freq(Path(ld_f2["path"]), fmin=55.0, fmax=220.0)
    f_c3 = _wav_dominant_freq(Path(ld_c3["path"]), fmin=80.0, fmax=260.0)
    f_110 = _wav_dominant_freq(Path(ld_hz["path"]), fmin=70.0, fmax=220.0)
    assert 75.0 <= f_f2 <= 105.0  # F2 ~= 87.3 Hz
    assert 115.0 <= f_c3 <= 150.0  # C3 ~= 130.8 Hz
    assert 95.0 <= f_110 <= 128.0  # A2 = 110 Hz
    assert f_c3 > f_f2

    # 2. Shaker
    sh = audio_synth.synthesize_one_shot("shaker", tmp_path / "shaker.wav")
    assert sh["ok"] is True and sh["kind"] == "shaker"
    assert Path(sh["path"]).stat().st_size > 1000

    # 3. 808 Phonk Cowbell (540/800 Hz metallic oscillators) + alias
    cb = audio_synth.synthesize_one_shot("cowbell", tmp_path / "cowbell.wav")
    cb_alias = audio_synth.synthesize_one_shot("808_cowbell", tmp_path / "cb_memphis.wav", note="F#5")
    assert cb["ok"] is True and cb["kind"] == "cowbell"
    assert cb_alias["ok"] is True and cb_alias["kind"] == "cowbell"
    cb_peak = _wav_dominant_freq(Path(cb["path"]), fmin=350.0, fmax=1200.0)
    assert 480.0 <= cb_peak <= 860.0  # classic 540/800 Hz TR-808 metallic band

    # 4. New genre kick & snare styles synthesize cleanly
    for ks in ("amapiano", "uk_garage", "melodic_techno", "phonk"):
        res_k = audio_synth.synthesize_one_shot("kick", tmp_path / f"kick_{ks}.wav", style=ks)
        assert res_k["ok"] is True
    for ss in ("rim", "phonk"):
        res_s = audio_synth.synthesize_one_shot("snare", tmp_path / f"snare_{ss}.wav", style=ss)
        assert res_s["ok"] is True


@pytest.mark.parametrize(
    ("query", "canonical", "expected_synth"),
    [
        ("amapiano", "amapiano", "log_drum"),
        ("afrobeats", "afrobeats", "shaker"),
        ("uk_garage", "uk_garage", None),
        ("ukg", "uk_garage", None),
        ("2step", "uk_garage", None),
        ("2_step", "uk_garage", None),
        ("melodic_techno", "melodic_techno", None),
        ("afterlife", "melodic_techno", None),
        ("acid_techno", "melodic_techno", None),
        ("rnb_neosoul", "rnb_neosoul", None),
        ("neosoul", "rnb_neosoul", None),
        ("neo_soul", "rnb_neosoul", None),
        ("phonk", "phonk", "cowbell"),
        ("drift_phonk", "phonk", "cowbell"),
        ("memphis", "phonk", "cowbell"),
    ],
)
def test_kit_builder_six_modern_genres_aliases_and_path_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    canonical: str,
    expected_synth: str | None,
) -> None:
    assert kit_builder.resolve_style(query) == canonical
    bp = kit_builder.KIT_STYLES[canonical]
    for fx_key in bp["fx_chains"].values():
        assert fx_key in fx_chains.CHAINS, f"{canonical} references unknown FX chain {fx_key!r}"

    # Build full kit for each canonical genre (avoid repeating heavy synthesis on every alias)
    if query == canonical:
        out_dir = tmp_path / f"kit_{canonical}"
        built = kit_builder.build_kit(
            style=query,
            key="D minor",
            output_dir=out_dir,
            prefer_local_samples=False,
            use_patch_mine=False,
            synthesize_missing=True,
            preview_wav=True,
        )
        assert built["ok"] is True
        assert built["style"] == canonical
        assert Path(built["preview"]["path"]).is_file()
        assert built["filled"] == len(built["slots"])
        for sl in built["slots"]:
            assert Path(sl["path"]).is_file()
        if expected_synth is not None:
            assert any(
                (sl.get("synth") or {}).get("kind") == expected_synth
                for sl in built["slots"]
            ), f"{canonical} did not synthesize {expected_synth!r}: {built['slots']}"

    # Verify path_guard filtering in _search_slot remains 100% intact for kit_builder
    if query == "amapiano":
        sandbox = tmp_path / "strict_sandbox"
        sandbox.mkdir()
        outside_wav = tmp_path / "outside_kick.wav"
        inside_wav = sandbox / "inside_kick.wav"
        outside_wav.write_bytes(b"RIFF")
        inside_wav.write_bytes(b"RIFF")

        def _fake_search(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
            return [
                {"path": str(outside_wav), "filename": "outside_kick.wav", "score": 0.99, "duration_sec": 0.35},
                {"path": str(inside_wav), "filename": "inside_kick.wav", "score": 0.85, "duration_sec": 0.35},
            ]

        monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(sandbox))
        picked = kit_builder._search_slot(_fake_search, "kick", bp, root="D", need_key=False)
        assert picked is not None
        assert Path(picked["path"]) == inside_wav


@pytest.mark.parametrize(
    ("template_arg", "expected_canonical"),
    [
        ("amapiano", "amapiano"),
        ("afrobeats", "afrobeats"),
        ("uk_garage", "uk_garage"),
        ("ukg", "uk_garage"),
        ("2step", "uk_garage"),
        ("2_step", "uk_garage"),
        ("melodic_techno", "melodic_techno"),
        ("afterlife", "melodic_techno"),
        ("acid_techno", "melodic_techno"),
        ("rnb_neosoul", "rnb_neosoul"),
        ("neosoul", "rnb_neosoul"),
        ("neo_soul", "rnb_neosoul"),
        ("rnb", "rnb_neosoul"),
        ("phonk", "phonk"),
        ("drift_phonk", "phonk"),
        ("memphis", "phonk"),
    ],
)
def test_song_arranger_six_modern_genre_templates_and_aliases(
    tmp_path: Path,
    template_arg: str,
    expected_canonical: str,
) -> None:
    assert expected_canonical in song_arranger.ALL_ARRANGEMENT_TEMPLATES
    bp = song_arranger._template_to_blueprint(template_arg, bpm=120.0, beats_per_bar=4.0)
    assert bp["template"] == expected_canonical
    assert len(bp["sections"]) >= 5
    # Verify legacy ARRANGEMENT_TEMPLATES stays at its 5 core keys
    assert len(song_arranger.ARRANGEMENT_TEMPLATES) == 5

    # Run full arrange_song_from_blueprint dry-run on canonical genres
    if template_arg == expected_canonical:
        src = _build_multi_channel_sketch_flp(tmp_path / f"src_{expected_canonical}.flp", bars=4)
        res = song_arranger.arrange_song_from_blueprint(
            src,
            template=template_arg,
            include_transitions=False,
            commit=False,
        )
        assert res["ok"] is True
        assert res["summary"]["total_bars"] >= 48
        assert res["summary"]["sections"] >= 5


@pytest.mark.parametrize(
    ("style_in", "canonical"),
    [
        ("amapiano", "amapiano"),
        ("afrobeats", "afrobeats"),
        ("uk_garage", "uk_garage"),
        ("ukg", "uk_garage"),
        ("2step", "uk_garage"),
        ("melodic_techno", "melodic_techno"),
        ("afterlife", "melodic_techno"),
        ("rnb_neosoul", "rnb_neosoul"),
        ("neosoul", "rnb_neosoul"),
        ("phonk", "phonk"),
        ("drift_phonk", "phonk"),
        ("memphis", "phonk"),
    ],
)
def test_generators_six_modern_genres_drums_bass_and_chords(
    gen_tools: dict[str, Any],
    style_in: str,
    canonical: str,
) -> None:
    # 1. Drums
    dr = gen_tools["gen_emit_drum_pattern_notes"](style=style_in, repeats=4, dry_run=True)
    assert dr["ok"] is True
    expected_drum_style = "ukg" if style_in == "ukg" else canonical
    assert dr["style"] == expected_drum_style
    assert dr["note_count"] > 16
    midis = {n["midi"] for n in dr["notes"]}
    if canonical == "phonk":
        assert 56 in midis, "Phonk drum pattern must include 808 Cowbell (MIDI 56)"
    elif canonical == "uk_garage":
        # Verify signature 60-64% 2-step hat swing (offbeat 16th shifted into ~0.070..0.092 bar window)
        hat_times = sorted(n["time_bars"] % 1.0 for n in dr["notes"] if n["midi"] == 42)
        swung = [t for t in hat_times if 0.068 <= (t % 0.125) <= 0.092]
        assert swung, f"UK Garage hats missing 60-64% swing: {hat_times[:8]}"
    elif canonical == "amapiano":
        assert 42 in midis and 45 in midis, "Amapiano drum pattern must include 16th shaker/hat (42) & log/conga perc (45)"
    elif canonical == "afrobeats":
        assert 36 in midis and 38 in midis and 42 in midis, "Afrobeats must include tresillo kick, rim/snare, and shaker/hat"
    elif canonical == "melodic_techno":
        assert 46 in midis, "Melodic Techno must include offbeat open hat (MIDI 46)"
    elif canonical == "rnb_neosoul":
        # Verify laid-back Dilla snare drag (> 0.25 and > 0.75)
        snare_times = [n["time_bars"] % 1.0 for n in dr["notes"] if n["midi"] == 38]
        assert any(t > 0.252 for t in snare_times if t < 0.5)

    # 2. Bassline
    bs = gen_tools["gen_emit_bassline"](
        progression=canonical,
        root="D2",
        scale="minor",
        pattern_style=style_in,
        dry_run=True,
    )
    assert bs["ok"] is True
    assert bs["note_count"] >= 8

    # 3. Chord progression
    ch = gen_tools["gen_emit_chord_progression"](
        progression=canonical,
        root="D4",
        scale="minor",
        comping=style_in,
        dry_run=True,
    )
    assert ch["ok"] is True
    assert ch["note_count"] >= 12


# ---------------------------------------------------------------------------
# 5. Strict Lazy Audio Dependency Imports
# ---------------------------------------------------------------------------


def test_mp6_modules_keep_heavy_audio_imports_strictly_lazy() -> None:
    code = """
import sys
for mod in (
    "fl_studio_mcp.music_theory",
    "fl_studio_mcp.compose_context",
    "fl_studio_mcp.audio_synth",
    "fl_studio_mcp.kit_builder",
    "fl_studio_mcp.song_arranger",
    "fl_studio_mcp.stem_transcription",
    "fl_studio_mcp.tools.generators",
):
    __import__(mod)
loaded = [m for m in ("numpy", "scipy", "soundfile", "librosa") if m in sys.modules]
assert not loaded, f"Eager heavy imports detected: {loaded}"
print("OK")
"""
    env = dict(os.environ)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\n{proc.stdout}\n{proc.stderr}"
    assert "OK" in proc.stdout
