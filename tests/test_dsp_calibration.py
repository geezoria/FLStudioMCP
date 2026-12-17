"""Multi-genre golden DSP calibration suite for `musical_critique` and `vocal_engine`.

Synthesizes realistic multi-instrument stereo WAV mixes across 5 distinct genres
(Trap/808, House, Acoustic Pop, Dark UK Drill, Dense Rock) plus realistic clean and
sibilant vocals to verify:
  1. Zero critical/high false positives and healthy overall scores (>= 65) on clean mixes.
  2. High recall on planted defects: inverted-polarity sub, +12 dB 250-400 Hz mud boost,
     dissonant semitone clash, flat 8-bar static loop vs dynamic build->drop, and
     harsh 6-9 kHz vocal sibilance vs smooth clean vocal.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from fl_studio_mcp import musical_critique as mc
from fl_studio_mcp import vocal_engine as ve

SR = 44100


# ---------------------------------------------------------------------------
# Realistic multi-instrument DSP synthesis building blocks
# ---------------------------------------------------------------------------


def _midi_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def _place(buf: np.ndarray, start_idx: int, chunk: np.ndarray) -> None:
    if start_idx >= len(buf) or len(chunk) == 0:
        return
    if start_idx < 0:
        chunk = chunk[-start_idx:]
        start_idx = 0
    end_idx = min(len(buf), start_idx + len(chunk))
    if end_idx > start_idx:
        buf[start_idx:end_idx] += chunk[: end_idx - start_idx]


def _synth_kick(sr: int, *, f_start: float = 155.0, f_end: float = 52.0, dur: float = 0.22, click: float = 0.25) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    # Smooth exponential pitch drop + tight click transient
    tau = 0.028
    phase = 2.0 * math.pi * (f_end * t + (f_start - f_end) * tau * (1.0 - np.exp(-t / tau)))
    body = np.sin(phase) * np.exp(-t * 14.0)
    transient = click * np.sin(2.0 * math.pi * 2600.0 * t) * np.exp(-t * 240.0)
    return (body + transient) * np.minimum(1.0, t / 0.002)


def _synth_snare(sr: int, rng: np.random.Generator, *, tone_hz: float = 195.0, dur: float = 0.20, bright: float = 1.0) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    shell = 0.50 * np.sin(2.0 * math.pi * tone_hz * t) * np.exp(-t * 22.0)
    sos_bp = signal.butter(3, [900.0, min(9500.0, sr * 0.45)], btype="bandpass", fs=sr, output="sos")
    wires = signal.sosfilt(sos_bp, rng.standard_normal(n)) * np.exp(-t * 18.0) * 0.65 * bright
    return (shell + wires) * np.minimum(1.0, t / 0.0015)


def _synth_hihat(sr: int, rng: np.random.Generator, *, dur: float = 0.06, decay: float = 55.0, hp_hz: float = 6500.0) -> np.ndarray:
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    sos_hp = signal.butter(4, hp_hz, btype="highpass", fs=sr, output="sos")
    noise = signal.sosfilt(sos_hp, rng.standard_normal(n))
    return noise * np.exp(-t * decay) * np.minimum(1.0, t / 0.001)


def _synth_band_limited_chord(
    sr: int,
    midi_notes: tuple[int, ...],
    dur: float,
    *,
    harmonics: tuple[tuple[int, float], ...] = ((1, 1.0), (2, 0.35), (3, 0.16), (4, 0.08)),
    detune_cents: float = 5.0,
    attack_sec: float = 0.02,
    release_sec: float = 0.05,
    decay_rate: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return stereo `(left, right)` chord voice with gentle L/R detune and clean harmonic rolloff."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    det_up = 2.0 ** (detune_cents / 1200.0)
    det_dn = 2.0 ** (-detune_cents / 1200.0)
    for idx, note in enumerate(midi_notes):
        f0 = _midi_hz(note)
        fl = f0 * (det_up if idx % 2 == 0 else det_dn)
        fr = f0 * (det_dn if idx % 2 == 0 else det_up)
        for h_num, h_amp in harmonics:
            if fl * h_num < sr * 0.42:
                left += h_amp * np.sin(2.0 * math.pi * fl * h_num * t + 0.3 * idx)
            if fr * h_num < sr * 0.42:
                right += h_amp * np.sin(2.0 * math.pi * fr * h_num * t + 0.7 * idx)
    env = np.ones(n, dtype=np.float64)
    if attack_sec > 0:
        env *= np.minimum(1.0, t / attack_sec)
    if release_sec > 0:
        env *= np.minimum(1.0, np.maximum(0.0, (dur - t) / release_sec))
    if decay_rate > 0:
        env *= np.exp(-t * decay_rate)
    scale = 1.0 / max(len(midi_notes), 1)
    return left * env * scale, right * env * scale


def _apply_ducking(sig: np.ndarray, sr: int, trigger_times: list[float], *, depth: float = 0.75, release_sec: float = 0.14) -> np.ndarray:
    """Apply smooth sidechain gain reduction around kick timestamps (mono/stereo compatible)."""
    n = sig.shape[0]
    gain = np.ones(n, dtype=np.float64)
    rel_n = max(1, int(round(release_sec * sr)))
    atk_n = max(1, int(round(0.004 * sr)))
    env_seg = np.concatenate([
        np.linspace(0.0, depth, atk_n, endpoint=False),
        depth * np.exp(-np.arange(rel_n, dtype=np.float64) / (rel_n * 0.35)),
    ])
    for t_trig in trigger_times:
        idx = int(round(t_trig * sr))
        if 0 <= idx < n:
            end = min(n, idx + len(env_seg))
            gain[idx:end] = np.minimum(gain[idx:end], 1.0 - env_seg[: end - idx])
    return sig * gain if sig.ndim == 1 else sig * gain[:, None]


def _normalize_stereo(left: np.ndarray, right: np.ndarray, peak_target: float = 0.85) -> np.ndarray:
    stereo = np.column_stack([left, right])
    pk = float(np.max(np.abs(stereo)))
    if pk > 1e-9:
        stereo = stereo * (peak_target / pk)
    return stereo


def _write_stereo_wav(path: Path, stereo: np.ndarray, sr: int = SR) -> Path:
    sf.write(str(path), stereo.astype(np.float32), sr, subtype="FLOAT")
    return path


# ---------------------------------------------------------------------------
# 5 Realistic Multi-Genre Synthesizers (8 bars each)
# ---------------------------------------------------------------------------


def synth_trap_808(sr: int = SR) -> tuple[np.ndarray, dict[str, Any]]:
    """Trap / 808: 140 BPM, A minor, mono 55 Hz 808 sub + punchy kick + crisp hi-hat rolls + sparse minor pad."""
    bpm = 140.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    n_bars = 8
    n = int(round(n_bars * bar * sr))
    rng = np.random.default_rng(101)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    sub = np.zeros(n, dtype=np.float64)

    kick_sample = _synth_kick(sr, f_start=150.0, f_end=55.0, dur=0.18, click=0.30)
    snare_sample = _synth_snare(sr, rng, tone_hz=210.0, dur=0.18, bright=1.1)
    hat_closed = _synth_hihat(sr, rng, dur=0.045, decay=68.0, hp_hz=7000.0)
    hat_open = _synth_hihat(sr, rng, dur=0.14, decay=18.0, hp_hz=6200.0)

    # Chord progression in A minor (Am -> F -> G -> Em), 2 bars each, with fuller drop on bars 5-8.
    chords = [(57, 60, 64), (53, 57, 60), (55, 59, 62), (52, 55, 59)]
    sub_freqs = [55.0, 43.65, 49.0, 55.0]  # A1, F1, G1, A1
    kick_times: list[float] = []

    for b in range(n_bars):
        b0 = b * bar
        is_drop = b >= 4
        chord = chords[b % 4]
        sub_f = sub_freqs[b % 4]

        # Sparse minor triad pad (high-passed > 240 Hz so low end stays super clean)
        cl, cr = _synth_band_limited_chord(
            sr, chord, bar, harmonics=((1, 1.0), (2, 0.32), (3, 0.14)), detune_cents=7.0, attack_sec=0.05, release_sec=0.08
        )
        pad_gain = 0.18 if is_drop else 0.12
        _place(left, int(round(b0 * sr)), cl * pad_gain)
        _place(right, int(round(b0 * sr)), cr * pad_gain)

        # High bright bell arpeggio accent in bars 5-8 for drop lift & spectral contrast
        if is_drop:
            for step, note in enumerate((69, 72, 76, 72)):
                t_note = b0 + step * beat
                bl, br = _synth_band_limited_chord(
                    sr, (note,), beat * 0.7, harmonics=((1, 1.0), (2, 0.25)), detune_cents=3.0, attack_sec=0.005, decay_rate=6.0
                )
                _place(left, int(round(t_note * sr)), bl * 0.14)
                _place(right, int(round(t_note * sr)), br * 0.14)

        # Punchy kick on trap pattern (beats 0, 1.5, 2.75) in drop; sparser in intro bars 1-4
        k_beats = (0.0, 1.5, 2.75) if is_drop else (0.0, 2.5)
        for kb in k_beats:
            tk = b0 + kb * beat
            kick_times.append(tk)
            idx = int(round(tk * sr))
            kg = 0.65 if is_drop else 0.42
            _place(left, idx, kick_sample * kg)
            _place(right, idx, kick_sample * kg)

        # Half-time trap snare on beat 2 (3rd beat of bar)
        idx_sn = int(round((b0 + 2.0 * beat) * sr))
        sg = 0.50 if is_drop else 0.35
        _place(left, idx_sn, snare_sample * sg)
        _place(right, idx_sn, snare_sample * sg)

        # Crisp 8th-note hi-hats + occasional 16th-note trap hi-hat rolls on beat 3.5..4.0
        for h8 in range(8):
            idx_h = int(round((b0 + h8 * 0.5 * beat) * sr))
            hg = (0.24 if h8 % 2 == 0 else 0.16) * (1.0 if is_drop else 0.65)
            h_smp = hat_open if (is_drop and h8 == 3) else hat_closed
            _place(left, idx_h, h_smp * hg * 1.05)
            _place(right, idx_h, h_smp * hg * 0.92)
        if is_drop and b % 2 == 1:
            for r16 in range(4):
                idx_r = int(round((b0 + (3.0 + r16 * 0.25) * beat) * sr))
                _place(left, idx_r, hat_closed * 0.22)
                _place(right, idx_r, hat_closed * 0.19)

        # Mono 55 Hz 808 sub with tight decay (punchy, clean pocket, no wall-of-sub mud)
        if is_drop:
            for s_beat, s_len in ((0.0, 1.4 * beat), (1.5, 1.15 * beat), (2.75, 1.05 * beat)):
                ns = int(round(s_len * sr))
                ts = np.arange(ns, dtype=np.float64) / sr
                env = np.minimum(1.0, ts / 0.008) * np.exp(-ts * 2.6) * np.minimum(1.0, np.maximum(0.0, (s_len - ts) / 0.02))
                note_808 = (np.sin(2.0 * math.pi * sub_f * ts) + 0.18 * np.sin(2.0 * math.pi * 2.0 * sub_f * ts)) * env * 0.42
                _place(sub, int(round((b0 + s_beat * beat) * sr)), note_808)

    sub = _apply_ducking(sub, sr, kick_times, depth=0.72, release_sec=0.11)
    left += sub
    right += sub
    return _normalize_stereo(left, right), {"genre": "modern_trap", "bpm": bpm, "expected_key": "A minor"}


def synth_house_four_on_floor(sr: int = SR) -> tuple[np.ndarray, dict[str, Any]]:
    """House: 124 BPM, C minor, 4/4 kick + offbeat bass + wide stereo chords + hi-hats + build/drop contrast."""
    bpm = 124.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    n_bars = 8
    n = int(round(n_bars * bar * sr))
    rng = np.random.default_rng(202)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    sub = np.zeros(n, dtype=np.float64)

    kick_sample = _synth_kick(sr, f_start=165.0, f_end=54.0, dur=0.19, click=0.35)
    clap_sample = _synth_snare(sr, rng, tone_hz=260.0, dur=0.15, bright=1.25)
    hat_open = _synth_hihat(sr, rng, dur=0.12, decay=24.0, hp_hz=6200.0)
    hat_closed = _synth_hihat(sr, rng, dur=0.04, decay=75.0, hp_hz=7200.0)

    # Diatonic C minor progression: Cm -> Ab -> Fm -> Gm
    chords = [(60, 63, 67, 72), (56, 60, 63, 68), (53, 56, 60, 65), (55, 58, 62, 67)]
    bass_notes = [36, 44, 41, 43]  # C2=65.4, Ab2=103.8 -> keep sub in 55-98 Hz: C2(36)=65.4, Ab1(32)=51.9, F1(29)=43.65, G1(31)=49.0
    bass_notes = [36, 32, 41, 43]
    kick_times: list[float] = []

    for b in range(n_bars):
        b0 = b * bar
        is_drop = b >= 4
        chord = chords[b % 4]
        b_midi = bass_notes[b % 4]

        # Wide stereo house chord stabs (subtle in build, lush and bright in drop)
        chord_gain = 0.26 if is_drop else 0.11 + 0.02 * b
        stab_beats = (0.0, 0.75, 1.5, 2.5, 3.25) if is_drop else (0.0, 2.0)
        for sb in stab_beats:
            cl, cr = _synth_band_limited_chord(
                sr, chord, beat * 0.65, harmonics=((1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10)),
                detune_cents=9.0, attack_sec=0.01, release_sec=0.05, decay_rate=3.0,
            )
            _place(left, int(round((b0 + sb * beat) * sr)), cl * chord_gain * 1.12)
            _place(right, int(round((b0 + sb * beat) * sr)), cr * chord_gain * 0.88)

        if is_drop:
            # 4-on-the-floor kick + claps on 2 & 4 + offbeat open hats + offbeat mono bass
            for q in range(4):
                tk = b0 + q * beat
                kick_times.append(tk)
                idx = int(round(tk * sr))
                _place(left, idx, kick_sample * 0.72)
                _place(right, idx, kick_sample * 0.72)
                if q in (1, 3):
                    _place(left, idx, clap_sample * 0.42)
                    _place(right, idx, clap_sample * 0.38)
                # Offbeat open hi-hat
                idx_oh = int(round((tk + 0.5 * beat) * sr))
                _place(left, idx_oh, hat_open * 0.25)
                _place(right, idx_oh, hat_open * 0.28)
                # Offbeat mono bass pump
                nb = int(round(0.36 * beat * sr))
                tb = np.arange(nb, dtype=np.float64) / sr
                bf = _midi_hz(b_midi)
                b_env = np.minimum(1.0, tb / 0.008) * np.exp(-tb * 4.5)
                b_sig = (np.sin(2.0 * math.pi * bf * tb) + 0.28 * np.sin(2.0 * math.pi * 2.0 * bf * tb)) * b_env * 0.40
                _place(sub, idx_oh, b_sig)
        else:
            # Build: filtered light snare/hat pulse building tension into bar 5 drop
            for h8 in range(8):
                idx_h = int(round((b0 + h8 * 0.5 * beat) * sr))
                _place(left, idx_h, hat_closed * (0.08 + 0.03 * b))
                _place(right, idx_h, hat_closed * (0.08 + 0.03 * b))
            if b == 3:
                for q in range(4):
                    idx_s = int(round((b0 + q * beat) * sr))
                    _place(left, idx_s, clap_sample * (0.14 + 0.05 * q))
                    _place(right, idx_s, clap_sample * (0.14 + 0.05 * q))

    sub = _apply_ducking(sub, sr, kick_times, depth=0.65, release_sec=0.09)
    left += sub
    right += sub
    return _normalize_stereo(left, right), {"genre": "house_club", "bpm": bpm, "expected_key": "C minor"}


def synth_acoustic_pop(sr: int = SR) -> tuple[np.ndarray, dict[str, Any]]:
    """Acoustic Pop: 110 BPM, G major, warm strummed chords + bass + vocal-band lead + dynamic verse->chorus lift."""
    bpm = 110.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    n_bars = 8
    n = int(round(n_bars * bar * sr))
    rng = np.random.default_rng(303)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    bass = np.zeros(n, dtype=np.float64)

    kick_sample = _synth_kick(sr, f_start=135.0, f_end=58.0, dur=0.17, click=0.22)
    snare_sample = _synth_snare(sr, rng, tone_hz=205.0, dur=0.17, bright=0.95)
    hat_closed = _synth_hihat(sr, rng, dur=0.045, decay=62.0, hp_hz=6800.0)

    # Classic G major pop progression: G -> D -> Em -> C
    chords = [(55, 59, 62, 67), (50, 57, 62, 66), (52, 55, 59, 64), (48, 55, 60, 64)]
    bass_roots = [43, 38, 40, 36]  # G2, D2, E2, C2
    lead_melody = [
        (71, 74, 76, 74), (74, 71, 69, 66), (67, 71, 74, 71), (72, 71, 67, 67),
    ]
    kick_times: list[float] = []

    for b in range(n_bars):
        b0 = b * bar
        is_chorus = b >= 4
        chord = chords[b % 4]
        b_midi = bass_roots[b % 4]
        mel = lead_melody[b % 4]

        # Warm strummed acoustic guitar chords (natural pluck harmonics + slight stereo spread)
        strum_beats = (0.0, 1.0, 1.5, 2.5, 3.0) if is_chorus else (0.0, 1.5, 3.0)
        g_gain = 0.24 if is_chorus else 0.14
        for sb in strum_beats:
            for s_idx, note in enumerate(chord):
                t_s = b0 + sb * beat + s_idx * 0.008  # 8 ms realistic pick strum stagger
                gl, gr = _synth_band_limited_chord(
                    sr, (note,), beat * 1.1,
                    harmonics=((1, 1.0), (2, 0.52), (3, 0.28), (4, 0.14), (5, 0.06)),
                    detune_cents=4.0, attack_sec=0.004, release_sec=0.04, decay_rate=2.8,
                )
                pan_l = 0.72 if s_idx % 2 == 0 else 0.45
                pan_r = 1.15 - pan_l
                _place(left, int(round(t_s * sr)), gl * g_gain * pan_l)
                _place(right, int(round(t_s * sr)), gr * g_gain * pan_r)

        # Warm mono bass following chord roots
        for bb in (0.0, 2.0) if not is_chorus else (0.0, 1.5, 2.0, 3.0):
            nb = int(round(beat * 0.85 * sr))
            tb = np.arange(nb, dtype=np.float64) / sr
            bf = _midi_hz(b_midi)
            b_env = np.minimum(1.0, tb / 0.01) * np.exp(-tb * 2.2)
            bg = 0.26 if is_chorus else 0.17
            b_sig = (np.sin(2.0 * math.pi * bf * tb) + 0.30 * np.sin(2.0 * math.pi * 2.0 * bf * tb)) * b_env * bg
            _place(bass, int(round((b0 + bb * beat) * sr)), b_sig)

        # Vocal-band melodic lead (centered, bright vocal formant harmonics in 500-2800 Hz)
        for q, note in enumerate(mel):
            l_note = note + (12 if is_chorus and q == 0 else 0)
            ll, lr = _synth_band_limited_chord(
                sr, (l_note,), beat * 0.82,
                harmonics=((1, 1.0), (2, 0.42), (3, 0.22), (4, 0.10)),
                detune_cents=2.0, attack_sec=0.025, release_sec=0.06, decay_rate=1.2,
            )
            lg = 0.24 if is_chorus else 0.14
            _place(left, int(round((b0 + q * beat) * sr)), ll * lg)
            _place(right, int(round((b0 + q * beat) * sr)), lr * lg)

        # Drums: gentle verse -> punchy full chorus kit
        k_beats = (0.0, 2.5) if is_chorus else (0.0, 2.0)
        for kb in k_beats:
            tk = b0 + kb * beat
            kick_times.append(tk)
            kg = 0.55 if is_chorus else 0.28
            _place(left, int(round(tk * sr)), kick_sample * kg)
            _place(right, int(round(tk * sr)), kick_sample * kg)
        for sb in (1.0, 3.0):
            sg = 0.44 if is_chorus else 0.20
            _place(left, int(round((b0 + sb * beat) * sr)), snare_sample * sg)
            _place(right, int(round((b0 + sb * beat) * sr)), snare_sample * sg)
        for h8 in range(8):
            hg = (0.18 if h8 % 2 == 0 else 0.12) * (1.0 if is_chorus else 0.55)
            _place(left, int(round((b0 + h8 * 0.5 * beat) * sr)), hat_closed * hg)
            _place(right, int(round((b0 + h8 * 0.5 * beat) * sr)), hat_closed * hg)

    bass = _apply_ducking(bass, sr, kick_times, depth=0.55, release_sec=0.10)
    left += bass
    right += bass
    return _normalize_stereo(left, right), {"genre": "streaming_pop", "bpm": bpm, "expected_key": "G major"}


def synth_dark_uk_drill(sr: int = SR) -> tuple[np.ndarray, dict[str, Any]]:
    """Dark UK Drill: 142 BPM, C# minor, sliding minor sub + syncopated snare/hats + dark bell motif."""
    bpm = 142.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    n_bars = 8
    n = int(round(n_bars * bar * sr))
    rng = np.random.default_rng(404)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    sub = np.zeros(n, dtype=np.float64)

    kick_sample = _synth_kick(sr, f_start=158.0, f_end=50.0, dur=0.17, click=0.32)
    snare_sample = _synth_snare(sr, rng, tone_hz=225.0, dur=0.15, bright=1.25)
    hat_closed = _synth_hihat(sr, rng, dur=0.04, decay=75.0, hp_hz=7200.0)

    # C# minor dark bell motif: C#5(73), E5(76), G#5(80), A5(81), F#5(78), B4(71)
    bell_seq = [(0.0, 73), (0.75, 76), (1.5, 80), (2.25, 76), (3.0, 81), (3.5, 80)]
    kick_times: list[float] = []

    for b in range(n_bars):
        b0 = b * bar
        is_drop = b >= 2  # 2-bar atmospheric intro -> 6-bar heavy drill drop

        # Dark bell motif + subtle C#m pad
        for sb, note in bell_seq:
            bl, br = _synth_band_limited_chord(
                sr, (note,), beat * 0.72,
                harmonics=((1, 1.0), (2, 0.35), (3, 0.15)), detune_cents=4.0,
                attack_sec=0.003, release_sec=0.04, decay_rate=5.0,
            )
            bg = 0.22 if is_drop else 0.14
            _place(left, int(round((b0 + sb * beat) * sr)), bl * bg * 1.1)
            _place(right, int(round((b0 + sb * beat) * sr)), br * bg * 0.9)

        cl, cr = _synth_band_limited_chord(
            sr, (61, 64, 68), bar, harmonics=((1, 1.0), (2, 0.25)), detune_cents=6.0, attack_sec=0.06, release_sec=0.08
        )
        pg = 0.14 if is_drop else 0.09
        _place(left, int(round(b0 * sr)), cl * pg)
        _place(right, int(round(b0 * sr)), cr * pg)

        # Signature UK Drill syncopated hi-hat 3-3-2 bounce on 16th grid
        drill_hat_16s = (0, 3, 6, 8, 11, 14) if is_drop else (0, 4, 8, 12)
        for s16 in drill_hat_16s:
            idx_h = int(round((b0 + s16 * 0.25 * beat) * sr))
            hg = 0.24 if is_drop else 0.13
            _place(left, idx_h, hat_closed * hg * 1.08)
            _place(right, idx_h, hat_closed * hg * 0.92)

        if is_drop:
            # Signature UK Drill syncopated snare on beat 2.0 (beat 3) and beat 3.5 (4-and)!
            for sn_b in (2.0, 3.5) if b % 2 == 1 else (2.0,):
                idx_sn = int(round((b0 + sn_b * beat) * sr))
                _place(left, idx_sn, snare_sample * 0.50)
                _place(right, idx_sn, snare_sample * 0.50)

            for kb in (0.0, 1.75, 2.5):
                tk = b0 + kb * beat
                kick_times.append(tk)
                idx_k = int(round(tk * sr))
                _place(left, idx_k, kick_sample * 0.68)
                _place(right, idx_k, kick_sample * 0.68)

            # Mono sliding C# minor 808 sub (C#1=34.65 -> C#2=69.30 Hz with octave glide on beat 3.25)
            f_base = 69.2957 if b % 2 == 0 else 51.9131  # C#2 / G#1
            ns1 = int(round(1.6 * beat * sr))
            t1 = np.arange(ns1, dtype=np.float64) / sr
            e1 = np.minimum(1.0, t1 / 0.008) * np.exp(-t1 * 2.5)
            _place(sub, int(round(b0 * sr)), (np.sin(2.0 * math.pi * f_base * t1) + 0.16 * np.sin(4.0 * math.pi * f_base * t1)) * e1 * 0.44)

            # Characteristic fast drill glide from C#2 (69.3 Hz) up to C#3 (138.6 Hz) in 0.12s
            ns2 = int(round(0.65 * beat * sr))
            t2 = np.arange(ns2, dtype=np.float64) / sr
            f_inst = f_base * (2.0 ** np.minimum(1.0, t2 / 0.12))
            phase2 = 2.0 * math.pi * np.cumsum(f_inst) / sr
            e2 = np.minimum(1.0, t2 / 0.006) * np.exp(-t2 * 4.5)
            _place(sub, int(round((b0 + 3.25 * beat) * sr)), np.sin(phase2) * e2 * 0.36)

    sub = _apply_ducking(sub, sr, kick_times, depth=0.72, release_sec=0.10)
    left += sub
    right += sub
    return _normalize_stereo(left, right), {"genre": "modern_trap", "bpm": bpm, "expected_key": "C# minor"}


def synth_dense_rock(sr: int = SR) -> tuple[np.ndarray, dict[str, Any]]:
    """Dense Rock / Mid-Rich: 128 BPM, E minor, driving drums + wide crunch guitars + mono bass."""
    bpm = 128.0
    beat = 60.0 / bpm
    bar = 4.0 * beat
    n_bars = 8
    n = int(round(n_bars * bar * sr))
    rng = np.random.default_rng(505)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)
    bass = np.zeros(n, dtype=np.float64)
    gtr_l = np.zeros(n, dtype=np.float64)
    gtr_r = np.zeros(n, dtype=np.float64)

    kick_sample = _synth_kick(sr, f_start=150.0, f_end=56.0, dur=0.16, click=0.35)
    snare_sample = _synth_snare(sr, rng, tone_hz=200.0, dur=0.18, bright=1.15)
    hat_closed = _synth_hihat(sr, rng, dur=0.055, decay=42.0, hp_hz=5500.0)

    # E minor rock progression: Em -> C -> G -> D (power chords + fifths/octaves for authentic crunch guitars)
    power_chords = [(52, 59, 64), (48, 55, 60), (55, 62, 67), (50, 57, 62)]
    bass_roots = [40, 36, 43, 38]  # E2, C2, G2, D2
    kick_times: list[float] = []

    for b in range(n_bars):
        b0 = b * bar
        is_chorus = b >= 4
        chord = power_chords[b % 4]
        b_midi = bass_roots[b % 4]

        # Wide double-tracked crunch guitars (8th-note palm-muted in verse, full open chords in chorus)
        n_hits = 8 if not is_chorus else 4
        step_b = 4.0 / n_hits
        for h in range(n_hits):
            t_h = b0 + h * step_b * beat
            dur_h = step_b * beat * (0.65 if not is_chorus else 0.96)
            gl, gr = _synth_band_limited_chord(
                sr, chord, dur_h,
                harmonics=((1, 1.0), (2, 0.55), (3, 0.35), (4, 0.22), (5, 0.14)),
                detune_cents=11.0, attack_sec=0.005, release_sec=0.03,
                decay_rate=4.5 if not is_chorus else 1.2,
            )
            gain = 0.22 if is_chorus else 0.13
            _place(gtr_l, int(round(t_h * sr)), gl * gain)
            _place(gtr_r, int(round((t_h + 0.003) * sr)), gr * gain)  # 3 ms double-track width

        # Locked mono electric bass guitar (8th notes)
        for h8 in range(8):
            t_b = b0 + h8 * 0.5 * beat
            nb = int(round(0.42 * beat * sr))
            tb = np.arange(nb, dtype=np.float64) / sr
            bf = _midi_hz(b_midi)
            env = np.minimum(1.0, tb / 0.006) * np.exp(-tb * 4.2)
            bg = 0.28 if is_chorus else 0.20
            b_sig = (np.sin(2.0 * math.pi * bf * tb) + 0.35 * np.sin(2.0 * math.pi * 2.0 * bf * tb)) * env * bg
            _place(bass, int(round(t_b * sr)), b_sig)

        # Driving rock drums
        for kb in (0.0, 1.5, 2.0, 2.5) if is_chorus else (0.0, 2.0):
            tk = b0 + kb * beat
            kick_times.append(tk)
            kg = 0.58 if is_chorus else 0.42
            _place(left, int(round(tk * sr)), kick_sample * kg)
            _place(right, int(round(tk * sr)), kick_sample * kg)
        for sb in (1.0, 3.0):
            sg = 0.52 if is_chorus else 0.36
            _place(left, int(round((b0 + sb * beat) * sr)), snare_sample * sg)
            _place(right, int(round((b0 + sb * beat) * sr)), snare_sample * sg)
        for h8 in range(8):
            hg = (0.24 if h8 % 2 == 0 else 0.16) * (1.0 if is_chorus else 0.65)
            _place(left, int(round((b0 + h8 * 0.5 * beat) * sr)), hat_closed * hg * 1.05)
            _place(right, int(round((b0 + h8 * 0.5 * beat) * sr)), hat_closed * hg * 0.95)

    # Realistic guitar amp crunch (`tanh` overdrive) + warm 4x12 cabinet body (150-4500 Hz)
    # with natural 220-400 Hz guitar warmth (tests zero false-positive mud/clash on rock mixes).
    sos_cab = signal.butter(3, [150.0, 4500.0], btype="bandpass", fs=sr, output="sos")
    sos_warm = signal.butter(2, [210.0, 420.0], btype="bandpass", fs=sr, output="sos")
    drive_l = np.tanh(gtr_l * 2.8) * 0.36
    drive_r = np.tanh(gtr_r * 2.8) * 0.36
    gtr_l = signal.sosfilt(sos_cab, drive_l) + 0.55 * signal.sosfilt(sos_warm, drive_l)
    gtr_r = signal.sosfilt(sos_cab, drive_r) + 0.55 * signal.sosfilt(sos_warm, drive_r)

    bass = _apply_ducking(bass, sr, kick_times, depth=0.45, release_sec=0.08)
    left += gtr_l + bass
    right += gtr_r + bass
    return _normalize_stereo(left, right), {"genre": "rock_master", "bpm": bpm, "expected_key": "E minor"}


GENRE_SYNTHS = [
    ("trap_808", synth_trap_808),
    ("house_4x4", synth_house_four_on_floor),
    ("acoustic_pop", synth_acoustic_pop),
    ("dark_uk_drill", synth_dark_uk_drill),
    ("dense_rock", synth_dense_rock),
]


# ---------------------------------------------------------------------------
# Defect injectors
# ---------------------------------------------------------------------------


def _inject_inverted_sub(stereo: np.ndarray, sr: int) -> np.ndarray:
    """Invert right-channel polarity below 120 Hz while keeping > 120 Hz intact."""
    sos_lo = signal.butter(4, 120.0, btype="lowpass", fs=sr, output="sos")
    sos_hi = signal.butter(4, 120.0, btype="highpass", fs=sr, output="sos")
    lo = signal.sosfiltfilt(sos_lo, stereo, axis=0)
    hi = signal.sosfiltfilt(sos_hi, stereo, axis=0)
    mono_sub = 0.5 * (lo[:, 0] + lo[:, 1])
    # Ensure prominent sub energy + 180 deg L/R inversion
    out = hi.copy()
    out[:, 0] += mono_sub * 1.15
    out[:, 1] -= mono_sub * 1.15
    return _normalize_stereo(out[:, 0], out[:, 1])


def _inject_mud_boost(stereo: np.ndarray, sr: int, boost_db: float = 12.0) -> np.ndarray:
    """Boost 250-400 Hz mud band by +12 dB (plus resonant low-mid layer if sparse)."""
    sos_mud = signal.butter(4, [250.0, 400.0], btype="bandpass", fs=sr, output="sos")
    mud = signal.sosfiltfilt(sos_mud, stereo, axis=0)
    gain = 10.0 ** (boost_db / 20.0) - 1.0
    out = stereo + mud * gain
    return _normalize_stereo(out[:, 0], out[:, 1])


def _inject_semitone_clash(stereo: np.ndarray, sr: int, *, expected_key: str, bpm: float) -> np.ndarray:
    """Inject a loud sustained out-of-scale semitone clash (+1 semitone above tonic) in bar 6."""
    root_pc, _scale, _name = mc._parse_key(expected_key)
    clash_pc = (root_pc + 1) % 12  # harsh minor-second clash above tonic
    clash_midi = 60 + clash_pc
    clash_hz = _midi_hz(clash_midi)
    bar_sec = 4.0 * 60.0 / bpm
    s0 = int(round(5.0 * bar_sec * sr))
    s1 = min(len(stereo), int(round(6.0 * bar_sec * sr)))
    out = stereo.copy()
    t = np.arange(s1 - s0, dtype=np.float64) / sr
    # Sustained organ/synth clash strong enough to dominate bar 6 chroma
    clash_sig = (
        0.55 * np.sin(2.0 * math.pi * clash_hz * t)
        + 0.30 * np.sin(2.0 * math.pi * 2.0 * clash_hz * t)
    )
    out[s0:s1, 0] += clash_sig
    out[s0:s1, 1] += clash_sig
    return _normalize_stereo(out[:, 0], out[:, 1])


def _synth_realistic_vocal(
    sr: int,
    *,
    sibilant: bool = False,
    sib_center_hz: float = 7400.0,
    dur: float = 4.0,
) -> np.ndarray:
    """Synthesize a realistic multi-phrase vocal with formant body, gentle breaths, and optional harsh sibilance."""
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(707 if sibilant else 708)

    # Pitch contour around ~220 Hz with gentle vibrato
    f0 = 220.0 + 18.0 * np.sin(2.0 * math.pi * 0.5 * t) + 3.5 * np.sin(2.0 * math.pi * 5.4 * t)
    phase = 2.0 * math.pi * np.cumsum(f0) / sr
    glottal = np.zeros(n, dtype=np.float64)
    for k in range(1, 14):
        glottal += (1.0 / (k ** 1.35)) * np.sin(k * phase)

    # Shape with vocal formants F1 (~550 Hz) + F2 (~1450 Hz) + F3 (~2600 Hz)
    sos_f1 = signal.butter(2, [350.0, 850.0], btype="bandpass", fs=sr, output="sos")
    sos_f2 = signal.butter(2, [1100.0, 2100.0], btype="bandpass", fs=sr, output="sos")
    body = 0.65 * signal.sosfilt(sos_f1, glottal) + 0.35 * signal.sosfilt(sos_f2, glottal)

    # Multi-phrase amplitude envelope with realistic breaths/gaps between sung phrases
    phrase_env = np.zeros(n, dtype=np.float64)
    for p_start, p_end in ((0.15, 1.35), (1.60, 2.75), (3.00, 3.85)):
        mask = (t >= p_start) & (t < p_end)
        seg = np.minimum(1.0, (t[mask] - p_start) / 0.04) * np.minimum(1.0, (p_end - t[mask]) / 0.06)
        phrase_env[mask] = seg

    # Gentle natural high-frequency air/consonant sheen on clean vocal (-24 dB below body)
    sos_air = signal.butter(3, [4200.0, 9500.0], btype="bandpass", fs=sr, output="sos")
    soft_breath = signal.sosfilt(sos_air, rng.standard_normal(n)) * 0.015 * (0.35 + 0.65 * phrase_env)
    vocal = body * phrase_env + soft_breath

    if sibilant:
        # Plant sharp 6-9 kHz "S" / "SH" fricative bursts centered at `sib_center_hz`
        bw = 650.0
        sos_sib = signal.butter(4, [max(4200.0, sib_center_hz - bw), min(9800.0, sib_center_hz + bw)], btype="bandpass", fs=sr, output="sos")
        sib_noise = signal.sosfilt(sos_sib, rng.standard_normal(n))
        sib_noise = sib_noise / max(float(np.sqrt(np.mean(sib_noise ** 2))), 1e-9)
        # Add resonant narrowband sibilant whistle peak + fricative hiss during "S" syllables
        sib_env = np.zeros(n, dtype=np.float64)
        for s_start, s_end in ((0.45, 0.68), (1.10, 1.30), (2.05, 2.28), (3.30, 3.55)):
            m = (t >= s_start) & (t < s_end)
            sib_env[m] = np.minimum(1.0, (t[m] - s_start) / 0.015) * np.minimum(1.0, (s_end - t[m]) / 0.02)
        harsh = (0.20 * sib_noise + 0.14 * np.sin(2.0 * math.pi * sib_center_hz * t)) * sib_env
        vocal = vocal + harsh

    pk = float(np.max(np.abs(vocal)))
    return (vocal * (0.75 / pk)) if pk > 1e-9 else vocal


# ---------------------------------------------------------------------------
# 1. Clean Multi-Genre Golden Calibration (zero critical/high false positives)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,synth_fn", GENRE_SYNTHS, ids=[g[0] for g in GENRE_SYNTHS])
def test_clean_genre_mixes_score_high_with_zero_critical_or_high_false_positives(name, synth_fn, tmp_path):
    stereo, meta = synth_fn(SR)
    wav = _write_stereo_wav(tmp_path / f"clean_{name}.wav", stereo, SR)

    res = mc.critique_mix(
        wav,
        bpm=meta["bpm"],
        expected_key=meta["expected_key"],
        genre=meta["genre"],
    )
    assert res["ok"] is True and res["silent"] is False
    assert res["overall_score"] >= 80.0, (name, res["overall_score"], res["sub_scores"], res["issues"])

    high_or_crit = [i for i in res["issues"] if i.get("severity") in ("critical", "high")]
    assert not high_or_crit, f"{name} triggered false high/critical issues: {high_or_crit}"

    # Mono sub must never trigger sub_phase_cancellation!
    assert res["low_end"]["sub_correlation"] > 0.85, (name, res["low_end"])
    assert not any(i["category"] == "sub_phase_cancellation" for i in res["issues"]), (name, res["issues"])

    # Consonant diatonic chords must never trigger severe/high tonal clash!
    severe_clashes = [i for i in res["issues"] if i["category"] == "tonal_clash" and i["severity"] in ("high", "critical")]
    assert not severe_clashes, (name, severe_clashes)


# ---------------------------------------------------------------------------
# 2. Planted Defect Recall across All 5 Genres
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,synth_fn", GENRE_SYNTHS, ids=[g[0] for g in GENRE_SYNTHS])
def test_planted_inverted_sub_defect_flagged_across_genres(name, synth_fn, tmp_path):
    stereo, meta = synth_fn(SR)
    bad = _inject_inverted_sub(stereo, SR)
    wav = _write_stereo_wav(tmp_path / f"inv_sub_{name}.wav", bad, SR)

    res = mc.critique_mix(wav, bpm=meta["bpm"], expected_key=meta["expected_key"], genre=meta["genre"])
    phase_issues = [i for i in res["issues"] if i["category"] == "sub_phase_cancellation"]
    assert phase_issues, f"{name}: inverted sub was NOT flagged ({res['low_end']})"
    assert res["low_end"]["mono_loss_db"] < -3.0
    assert res["low_end"]["sub_correlation"] < 0.2


@pytest.mark.parametrize("name,synth_fn", GENRE_SYNTHS, ids=[g[0] for g in GENRE_SYNTHS])
def test_planted_mud_boost_defect_flagged_across_genres(name, synth_fn, tmp_path):
    stereo, meta = synth_fn(SR)
    # Apply +12 dB boost in 250-400 Hz (on sparse sub/hat genres, ensure there is mud energy to boost)
    bad = _inject_mud_boost(stereo, SR, boost_db=12.0)
    wav = _write_stereo_wav(tmp_path / f"mud_{name}.wav", bad, SR)

    res = mc.critique_mix(wav, bpm=meta["bpm"], expected_key=meta["expected_key"], genre=meta["genre"])
    mud_issues = [i for i in res["issues"] if i["category"] in ("low_mid_mud", "low_mid_harmonic_mud")]
    assert mud_issues, f"{name}: +12 dB 250-400 Hz mud boost was NOT flagged ({res['low_end']})"


@pytest.mark.parametrize("name,synth_fn", GENRE_SYNTHS, ids=[g[0] for g in GENRE_SYNTHS])
def test_planted_semitone_clash_defect_flagged_across_genres(name, synth_fn, tmp_path):
    stereo, meta = synth_fn(SR)
    bad = _inject_semitone_clash(stereo, SR, expected_key=meta["expected_key"], bpm=meta["bpm"])
    wav = _write_stereo_wav(tmp_path / f"clash_{name}.wav", bad, SR)

    res = mc.critique_mix(wav, bpm=meta["bpm"], expected_key=meta["expected_key"], genre=meta["genre"])
    clash_issues = [i for i in res["issues"] if i["category"] == "tonal_clash"]
    assert clash_issues, f"{name}: dissonant semitone clash was NOT flagged ({res['tonal']})"
    assert any(i.get("bar") == 6 for i in clash_issues), (name, clash_issues)


def test_planted_static_8bar_loop_vs_dynamic_build_drop_arrangement():
    """Flat identical 8-bar loop is penalized while dynamic build->drop arrangement is recognized."""
    dynamic_stereo, meta = synth_house_four_on_floor(SR)
    bpm = meta["bpm"]
    bar_n = int(round((4.0 * 60.0 / bpm) * SR))

    # Build an identical 8-bar static loop by repeating the loudest single drop bar 8 times.
    drop_bar = dynamic_stereo[5 * bar_n : 6 * bar_n]
    static_8bar = np.tile(drop_bar, (8, 1))

    arr_static = mc.analyze_arrangement(static_8bar, SR, bpm=bpm)
    arr_dynamic = mc.analyze_arrangement(dynamic_stereo, SR, bpm=bpm)

    assert arr_static["static_run_bars"] >= 8
    assert any(i["category"] == "arrangement_fatigue" for i in arr_static["issues"])
    assert arr_dynamic["has_strong_drop"] is True
    assert arr_dynamic["drop_bar"] == 5
    assert arr_dynamic["drop_impact_db"] >= 4.0
    assert not any(i["category"] == "arrangement_fatigue" for i in arr_dynamic["issues"])
    assert arr_dynamic["score"] > arr_static["score"] + 15.0


# ---------------------------------------------------------------------------
# 3. Vocal Sibilance Calibration (vocal_engine.py)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_hz", [6400.0, 7400.0, 8300.0])
def test_vocal_sibilance_detects_harsh_peak_while_clean_vocal_stays_safe(target_hz, tmp_path):
    clean = _synth_realistic_vocal(SR, sibilant=False)
    harsh = _synth_realistic_vocal(SR, sibilant=True, sib_center_hz=target_hz)

    clean_wav = tmp_path / f"clean_vox_{int(target_hz)}.wav"
    harsh_wav = tmp_path / f"harsh_vox_{int(target_hz)}.wav"
    sf.write(str(clean_wav), clean.astype(np.float32), SR, subtype="PCM_16")
    sf.write(str(harsh_wav), harsh.astype(np.float32), SR, subtype="PCM_16")

    res_clean = ve.measure_vocal_sibilance(clean_wav)
    res_harsh = ve.measure_vocal_sibilance(harsh_wav)

    # Clean smooth vocal MUST NOT falsely trigger high/severe sibilance!
    assert res_clean["sibilance_severity"] in ("low", "moderate"), res_clean
    assert res_clean["sibilance_severity"] not in ("high", "severe"), res_clean

    # Harsh 6-9 kHz sibilant vocal MUST pinpoint peak frequency & recommend targeted de-essing!
    assert res_harsh["sibilance_severity"] in ("high", "severe"), res_harsh
    assert abs(res_harsh["sibilance_peak_hz"] - target_hz) <= 500.0, (target_hz, res_harsh["sibilance_peak_hz"])
    assert res_harsh["de_esser"]["needed"] is True
    assert abs(res_harsh["de_esser"]["center_hz"] - target_hz) <= 500.0
    assert res_harsh["de_esser"]["cut_db"] <= -2.5
    assert res_harsh["sibilance_to_body_db"] > res_clean["sibilance_to_body_db"] + 8.0


def test_musical_critique_package_aliases_and_monkeypatch_compat(tmp_path, monkeypatch):
    """Modularized `musical_critique` package exposes short aliases and preserves monkeypatch hooks."""
    assert mc.analyze_sub_phase is mc.analyze_sub_phase_and_low_end
    assert mc.analyze_groove is mc.analyze_groove_and_pocket
    assert mc.analyze_harmony_and_mud is mc.analyze_tonal_and_harmonic_clash
    assert mc.analyze_arrangement is mc.analyze_arrangement_and_impact

    called = {"load": 0}
    stereo, meta = synth_trap_808(SR)
    wav = _write_stereo_wav(tmp_path / "alias_trap.wav", stereo[: SR * 2], SR)

    orig_loader = mc.load_audio_samples

    def tracked_loader(path, **kw):
        called["load"] += 1
        return orig_loader(path, **kw)

    monkeypatch.setattr(mc, "load_audio_samples", tracked_loader)
    res = mc.critique_mix(wav, bpm=meta["bpm"], expected_key=meta["expected_key"])
    assert res["ok"] is True and called["load"] == 1


def test_out_of_key_sustained_808_with_quiet_diatonic_pad_flagged_wr2_c3():
    """[WR2-C3] Sustained out-of-key C#2/C#3 808 over quiet A minor pad must be caught with high recall."""
    t = np.arange(int(8.0 * SR), dtype=np.float64) / SR
    pad = 0.09 * (
        np.sin(2.0 * math.pi * 220.0 * t)
        + np.sin(2.0 * math.pi * 261.6256 * t)
        + np.sin(2.0 * math.pi * 329.6276 * t)
    )
    bad_808 = (
        0.65 * np.sin(2.0 * math.pi * 69.2957 * t)   # C#2
        + 0.30 * np.sin(2.0 * math.pi * 138.5913 * t)  # C#3
    )
    mix = np.column_stack([pad + bad_808, pad + bad_808])

    res = mc.analyze_tonal_and_harmonic_clash(mix, SR, expected_key="A minor", bpm=120.0)
    assert len(res["clash_windows"]) > 0, res
    assert res["issues"], res
    assert res["score"] < 100.0, res
    assert any("C#" in w["clashing_notes"] for w in res["clash_windows"])
    assert any(i["category"] == "tonal_clash" for i in res["issues"])


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16"])
def test_pure_15khz_tone_does_not_trigger_severe_vocal_sibilance_wr2_l1(subtype, tmp_path):
    """[WR2-L1] Out-of-band 15 kHz sine with negligible 4-10 kHz energy must not flag severe sibilance."""
    t = np.arange(int(2.0 * SR), dtype=np.float64) / SR
    sig = (0.5 * np.sin(2.0 * math.pi * 15000.0 * t)).astype(np.float32)
    wav = tmp_path / f"tone_15khz_{subtype}.wav"
    sf.write(str(wav), sig, SR, subtype=subtype)

    res = ve.measure_vocal_sibilance(wav)
    assert res["sibilance_band_db"] <= -65.0, res
    assert res["sibilance_severity"] == "low", res
    assert res["de_esser"]["needed"] is False, res
    assert res["de_esser"]["cut_db"] == 0.0, res

