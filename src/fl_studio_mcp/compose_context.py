"""Project-aware musical context analyzer, companion part co-composer, and groove transfer engine.

Pure-Python music-information processing operating on FL Piano Roll / `.flp` note lists:
- Krumhansl-Schmuckler key & scale inference
- Bar-by-bar chord recognition (triads, 7ths, 9ths, sus)
- Melodic activity / open call-and-response gap detection
- 16-slot micro-timing push/pull & velocity groove extraction and transfer
- Context-aware companion generation (`bass_locked` with FL native slides,
  `countermelody`, `harmony_pad` with minimal voice leading, `drum_variation` with fills/rolls)
"""

from __future__ import annotations

import math
import os
import random
import re
from typing import Any

from ._bounded_io import read_bounded

NOTE_NAMES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NOTE_NAME_RE = re.compile(r"^\s*([A-Ga-g])\s*([#♯b♭]?)\s*(-?\d+)\s*$")
_NOTE_LETTER_PCS: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Krumhansl-Schmuckler cognitive key profiles (major / minor).
_KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)

_SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
}

_CHORD_TEMPLATES: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("maj", "", (0, 4, 7)),
    ("min", "m", (0, 3, 7)),
    ("maj7", "maj7", (0, 4, 7, 11)),
    ("min7", "m7", (0, 3, 7, 10)),
    ("7", "7", (0, 4, 7, 10)),
    ("dim", "dim", (0, 3, 6)),
    ("dim7", "dim7", (0, 3, 6, 9)),
    ("m7b5", "m7b5", (0, 3, 6, 10)),
    ("sus2", "sus2", (0, 2, 7)),
    ("sus4", "sus4", (0, 5, 7)),
    ("min9", "m9", (0, 3, 7, 10, 2)),
    ("min11", "m11", (0, 3, 10, 2, 5)),
    ("min11", "m11", (0, 3, 7, 10, 2, 5)),
    ("maj9", "maj9", (0, 4, 7, 11, 2)),
    ("dom9", "9", (0, 4, 7, 10, 2)),
    ("7#5", "7#5", (0, 4, 8, 10)),
    ("7b9", "7b9", (0, 4, 7, 10, 1)),
    ("7alt", "7alt", (0, 4, 8, 10, 1)),
    ("7alt", "7alt", (0, 4, 8, 10, 3)),
    ("7alt", "7alt", (0, 4, 6, 10, 1)),
    ("7alt", "7alt", (0, 4, 6, 10, 3)),
)


def _extract_note_midi(n: dict[str, Any]) -> int:
    """Resolve MIDI pitch from `midi`, `note`, `key`, or `number` (raising ValueError if missing)."""
    if not isinstance(n, dict):
        raise ValueError(f"Expected note dict, got {type(n).__name__}")
    raw: Any = None
    for k in ("midi", "note", "key", "number"):
        if k in n and n[k] is not None:
            raw = n[k]
            break
    if raw is None:
        raise ValueError(
            "Note dict is missing pitch key; provide one of 'midi', 'note', 'key', or 'number'"
        )
    if isinstance(raw, bool):
        raise ValueError(f"Note pitch must be an integer 0..127 or note name, got {raw!r}")
    if isinstance(raw, (int, float)):
        fval = float(raw)
        if not math.isfinite(fval):
            raise ValueError(f"Note pitch must be finite, got {raw!r}")
        return max(0, min(127, int(round(fval))))
    if isinstance(raw, str):
        m = _NOTE_NAME_RE.match(raw)
        if m:
            letter, acc, oct_s = m.groups()
            pc = _NOTE_LETTER_PCS[letter.upper()]
            if acc in ("#", "♯"):
                pc += 1
            elif acc in ("b", "♭"):
                pc -= 1
            return max(0, min(127, (int(oct_s) + 1) * 12 + pc))
        try:
            fval = float(raw.strip())
            if math.isfinite(fval):
                return max(0, min(127, int(round(fval))))
        except ValueError:
            pass
    raise ValueError(f"Invalid note pitch {raw!r}; expected MIDI int 0..127 or note name like 'C4'")


def _validate_beats_per_bar(beats_per_bar: Any) -> float:
    if isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float)):
        raise ValueError(f"beats_per_bar must be a finite number between 1 and 16, got {beats_per_bar!r}")
    bpb = float(beats_per_bar)
    if not math.isfinite(bpb) or not (1.0 <= bpb <= 16.0):
        raise ValueError(f"beats_per_bar must be a finite number between 1 and 16, got {beats_per_bar!r}")
    return bpb


def _validate_ppq(ppq: Any) -> float:
    if isinstance(ppq, bool) or not isinstance(ppq, (int, float)):
        raise ValueError(f"ppq must be a positive finite number, got {ppq!r}")
    val = float(ppq)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"ppq must be a positive finite number, got {ppq!r}")
    return val


def _extract_note_bar_coords(
    n: dict[str, Any],
    *,
    ppq: int = 96,
    beats_per_bar: float = 4.0,
) -> tuple[float, float]:
    """Resolve `(time_bars, duration_bars)` from bar, tick, or beat note keys."""
    if not isinstance(n, dict):
        raise ValueError(f"Expected note dict, got {type(n).__name__}")
    bpb = _validate_beats_per_bar(beats_per_bar)
    ppq_f = _validate_ppq(ppq)
    ticks_per_bar = max(1.0, ppq_f * bpb)
    try:
        if "time_bars" in n and n["time_bars"] is not None:
            t = float(n["time_bars"])
        elif "start_bar" in n and n["start_bar"] is not None:
            t = float(n["start_bar"])
        elif "bar" in n and n["bar"] is not None:
            t = float(n["bar"])
        elif "position_ticks" in n and n["position_ticks"] is not None:
            t = float(n["position_ticks"]) / ticks_per_bar
        elif "start_beats" in n and n["start_beats"] is not None:
            t = float(n["start_beats"]) / bpb
        elif "time" in n and n["time"] is not None:
            t = float(n["time"]) / bpb
        else:
            t = 0.0

        if "duration_bars" in n and n["duration_bars"] is not None:
            d = float(n["duration_bars"])
        elif "length_bars" in n and n["length_bars"] is not None:
            d = float(n["length_bars"])
        elif "length_ticks" in n and n["length_ticks"] is not None:
            d = float(n["length_ticks"]) / ticks_per_bar
        elif "duration_beats" in n and n["duration_beats"] is not None:
            d = float(n["duration_beats"]) / bpb
        elif "length_beats" in n and n["length_beats"] is not None:
            d = float(n["length_beats"]) / bpb
        elif "duration" in n and n["duration"] is not None:
            d = float(n["duration"]) / bpb
        else:
            d = 0.25
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric timing field in note dict: {exc}") from exc
    return t, d


def normalize_notes(
    notes: list[dict[str, Any]],
    *,
    ppq: int = 96,
    beats_per_bar: float = 4.0,
    include_slides: bool = True,
) -> list[dict[str, Any]]:
    """Normalize heterogeneous Piano Roll / generator / FLP note dicts into canonical bar coordinates."""
    bpb = _validate_beats_per_bar(beats_per_bar)
    _validate_ppq(ppq)
    out: list[dict[str, Any]] = []
    for n in notes:
        if not isinstance(n, dict):
            raise ValueError(f"Expected note dict in notes list, got {type(n).__name__}")
        if n.get("muted"):
            continue
        if not include_slides and n.get("slide"):
            continue
        midi = _extract_note_midi(n)
        t, d = _extract_note_bar_coords(n, ppq=ppq, beats_per_bar=bpb)
        raw_vel = n.get("velocity", 0.8)
        try:
            vel = float(0.8 if raw_vel is None else raw_vel)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Note velocity must be a finite number, got {raw_vel!r}") from exc
        if not (math.isfinite(t) and math.isfinite(d) and math.isfinite(vel)):
            raise ValueError("Note time_bars, duration_bars, and velocity must be finite numbers")
        if t < 0.0 or t > 4096.0 or d < 0.0 or d > 4096.0:
            raise ValueError("Note time_bars and duration_bars must be between 0 and 4096 bars")
        out.append({
            "midi": max(0, min(127, midi)),
            "time_bars": t,
            "duration_bars": max(0.015625, d),
            "velocity": max(0.05, min(1.0, vel)),
            "slide": bool(n.get("slide", False)),
            "porta": bool(n.get("porta", False)),
            "color": int(n.get("color", 0)),
        })
    out.sort(key=lambda item: (item["time_bars"], item["midi"]))
    return out


def _pearson(x: tuple[float, ...] | list[float], y: tuple[float, ...] | list[float]) -> float:
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    return num / (dx * dy) if dx > 1e-12 and dy > 1e-12 else 0.0


def infer_key(
    notes: list[dict[str, Any]],
    *,
    bass_notes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Infer musical key and scale from normalized notes using Krumhansl-Schmuckler profiles.

    When `bass_notes` is supplied (e.g., extracted from a multi-pattern `.flp`), bass pitch-class
    distribution and bar-0 bass root anchor tonic selection so short extended-chord progressions
    (like 4-bar D minor / A minor 9th/11th loops) lock onto their true minor tonic instead of
    drifting to the relative major.
    """
    if not notes and not bass_notes:
        return {"root": "C", "root_pc": 0, "scale": "minor", "confidence": 0.0, "candidates": []}

    chord_hist = [0.0] * 12
    for n in notes:
        weight = max(0.05, float(n["duration_bars"])) * (0.5 + 0.5 * float(n["velocity"]))
        chord_hist[int(n["midi"]) % 12] += weight
    chord_total = sum(chord_hist)

    bass_hist = [0.0] * 12
    first_bass_pc: int | None = None
    if bass_notes:
        norm_bass = [
            b for b in bass_notes
            if isinstance(b, dict) and not b.get("muted") and not b.get("slide")
        ]
        if norm_bass:
            earliest_t = min(float(b.get("time_bars", 0.0)) for b in norm_bass)
            first_group = [
                b for b in norm_bass
                if float(b.get("time_bars", 0.0)) <= earliest_t + 0.05
            ]
            if first_group:
                first_bass_pc = int(min(first_group, key=lambda b: int(b["midi"]))["midi"]) % 12
            for b in norm_bass:
                bw = max(0.05, float(b.get("duration_bars", b.get("length_bars", 0.25)))) * (
                    0.5 + 0.5 * float(b.get("velocity", 0.8))
                )
                bass_hist[int(b["midi"]) % 12] += bw
    bass_total = sum(bass_hist)

    # Fallback low-register anchor when a single polyphonic track includes left-hand bass (< E3 / MIDI 52)
    # alongside treble harmony (>= C4 / MIDI 60), without overriding monophonic bass or treble-only inputs.
    low_hist = [0.0] * 12
    low_first_pc: int | None = None
    if bass_total <= 1e-9 and notes:
        pitches = [int(n["midi"]) for n in notes]
        if pitches and min(pitches) < 52 and max(pitches) >= 60:
            low_notes = [n for n in notes if int(n["midi"]) < 52]
            if low_notes:
                earliest_l = min(float(n["time_bars"]) for n in low_notes)
                first_l = [n for n in low_notes if float(n["time_bars"]) <= earliest_l + 0.05]
                if first_l:
                    low_first_pc = int(min(first_l, key=lambda n: int(n["midi"]))["midi"]) % 12
                for n in low_notes:
                    lw = max(0.05, float(n["duration_bars"])) * (0.5 + 0.5 * float(n["velocity"]))
                    low_hist[int(n["midi"]) % 12] += lw
    low_total = sum(low_hist)

    hist = [0.0] * 12
    if chord_total > 1e-9:
        for pc in range(12):
            hist[pc] += chord_hist[pc] / chord_total
    if bass_total > 1e-9:
        bass_norm = [v / bass_total for v in bass_hist]
        for pc in range(12):
            hist[pc] += 0.85 * bass_norm[pc]
    else:
        bass_norm = [0.0] * 12
    low_norm = [v / low_total for v in low_hist] if low_total > 1e-9 else [0.0] * 12

    scored: list[tuple[float, float, int, str]] = []
    for root in range(12):
        rotated = [hist[(root + i) % 12] for i in range(12)]
        for sc_name, profile in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            r = _pearson(rotated, profile)
            scale_pcs = {(root + iv) % 12 for iv in _SCALE_INTERVALS[sc_name]}
            anchor = 0.0
            if bass_total > 1e-9:
                bass_in_scale = sum(bass_norm[pc] for pc in scale_pcs)
                first_hit = 0.16 if first_bass_pc == root else 0.0
                anchor = (0.20 * bass_norm[root] + first_hit) * bass_in_scale
            elif low_total > 1e-9:
                low_in_scale = sum(low_norm[pc] for pc in scale_pcs)
                first_hit = 0.08 if low_first_pc == root else 0.0
                anchor = (0.10 * low_norm[root] + first_hit) * low_in_scale
            scored.append((r + anchor, r, root, sc_name))
    scored.sort(key=lambda item: -item[0])
    best_total, best_r, best_pc, best_scale = scored[0]
    return {
        "root": NOTE_NAMES[best_pc],
        "root_pc": best_pc,
        "scale": best_scale,
        "confidence": round(max(0.0, min(1.0, (best_r + 1.0) / 2.0)), 3),
        "candidates": [
            {"key": f"{NOTE_NAMES[pc]} {sc}", "correlation": round(r, 3)}
            for _tot, r, pc, sc in scored[:3]
        ],
    }


def detect_bar_chords(
    notes: list[dict[str, Any]],
    num_bars: int,
    key_info: dict[str, Any],
    *,
    bass_notes: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Recognize the most likely chord in each bar (0..num_bars-1)."""
    key_root = int(key_info.get("root_pc", 0))
    key_scale = str(key_info.get("scale", "minor"))
    key_pcs = {(key_root + iv) % 12 for iv in _SCALE_INTERVALS.get(key_scale, _SCALE_INTERVALS["minor"])}
    norm_bass = (
        [b for b in bass_notes if isinstance(b, dict) and not b.get("muted") and not b.get("slide")]
        if bass_notes
        else []
    )

    bar_chords: list[dict[str, Any]] = []
    last_chord: dict[str, Any] | None = None
    for bar in range(num_bars):
        b0, b1 = float(bar), float(bar + 1)
        pc_weight = [0.0] * 12
        lowest_midi: int | None = None
        for n in notes:
            n0, n1 = n["time_bars"], n["time_bars"] + n["duration_bars"]
            overlap = min(b1, n1) - max(b0, n0)
            if overlap <= 1e-6:
                continue
            pc_weight[n["midi"] % 12] += overlap * (0.6 + 0.4 * n["velocity"])
            if lowest_midi is None or n["midi"] < lowest_midi:
                lowest_midi = n["midi"]

        # Derive external bass root for this bar when multi-pattern bass notes are supplied.
        ext_bass_pc: int | None = None
        if norm_bass:
            b_pc_w: dict[int, float] = {}
            earliest_b_t: float | None = None
            earliest_b_pc: int | None = None
            for bn in norm_bass:
                bn0 = float(bn.get("time_bars", 0.0))
                bn1 = bn0 + float(bn.get("duration_bars", bn.get("length_bars", 0.25)))
                ov = min(b1, bn1) - max(b0, bn0)
                if ov <= 1e-6:
                    continue
                bpc = int(bn["midi"]) % 12
                b_pc_w[bpc] = b_pc_w.get(bpc, 0.0) + ov
                if earliest_b_t is None or bn0 < earliest_b_t - 1e-5:
                    earliest_b_t = bn0
                    earliest_b_pc = bpc
            if b_pc_w:
                # Prefer downbeat bass note when it anchors the start of the bar, else longest bass pc.
                if earliest_b_pc is not None and earliest_b_t is not None and (earliest_b_t - b0) < 0.125:
                    ext_bass_pc = earliest_b_pc
                else:
                    ext_bass_pc = max(b_pc_w.items(), key=lambda kv: kv[1])[0]

        total_w = sum(pc_weight)
        if total_w <= 1e-6:
            if last_chord is not None:
                bar_chords.append({**last_chord, "bar": bar, "inferred": True})
            else:
                qual = "min" if key_scale == "minor" else "maj"
                suf = "m" if qual == "min" else ""
                ivs = (0, 3, 7) if qual == "min" else (0, 4, 7)
                bar_chords.append({
                    "bar": bar,
                    "chord": f"{NOTE_NAMES[key_root]}{suf}",
                    "root": NOTE_NAMES[key_root],
                    "root_pc": key_root,
                    "quality": qual,
                    "pcs": [(key_root + i) % 12 for i in ivs],
                    "score": 0.0,
                    "inferred": True,
                })
            continue

        bass_pc = ext_bass_pc if ext_bass_pc is not None else ((lowest_midi % 12) if lowest_midi is not None else None)
        active_pcs = {pc for pc in range(12) if pc_weight[pc] > total_w * 0.05}
        best_score = -1e9
        best_row: dict[str, Any] | None = None
        for root in range(12):
            for qual, suf, intervals in _CHORD_TEMPLATES:
                chord_pcs = {(root + iv) % 12 for iv in intervals}
                in_w = sum(pc_weight[pc] for pc in chord_pcs)
                out_w = total_w - in_w
                # Reward chord coverage and penalize missing required tones (root, 3rd, 7th, extensions)
                # so an incomplete 5-note altered template never beats a 100%-complete inverted triad.
                active_members = sum(1 for pc in chord_pcs if pc in active_pcs)
                n_tones = len(chord_pcs)
                coverage = active_members / n_tones
                missing_members = n_tones - active_members

                missing_pen = 0.20 * missing_members
                if root not in active_pcs:
                    missing_pen += 0.25
                has_3rd_tpl = (3 in intervals) or (4 in intervals)
                if has_3rd_tpl:
                    third_iv = 3 if 3 in intervals else 4
                    if ((root + third_iv) % 12) not in active_pcs:
                        missing_pen += 0.35
                has_7th_tpl = (10 in intervals) or (11 in intervals)
                if has_7th_tpl:
                    seventh_iv = 10 if 10 in intervals else 11
                    if ((root + seventh_iv) % 12) not in active_pcs:
                        missing_pen += 0.30

                # Scale bass bonus by completeness (coverage^2) and give modest credit for valid chord inversions.
                if bass_pc == root:
                    bass_bonus = 0.28 * (coverage * coverage)
                elif bass_pc is not None and bass_pc in chord_pcs:
                    bass_bonus = 0.08 * (coverage * coverage)
                else:
                    bass_bonus = 0.0

                diatonic_bonus = 0.14 if chord_pcs <= key_pcs else 0.0
                simplicity = 0.05 if n_tones == 3 else (0.02 if n_tones == 4 else 0.0)
                score = (
                    (in_w - 0.8 * out_w) / total_w
                    + 0.45 * coverage
                    - missing_pen
                    + bass_bonus
                    + diatonic_bonus
                    + simplicity
                )
                if score > best_score:
                    best_score = score
                    best_row = {
                        "bar": bar,
                        "chord": f"{NOTE_NAMES[root]}{suf}",
                        "root": NOTE_NAMES[root],
                        "root_pc": root,
                        "quality": qual,
                        "pcs": sorted(chord_pcs),
                        "score": round(score, 3),
                        "inferred": False,
                    }
        assert best_row is not None
        last_chord = best_row
        bar_chords.append(best_row)
    return bar_chords


def _steps_per_bar(beats_per_bar: float) -> int:
    bpb = float(beats_per_bar) if (beats_per_bar and math.isfinite(float(beats_per_bar)) and float(beats_per_bar) > 0) else 4.0
    return max(4, int(round(bpb * 4.0)))


def extract_groove(notes: list[dict[str, Any]], *, beats_per_bar: float = 4.0) -> dict[str, Any]:
    """Extract meter-aware per-bar onset density, signed micro-timing offsets, and velocity accents."""
    steps = _steps_per_bar(beats_per_bar)
    slot_offsets: list[list[float]] = [[] for _ in range(steps)]
    slot_vels: list[list[float]] = [[] for _ in range(steps)]
    step = 1.0 / float(steps)
    for n in notes:
        in_bar = n["time_bars"] % 1.0
        nearest = int(round(in_bar / step)) % steps
        grid_pos = nearest * step
        diff = in_bar - grid_pos
        if diff > 0.5:
            diff -= 1.0
        elif diff < -0.5:
            diff += 1.0
        # Ignore notes further than 45% of a 16th from a grid slot.
        if abs(diff) <= step * 0.45:
            slot_offsets[nearest].append(diff)
            slot_vels[nearest].append(n["velocity"])

    offsets_bars = [
        round(sum(vals) / len(vals), 5) if vals else 0.0
        for vals in slot_offsets
    ]
    velocities = [
        round(sum(vals) / len(vals), 3) if vals else None
        for vals in slot_vels
    ]
    active_slots = [i for i, vals in enumerate(slot_offsets) if vals]
    # Estimate classic 16th swing ratio from odd 16th offsets.
    odd_offs = [offsets_bars[i] for i in range(1, steps, 2) if slot_offsets[i]]
    mean_swing_bars = round(sum(odd_offs) / len(odd_offs), 5) if odd_offs else 0.0
    return {
        "steps_per_bar": steps,
        "beats_per_bar": float(beats_per_bar),
        "active_slots": active_slots,
        "slot_counts": [len(v) for v in slot_offsets],
        "offsets_bars": offsets_bars,
        "velocities": velocities,
        "mean_odd_swing_bars": mean_swing_bars,
    }


def detect_melodic_gaps(
    notes: list[dict[str, Any]],
    num_bars: int,
    *,
    beats_per_bar: float = 4.0,
) -> list[dict[str, float]]:
    """Find silent call-and-response windows (>= 1 quarter beat) across `0..num_bars`."""
    if num_bars <= 0:
        return []
    eighths_per_bar = max(2, int(round(float(beats_per_bar) * 2.0)))
    step = 1.0 / float(eighths_per_bar)  # 8th-note grid in current meter
    min_gap = 2.0 * step - 1e-6  # >= 1 quarter beat (0.25 bar in 4/4)
    total_steps = num_bars * eighths_per_bar
    occupied = [False] * total_steps
    for n in notes:
        s0 = max(0, int(math.floor(n["time_bars"] / step)))
        s1 = min(total_steps, int(math.ceil((n["time_bars"] + n["duration_bars"]) / step)))
        for idx in range(s0, s1):
            occupied[idx] = True

    gaps: list[dict[str, float]] = []
    run_start: int | None = None
    for idx, busy in enumerate(occupied):
        if not busy and run_start is None:
            run_start = idx
        elif busy and run_start is not None:
            length = (idx - run_start) * step
            if length >= min_gap:
                gaps.append({"start_bar": round(run_start * step, 4), "length_bars": round(length, 4)})
            run_start = None
    if run_start is not None:
        length = (total_steps - run_start) * step
        if length >= min_gap:
            gaps.append({"start_bar": round(run_start * step, 4), "length_bars": round(length, 4)})
    return gaps


def _exact_complement_gaps(
    notes: list[dict[str, Any]],
    num_bars: int,
    *,
    margin: float = 0.015625,
    min_gap: float = 0.125,
) -> list[dict[str, float]]:
    """Compute exact continuous silent windows inside `[0, num_bars]` with zero overlap against `notes`."""
    if num_bars <= 0:
        return []
    if not notes:
        return [{"start_bar": 0.0, "length_bars": float(num_bars)}]

    src_end = max(n["time_bars"] + n["duration_bars"] for n in notes)
    src_bars = max(1, int(math.ceil(src_end)))
    raw_intervals: list[tuple[float, float]] = []
    reps = (num_bars + src_bars - 1) // src_bars
    for rep in range(reps):
        off = float(rep * src_bars)
        for n in notes:
            s = n["time_bars"] + off
            e = s + n["duration_bars"]
            if s >= num_bars:
                continue
            raw_intervals.append((max(0.0, s), min(float(num_bars), e)))

    raw_intervals.sort()
    merged: list[tuple[float, float]] = []
    for s, e in raw_intervals:
        if not merged or s > merged[-1][1] + 1e-6:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    gaps: list[dict[str, float]] = []
    cursor = 0.0
    for s, e in merged:
        g0 = cursor + (margin if cursor > 1e-6 else 0.0)
        g1 = s - margin
        if g1 - g0 >= min_gap:
            gaps.append({"start_bar": round(g0, 5), "length_bars": round(g1 - g0, 5)})
        cursor = max(cursor, e)
    if cursor < float(num_bars):
        g0 = cursor + (margin if cursor > 1e-6 else 0.0)
        g1 = float(num_bars)
        if g1 - g0 >= min_gap:
            gaps.append({"start_bar": round(g0, 5), "length_bars": round(g1 - g0, 5)})
    return gaps


def _prioritize_chord_pcs(ch: dict[str, Any], max_voices: int = 4) -> list[int]:
    """Select chord pitch classes in harmonic importance order: [root, 3rd, 7th, 5th, 9th/extensions]."""
    root_pc = int(ch.get("root_pc", 0)) % 12
    unique_pcs = list(dict.fromkeys(int(pc) % 12 for pc in (ch.get("pcs") or [])))
    if not unique_pcs:
        return []
    intervals = {(pc - root_pc) % 12 for pc in unique_pcs}
    has_third = (3 in intervals) or (4 in intervals)

    def _importance(pc: int) -> tuple[int, int]:
        iv = (pc - root_pc) % 12
        if iv == 0:
            return (0, 0)  # Root (always kept!)
        if iv in (3, 4):
            return (1, iv)  # Minor / major 3rd (always kept!)
        if not has_third and iv in (5, 2):
            return (1, iv)  # sus4 / sus2 replaces 3rd
        if iv in (10, 11):
            return (2, iv)  # 7th
        if iv in (7, 6, 8):
            return (3, iv)  # 5th (perfect, b5, #5)
        if iv == 9:
            return (4, iv)  # 6th / dim7 / 13th
        return (5, iv)      # 9th / 11th / alterations

    ranked = sorted(unique_pcs, key=_importance)
    return ranked[: max(1, max_voices)]


def _average_polyphony(notes: list[dict[str, Any]]) -> float:
    """Duration-weighted mean number of simultaneously sounding voices across active intervals."""
    if not notes:
        return 0.0
    events: list[tuple[float, int]] = []
    for n in notes:
        t0 = float(n["time_bars"])
        t1 = t0 + float(n["duration_bars"])
        if t1 > t0 + 1e-6:
            events.append((t0, 1))
            events.append((t1, -1))
    if not events:
        return 0.0
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    occupied = 0.0
    voice_time = 0.0
    prev_t = events[0][0]
    for t, delta in events:
        dt = t - prev_t
        if dt > 1e-6 and active > 0:
            occupied += dt
            voice_time += dt * active
        active += delta
        prev_t = t
    return (voice_time / occupied) if occupied > 1e-6 else 0.0


def analyze_musical_context(
    notes: list[dict[str, Any]],
    *,
    bars: int | None = None,
    ppq: int = 96,
    beats_per_bar: float = 4.0,
    lead_notes: list[dict[str, Any]] | None = None,
    bass_notes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Analyze existing Piano Roll notes into key, bar chords, melodic gaps, pitch range, and groove.

    When `lead_notes` is supplied alongside chord `notes`, key and bar-by-bar harmony are
    analyzed from `notes` while `melodic_gaps` and `pitch_range` are derived from `lead_notes`
    so countermelodies harmonize with chords without colliding with the vocal/lead.
    When `bass_notes` is supplied (e.g. from multi-pattern `.flp` extraction), key and bar-chord
    root detection incorporate the bass pattern's tonic anchor.
    """
    norm = normalize_notes(notes, ppq=ppq, beats_per_bar=beats_per_bar, include_slides=False)
    norm_lead = (
        normalize_notes(lead_notes, ppq=ppq, beats_per_bar=beats_per_bar, include_slides=False)
        if lead_notes is not None
        else None
    )
    norm_bass = (
        normalize_notes(bass_notes, ppq=ppq, beats_per_bar=beats_per_bar, include_slides=False)
        if bass_notes is not None
        else None
    )
    max_end = max((n["time_bars"] + n["duration_bars"] for n in norm), default=4.0)
    if norm_lead:
        max_end = max(max_end, max(n["time_bars"] + n["duration_bars"] for n in norm_lead))
    if bars is not None:
        if isinstance(bars, bool) or int(bars) < 1 or int(bars) > 512:
            raise ValueError("bars must be between 1 and 512")
        num_bars = int(bars)
    else:
        num_bars = max(1, min(512, int(math.ceil(max_end))))
    key_info = infer_key(norm, bass_notes=norm_bass)
    chords = detect_bar_chords(norm, num_bars, key_info, bass_notes=norm_bass)
    groove = extract_groove(norm, beats_per_bar=beats_per_bar)

    gap_source = norm_lead if norm_lead is not None else norm
    gaps = detect_melodic_gaps(gap_source, num_bars, beats_per_bar=beats_per_bar)
    pitches = [n["midi"] for n in (norm_lead if norm_lead else norm)]
    avg_poly = round(_average_polyphony(norm), 3)
    out: dict[str, Any] = {
        "ok": True,
        "note_count": len(norm),
        "bars": num_bars,
        "beats_per_bar": float(beats_per_bar),
        "steps_per_bar": _steps_per_bar(beats_per_bar),
        "avg_polyphony": avg_poly,
        "key": key_info,
        "chords": chords,
        "progression_summary": " | ".join(c["chord"] for c in chords),
        "pitch_range": {
            "min_midi": min(pitches) if pitches else None,
            "max_midi": max(pitches) if pitches else None,
            "median_midi": sorted(pitches)[len(pitches) // 2] if pitches else None,
        },
        "melodic_gaps": gaps,
        "groove": groove,
    }
    if norm_lead is not None:
        out["lead_notes"] = norm_lead
    return out


def _nearest_scale_midi(target: int, scale_pcs: set[int]) -> int:
    for delta in (0, 1, -1, 2, -2, 3, -3):
        cand = target + delta
        if 0 <= cand <= 127 and (cand % 12) in scale_pcs:
            return cand
    return max(0, min(127, target))


def compose_companion(
    context: dict[str, Any],
    *,
    role: str,
    kick_notes: list[dict[str, Any]] | None = None,
    drum_notes: list[dict[str, Any]] | None = None,
    lead_notes: list[dict[str, Any]] | None = None,
    bars: int | None = None,
    include_slides: bool = True,
    density: float = 0.65,
    seed: int = 42,
    style: str = "trap",
    beats_per_bar: float | None = None,
) -> dict[str, Any]:
    """Generate a context-aware musical companion part (`bass_locked`, `countermelody`, `harmony_pad`, `drum_variation`)."""
    rng = random.Random(seed)
    if bars is not None:
        if isinstance(bars, bool) or int(bars) < 1 or int(bars) > 512:
            raise ValueError("bars must be between 1 and 512")
        num_bars = int(bars)
    else:
        num_bars = int(context.get("bars") or 4)
        if num_bars < 1:
            raise ValueError("bars must be >= 1")
    chords = context.get("chords") or []
    if not chords:
        raise ValueError("Musical context contains no bar chords")
    eff_bpb = float(beats_per_bar if beats_per_bar is not None else context.get("beats_per_bar", 4.0))
    if not math.isfinite(eff_bpb) or not (1.0 <= eff_bpb <= 16.0):
        raise ValueError(f"beats_per_bar must be between 1 and 16, got {eff_bpb!r}")
    steps_per_bar = _steps_per_bar(eff_bpb)
    step_16 = 1.0 / float(steps_per_bar)
    eighths_per_bar = max(2, int(round(eff_bpb * 2.0)))
    step_8 = 1.0 / float(eighths_per_bar)
    beat_bar = 1.0 / eff_bpb

    key_info = context.get("key") or {"root_pc": 0, "scale": "minor"}
    root_pc = int(key_info.get("root_pc", 0))
    scale_name = str(key_info.get("scale", "minor"))
    scale_pcs = {(root_pc + iv) % 12 for iv in _SCALE_INTERVALS.get(scale_name, _SCALE_INTERVALS["minor"])}
    groove = context.get("groove") or {}
    offsets = groove.get("offsets_bars") or [0.0] * steps_per_bar
    n_groove_slots = len(offsets) if offsets else steps_per_bar
    eff_style = str(style or "trap").strip().lower()

    def _chord_for_bar(b: int) -> dict[str, Any]:
        return chords[b % len(chords)]

    def _nudge(t_bar: float) -> float:
        slot = int(round((t_bar % 1.0) * float(n_groove_slots))) % n_groove_slots
        return max(0.0, round(t_bar + offsets[slot] * 0.5, 5))

    def _bass_root_midi(ch: dict[str, Any]) -> int:
        m = 24 + int(ch["root_pc"])
        if m < 28:
            m += 12
        return m

    generated: list[dict[str, Any]] = []

    if role == "bass_locked":
        norm_kicks = normalize_notes(kick_notes or [], beats_per_bar=eff_bpb)
        # Filter to low drum hits if full kit passed (MIDI <= 40 or all notes if single-pitch channel).
        if norm_kicks:
            distinct_pitches = {n["midi"] for n in norm_kicks}
            if len(distinct_pitches) > 2:
                kicks = [n for n in norm_kicks if n["midi"] in (35, 36, 37)] or norm_kicks
            else:
                kicks = norm_kicks
            kick_bars = max(1, int(math.ceil(max(n["time_bars"] + 0.01 for n in kicks))))
            hit_times: list[float] = []
            for b in range(num_bars):
                src_b = b % kick_bars
                for k in kicks:
                    if src_b <= k["time_bars"] < src_b + 1.0:
                        hit_times.append(b + (k["time_bars"] - src_b))
        else:
            # Default punchy syncopated bass rhythm locked to bar downbeats + anticipation in current meter.
            hit_times = []
            if steps_per_bar == 16:
                default_bar_offs = (0.0, 0.375, 0.625, 0.875)
            else:
                s0 = 0
                s1 = max(2, min(steps_per_bar - 4, int(round(steps_per_bar * 0.375))))
                s2 = max(s1 + 2, min(steps_per_bar - 2, int(round(steps_per_bar * 0.625))))
                s3 = max(s2 + 1, steps_per_bar - 2)
                default_bar_offs = tuple(s * step_16 for s in sorted({s0, s1, s2, s3}))
            for b in range(num_bars):
                hit_times.extend(b + off for off in default_bar_offs)

        hit_times = sorted({round(t, 4) for t in hit_times if 0.0 <= t < num_bars})

        # Pre-select slide-eligible hit indices per bar so late trap/drill kicks (0.8125 / 0.875)
        # ALWAYS produce >= 1 musical slide per 2 bars (never gated out by gap >= 0.25!).
        slide_indices: set[int] = set()
        if include_slides and hit_times:
            by_bar_indices: dict[int, list[int]] = {}
            for idx, t in enumerate(hit_times):
                by_bar_indices.setdefault(int(t), []).append(idx)
            for bar_i, idxs in sorted(by_bar_indices.items()):
                last_idx = idxs[-1]
                next_t = hit_times[last_idx + 1] if last_idx + 1 < len(hit_times) else float(num_bars)
                last_gap = next_t - hit_times[last_idx]
                if last_gap >= 0.09375:
                    slide_indices.add(last_idx)
                else:
                    # Fallback to longest gap inside the bar if final kick sits right on the barline
                    best_i = max(
                        idxs,
                        key=lambda i: (hit_times[i + 1] if i + 1 < len(hit_times) else float(num_bars)) - hit_times[i],
                    )
                    best_gap = (hit_times[best_i + 1] if best_i + 1 < len(hit_times) else float(num_bars)) - hit_times[best_i]
                    if best_gap >= 0.09375:
                        slide_indices.add(best_i)
                # UK Drill adds an extra mid-bar glide on roomy hits for signature bounce!
                if eff_style == "uk_drill":
                    for i in idxs[:-1]:
                        g = hit_times[i + 1] - hit_times[i]
                        if g >= 0.25:
                            slide_indices.add(i)
                            break

        for idx, t in enumerate(hit_times):
            bar_i = int(t)
            ch = _chord_for_bar(bar_i)
            bass_midi = _bass_root_midi(ch)
            next_t = hit_times[idx + 1] if idx + 1 < len(hit_times) else float(num_bars)
            gap = max(0.0625, next_t - t)
            want_slide = idx in slide_indices
            is_bar_end = (idx + 1 == len(hit_times)) or (int(next_t) > bar_i)

            carrier_start = _nudge(t)
            # Keep carrier end strictly before next hit so notes don't overlap the next onset
            max_span = max(0.0625, (next_t - carrier_start) * 0.96) if next_t > carrier_start else gap * 0.94
            carrier_dur = (
                max(0.09, min(0.75, max_span))
                if want_slide
                else max(0.0625, min(0.75, max_span * 0.94))
            )
            carrier_midi = bass_midi
            if want_slide and eff_style == "uk_drill" and is_bar_end and bar_i % 2 == 1:
                # UK Drill downward drop glide: start high octave and drop smoothly to next root!
                carrier_midi = min(56, bass_midi + 12)

            vel = 0.92 if (t % 1.0) < 0.05 else round(rng.uniform(0.76, 0.88), 3)
            carrier_end = carrier_start + carrier_dur
            generated.append({
                "midi": carrier_midi,
                "time_bars": carrier_start,
                "duration_bars": round(carrier_dur, 4),
                "velocity": vel,
            })

            # Place FL Studio native slide strictly inside [carrier_start, carrier_end] so FL glides!
            if want_slide:
                next_ch = _chord_for_bar((bar_i + 1) % num_bars)
                next_bass = _bass_root_midi(next_ch)
                if eff_style == "uk_drill":
                    if is_bar_end and bar_i % 2 == 1:
                        slide_target = next_bass  # downward drop into next bar's root
                    elif not is_bar_end:
                        slide_target = min(60, bass_midi + 12)  # mid-bar octave jump glide
                    else:
                        slide_target = min(60, next_bass + 7 if next_bass != bass_midi else bass_midi + 7)
                else:
                    # Target next bar's chord root or fifth (or +12 octave when root repeats)
                    if next_bass != bass_midi:
                        slide_target = next_bass if (bar_i % 2 == 0) else min(60, next_bass + 7)
                    else:
                        slide_target = min(60, bass_midi + (12 if bar_i % 2 == 0 else 7))

                slide_dur = min(0.11, max(0.03125, carrier_dur * 0.45))
                slide_start = max(carrier_start + 0.015625, carrier_end - slide_dur)
                if slide_start < carrier_end - 0.015:
                    generated.append({
                        "midi": max(24, min(60, slide_target)),
                        "time_bars": round(slide_start, 5),
                        "duration_bars": round(carrier_end - slide_start, 4),
                        "velocity": 0.82,
                        "slide": True,
                    })

    elif role == "countermelody":
        # Separate lead_notes (if supplied directly or stored in context) so chords drive harmony
        # while the vocal/lead drives exact zero-overlap call-and-response gaps!
        eff_lead_norm: list[dict[str, Any]] | None = None
        if lead_notes is not None:
            eff_lead_norm = normalize_notes(lead_notes, beats_per_bar=eff_bpb, include_slides=False)
        elif isinstance(context.get("lead_notes"), list):
            eff_lead_norm = normalize_notes(context["lead_notes"], beats_per_bar=eff_bpb, include_slides=False)

        if eff_lead_norm is not None:
            lead_pitches = [n["midi"] for n in eff_lead_norm]
            med = sorted(lead_pitches)[len(lead_pitches) // 2] if lead_pitches else None
            gaps = _exact_complement_gaps(eff_lead_norm, num_bars, margin=0.015625, min_gap=step_8)
        else:
            med = (context.get("pitch_range") or {}).get("median_midi")
            raw_gaps = context.get("melodic_gaps") or []
            ctx_bars = max(1, int(context.get("bars") or 4))
            if not raw_gaps:
                half_e = (eighths_per_bar + 1) // 2
                gaps = [
                    {"start_bar": round(b + half_e * step_8, 5), "length_bars": round((eighths_per_bar - half_e) * step_8, 5)}
                    for b in range(num_bars)
                ]
            else:
                gaps = []
                for rep in range((num_bars + ctx_bars - 1) // ctx_bars):
                    bar_off = rep * ctx_bars
                    for g in raw_gaps:
                        s = float(g["start_bar"]) + bar_off
                        if s < num_bars:
                            gaps.append({"start_bar": s, "length_bars": float(g["length_bars"])})

        # Place countermelody cleanly ABOVE polyphonic chord voicings (avg_polyphony > 2.2)
        # when no separate vocal/lead is given; otherwise pick a complementary band around the lead.
        src_range = context.get("pitch_range") or {}
        src_max = src_range.get("max_midi")
        avg_poly = float(context.get("avg_polyphony") or 0.0)
        if eff_lead_norm is None and avg_poly > 2.2 and src_max is not None:
            band_lo = min(90, int(src_max) + 1)
            band_hi = min(102, band_lo + 14)
            center = min(band_hi - 2, max(band_lo + 4, int(src_max) + 5))
            prev_midi = _nearest_scale_midi(center, scale_pcs)
            if prev_midi < band_lo:
                prev_midi = min(band_hi, prev_midi + 12)
        else:
            center = 74 if (med is None or med < 66) else 60
            band_lo = max(48, center - 9)
            band_hi = min(92, center + 9)
            prev_midi = _nearest_scale_midi(center, scale_pcs)
        min_note_step = max(0.03125, step_16 * 0.5)
        for gap in gaps:
            g0 = float(gap["start_bar"])
            glen = float(gap["length_bars"])
            if g0 >= num_bars or glen < step_16 * 1.4:
                continue
            end = min(float(num_bars), g0 + glen)
            # Snap phrase entry UP to the next meter-aligned 8th-note (or 16th-note) grid slot inside [g0, end]
            # so countermelody sits cleanly in the groove & aligns strong beats with chord tones!
            snapped_8 = math.ceil((g0 - 1e-6) / step_8) * step_8
            snapped_16 = math.ceil((g0 - 1e-6) / step_16) * step_16
            if snapped_8 <= end - step_8 * 0.95:
                cursor = snapped_8
            elif snapped_16 <= end - step_16 * 1.4:
                cursor = snapped_16
            else:
                cursor = g0
            first_in_gap = True
            while cursor < end - step_16 * 0.9:
                bar_i = int(cursor)
                ch = _chord_for_bar(bar_i)
                chord_pcs = set(ch["pcs"])
                step_dur = (
                    rng.choice([step_8, step_8, 2.0 * step_8])
                    if density >= 0.5
                    else rng.choice([2.0 * step_8, 3.0 * step_8])
                )
                step_dur = min(step_dur, end - cursor)
                in_bar_pos = cursor - math.floor(cursor)
                beat_frac = in_bar_pos % beat_bar
                on_strong = first_in_gap or beat_frac < 0.03 or abs(beat_frac - beat_bar) < 0.03
                target_pcs = chord_pcs if on_strong else (chord_pcs | scale_pcs)
                # Prefer smooth voice leading within the chosen register band.
                cands = [
                    m for m in range(band_lo, band_hi + 1)
                    if (m % 12) in target_pcs
                ]
                if not cands:
                    cands = [prev_midi]
                cands.sort(key=lambda m: (abs(m - prev_midi) + 0.25 * abs(m - center), rng.random()))
                pick = cands[0] if len(cands) == 1 else rng.choice(cands[: min(3, len(cands))])

                # Clamp strictly inside [g0, end] so countermelody NEVER overlaps lead/vocal notes!
                note_start = max(g0, min(end - min_note_step, _nudge(cursor)))
                note_dur = min(step_dur * 0.88, max(min_note_step, (end - note_start) - 0.004))
                if note_start + note_dur <= end + 1e-6 and note_dur >= min_note_step:
                    generated.append({
                        "midi": pick,
                        "time_bars": round(note_start, 5),
                        "duration_bars": round(note_dur, 4),
                        "velocity": round(rng.uniform(0.64, 0.78), 3),
                    })
                prev_midi = pick
                first_in_gap = False
                cursor += step_dur

    elif role == "harmony_pad":
        prev_voicing: list[int] | None = None
        for b in range(num_bars):
            ch = _chord_for_bar(b)
            # Prioritize chord tones in harmonic importance order [root, 3rd, 7th, 5th, 9th/extensions]
            # so roots and thirds are NEVER deleted on 7th/9th chords!
            selected_pcs = _prioritize_chord_pcs(ch, max_voices=4)
            if not selected_pcs:
                continue
            # Sort selected PCs circularly before rotating inversions for compact close voice-leading.
            pcs = sorted(selected_pcs)
            best_voicing: list[int] | None = None
            best_cost = 1e9
            for base_oct in (48, 60):
                for inv in range(len(pcs)):
                    rotated = pcs[inv:] + pcs[:inv]
                    voicing: list[int] = []
                    cur = base_oct + rotated[0]
                    voicing.append(cur)
                    for pc in rotated[1:]:
                        nxt = base_oct + pc
                        while nxt <= voicing[-1]:
                            nxt += 12
                        voicing.append(nxt)
                    avg_pitch = sum(voicing) / len(voicing)
                    if not 54 <= avg_pitch <= 74:
                        continue
                    if prev_voicing is None:
                        cost = abs(avg_pitch - 63.0)
                    else:
                        pairs = min(len(voicing), len(prev_voicing))
                        cost = sum(abs(voicing[i] - prev_voicing[i]) for i in range(pairs)) + 0.15 * abs(avg_pitch - 63.0)
                    if cost < best_cost:
                        best_cost = cost
                        best_voicing = voicing
            if best_voicing is None:
                best_voicing = [60 + pc for pc in pcs]
            prev_voicing = best_voicing
            for m in best_voicing:
                generated.append({
                    "midi": m,
                    "time_bars": float(b),
                    "duration_bars": 0.98,
                    "velocity": round(rng.uniform(0.64, 0.74), 3),
                })

    elif role == "drum_variation":
        src_drums = normalize_notes(drum_notes or [], beats_per_bar=eff_bpb)
        if not src_drums:
            raise ValueError("role='drum_variation' requires existing drum notes (from source channel or `drum_notes`)")
        src_bars = max(1, int(math.ceil(max(n["time_bars"] + 0.01 for n in src_drums))))
        # Identify snare & hat MIDI numbers present in source drums (fallback GM 38 / 42).
        pitches = sorted({n["midi"] for n in src_drums})
        snare_midi = 38 if 38 in pitches else (40 if 40 in pitches else (pitches[1] if len(pitches) > 1 else pitches[0]))
        hat_midi = 42 if 42 in pitches else (44 if 44 in pitches else pitches[-1])
        non_hat_pitches = {p for p in pitches if p != hat_midi} | {36, 38, 39}
        # NEVER pitch-drop GM/FPC closed hat MIDI 42 (or any GM pad < 54) down to Floor Tom 41 / E-Snare 40!
        # Keep MIDI 42 strictly on 42 and express roll tension via velocity ramp + fine pitch (matching generators.py).
        gm_kit_mode = hat_midi < 54
        fine_drop_cents = (0, -120, -240, -360)

        def _drop_hat_pitch(step_i: int) -> int:
            if step_i <= 0 or gm_kit_mode:
                return hat_midi
            offsets_drop = (0, -2, -4, -5)
            cand = max(24, hat_midi + offsets_drop[min(step_i, len(offsets_drop) - 1)])
            while cand in non_hat_pitches and cand > 24:
                cand -= 1
            return cand

        # Derive ALL roll, ghost, and fill boundaries strictly from `steps_per_bar` (16 in 4/4, 14 in 7/8, 20 in 5/4)!
        step_32 = 0.5 * step_16
        triplet_step = (2.0 * step_16) / 3.0  # 3 hits across 1 eighth note (1/24 in 4/4, 1/21 in 7/8, 1/30 in 5/4)
        fill_start_step = max(2, steps_per_bar - 4)
        fill_start_bar = fill_start_step * step_16
        trip_start_step = max(1, fill_start_step - 2)
        trip_start_bar = trip_start_step * step_16
        trip_end_bar = (trip_start_step + 2) * step_16
        roll32_start_step = max(1, steps_per_bar - 2)
        roll32_start_bar = roll32_start_step * step_16
        ghost_step = max(1, min(steps_per_bar - 1, int(round(steps_per_bar * 0.4375))))
        ghost_bar = ghost_step * step_16

        for b in range(num_bars):
            src_b = b % src_bars
            is_turnaround = (b + 1) % 4 == 0
            has_hat_roll = (b + 1) % 2 == 0 and len(pitches) > 1
            for n in src_drums:
                if src_b <= n["time_bars"] < src_b + 1.0:
                    local_t = n["time_bars"] - src_b
                    # Leave final beat/4-16ths open on turnaround bars for dynamic snare build fill.
                    if is_turnaround and local_t >= fill_start_bar - 1e-4:
                        continue
                    # Avoid duplicating hats inside the triplet or 32nd roll windows.
                    if has_hat_roll and n["midi"] == hat_midi and (
                        (trip_start_bar - 0.005 <= local_t < trip_end_bar - 1e-4)
                        or (not is_turnaround and local_t >= roll32_start_bar - 0.005)
                    ):
                        continue
                    vel_jitter = rng.uniform(-0.06, 0.06)
                    generated.append({
                        "midi": n["midi"],
                        "time_bars": round(b + local_t, 5),
                        "duration_bars": n["duration_bars"],
                        "velocity": round(max(0.2, min(1.0, n["velocity"] + vel_jitter)), 3),
                    })
            # Ghost snare for groove pocket (only when distinct snare pitch exists).
            if b % 2 == 1 and len(pitches) > 1:
                generated.append({
                    "midi": snare_midi,
                    "time_bars": round(b + ghost_bar, 5),
                    "duration_bars": round(step_16, 5),
                    "velocity": round(rng.uniform(0.28, 0.42), 3),
                })
            # Meter-aligned triplet hi-hat roll on even bars with velocity ramp (strictly on MIDI 42 for GM/FPC!).
            if has_hat_roll:
                for sub in range(3):
                    hat_row: dict[str, Any] = {
                        "midi": _drop_hat_pitch(sub),
                        "time_bars": round(b + trip_start_bar + sub * triplet_step, 5),
                        "duration_bars": round(triplet_step * 0.92, 5),
                        "velocity": round(0.46 + sub * 0.18, 3),
                    }
                    if gm_kit_mode and sub > 0:
                        cents = fine_drop_cents[min(sub, len(fine_drop_cents) - 1)]
                        hat_row["pitch"] = cents
                        hat_row["pitchofs"] = cents // 10
                        hat_row["fine_pitch"] = max(0, min(240, 120 + cents // 10))
                    generated.append(hat_row)
                # Additional 32nd-note hat roll on non-turnaround even bars at final 2 sixteenths.
                if not is_turnaround:
                    for sub in range(4):
                        pitch = hat_midi if sub < 2 else _drop_hat_pitch(sub - 1)
                        hat_row = {
                            "midi": pitch,
                            "time_bars": round(b + roll32_start_bar + sub * step_32, 5),
                            "duration_bars": round(step_32, 5),
                            "velocity": round(0.44 + sub * 0.14, 3),
                        }
                        if gm_kit_mode and sub >= 2:
                            cents = fine_drop_cents[min(sub - 1, len(fine_drop_cents) - 1)]
                            hat_row["pitch"] = cents
                            hat_row["pitchofs"] = cents // 10
                            hat_row["fine_pitch"] = max(0, min(240, 120 + cents // 10))
                        generated.append(hat_row)
            # Dynamic accelerating Bar-4 / Bar-8 snare build fill (16ths -> 32nds crescendo in current meter!).
            if is_turnaround:
                fill_steps = (
                    (0.0, step_16, 0.50),
                    (1.0, step_16, 0.64),
                    (2.0, step_32, 0.72),
                    (2.5, step_32, 0.80),
                    (3.0, step_32, 0.89),
                    (3.5, step_32, 0.98),
                )
                for step_off, sub_dur, sub_vel in fill_steps:
                    t_fill = fill_start_bar + step_off * step_16
                    if t_fill >= 1.0 - 1e-5:
                        break
                    generated.append({
                        "midi": snare_midi,
                        "time_bars": round(b + t_fill, 5),
                        "duration_bars": round(min(sub_dur, 1.0 - t_fill), 5),
                        "velocity": sub_vel,
                    })
    else:
        raise ValueError(
            f"Unknown companion role {role!r}. Choose from 'bass_locked', 'countermelody', 'harmony_pad', 'drum_variation'."
        )

    generated.sort(key=lambda item: (item["time_bars"], item["midi"]))
    return {
        "ok": True,
        "role": role,
        "bars": num_bars,
        "beats_per_bar": eff_bpb,
        "steps_per_bar": steps_per_bar,
        "key": f"{key_info.get('root')} {key_info.get('scale')}",
        "progression": context.get("progression_summary"),
        "note_count": len(generated),
        "notes": generated,
    }


def transfer_groove(
    source_notes: list[dict[str, Any]],
    target_notes: list[dict[str, Any]],
    *,
    timing_strength: float = 0.75,
    velocity_strength: float = 0.5,
    ppq: int = 96,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Extract meter-aware micro-timing + velocity groove from `source_notes` and apply it to `target_notes`.

    Derives grid slots from `beats_per_bar` (`16` in 4/4, `14` in 7/8, `20` in 5/4), preserves
    muted notes and native per-note FL fields (`pan`, `release`, `fcut`, `fres`, `pitchofs`)
    in place, blending unmuted note timestamps cleanly toward `grid_pos + offset` to avoid double-swinging.
    """
    if isinstance(timing_strength, bool) or not isinstance(timing_strength, (int, float)) or not math.isfinite(float(timing_strength)) or not 0.0 <= float(timing_strength) <= 1.5:
        raise ValueError("timing_strength must be between 0.0 and 1.5")
    if isinstance(velocity_strength, bool) or not isinstance(velocity_strength, (int, float)) or not math.isfinite(float(velocity_strength)) or not 0.0 <= float(velocity_strength) <= 1.0:
        raise ValueError("velocity_strength must be between 0.0 and 1.0")
    bpb = _validate_beats_per_bar(beats_per_bar)
    _validate_ppq(ppq)
    steps = _steps_per_bar(bpb)
    src = normalize_notes(source_notes, ppq=ppq, beats_per_bar=bpb, include_slides=False)
    groove = extract_groove(src, beats_per_bar=bpb)
    offsets = groove["offsets_bars"]
    vels = groove["velocities"]
    step = 1.0 / float(steps)

    transformed: list[dict[str, Any]] = []
    nudged_count = 0
    for orig in target_notes:
        copy = dict(orig)
        cur_t, cur_d = _extract_note_bar_coords(copy, ppq=ppq, beats_per_bar=beats_per_bar)
        cur_v = float(copy.get("velocity", 0.8))
        if not (math.isfinite(cur_t) and math.isfinite(cur_d) and math.isfinite(cur_v)):
            raise ValueError("Target note time, duration, and velocity must be finite")
        cur_t = max(0.0, cur_t)
        cur_d = max(0.015625, cur_d)
        if copy.get("muted"):
            copy["time_bars"] = cur_t
            copy["duration_bars"] = cur_d
            transformed.append(copy)
            continue
        bar_idx = math.floor(cur_t)
        in_bar = cur_t - bar_idx
        slot_pos = round(in_bar / step)
        slot = slot_pos % steps
        grid_t = bar_idx + slot_pos * step
        target_t = max(0.0, grid_t + offsets[slot])
        blend_t = min(1.0, timing_strength)
        extra_push = max(0.0, timing_strength - 1.0) * offsets[slot]
        new_t = max(0.0, round(cur_t * (1.0 - blend_t) + target_t * blend_t + extra_push, 5))
        new_v = cur_v
        if vels[slot] is not None and velocity_strength > 0:
            new_v = round(
                max(0.05, min(1.0, cur_v * (1.0 - velocity_strength) + vels[slot] * velocity_strength)),
                3,
            )
        if abs(new_t - cur_t) > 1e-5 or abs(new_v - cur_v) > 1e-3:
            nudged_count += 1
        copy["time_bars"] = new_t
        copy["duration_bars"] = cur_d
        copy["velocity"] = new_v
        transformed.append(copy)

    transformed.sort(
        key=lambda item: (
            float(item.get("time_bars", 0.0)),
            int(item.get("midi", item.get("note", item.get("key", item.get("number", 0))))),
        )
    )
    return {
        "ok": True,
        "groove": groove,
        "beats_per_bar": float(beats_per_bar),
        "steps_per_bar": steps,
        "timing_strength": timing_strength,
        "velocity_strength": velocity_strength,
        "note_count": len(transformed),
        "modified_count": nudged_count,
        "notes": transformed,
    }


_FLP_DRUM_ROLES: frozenset[str] = frozenset({"kick", "snare", "hats", "drums"})
_FLP_HARMONIC_PRIORITY: dict[str, float] = {
    "chords": 3.0,
    "pad": 2.6,
    "piano": 2.8,
    "keys": 2.8,
    "lead": 2.2,
    "arp": 2.0,
    "vocal": 1.8,
    "strings": 2.4,
    "synth": 2.1,
    "other": 1.4,
    "bass": 1.1,
    "808": 1.0,
}


def extract_flp_source_notes(
    flp_path: str | os.PathLike[str],
    *,
    pattern_index: int | None = None,
    channel: int | None = None,
    max_notes: int = 512,
    prefer_drums: bool = False,
) -> dict[str, Any]:
    """Extract bar-based note dicts directly from a saved `.flp` project for 1-call composition handoff.

    Enforces `path_guard.guard_path(..., mode='read', allow_missing=False)` and
    `flp_parser._MAX_BYTES` before reading, parses the `.flp` via `flp_parser.inspect_flp`,
    auto-derives `beats_per_bar`, `ppq`, and `tempo`, selects the richest melodic/chord
    pattern & channel (skipping drum channels unless `channel` is specified or `prefer_drums=True`),
    and converts FL ticks cleanly into bar coordinates (`midi`, `time_bars`, `length_bars`,
    `duration_bars`, `velocity`, `channel`).
    """
    from . import flp_builder, flp_parser, path_guard, project_memory

    if isinstance(max_notes, bool) or not isinstance(max_notes, int) or not (1 <= max_notes <= 8192):
        raise ValueError(f"max_notes must be an integer between 1 and 8192, got {max_notes!r}")
    if pattern_index is not None and (
        isinstance(pattern_index, bool) or not isinstance(pattern_index, int) or pattern_index < 1
    ):
        raise ValueError(f"pattern_index must be a 1-based positive integer, got {pattern_index!r}")
    if channel is not None and (isinstance(channel, bool) or not isinstance(channel, int) or channel < 0):
        raise ValueError(f"channel must be a 0-based non-negative integer, got {channel!r}")

    guarded = path_guard.guard_path(
        flp_path,
        mode="read",
        purpose="source project",
        allow_missing=False,
    )
    if not guarded.is_file():
        raise ValueError(f"source project must be a regular .flp file: {guarded}")
    file_size = guarded.stat().st_size
    if file_size > flp_parser._MAX_BYTES:
        raise ValueError(
            f"source project exceeds {flp_parser._MAX_BYTES} byte FLP inspection limit ({file_size} bytes): {guarded}"
        )
    with guarded.open("rb") as fh:
        raw_bytes = read_bounded(fh, flp_parser._MAX_BYTES, file_size)
    if len(raw_bytes) > flp_parser._MAX_BYTES:
        raise ValueError(f"source project exceeds {flp_parser._MAX_BYTES} byte FLP inspection limit: {guarded}")

    inspected = flp_parser.inspect_flp(guarded)
    if not inspected.get("ok"):
        raise ValueError(f"Could not parse source project {guarded}: {inspected.get('error')}")

    beats_per_bar = float(flp_builder.derive_beats_per_bar(inspected, default=4.0))
    quarter_ppq = float(flp_builder.effective_quarter_ppq(raw_bytes))
    ppq_out = max(1, int(round(quarter_ppq)))
    ticks_per_bar = max(1.0, quarter_ppq * beats_per_bar)
    tempo_val = inspected.get("tempo")
    tempo = float(tempo_val) if isinstance(tempo_val, (int, float)) and not isinstance(tempo_val, bool) else 120.0

    channels_list = inspected.get("channels") or []
    ch_meta: dict[int, dict[str, Any]] = {int(c["index"]): c for c in channels_list if isinstance(c, dict) and "index" in c}
    inferred_roles = project_memory.infer_channel_roles(channels_list)

    patterns = [p for p in (inspected.get("patterns") or []) if isinstance(p, dict)]
    if pattern_index is not None:
        patterns = [p for p in patterns if int(p.get("index", -1)) == pattern_index]
        if not patterns:
            raise ValueError(f"Pattern {pattern_index} not found in source project {guarded.name}")

    # Gather (pattern, channel) note buckets with musicality scoring.
    candidates: list[dict[str, Any]] = []
    for pat in patterns:
        pat_idx = int(pat.get("index", 1))
        pat_name = pat.get("name")
        raw_notes = [n for n in (pat.get("notes") or []) if isinstance(n, dict) and not n.get("muted")]
        if not raw_notes:
            continue
        by_ch: dict[int, list[dict[str, Any]]] = {}
        for n in raw_notes:
            ch_i = int(n.get("channel", 0))
            if channel is not None and ch_i != channel:
                continue
            by_ch.setdefault(ch_i, []).append(n)

        for ch_i, ch_notes in by_ch.items():
            role_info = inferred_roles.get(str(ch_i)) or {}
            role = str(role_info.get("role") or "other")
            if role == "other" and pat_name:
                pat_role, _ = project_memory.infer_role(str(pat_name))
                if pat_role != "other":
                    role = pat_role
            ch_name = str((ch_meta.get(ch_i) or {}).get("name") or role_info.get("name") or f"Channel {ch_i}")
            is_drum = role in _FLP_DRUM_ROLES
            distinct_pcs = len({int(n.get("midi", 60)) % 12 for n in ch_notes})
            distinct_pitches = len({int(n.get("midi", 60)) for n in ch_notes})

            # Convert temporarily to estimate polyphony so rich chord beds beat single-note lines.
            norm_probe = [
                {
                    "midi": int(n.get("midi", 60)),
                    "time_bars": float(n.get("position_ticks", 0)) / ticks_per_bar,
                    "duration_bars": max(0.015625, float(max(1, int(n.get("length_ticks", 1)))) / ticks_per_bar),
                    "velocity": float(n.get("velocity", 0.8)),
                }
                for n in ch_notes[:256]
            ]
            avg_poly = _average_polyphony(norm_probe)
            if prefer_drums:
                score = (10.0 if is_drum else 0.0) + min(4.0, len(ch_notes) / 8.0) + 0.5 * distinct_pitches
            else:
                role_w = _FLP_HARMONIC_PRIORITY.get(role, 1.2)
                score = (
                    role_w * 3.0
                    + min(6.0, distinct_pcs * 1.1)
                    + min(5.0, avg_poly * 1.6)
                    + min(3.0, math.log1p(len(ch_notes)))
                )
            candidates.append({
                "pattern_index": pat_idx,
                "pattern_name": pat_name,
                "channel": ch_i,
                "channel_name": ch_name,
                "role": role,
                "is_drum": is_drum,
                "score": score,
                "raw_notes": ch_notes,
            })

    if not candidates:
        detail = []
        if pattern_index is not None:
            detail.append(f"pattern={pattern_index}")
        if channel is not None:
            detail.append(f"channel={channel}")
        suffix = f" ({', '.join(detail)})" if detail else ""
        raise ValueError(f"No playable notes found in source project {guarded.name}{suffix}")

    if channel is None and not prefer_drums:
        melodic_candidates = [c for c in candidates if not c["is_drum"]]
        pool = melodic_candidates if melodic_candidates else candidates
    else:
        pool = candidates

    chosen = max(pool, key=lambda c: (c["score"], len(c["raw_notes"]), -c["pattern_index"], -c["channel"]))

    # Also inspect all patterns for bass/808 anchor notes so multi-pattern `.flp` handoffs
    # preserve true minor/major tonic inference on short extended-chord sketches.
    all_patterns = [p for p in (inspected.get("patterns") or []) if isinstance(p, dict)]
    bass_buckets: list[dict[str, Any]] = []
    for pat in all_patterns:
        b_pat_idx = int(pat.get("index", 1))
        b_pat_name = pat.get("name")
        b_raw_notes = [n for n in (pat.get("notes") or []) if isinstance(n, dict) and not n.get("muted")]
        if not b_raw_notes:
            continue
        b_by_ch: dict[int, list[dict[str, Any]]] = {}
        for n in b_raw_notes:
            b_by_ch.setdefault(int(n.get("channel", 0)), []).append(n)
        for ch_i, ch_notes in b_by_ch.items():
            r_info = inferred_roles.get(str(ch_i)) or {}
            b_role = str(r_info.get("role") or "other")
            if b_role == "other" and b_pat_name:
                pr, _ = project_memory.infer_role(str(b_pat_name))
                if pr != "other":
                    b_role = pr
            if b_role in ("bass", "808"):
                ch_name = str((ch_meta.get(ch_i) or {}).get("name") or r_info.get("name") or f"Channel {ch_i}")
                non_slide = [n for n in ch_notes if not n.get("slide")]
                if non_slide:
                    bass_buckets.append({
                        "pattern_index": b_pat_idx,
                        "channel": ch_i,
                        "channel_name": ch_name,
                        "raw_notes": non_slide,
                    })

    bass_chosen = (
        max(bass_buckets, key=lambda b: (len(b["raw_notes"]), -b["pattern_index"], -b["channel"]))
        if bass_buckets
        else None
    )

    def _convert_raw_notes(raw_list: list[dict[str, Any]], default_ch: int, limit: int) -> tuple[list[dict[str, Any]], int, bool]:
        raw_sorted = sorted(
            raw_list,
            key=lambda n: (int(n.get("position_ticks", 0)), int(n.get("midi", 60)), 1 if n.get("slide") else 0),
        )
        total_cnt = len(raw_sorted)
        trunc = total_cnt > limit
        out_list: list[dict[str, Any]] = []
        for n in raw_sorted[:limit]:
            pos_t = max(0, int(n.get("position_ticks", 0)))
            len_t = max(1, int(n.get("length_ticks", 1)))
            t_bars = round(pos_t / ticks_per_bar, 5)
            l_bars = round(max(0.015625, len_t / ticks_per_bar), 5)
            vel = round(max(0.05, min(1.0, float(n.get("velocity", 0.8)))), 3)
            row: dict[str, Any] = {
                "midi": max(0, min(127, int(n.get("midi", 60)))),
                "time_bars": t_bars,
                "length_bars": l_bars,
                "duration_bars": l_bars,
                "velocity": vel,
                "channel": int(n.get("channel", default_ch)),
            }
            if n.get("slide"):
                row["slide"] = True
            if n.get("porta"):
                row["porta"] = True
            out_list.append(row)
        return out_list, total_cnt, trunc

    notes_out, total_source_notes, truncated = _convert_raw_notes(
        chosen["raw_notes"], chosen["channel"], max_notes,
    )
    bass_notes_out: list[dict[str, Any]] = []
    bass_root_pcs: list[int] = []
    if bass_chosen is not None:
        bass_notes_out, _btot, _btrunc = _convert_raw_notes(
            bass_chosen["raw_notes"], bass_chosen["channel"], min(max_notes, 512),
        )
        bass_root_pcs = list(dict.fromkeys(int(n["midi"]) % 12 for n in bass_notes_out))

    return {
        "ok": True,
        "path": str(guarded),
        "notes": notes_out,
        "bass_notes": bass_notes_out,
        "bass_channel": bass_chosen["channel"] if bass_chosen is not None else None,
        "bass_channel_name": bass_chosen["channel_name"] if bass_chosen is not None else None,
        "bass_root_pcs": bass_root_pcs,
        "note_count": len(notes_out),
        "total_source_notes": total_source_notes,
        "truncated": truncated,
        "beats_per_bar": beats_per_bar,
        "tempo": round(tempo, 3),
        "ppq": ppq_out,
        "pattern_index": chosen["pattern_index"],
        "pattern_name": chosen["pattern_name"],
        "channel": chosen["channel"],
        "channel_name": chosen["channel_name"],
        "role": chosen["role"],
    }
