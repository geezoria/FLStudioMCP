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
import random
from typing import Any

NOTE_NAMES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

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
    ("sus2", "sus2", (0, 2, 7)),
    ("sus4", "sus4", (0, 5, 7)),
    ("min9", "m9", (0, 3, 7, 10, 2)),
    ("maj9", "maj9", (0, 4, 7, 11, 2)),
)


def _extract_note_bar_coords(
    n: dict[str, Any],
    *,
    ppq: int = 96,
    beats_per_bar: float = 4.0,
) -> tuple[float, float]:
    """Resolve `(time_bars, duration_bars)` from bar, tick, or beat note keys."""
    ticks_per_bar = max(1.0, float(ppq) * float(beats_per_bar))
    if "time_bars" in n or "start_bar" in n:
        t = float(n.get("time_bars", n.get("start_bar", 0.0)))
    elif "position_ticks" in n:
        t = float(n["position_ticks"]) / ticks_per_bar
    elif "time" in n:
        t = float(n["time"]) / float(beats_per_bar)
    else:
        t = 0.0

    if "duration_bars" in n or "length_bars" in n:
        d = float(n.get("duration_bars", n.get("length_bars", 0.25)))
    elif "length_ticks" in n:
        d = float(n["length_ticks"]) / ticks_per_bar
    elif "duration" in n:
        d = float(n["duration"]) / float(beats_per_bar)
    else:
        d = 0.25
    return t, d


def normalize_notes(
    notes: list[dict[str, Any]],
    *,
    ppq: int = 96,
    beats_per_bar: float = 4.0,
    include_slides: bool = True,
) -> list[dict[str, Any]]:
    """Normalize heterogeneous Piano Roll / generator / FLP note dicts into canonical bar coordinates."""
    out: list[dict[str, Any]] = []
    for n in notes:
        if n.get("muted"):
            continue
        if not include_slides and n.get("slide"):
            continue
        midi = int(n["midi"])
        t, d = _extract_note_bar_coords(n, ppq=ppq, beats_per_bar=beats_per_bar)
        vel = float(n.get("velocity", 0.8))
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


def infer_key(notes: list[dict[str, Any]]) -> dict[str, Any]:
    """Infer musical key and scale from normalized notes using Krumhansl-Schmuckler profiles."""
    if not notes:
        return {"root": "C", "root_pc": 0, "scale": "minor", "confidence": 0.0, "candidates": []}

    hist = [0.0] * 12
    for n in notes:
        weight = max(0.05, n["duration_bars"]) * (0.5 + 0.5 * n["velocity"])
        hist[n["midi"] % 12] += weight

    scored: list[tuple[float, int, str]] = []
    for root in range(12):
        rotated = [hist[(root + i) % 12] for i in range(12)]
        scored.append((_pearson(rotated, _KS_MAJOR), root, "major"))
        scored.append((_pearson(rotated, _KS_MINOR), root, "minor"))
    scored.sort(key=lambda item: -item[0])
    best_r, best_pc, best_scale = scored[0]
    return {
        "root": NOTE_NAMES[best_pc],
        "root_pc": best_pc,
        "scale": best_scale,
        "confidence": round(max(0.0, min(1.0, (best_r + 1.0) / 2.0)), 3),
        "candidates": [
            {"key": f"{NOTE_NAMES[pc]} {sc}", "correlation": round(r, 3)}
            for r, pc, sc in scored[:3]
        ],
    }


def detect_bar_chords(notes: list[dict[str, Any]], num_bars: int, key_info: dict[str, Any]) -> list[dict[str, Any]]:
    """Recognize the most likely chord in each bar (0..num_bars-1)."""
    key_root = int(key_info.get("root_pc", 0))
    key_scale = str(key_info.get("scale", "minor"))
    key_pcs = {(key_root + iv) % 12 for iv in _SCALE_INTERVALS.get(key_scale, _SCALE_INTERVALS["minor"])}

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

        bass_pc = (lowest_midi % 12) if lowest_midi is not None else None
        best_score = -1e9
        best_row: dict[str, Any] | None = None
        for root in range(12):
            for qual, suf, intervals in _CHORD_TEMPLATES:
                chord_pcs = {(root + iv) % 12 for iv in intervals}
                in_w = sum(pc_weight[pc] for pc in chord_pcs)
                out_w = total_w - in_w
                # Reward chord coverage, penalize unplayed extensions and clashing out-of-chord notes.
                active_members = sum(1 for pc in chord_pcs if pc_weight[pc] > total_w * 0.05)
                coverage = active_members / len(chord_pcs)
                bass_bonus = 0.25 if bass_pc == root else 0.0
                diatonic_bonus = 0.12 if chord_pcs <= key_pcs else 0.0
                simplicity = 0.04 if len(intervals) == 3 else 0.0
                score = (in_w - 0.8 * out_w) / total_w + 0.45 * coverage + bass_bonus + diatonic_bonus + simplicity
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


def extract_groove(notes: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract 16-slot per-bar onset density, signed micro-timing offsets, and velocity accents."""
    slot_offsets: list[list[float]] = [[] for _ in range(16)]
    slot_vels: list[list[float]] = [[] for _ in range(16)]
    step = 1.0 / 16.0
    for n in notes:
        in_bar = n["time_bars"] % 1.0
        nearest = int(round(in_bar / step)) % 16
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
    odd_offs = [offsets_bars[i] for i in range(1, 16, 2) if slot_offsets[i]]
    mean_swing_bars = round(sum(odd_offs) / len(odd_offs), 5) if odd_offs else 0.0
    return {
        "steps_per_bar": 16,
        "active_slots": active_slots,
        "slot_counts": [len(v) for v in slot_offsets],
        "offsets_bars": offsets_bars,
        "velocities": velocities,
        "mean_odd_swing_bars": mean_swing_bars,
    }


def detect_melodic_gaps(notes: list[dict[str, Any]], num_bars: int) -> list[dict[str, float]]:
    """Find silent call-and-response windows (>= 0.25 bar) across `0..num_bars`."""
    if num_bars <= 0:
        return []
    step = 0.125  # 8th-note grid
    total_steps = num_bars * 8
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
            if length >= 0.25:
                gaps.append({"start_bar": round(run_start * step, 4), "length_bars": round(length, 4)})
            run_start = None
    if run_start is not None:
        length = (total_steps - run_start) * step
        if length >= 0.25:
            gaps.append({"start_bar": round(run_start * step, 4), "length_bars": round(length, 4)})
    return gaps


def analyze_musical_context(
    notes: list[dict[str, Any]],
    *,
    bars: int | None = None,
    ppq: int = 96,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Analyze existing Piano Roll notes into key, bar chords, melodic gaps, pitch range, and groove."""
    norm = normalize_notes(notes, ppq=ppq, beats_per_bar=beats_per_bar, include_slides=False)
    max_end = max((n["time_bars"] + n["duration_bars"] for n in norm), default=4.0)
    if bars is not None:
        if isinstance(bars, bool) or int(bars) < 1 or int(bars) > 512:
            raise ValueError("bars must be between 1 and 512")
        num_bars = int(bars)
    else:
        num_bars = max(1, min(512, int(math.ceil(max_end))))
    key_info = infer_key(norm)
    chords = detect_bar_chords(norm, num_bars, key_info)
    groove = extract_groove(norm)
    gaps = detect_melodic_gaps(norm, num_bars)
    pitches = [n["midi"] for n in norm]
    return {
        "ok": True,
        "note_count": len(norm),
        "bars": num_bars,
        "beats_per_bar": beats_per_bar,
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
    bars: int | None = None,
    include_slides: bool = True,
    density: float = 0.65,
    seed: int = 42,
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
    key_info = context.get("key") or {"root_pc": 0, "scale": "minor"}
    root_pc = int(key_info.get("root_pc", 0))
    scale_name = str(key_info.get("scale", "minor"))
    scale_pcs = {(root_pc + iv) % 12 for iv in _SCALE_INTERVALS.get(scale_name, _SCALE_INTERVALS["minor"])}
    groove = context.get("groove") or {}
    offsets = groove.get("offsets_bars") or [0.0] * 16

    def _chord_for_bar(b: int) -> dict[str, Any]:
        return chords[b % len(chords)]

    def _nudge(t_bar: float) -> float:
        slot = int(round((t_bar % 1.0) * 16.0)) % 16
        return max(0.0, round(t_bar + offsets[slot] * 0.5, 5))

    generated: list[dict[str, Any]] = []

    if role == "bass_locked":
        norm_kicks = normalize_notes(kick_notes or [])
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
            # Default punchy syncopated bass rhythm locked to bar downbeats + anticipation.
            hit_times = []
            for b in range(num_bars):
                hit_times.extend([b + 0.0, b + 0.375, b + 0.625, b + 0.875])

        hit_times = sorted({round(t, 4) for t in hit_times if 0.0 <= t < num_bars})
        for idx, t in enumerate(hit_times):
            bar_i = int(t)
            ch = _chord_for_bar(bar_i)
            # Place root cleanly in sub/bass sweet spot (E1=28 .. D#2=39).
            bass_midi = 24 + int(ch["root_pc"])
            if bass_midi < 28:
                bass_midi += 12
            next_t = hit_times[idx + 1] if idx + 1 < len(hit_times) else float(num_bars)
            want_slide = (
                include_slides
                and (idx + 1 == len(hit_times) or int(next_t) > bar_i)
                and (next_t - t) >= 0.25
            )
            # Extend carrier to cover the slide window so FL Studio's native slide note actually glides!
            carrier_dur = (
                max(0.25, (next_t - t) * 0.98)
                if want_slide
                else max(0.09375, min(0.75, (next_t - t) * 0.92))
            )
            vel = 0.92 if (t % 1.0) < 0.05 else round(rng.uniform(0.76, 0.88), 3)
            carrier_start = _nudge(t)
            carrier_end = carrier_start + carrier_dur
            generated.append({
                "midi": bass_midi,
                "time_bars": carrier_start,
                "duration_bars": round(carrier_dur, 4),
                "velocity": vel,
            })
            # Place FL Studio native slide strictly inside [carrier_start, carrier_end] so it overlaps the carrier.
            if want_slide:
                next_ch = _chord_for_bar((bar_i + 1) % num_bars)
                slide_target = bass_midi + 12 if next_ch["root_pc"] == ch["root_pc"] else bass_midi + 7
                slide_start = max(carrier_start + 0.0625, carrier_end - 0.125)
                if slide_start < carrier_end - 0.03:
                    generated.append({
                        "midi": min(60, slide_target),
                        "time_bars": round(slide_start, 5),
                        "duration_bars": round(carrier_end - slide_start, 4),
                        "velocity": 0.82,
                        "slide": True,
                    })

    elif role == "countermelody":
        med = (context.get("pitch_range") or {}).get("median_midi")
        # Sit comfortably in a complementary octave band (avoid colliding with lead median).
        center = 72 if (med is None or med < 66) else 60
        raw_gaps = context.get("melodic_gaps") or []
        ctx_bars = max(1, int(context.get("bars") or 4))
        if not raw_gaps:
            gaps = [{"start_bar": b + 0.5, "length_bars": 0.5} for b in range(num_bars)]
        else:
            # Tile/wrap context melodic gaps when requested `num_bars` exceeds analyzed `ctx_bars`.
            gaps = []
            for rep in range((num_bars + ctx_bars - 1) // ctx_bars):
                bar_off = rep * ctx_bars
                for g in raw_gaps:
                    s = float(g["start_bar"]) + bar_off
                    if s < num_bars:
                        gaps.append({"start_bar": s, "length_bars": float(g["length_bars"])})

        prev_midi = _nearest_scale_midi(center, scale_pcs)
        for gap in gaps:
            g0 = float(gap["start_bar"])
            glen = float(gap["length_bars"])
            if g0 >= num_bars:
                continue
            cursor = g0
            end = min(float(num_bars), g0 + glen)
            while cursor < end - 0.06:
                bar_i = int(cursor)
                ch = _chord_for_bar(bar_i)
                chord_pcs = set(ch["pcs"])
                step_dur = rng.choice([0.125, 0.125, 0.25]) if density >= 0.5 else rng.choice([0.25, 0.375])
                step_dur = min(step_dur, end - cursor)
                on_strong = abs((cursor % 0.25)) < 0.02
                target_pcs = chord_pcs if on_strong else scale_pcs
                # Prefer smooth voice leading within +/- 5 semitones around prev_midi & center.
                cands = [
                    m for m in range(max(48, center - 9), min(92, center + 10))
                    if (m % 12) in target_pcs
                ]
                if not cands:
                    cands = [prev_midi]
                cands.sort(key=lambda m: (abs(m - prev_midi) + 0.25 * abs(m - center), rng.random()))
                pick = cands[0] if len(cands) == 1 else rng.choice(cands[: min(3, len(cands))])
                generated.append({
                    "midi": pick,
                    "time_bars": _nudge(cursor),
                    "duration_bars": round(step_dur * 0.9, 4),
                    "velocity": round(rng.uniform(0.62, 0.78), 3),
                })
                prev_midi = pick
                cursor += step_dur

    elif role == "harmony_pad":
        prev_voicing: list[int] | None = None
        for b in range(num_bars):
            ch = _chord_for_bar(b)
            pcs = list(ch["pcs"])[:4]
            if not pcs:
                continue
            # Generate candidate closed voicings centered near MIDI 60..72 and pick minimum movement.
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
        src_drums = normalize_notes(drum_notes or [])
        if not src_drums:
            raise ValueError("role='drum_variation' requires existing drum notes (from source channel or `drum_notes`)")
        src_bars = max(1, int(math.ceil(max(n["time_bars"] + 0.01 for n in src_drums))))
        # Identify snare & hat MIDI numbers present in source drums (fallback GM 38 / 42).
        pitches = sorted({n["midi"] for n in src_drums})
        snare_midi = 38 if 38 in pitches else (40 if 40 in pitches else (pitches[1] if len(pitches) > 1 else pitches[0]))
        hat_midi = 42 if 42 in pitches else (44 if 44 in pitches else pitches[-1])

        for b in range(num_bars):
            src_b = b % src_bars
            is_turnaround = (b + 1) % 4 == 0
            has_hat_roll = (b + 1) % 2 == 0 and len(pitches) > 1
            for n in src_drums:
                if src_b <= n["time_bars"] < src_b + 1.0:
                    local_t = n["time_bars"] - src_b
                    # Leave last beat open on turnaround bars for transition fill.
                    if is_turnaround and local_t >= 0.75 and n["midi"] != hat_midi:
                        continue
                    # Avoid duplicating hats inside the 32nd-note roll window.
                    if has_hat_roll and n["midi"] == hat_midi and local_t >= 0.87:
                        continue
                    vel_jitter = rng.uniform(-0.06, 0.06)
                    generated.append({
                        "midi": n["midi"],
                        "time_bars": round(b + local_t, 5),
                        "duration_bars": n["duration_bars"],
                        "velocity": round(max(0.2, min(1.0, n["velocity"] + vel_jitter)), 3),
                    })
            # Ghost snare on beat 2.75 for groove pocket (only when distinct snare pitch exists).
            if b % 2 == 1 and len(pitches) > 1:
                generated.append({
                    "midi": snare_midi,
                    "time_bars": round(b + 0.4375, 5),
                    "duration_bars": 0.0625,
                    "velocity": round(rng.uniform(0.28, 0.42), 3),
                })
            # 32nd-note hi-hat roll at end of even bars.
            if has_hat_roll:
                for sub in range(4):
                    generated.append({
                        "midi": hat_midi,
                        "time_bars": round(b + 0.875 + sub * 0.03125, 5),
                        "duration_bars": 0.03125,
                        "velocity": round(0.45 + sub * 0.12, 3),
                    })
            # Bar-4 / Bar-8 snare crescendo transition fill.
            if is_turnaround:
                for step_i, sub_off in enumerate((0.75, 0.8125, 0.875, 0.9375)):
                    generated.append({
                        "midi": snare_midi,
                        "time_bars": round(b + sub_off, 5),
                        "duration_bars": 0.0625,
                        "velocity": round(0.55 + step_i * 0.13, 3),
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
    """Extract 16-slot micro-timing + velocity groove from `source_notes` and apply it to `target_notes`.

    Preserves muted notes and native per-note FL fields (`pan`, `release`, `fcut`, `fres`, `pitchofs`)
    in place, blending unmuted note timestamps cleanly toward `grid_pos + offset` to avoid double-swinging.
    """
    if not 0.0 <= timing_strength <= 1.5:
        raise ValueError("timing_strength must be between 0.0 and 1.5")
    if not 0.0 <= velocity_strength <= 1.0:
        raise ValueError("velocity_strength must be between 0.0 and 1.0")
    src = normalize_notes(source_notes, ppq=ppq, beats_per_bar=beats_per_bar, include_slides=False)
    groove = extract_groove(src)
    offsets = groove["offsets_bars"]
    vels = groove["velocities"]
    step = 1.0 / 16.0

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
        slot = slot_pos % 16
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

    transformed.sort(key=lambda item: (float(item.get("time_bars", 0.0)), int(item.get("midi", 0))))
    return {
        "ok": True,
        "groove": groove,
        "timing_strength": timing_strength,
        "velocity_strength": velocity_strength,
        "note_count": len(transformed),
        "modified_count": nudged_count,
        "notes": transformed,
    }
