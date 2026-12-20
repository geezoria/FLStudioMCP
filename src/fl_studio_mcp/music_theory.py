"""Harmony & Voicing 2.0 — pure-Python music theory, chord parsing, extended voicings & voice leading.

Provides a single source of truth for scales, extended/altered/quartal/slash chord parsing,
voicing construction (`close`, `open`, `drop2`, `neo_soul`, `jazz`, `film`, `quartal`), and
smooth common-tone-preserving voice leading with independent slash-chord bass lines.

Pure Python standard library only. Never imports heavy audio/DSP libraries and never prints to stdout.
"""

from __future__ import annotations

import itertools
import re
from typing import Any

NOTE_NAMES: list[str] = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

PITCH_CLASS_MAP: dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "E#": 5, "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11, "B#": 0,
}

SCALES: dict[str, list[int]] = {
    "major":             [0, 2, 4, 5, 7, 9, 11],
    "minor":             [0, 2, 3, 5, 7, 8, 10],
    "harmonic_minor":    [0, 2, 3, 5, 7, 8, 11],
    "melodic_minor":     [0, 2, 3, 5, 7, 9, 11],
    "dorian":            [0, 2, 3, 5, 7, 9, 10],
    "phrygian":          [0, 1, 3, 5, 7, 8, 10],
    "phrygian_dominant": [0, 1, 4, 5, 7, 8, 10],
    "lydian":            [0, 2, 4, 6, 7, 9, 11],
    "mixolydian":        [0, 2, 4, 5, 7, 9, 10],
    "locrian":           [0, 1, 3, 5, 6, 8, 10],
    "pentatonic":        [0, 2, 4, 7, 9],
    "minor_pent":        [0, 3, 5, 7, 10],
    "blues":             [0, 3, 5, 6, 7, 10],
    "chromatic":         list(range(12)),
}

# Canonical chord quality -> semitone intervals from root
CHORDS: dict[str, list[int]] = {
    "maj":     [0, 4, 7],
    "min":     [0, 3, 7],
    "dim":     [0, 3, 6],
    "dim7":    [0, 3, 6, 9],
    "m7b5":    [0, 3, 6, 10],
    "aug":     [0, 4, 8],
    "sus2":    [0, 2, 7],
    "sus4":    [0, 5, 7],
    "7sus4":   [0, 5, 7, 10],
    "9sus4":   [0, 5, 7, 10, 14],
    "maj7":    [0, 4, 7, 11],
    "min7":    [0, 3, 7, 10],
    "mMaj7":   [0, 3, 7, 11],
    "7":       [0, 4, 7, 10],
    "7alt":    [0, 4, 8, 10, 13],
    "7b9":     [0, 4, 7, 10, 13],
    "7#9":     [0, 4, 7, 10, 15],
    "7#11":    [0, 4, 7, 10, 18],
    "9#11":    [0, 4, 7, 10, 14, 18],
    "7b9#11":  [0, 4, 7, 10, 13, 18],
    "7#9#11":  [0, 4, 7, 10, 15, 18],
    "7#5":     [0, 4, 8, 10],
    "7b5":     [0, 4, 6, 10],
    "7b13":    [0, 4, 7, 10, 20],
    "9":       [0, 4, 7, 10, 14],
    "min9":    [0, 3, 7, 10, 14],
    "maj9":    [0, 4, 7, 11, 14],
    "add9":    [0, 4, 7, 14],
    "madd9":   [0, 3, 7, 14],
    "6":       [0, 4, 7, 9],
    "min6":    [0, 3, 7, 9],
    "69":      [0, 4, 7, 9, 14],
    "min69":   [0, 3, 7, 9, 14],
    "11":      [0, 7, 10, 14, 17],
    "min11":   [0, 3, 7, 10, 14, 17],
    "maj11":   [0, 4, 7, 11, 14, 17],
    "13":      [0, 4, 7, 10, 14, 21],
    "13b9":    [0, 4, 10, 13, 21],
    "min13":   [0, 3, 7, 10, 14, 21],
    "maj13":   [0, 4, 7, 11, 14, 21],
    "maj7#11": [0, 4, 7, 11, 18],
    "quartal": [0, 5, 10, 15],
    "quartal3": [0, 5, 10],
    "5":       [0, 7],
}

CHORD_QUALITY_ALIASES: dict[str, str] = {
    "": "maj", "maj": "maj", "major": "maj", "M": "maj", "Δ": "maj",
    "m": "min", "min": "min", "minor": "min", "-": "min",
    "dim": "dim", "diminished": "dim", "°": "dim", "o": "dim",
    "dim7": "dim7", "°7": "dim7", "o7": "dim7",
    "m7b5": "m7b5", "min7b5": "m7b5", "ø": "m7b5", "ø7": "m7b5", "-7b5": "m7b5",
    "aug": "aug", "augmented": "aug", "+": "aug",
    "sus2": "sus2", "2": "sus2",
    "sus4": "sus4", "sus": "sus4",
    "7sus4": "7sus4", "7sus": "7sus4",
    "9sus4": "9sus4", "9sus": "9sus4",
    "maj7": "maj7", "major7": "maj7", "M7": "maj7", "Δ7": "maj7",
    "m7": "min7", "min7": "min7", "minor7": "min7", "-7": "min7",
    "mMaj7": "mMaj7", "mmaj7": "mMaj7", "minmaj7": "mMaj7", "minMaj7": "mMaj7",
    "mM7": "mMaj7", "-maj7": "mMaj7", "mΔ7": "mMaj7",
    "7": "7", "dom7": "7", "dominant7": "7",
    "7alt": "7alt", "alt": "7alt", "7#9b13": "7alt", "7b9#5": "7alt",
    "7b9": "7b9", "7#9": "7#9",
    "7#11": "7#11", "dom7#11": "7#11", "lyd7": "7#11", "7+11": "7#11",
    "9#11": "9#11", "dom9#11": "9#11",
    "7b9#11": "7b9#11", "7#9#11": "7#9#11",
    "7#5": "7#5", "aug7": "7#5", "+7": "7#5",
    "7b5": "7b5",
    "7b13": "7b13",
    "9": "9", "dom9": "9",
    "m9": "min9", "min9": "min9", "minor9": "min9", "-9": "min9",
    "maj9": "maj9", "major9": "maj9", "M9": "maj9", "Δ9": "maj9",
    "add9": "add9", "add2": "add9",
    "madd9": "madd9", "minadd9": "madd9", "m(add9)": "madd9",
    "6": "6", "maj6": "6",
    "m6": "min6", "min6": "min6", "-6": "min6",
    "69": "69", "6/9": "69", "maj69": "69", "maj6/9": "69",
    "m69": "min69", "m6/9": "min69", "min69": "min69", "min6/9": "min69",
    "11": "11", "dom11": "11",
    "m11": "min11", "min11": "min11", "-11": "min11",
    "maj11": "maj11", "M11": "maj11", "Δ11": "maj11",
    "13": "13", "dom13": "13",
    "13b9": "13b9", "7b9add13": "13b9",
    "m13": "min13", "min13": "min13", "-13": "min13",
    "maj13": "maj13", "M13": "maj13", "Δ13": "maj13",
    "maj7#11": "maj7#11", "M7#11": "maj7#11", "Δ7#11": "maj7#11",
    "quartal": "quartal", "q4": "quartal", "4th": "quartal", "4ths": "quartal",
    "quartal3": "quartal3",
    "5": "5",
}

# Roman-numeral & genre progressions in a diatonic scale (0-indexed scale-degree + chord quality)
COMMON_PROGRESSIONS: dict[str, list[tuple[int, str]]] = {
    "I-V-vi-IV":       [(0, "maj"), (4, "maj"), (5, "min"), (3, "maj")],
    "vi-IV-I-V":       [(5, "min"), (3, "maj"), (0, "maj"), (4, "maj")],
    "ii-V-I":          [(1, "min7"), (4, "7"),  (0, "maj7")],
    "I-vi-IV-V":       [(0, "maj"), (5, "min"), (3, "maj"), (4, "maj")],
    "I-IV-V":          [(0, "maj"), (3, "maj"), (4, "maj")],
    "i-VI-III-VII":    [(0, "min"), (5, "maj"), (2, "maj"), (6, "maj")],
    "i-iv-v":          [(0, "min"), (3, "min"), (4, "min")],
    "i-VII-VI-V":      [(0, "min"), (6, "maj"), (5, "maj"), (4, "maj")],
    "12-bar-blues":    [(0, "7")] * 4 + [(3, "7")] * 2 + [(0, "7")] * 2 + [(4, "7"), (3, "7"), (0, "7"), (4, "7")],
    # Dark trap, UK drill, and modern R&B / Pop progressions
    "i-VI":            [(0, "min"), (5, "maj")],
    "i-bII":           [(0, "min"), (1, "maj")],
    "i-VI-i-V":        [(0, "min"), (5, "maj"), (0, "min"), (4, "maj")],
    "i-iv-bVI-V":      [(0, "min"), (3, "min"), (5, "maj"), (4, "maj")],
    "i-bVII-bVI-V":    [(0, "min"), (6, "maj"), (5, "maj"), (4, "maj")],
    "i9-VI7-iv9-V7":   [(0, "min9"), (5, "maj7"), (3, "min9"), (4, "7")],
    "i-bVI-bIII-bVII": [(0, "min"), (5, "maj"), (2, "maj"), (6, "maj")],
    "i7-iv7-bVI7-V7":  [(0, "min7"), (3, "min7"), (5, "maj7"), (4, "7")],
    # Wave MP6-2 modern production genre progressions
    "amapiano":        [(0, "min9"), (5, "maj9"), (3, "min9"), (4, "7sus4")],
    "afrobeats":       [(0, "min7"), (5, "maj7"), (2, "maj7"), (6, "7")],
    "uk_garage":       [(0, "min9"), (3, "min9"), (5, "maj9"), (4, "min7")],
    "melodic_techno":  [(0, "min9"), (5, "maj7"), (6, "add9"), (0, "sus2")],
    "rnb_neosoul":     [(0, "min9"), (3, "min11"), (6, "13"), (2, "maj9")],
    "phonk":           [(0, "min"), (1, "maj7"), (0, "min"), (5, "maj")],
}
PROGRESSIONS = COMMON_PROGRESSIONS

_MAJOR_DEGREES = (0, 2, 4, 5, 7, 9, 11)
_ROMAN_NUMERALS: dict[str, int] = {
    "i": 0, "ii": 1, "iii": 2, "iv": 3, "v": 4, "vi": 5, "vii": 6,
}
_ROMAN_TOKEN_RE = re.compile(
    r"^([b#♭♯]?)([IiVv]+)([^/\s]*)(?:/([b#♭♯]?)([IiVv]+))?$"
)
_CHORD_SYMBOL_RE = re.compile(
    r"^([A-Ga-g])([#b♯♭]?)((?:[^/\s]|/9)*)(?:/([A-Ga-g])([#b♯♭]?))?$"
)

VOICING_STYLES: tuple[str, ...] = (
    "standard", "close", "open", "drop2", "neo_soul", "jazz", "film", "cinematic", "quartal",
)


def midi_to_name(midi: int) -> str:
    """Convert MIDI integer (0..127) to scientific pitch name (60 -> 'C4')."""
    m = max(0, min(127, int(midi)))
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def parse_root(root: str) -> int:
    """Convert scientific pitch root with octave (e.g. 'C4', 'F#3', 'Bb2') to MIDI integer."""
    if not isinstance(root, str) or not root.strip():
        raise ValueError(f"bad root note: {root!r}; include a note name and octave like 'C4' or 'F#3'")
    raw = root.strip().replace("♯", "#").replace("♭", "b")
    m = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d+)?", raw)
    if not m:
        raise ValueError(f"bad root note: {root!r}; include a note name and octave like 'C4' or 'F#3'")
    letter, acc, octave_str = m.group(1).upper(), m.group(2), m.group(3)
    if octave_str is None:
        example = f"{letter}{acc}4"
        raise ValueError(
            f"Root note {root!r} is missing an octave. Include an octave like '{example}' "
            "(e.g. 'C4' = MIDI 60, 'C2' = bass)."
        )
    note_key = letter + acc
    if note_key not in PITCH_CLASS_MAP:
        raise ValueError(f"bad root note: {root!r}")
    octave = int(octave_str)
    if not (-10 <= octave <= 20):
        raise ValueError(f"bad root note octave: {root!r}")
    return PITCH_CLASS_MAP[note_key] + 12 * (octave + 1)


def lookup_scale(scale: str) -> list[int]:
    if not isinstance(scale, str) or scale not in SCALES:
        raise ValueError(f"unknown scale: {scale!r}; valid scales: {', '.join(SCALES)}")
    return SCALES[scale]


def normalize_quality(raw_qual: str, *, default_minor: bool = False) -> str:
    """Resolve a chord quality string or alias into a canonical key in `CHORDS`."""
    cleaned = raw_qual.strip().replace("(", "").replace(")", "").replace("♯", "#").replace("♭", "b")
    cleaned = re.sub(r"\s+", "", cleaned)
    if cleaned == "":
        return "min" if default_minor else "maj"
    if cleaned in CHORDS:
        return cleaned
    if cleaned in CHORD_QUALITY_ALIASES:
        return CHORD_QUALITY_ALIASES[cleaned]
    lower = cleaned.lower()
    if lower in CHORDS:
        return lower
    if lower in CHORD_QUALITY_ALIASES:
        return CHORD_QUALITY_ALIASES[lower]
    raise ValueError(f"unknown chord quality: {raw_qual!r}; valid qualities: {', '.join(CHORDS)}")


def lookup_chord(quality: str) -> list[int]:
    if not isinstance(quality, str) or not quality.strip():
        raise ValueError(f"unknown chord quality: {quality!r}; valid qualities: {', '.join(CHORDS)}")
    canon = normalize_quality(quality)
    return CHORDS[canon][:]


def parse_chord(
    symbol: str,
    *,
    root_octave: int = 4,
    reference_midi: int | None = None,
) -> dict[str, Any]:
    """Parse a chord symbol including slash bass & extended/altered/quartal qualities.

    Supports:
    - Slash chords: `C/G`, `Dm7/F`, `Fmaj7/A`, `Am9/E`, `G13/B`, `C6/9/G`, `D/F#`
    - Extended & altered: `add9`, `sus2`, `sus4`, `7sus4`, `m9`, `maj9`, `9`, `m11`, `11`,
      `maj13`, `13`, `m13`, `7#9`, `7b9`, `7#11`, `6/9`, `quartal`, `7alt`, `m7b5`, `dim7`, etc.
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"could not parse chord token: {symbol!r}")
    tok = symbol.strip()
    # Allow space before 'quartal' (e.g. 'D quartal' or 'D quartal/G') without breaking slash parsing.
    tok_compact = re.sub(r"\s+(quartal\d*)", r"\1", tok, flags=re.IGNORECASE)
    tok_compact = re.sub(r"\s*/\s*", "/", tok_compact)
    m = _CHORD_SYMBOL_RE.match(tok_compact)
    if not m:
        raise ValueError(f"could not parse chord token: {symbol!r}")
    letter, acc, qual_raw, bass_letter, bass_acc = m.groups()
    acc_norm = acc.replace("♯", "#").replace("♭", "b")
    note_key = letter.upper() + acc_norm
    if note_key not in PITCH_CLASS_MAP:
        raise ValueError(f"bad chord root in {symbol!r}")
    root_pc = PITCH_CLASS_MAP[note_key]

    if bass_letter:
        b_acc = (bass_acc or "").replace("♯", "#").replace("♭", "b")
        bass_key = bass_letter.upper() + b_acc
        if bass_key not in PITCH_CLASS_MAP:
            raise ValueError(f"bad slash bass in {symbol!r}")
        bass_pc = PITCH_CLASS_MAP[bass_key]
    else:
        bass_pc = root_pc

    quality = normalize_quality(qual_raw, default_minor=False)
    if reference_midi is not None:
        base_oct = (int(reference_midi) // 12) * 12
        chord_root = base_oct + root_pc
        if chord_root - reference_midi > 6:
            chord_root -= 12
        elif reference_midi - chord_root > 6:
            chord_root += 12
    else:
        chord_root = 12 * (int(root_octave) + 1) + root_pc

    return {
        "symbol": tok,
        "root": NOTE_NAMES[root_pc],
        "root_pc": root_pc,
        "root_midi": max(0, min(127, chord_root)),
        "bass": NOTE_NAMES[bass_pc],
        "bass_pc": bass_pc,
        "is_slash": bass_pc != root_pc,
        "quality": quality,
        "intervals": CHORDS[quality][:],
    }


def _place_bass_below(bass_pc: int, upper_lowest: int, *, bass_octave: int | None = None) -> int:
    """Place `bass_pc` cleanly in the bass register strictly below `upper_lowest`."""
    if bass_octave is not None:
        cand = 12 * (int(bass_octave) + 1) + bass_pc
        while cand >= upper_lowest and cand >= 12:
            cand -= 12
        return max(0, min(127, cand))
    # Place bass in the left-hand bass register (<= G3 / MIDI 55 when upper structure is in mid/treble)
    # with at least 3 semitones clearance below `upper_lowest`.
    if upper_lowest >= 58:
        target_hi = min(upper_lowest - 3, 55)
    elif upper_lowest >= 27:
        target_hi = upper_lowest - 3
    else:
        target_hi = upper_lowest - 1
    cand = (target_hi // 12) * 12 + bass_pc
    while cand > target_hi:
        cand -= 12
    if cand < 24 and cand + 12 < upper_lowest:
        cand += 12
    return max(0, min(127, cand))


def _voicing_clash_penalty(
    notes: list[int],
    *,
    root_pc: int,
    intervals: list[int] | tuple[int, ...] = (),
) -> float:
    """Penalize semitone rubs across the full voicing register and inverted #9/M3 or 13/b7 clashes."""
    if len(notes) < 2:
        return 0.0
    pen = 0.0
    for a, b in zip(notes, notes[1:]):
        if (b - a) == 1:
            pen += 6.5 if a < 55 else 5.0

    iv_set = set(intervals)
    # 7#9 / 7#9#11: #9 (+15 -> pc +3) must sit strictly above M3 (+4), never below as A#3-B3.
    if 4 in iv_set and 15 in iv_set:
        m3_pc = (root_pc + 4) % 12
        s9_pc = (root_pc + 3) % 12
        m3_notes = [m for m in notes if (m % 12) == m3_pc]
        s9_notes = [m for m in notes if (m % 12) == s9_pc]
        if m3_notes and s9_notes and min(s9_notes) < max(m3_notes):
            pen += 14.0

    # 13 / min13 / 13b9: 13th (+21 -> pc +9) must sit strictly above b7 (+10), never rubbing D4-Eb4.
    if 10 in iv_set and 21 in iv_set:
        b7_pc = (root_pc + 10) % 12
        t13_pc = (root_pc + 9) % 12
        b7_notes = [m for m in notes if (m % 12) == b7_pc]
        t13_notes = [m for m in notes if (m % 12) == t13_pc]
        if b7_notes and t13_notes and min(t13_notes) < max(b7_notes):
            rub_below = any((b7 - t13) == 1 for b7 in b7_notes for t13 in t13_notes)
            pen += 14.0 if rub_below else 6.0
    return pen


def _build_quartal_voicing(
    upper: list[int],
    *,
    root_pc: int | None = None,
    intervals: list[int] | tuple[int, ...] = (),
) -> list[int]:
    """Arrange `upper` chord tones into a chord-faithful, clash-free quartal/fourth-heavy voicing."""
    if len(upper) <= 1:
        return list(upper)
    anchor = upper[0]
    unique_pcs = list(dict.fromkeys(m % 12 for m in upper))
    # Pure quartal pitch-class sets (already stacked P4s) stay exact 0, +5, +10, (+15).
    if len(unique_pcs) >= 3 and all(
        ((unique_pcs[i + 1] - unique_pcs[i]) % 12) == 5 for i in range(len(unique_pcs) - 1)
    ):
        return [min(108, anchor + 5 * i) for i in range(len(unique_pcs))]

    anchor_pc = anchor % 12
    eff_root_pc = anchor_pc if root_pc is None else int(root_pc) % 12
    rest_pcs = [pc for pc in unique_pcs if pc != anchor_pc]
    if not rest_pcs:
        return [anchor]

    iv_scores = {5: 0.0, 6: 0.6, 7: 0.8, 4: 1.4, 8: 2.0, 3: 2.2, 9: 2.8, 2: 4.5, 10: 4.5, 11: 5.5, 1: 12.0}
    best_voicing: list[int] | None = None
    best_cost = 1e9
    if len(rest_pcs) <= 6:
        for perm in itertools.permutations(rest_pcs):
            cur = [anchor]
            valid = True
            for pc in perm:
                delta = (pc - cur[-1]) % 12
                if delta == 0:
                    delta = 12
                elif delta <= 2:
                    delta += 12
                nxt = cur[-1] + delta
                if nxt > 108:
                    valid = False
                    break
                cur.append(nxt)
            if not valid:
                continue
            diffs = [b - a for a, b in zip(cur, cur[1:])]
            cost = (
                sum(iv_scores.get(d, 5.0 + 0.4 * max(0, d - 12)) for d in diffs)
                + 0.08 * (cur[-1] - cur[0])
                + _voicing_clash_penalty(cur, root_pc=eff_root_pc, intervals=intervals)
            )
            if cost < best_cost:
                best_cost = cost
                best_voicing = cur
    if best_voicing is not None:
        return best_voicing

    cur = [anchor]
    for pc in rest_pcs:
        delta = (pc - cur[-1]) % 12
        if delta <= 2:
            delta += 12
        cur.append(min(108, cur[-1] + delta))
    return sorted(set(cur))


def _apply_voicing_transform(
    notes: list[int],
    voicing: str,
    *,
    root_pc: int,
    bass_pc: int,
    intervals: list[int] | tuple[int, ...] = (),
) -> list[int]:
    """Shape an ascending MIDI note list according to a voicing style while preserving bass pitch class."""
    v = str(voicing or "close").strip().lower().replace("-", "_").replace(" ", "_")
    if v in ("close", "standard") or len(notes) < 2:
        return sorted(set(notes))

    # Separate explicit slash bass if present so transformations operate cleanly on the upper structure.
    has_slash = bass_pc != root_pc
    bass_note = notes[0]
    upper = list(notes[1:]) if has_slash else list(notes)

    if v == "drop2":
        if len(upper) >= 4:
            drop_val = upper.pop(-2) - 12
            if has_slash and drop_val <= bass_note:
                bass_note = max(24, bass_note - 12)
            upper.append(max(0, drop_val))
            upper.sort()
        elif len(upper) == 3:
            drop_val = upper.pop(1) - 12
            if has_slash and drop_val <= bass_note:
                bass_note = max(24, bass_note - 12)
            upper.append(max(0, drop_val))
            upper.sort()
    elif v in ("open", "film", "cinematic"):
        # Wide cinematic spread: anchor bass 1 octave lower and lift an inner voice without creating
        # top/middle semitone rubs (e.g. Am9/E B5-C6 or G7#9 A#5-B5).
        if has_slash:
            bass_note = max(28, bass_note - 12) if bass_note >= 44 else bass_note
            if len(upper) >= 3:
                best_u: list[int] | None = None
                best_score = 1e9
                for idx_l in range(1, max(2, len(upper) - 1)):
                    cand_u = list(upper)
                    cand_u[idx_l] = min(108, cand_u[idx_l] + 12)
                    cand_u = sorted(set(cand_u))
                    if len(cand_u) != len(upper):
                        continue
                    pen = _voicing_clash_penalty([bass_note, *cand_u], root_pc=root_pc, intervals=intervals)
                    sc = pen + 0.05 * idx_l + 0.01 * (cand_u[-1] - cand_u[0])
                    if sc < best_score:
                        best_score = sc
                        best_u = cand_u
                if best_u is not None:
                    upper = best_u
        else:
            anchor = max(28, upper[0] - 12) if upper[0] >= 44 else upper[0]
            rest = list(upper[1:])
            if len(rest) >= 2:
                best_u = None
                best_score = 1e9
                for idx_l in range(0, max(1, len(rest) - 1)):
                    cand_r = list(rest)
                    cand_r[idx_l] = min(108, cand_r[idx_l] + 12)
                    cand_u = sorted({anchor, *cand_r})
                    if len(cand_u) != len(upper):
                        continue
                    pen = _voicing_clash_penalty(cand_u, root_pc=root_pc, intervals=intervals)
                    sc = pen + 0.05 * idx_l + 0.01 * (cand_u[-1] - cand_u[0])
                    if sc < best_score:
                        best_score = sc
                        best_u = cand_u
                upper = best_u if best_u is not None else sorted({anchor, *rest})
            else:
                upper = sorted({anchor, *rest})
    elif v in ("neo_soul", "jazz"):
        # Lush extended shell + clean upper voicing (drop redundant 5th on 6-note chords, avoid semitone rubs).
        if not has_slash and len(upper) >= 4:
            bass_anchor = max(36, upper[0] - 12) if upper[0] >= 52 else upper[0]
            fifth_pc = (root_pc + 7) % 12
            top = list(upper[1:])
            if len(top) >= 5:
                top = [m for m in top if (m % 12) != fifth_pc]
            upper = sorted({bass_anchor, *top})
        elif has_slash and len(upper) >= 5:
            fifth_pc = (root_pc + 7) % 12
            upper = [m for m in upper if (m % 12) != fifth_pc] or upper
        # Lift any colliding minor-2nd rub across the voicing register.
        for _ in range(4):
            rub_i = next((i for i in range(len(upper) - 1) if upper[i + 1] - upper[i] == 1), None)
            if rub_i is None:
                break
            upper[rub_i + 1] = min(108, upper[rub_i + 1] + 12)
            upper = sorted(set(upper))
    elif v == "quartal":
        upper = _build_quartal_voicing(upper, root_pc=root_pc, intervals=intervals)
    else:
        raise ValueError(f"unknown voicing style: {voicing!r}; valid: {', '.join(VOICING_STYLES)}")

    if has_slash:
        if upper and bass_note >= upper[0]:
            bass_note = _place_bass_below(bass_pc, upper[0])
        return sorted({bass_note, *upper})
    return sorted(set(upper))


def chord_notes(
    chord_or_root: str,
    quality: str | None = None,
    *,
    octave: int = 4,
    inversion: int = 0,
    voicing: str = "close",
    bass_octave: int | None = None,
) -> list[int]:
    """Compute ascending MIDI notes for a chord symbol or `(root, quality)` pair.

    Examples:
    - `chord_notes("C/G")` -> bass G3 below C-E-G (`[55, 60, 64, 67]`)
    - `chord_notes("Dm7/F")` -> bass F3 below D-F-A-C
    - `chord_notes("G13/B")` -> bass B below G13 upper structure
    - `chord_notes("C4", "maj7", inversion=1)` -> `[64, 67, 71, 72]`
    """
    if isinstance(inversion, bool) or not isinstance(inversion, int) or not (-4 <= inversion <= 8):
        raise ValueError(f"inversion must be an integer between -4 and 8, got {inversion!r}")

    if quality is not None:
        raw = str(chord_or_root).strip().replace("♯", "#").replace("♭", "b")
        if re.search(r"-?\d+$", raw):
            root_midi = parse_root(raw)
        else:
            if raw not in PITCH_CLASS_MAP:
                raise ValueError(f"bad root note: {chord_or_root!r}")
            root_midi = 12 * (int(octave) + 1) + PITCH_CLASS_MAP[raw]
        canon_q = normalize_quality(quality)
        iv = CHORDS[canon_q][:]
        root_pc = root_midi % 12
        bass_pc = root_pc
        is_slash = False
    else:
        parsed = parse_chord(chord_or_root, root_octave=octave)
        root_midi = parsed["root_midi"]
        iv = list(parsed["intervals"])
        root_pc = parsed["root_pc"]
        bass_pc = parsed["bass_pc"]
        is_slash = parsed["is_slash"]

    if inversion > 0:
        for _ in range(inversion):
            iv.append(iv.pop(0) + 12)
    elif inversion < 0:
        for _ in range(-inversion):
            iv.insert(0, iv.pop() - 12)

    upper = [max(0, min(127, root_midi + x)) for x in iv]
    if is_slash:
        bass_midi = _place_bass_below(bass_pc, upper[0], bass_octave=bass_octave)
        raw_notes = [bass_midi, *upper]
    else:
        raw_notes = upper

    return _apply_voicing_transform(raw_notes, voicing, root_pc=root_pc, bass_pc=bass_pc, intervals=iv)


def build_chord(
    chord_or_root: str,
    quality: str | None = None,
    *,
    octave: int = 4,
    inversion: int = 0,
    voicing: str = "close",
    bass_octave: int | None = None,
) -> dict[str, Any]:
    """Parse and voice a chord into a structured dict with bass/upper separation and note names."""
    if quality is not None:
        raw = str(chord_or_root).strip().replace("♯", "#").replace("♭", "b")
        if re.search(r"-?\d+$", raw):
            root_midi = parse_root(raw)
            root_pc = root_midi % 12
        else:
            if raw not in PITCH_CLASS_MAP:
                raise ValueError(f"bad root note: {chord_or_root!r}")
            root_pc = PITCH_CLASS_MAP[raw]
            root_midi = 12 * (int(octave) + 1) + root_pc
        canon_q = normalize_quality(quality)
        parsed = {
            "symbol": f"{NOTE_NAMES[root_pc]}{'' if canon_q == 'maj' else canon_q}",
            "root": NOTE_NAMES[root_pc],
            "root_pc": root_pc,
            "root_midi": root_midi,
            "bass": NOTE_NAMES[root_pc],
            "bass_pc": root_pc,
            "is_slash": False,
            "quality": canon_q,
            "intervals": CHORDS[canon_q][:],
        }
    else:
        parsed = parse_chord(chord_or_root, root_octave=octave)

    notes = chord_notes(
        chord_or_root,
        quality,
        octave=octave,
        inversion=inversion,
        voicing=voicing,
        bass_octave=bass_octave,
    )
    return {
        "symbol": parsed["symbol"],
        "root": parsed["root"],
        "root_pc": parsed["root_pc"],
        "bass": parsed["bass"],
        "bass_pc": parsed["bass_pc"],
        "is_slash": parsed["is_slash"],
        "quality": parsed["quality"],
        "voicing": voicing,
        "notes": notes,
        "bass_midi": notes[0],
        "upper_notes": notes[1:] if len(notes) > 1 else [],
        "note_names": [midi_to_name(m) for m in notes],
    }


# ---------------------------------------------------------------------------
# Roman numerals & progression resolution
# ---------------------------------------------------------------------------


def _roman_semitone_offset(acc: str, numeral_lower: str, scale_deg: list[int]) -> int:
    deg = _ROMAN_NUMERALS[numeral_lower]
    if acc:
        shift = -1 if acc in ("b", "♭") else 1
        return (_MAJOR_DEGREES[deg] + shift) % 12
    if len(scale_deg) == 7:
        return scale_deg[deg]
    return _MAJOR_DEGREES[deg]


def parse_roman_token(
    token: str,
    root_midi: int,
    scale_deg: list[int],
) -> dict[str, Any] | None:
    m = _ROMAN_TOKEN_RE.match(token.strip())
    if not m:
        return None
    acc, numeral, qual_raw, sec_acc, sec_numeral = m.groups()
    num_low = numeral.lower()
    if num_low not in _ROMAN_NUMERALS:
        return None
    if sec_numeral is not None and sec_numeral.lower() not in _ROMAN_NUMERALS:
        return None

    is_minor_case = numeral == num_low
    if sec_numeral is not None:
        # Secondary dominant / tonicization (e.g. V/vi, V7/V, ii/V)
        target_semi = _roman_semitone_offset(sec_acc or "", sec_numeral.lower(), scale_deg)
        rel_deg = _ROMAN_NUMERALS[num_low]
        rel_shift = -1 if acc in ("b", "♭") else (1 if acc in ("#", "♯") else 0)
        rel_semi = (_MAJOR_DEGREES[rel_deg] + rel_shift) % 12
        semitone = (target_semi + rel_semi) % 12
    else:
        semitone = _roman_semitone_offset(acc or "", num_low, scale_deg)

    q_clean = qual_raw.strip().replace("(", "").replace(")", "")
    if q_clean == "":
        quality = "min" if is_minor_case else "maj"
    elif q_clean == "7":
        if is_minor_case:
            quality = "min7"
        elif sec_numeral is not None or num_low == "v":
            quality = "7"
        elif num_low in ("i", "iv", "vi"):
            quality = "maj7"
        else:
            quality = "7"
    elif q_clean == "9":
        quality = "min9" if is_minor_case else ("9" if num_low == "v" else "maj9")
    else:
        quality = normalize_quality(q_clean, default_minor=is_minor_case)

    chord_root = root_midi + semitone
    root_pc = chord_root % 12
    return {
        "symbol": token.strip(),
        "root": NOTE_NAMES[root_pc],
        "root_pc": root_pc,
        "root_midi": chord_root,
        "bass": NOTE_NAMES[root_pc],
        "bass_pc": root_pc,
        "is_slash": False,
        "quality": quality,
        "intervals": CHORDS[quality][:],
    }


def split_progression_tokens(text: str) -> list[str]:
    s = text.strip()
    if not s:
        raise ValueError("progression cannot be empty")
    if any(sep in s for sep in ("|", ",", ";")):
        return [tok.strip() for tok in re.split(r"[|,;]+", s) if tok.strip()]
    if " - " in s or " – " in s or " — " in s:
        return [tok.strip() for tok in re.split(r"\s+[-–—]\s+", s) if tok.strip()]
    if re.search(r"\s+", s):
        # Preserve multi-word "D quartal" tokens when space-separated
        s_joined = re.sub(r"\s+(quartal\d*)", r"\1", s, flags=re.IGNORECASE)
        return [tok.strip() for tok in re.split(r"\s+", s_joined) if tok.strip()]
    return [tok.strip() for tok in s.split("-") if tok.strip()]


def resolve_progression(
    progression: str | list[str] | tuple[str, ...],
    root_midi: int,
    scale: str = "major",
) -> list[dict[str, Any]]:
    """Resolve a template name, Roman-numeral string, or custom chord symbol list/string."""
    scale_deg = lookup_scale(scale)

    if isinstance(progression, str):
        key = progression.strip()
        if key in COMMON_PROGRESSIONS:
            raw_tokens = key.split("-")
            resolved: list[dict[str, Any]] = []
            for idx, (degree, quality) in enumerate(COMMON_PROGRESSIONS[key]):
                tok = raw_tokens[idx] if idx < len(raw_tokens) else ""
                if tok.startswith(("b", "♭")):
                    degree_offset = (_MAJOR_DEGREES[degree % 7] - 1) % 12
                elif tok.startswith(("#", "♯")):
                    degree_offset = (_MAJOR_DEGREES[degree % 7] + 1) % 12
                else:
                    degree_offset = scale_deg[degree % len(scale_deg)] + 12 * (degree // len(scale_deg))
                chord_root = root_midi + degree_offset
                root_pc = chord_root % 12
                resolved.append({
                    "symbol": tok if (len(raw_tokens) == len(COMMON_PROGRESSIONS[key]) and tok) else f"{NOTE_NAMES[root_pc]}{'' if quality == 'maj' else quality}",
                    "root": NOTE_NAMES[root_pc],
                    "root_pc": root_pc,
                    "root_midi": chord_root,
                    "bass": NOTE_NAMES[root_pc],
                    "bass_pc": root_pc,
                    "is_slash": False,
                    "quality": quality,
                    "intervals": CHORDS[quality][:],
                })
            return resolved
        tokens = split_progression_tokens(key)
    elif isinstance(progression, (list, tuple)):
        tokens = [str(tok).strip() for tok in progression if str(tok).strip()]
        if not tokens:
            raise ValueError("progression list cannot be empty")
    else:
        raise ValueError(f"progression must be a string or list of chord symbols, got {type(progression).__name__}")

    resolved = []
    for tok in tokens:
        roman = parse_roman_token(tok, root_midi, scale_deg)
        if roman is not None:
            resolved.append(roman)
        else:
            resolved.append(parse_chord(tok, reference_midi=root_midi))
    return resolved


# ---------------------------------------------------------------------------
# Smooth Common-Tone-Preserving Voice Leading 2.0
# ---------------------------------------------------------------------------


def voice_distance(prev: list[int], curr: list[int]) -> float:
    """Symmetric voice-leading distance (average semitone movement per voice)."""
    if not prev or not curr:
        return 0.0
    if len(prev) == len(curr):
        return sum(abs(a - b) for a, b in zip(prev, curr)) / len(curr)
    d1 = sum(min(abs(a - b) for b in prev) for a in curr) / len(curr)
    d2 = sum(min(abs(a - b) for a in curr) for b in prev) / len(prev)
    return 0.5 * (d1 + d2)


def common_tone_count(prev: list[int], curr: list[int]) -> int:
    """Count exact MIDI pitches held stationary between two consecutive voicings."""
    return len(set(prev) & set(curr))


def _choose_bass_midi(bass_pc: int, prev_bass: int | None, bass_center: int) -> int:
    lo = max(33, bass_center - 7)
    hi = min(60, bass_center + 7)
    cands = [m for m in range(lo, hi + 1) if m % 12 == bass_pc]
    if not cands:
        base = (bass_center // 12) * 12 + bass_pc
        cands = [base - 12, base, base + 12]
        cands = [m for m in cands if 28 <= m <= 64] or [max(33, min(60, base))]
    if prev_bass is None:
        return min(cands, key=lambda m: abs(m - bass_center))
    return min(cands, key=lambda m: (abs(m - prev_bass) + 0.15 * abs(m - bass_center), m))


def _enrich_chord_for_style(ch: dict[str, Any], style: str) -> dict[str, Any]:
    """Enrich plain triad/7th chords with idiomatic extensions when a rich style is explicitly requested."""
    if style not in ("neo_soul", "jazz", "film", "cinematic", "quartal"):
        return ch
    q = str(ch.get("quality") or "")
    if style == "neo_soul":
        upgrade = {
            "maj": "maj9",
            "min": "min9",
            "maj7": "maj9",
            "min7": "min9",
            "7": "13",
            "sus4": "9sus4",
        }.get(q, q)
    elif style == "jazz":
        upgrade = {
            "maj": "maj9",
            "min": "min9",
            "7": "13",
            "dim": "dim7",
        }.get(q, q)
    elif style in ("film", "cinematic"):
        upgrade = {
            "maj": "add9",
            "min": "madd9",
        }.get(q, q)
    else:  # quartal
        upgrade = "quartal" if q in ("sus4", "7sus4") else q
    if upgrade == q:
        return ch
    return {**ch, "quality": upgrade, "intervals": CHORDS[upgrade][:]}


def voice_lead_progression(
    chords: list[dict[str, Any]] | list[str] | tuple[str, ...] | str,
    *,
    center_midi: int = 60,
    voice_lead: bool = True,
    style: str = "standard",
    root: str | None = None,
    scale: str = "major",
) -> list[list[int]]:
    """Build smooth voice-led chord voicings preserving common tones and slash-bass independence.

    Accepts either pre-resolved chord dicts (as produced by `resolve_progression`) or raw
    chord symbols (`['Cmaj7', 'Am9', 'Dm7/F', 'G13/B']` / `'Cmaj7 | Dm7/F | G13/B'`).
    `style` can be `'standard'` (default), `'neo_soul'`, `'jazz'`, `'film'`/`'cinematic'`,
    `'quartal'`, `'drop2'`, `'open'`, or `'close'`.
    """
    eff_style = str(style or "standard").strip().lower().replace("-", "_").replace(" ", "_")
    if eff_style not in VOICING_STYLES:
        raise ValueError(f"unknown voicing style: {style!r}; valid: {', '.join(VOICING_STYLES)}")

    if isinstance(center_midi, bool) or not isinstance(center_midi, int):
        raise ValueError(f"center_midi must be an integer, got {center_midi!r}")
    eff_center = parse_root(root) if root is not None else int(center_midi)
    if isinstance(chords, str) or (
        isinstance(chords, (list, tuple)) and chords and all(isinstance(c, str) for c in chords)
    ):
        resolved_chords = resolve_progression(chords, eff_center, scale)
    elif isinstance(chords, (list, tuple)):
        resolved_chords = list(chords)
    else:
        raise ValueError(
            f"chords must be a chord progression string or sequence of chord symbols/dicts, got {type(chords).__name__}"
        )

    if not resolved_chords:
        return []

    for idx, ch in enumerate(resolved_chords):
        if not isinstance(ch, dict):
            raise ValueError(
                f"Chord entry at index {idx} must be a dict with 'root_pc', 'bass_pc', and 'intervals' "
                f"(or pass chord symbol strings), got {type(ch).__name__}"
            )
        missing = [k for k in ("root_pc", "bass_pc", "intervals") if k not in ch]
        if missing:
            raise ValueError(
                f"Chord dict at index {idx} is missing required key(s): {', '.join(missing)}. "
                "Expected keys 'root_pc', 'bass_pc', and 'intervals' (e.g. from parse_chord / resolve_progression)."
            )
        for pc_key in ("root_pc", "bass_pc"):
            pc_val = ch[pc_key]
            if isinstance(pc_val, bool) or not isinstance(pc_val, int):
                raise ValueError(f"Chord dict at index {idx} key {pc_key!r} must be an int pitch class, got {pc_val!r}")
        raw_ivs = ch["intervals"]
        if not isinstance(raw_ivs, (list, tuple)) or not raw_ivs:
            raise ValueError(f"Chord dict at index {idx} key 'intervals' must be a non-empty sequence of ints")
        for iv in raw_ivs:
            if isinstance(iv, bool) or not isinstance(iv, int):
                raise ValueError(f"Chord dict at index {idx} key 'intervals' entries must be ints, got {iv!r}")

    styled_chords = [_enrich_chord_for_style(ch, eff_style) for ch in resolved_chords]

    if not voice_lead:
        voicings: list[list[int]] = []
        for ch in styled_chords:
            raw_rm = ch.get("root_midi")
            root_midi = (
                int(raw_rm)
                if raw_rm is not None and not isinstance(raw_rm, bool)
                else ((eff_center // 12) * 12 + (int(ch["root_pc"]) % 12))
            )
            notes = sorted({root_midi + iv for iv in ch["intervals"]})
            if int(ch["bass_pc"]) != int(ch["root_pc"]):
                b_midi = _place_bass_below(int(ch["bass_pc"]), notes[0])
                notes = [b_midi, *notes]
            if eff_style in ("open", "film", "cinematic", "drop2", "quartal"):
                notes = _apply_voicing_transform(
                    notes,
                    eff_style,
                    root_pc=int(ch["root_pc"]),
                    bass_pc=int(ch["bass_pc"]),
                    intervals=ch["intervals"],
                )
            voicings.append(notes)
        return voicings

    is_wide = eff_style in ("open", "film", "cinematic")
    bass_center = max(34, min(48, eff_center - 14)) if is_wide else max(38, min(54, eff_center - 10))
    upper_center = max(62, min(78, eff_center + 7)) if is_wide else max(58, min(74, eff_center + 3))
    prev_bass: int | None = None
    prev_upper: list[int] | None = None
    voicings = []

    for ch in styled_chords:
        bass_pc = int(ch["bass_pc"])
        root_pc = int(ch["root_pc"])
        is_slash = bass_pc != root_pc
        all_pcs = list(dict.fromkeys((root_pc + iv) % 12 for iv in ch["intervals"]))
        bass_midi = _choose_bass_midi(bass_pc, prev_bass, bass_center)

        # Keep bass independent in LH and upper chord tones in RH:
        # - On 4+ note chords whose bass is in `all_pcs`, remove redundant bass doubling in RH
        #   so every chord extension rings cleanly without mud.
        # - On slash chords (`bass_pc != root_pc`), ALWAYS keep `root_pc` inside `upper_pcs` so
        #   the upper harmonic identity stays unmistakable over the independent bass!
        # - On 6-note chords (13, m13, maj13, m11, maj11), omit redundant perfect 5th in RH
        #   for classic R&B/jazz rootless upper voicings that voice-lead smoothly.
        if len(all_pcs) >= 4 and bass_pc in all_pcs:
            upper_pcs = sorted(pc for pc in all_pcs if pc != bass_pc)
            if is_slash and root_pc not in upper_pcs:
                upper_pcs = sorted({*upper_pcs, root_pc})
            fifth_pc = (root_pc + 7) % 12
            if len(upper_pcs) >= 5 and fifth_pc in upper_pcs and fifth_pc != root_pc:
                upper_pcs = [pc for pc in upper_pcs if pc != fifth_pc]
        else:
            upper_pcs = sorted(all_pcs)

        best_upper: list[int] | None = None
        best_cost = 1e9
        min_clearance = 5 if is_wide else 3
        max_top = upper_center + (20 if is_wide else 16)

        for start_oct in (36, 48, 60):
            for inv in range(len(upper_pcs)):
                rotated = upper_pcs[inv:] + upper_pcs[:inv]
                base_cand: list[int] = [start_oct + rotated[0]]
                for pc in rotated[1:]:
                    nxt = start_oct + pc
                    while nxt <= base_cand[-1]:
                        nxt += 12
                    base_cand.append(nxt)

                variant_cands: list[list[int]] = []
                if eff_style == "drop2" and len(base_cand) >= 4:
                    cand_drop = list(base_cand)
                    dropped = cand_drop.pop(-2) - 12
                    cand_drop.append(dropped)
                    variant_cands.append(sorted(cand_drop))
                elif is_wide and len(base_cand) >= 3:
                    # Open cinematic spread: test lifting each inner voice so wide voicings stay rub-free.
                    for lift_i in range(1, max(2, len(base_cand) - 1)):
                        cand_open = list(base_cand)
                        cand_open[lift_i] += 12
                        variant_cands.append(sorted(cand_open))
                elif eff_style == "quartal":
                    variant_cands.append(
                        _build_quartal_voicing(base_cand, root_pc=root_pc, intervals=ch["intervals"])
                    )
                    variant_cands.append(base_cand)
                else:
                    variant_cands.append(base_cand)
                    # If the closed inversion still has a clash (e.g. dense 5-note altered voicing),
                    # also consider lifting a colliding tone +12 for a clean spread upper structure.
                    if _voicing_clash_penalty([bass_midi, *base_cand], root_pc=root_pc, intervals=ch["intervals"]) > 0.0:
                        for i_r in range(len(base_cand) - 1):
                            if base_cand[i_r + 1] - base_cand[i_r] == 1:
                                for idx_shift in (i_r, i_r + 1):
                                    c_alt = list(base_cand)
                                    c_alt[idx_shift] += 12
                                    variant_cands.append(sorted(c_alt))

                for cand in variant_cands:
                    if len(set(cand)) != len(upper_pcs):
                        continue
                    if cand[0] < bass_midi + min_clearance or cand[-1] > max_top:
                        continue
                    centroid = sum(cand) / len(cand)
                    # Penalize semitone rubs across the full register + inverted #9/M3 or 13/b7 clashes.
                    mud_pen = _voicing_clash_penalty(
                        [bass_midi, *cand],
                        root_pc=root_pc,
                        intervals=ch["intervals"],
                    )
                    if eff_style == "quartal":
                        # Reward P4 / aug4 / P5 intervals in quartal voice leading.
                        q_bonus = 0.35 * sum(1 for a, b in zip(cand, cand[1:]) if (b - a) in (5, 6, 7))
                    else:
                        q_bonus = 0.0
                    if prev_upper is None:
                        cost = abs(centroid - upper_center) + mud_pen - q_bonus
                    else:
                        # Reward exact stationary common tones while minimizing voice movement!
                        ct_bonus = 0.45 * common_tone_count(prev_upper, cand)
                        cost = (
                            voice_distance(prev_upper, cand)
                            - ct_bonus
                            - q_bonus
                            + 0.14 * abs(centroid - upper_center)
                            + mud_pen
                        )
                    if cost < best_cost:
                        best_cost = cost
                        best_upper = cand

        if best_upper is None:
            best_upper = []
            cur_min = bass_midi + min_clearance
            for pc in upper_pcs:
                m = ((cur_min // 12) * 12) + pc
                while m < cur_min:
                    m += 12
                best_upper.append(m)
                cur_min = m + 1
            best_upper.sort()

        prev_bass = bass_midi
        prev_upper = best_upper
        voicings.append([bass_midi, *best_upper])
    return voicings


__all__ = [
    "CHORDS",
    "CHORD_QUALITY_ALIASES",
    "COMMON_PROGRESSIONS",
    "NOTE_NAMES",
    "PITCH_CLASS_MAP",
    "PROGRESSIONS",
    "SCALES",
    "VOICING_STYLES",
    "build_chord",
    "chord_notes",
    "common_tone_count",
    "lookup_chord",
    "lookup_scale",
    "midi_to_name",
    "normalize_quality",
    "parse_chord",
    "parse_roman_token",
    "parse_root",
    "resolve_progression",
    "split_progression_tokens",
    "voice_distance",
    "voice_lead_progression",
]
