"""One-Click Kit Builder: a style-matched drum + 808 kit from samples, presets or synthesis.

`build_kit()` fills every slot of a curated style blueprint (`KIT_STYLES`) in this order:

1. **Local samples** (`sample_library.search_samples`), filtered by category, the style's
   target character and, for pitched slots (the 808), the project key.
2. **Patch Mine** (808 only): an indexed generator preset tagged as bass/808 is attached as
   an optional `patch_candidate`. It is grafted into the project only when
   `graft_808_patch=True` or when no audio file could fill the slot.
3. **Synthesis** (`audio_synth.synthesize_one_shot`): clean WAV one-shots rendered into
   `output_dir`, with the 808 tuned to the key's root. Needs the `[audio]` extra; without
   it the slot stays empty and a warning says why.

It can also mix a short stdlib-only audition WAV of the kit (one bar of the style's check
pattern) and attach it as `_media`. With a saved `project_path` it stages an
`flp_transaction` that adds one Sampler channel per slot (or a grafted 808) routed to free
mixer inserts, plus a kit check pattern. It previews that transaction and commits only when
`commit=True`. `live_fx_plan` lists the `mixer_apply_chain` calls that put the style's stock
FX chains on those inserts once FL has the project open.

The heavy audio dependencies (numpy, scipy, soundfile) are used only inside
`audio_synth`, and only when a slot is synthesized, so importing this module stays light
(`tests/test_lazy_imports.py`). Never prints to stdout.
"""

from __future__ import annotations

import array
import datetime as _dt
import logging
import math
import os
import re
import struct
import sys
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Blueprints
# ---------------------------------------------------------------------------

SLOT_ORDER: tuple[str, ...] = (
    "kick", "snare", "clap", "hihat_closed", "hihat_open", "perc", "808", "riser", "impact",
)
CORE_SLOTS: tuple[str, ...] = SLOT_ORDER[:7]
OPTIONAL_SLOTS: tuple[str, ...] = ("riser", "impact")
PITCHED_SLOTS: frozenset[str] = frozenset({"808"})

# Shared per-slot facts: sample-library category, synth kind, channel label, role color,
# preview gain and the filename words that pick the right flavour of a shared category.
SLOT_INFO: dict[str, dict[str, Any]] = {
    "kick": {"label": "Kick", "category": "kick", "synth_kind": "kick", "color": "#E0533D", "gain": 0.95},
    "snare": {"label": "Snare", "category": "snare", "synth_kind": "snare", "color": "#E8A33D", "gain": 0.75},
    "clap": {"label": "Clap", "category": "clap", "synth_kind": "snare", "color": "#E8C93D", "gain": 0.6},
    "hihat_closed": {"label": "Hat", "category": "hat", "synth_kind": "hihat", "color": "#7FCF5A",
                     "gain": 0.32, "exclude": ("open", "ohh", "oh_", "crash", "ride", "cymbal")},
    "hihat_open": {"label": "Open Hat", "category": "hat", "synth_kind": "open_hat", "color": "#4FC79A",
                   "gain": 0.3, "require": ("open", "ohh", "oh_", "oh ")},
    "perc": {"label": "Perc", "category": "perc", "synth_kind": "snare", "color": "#3DB7E8", "gain": 0.4},
    "808": {"label": "808", "category": "808", "synth_kind": "808", "color": "#8F5AE8", "gain": 0.8},
    "riser": {"label": "Riser", "category": "fx", "synth_kind": "riser", "color": "#C95AE8", "gain": 0.0,
              "require": ("riser", "rise", "uplift", "sweep", "build")},
    "impact": {"label": "Impact", "category": "fx", "synth_kind": "impact", "color": "#E85A9C", "gain": 0.0,
               "require": ("impact", "boom", "hit", "crash", "downlifter")},
}

# Scale degrees (semitones) used to place the 808 check notes.
SCALES: dict[str, tuple[int, ...]] = {
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
}


def _eighths(vel_on: float = 0.85, vel_off: float = 0.6) -> list[tuple[float, float]]:
    return [(float(s), vel_on if s % 4 == 0 else vel_off) for s in range(0, 16, 2)]


def _sixteenths(vel_on: float = 0.8, vel_off: float = 0.45) -> list[tuple[float, float]]:
    return [(float(s), vel_on if s % 2 == 0 else vel_off) for s in range(16)]


# Each style: musical defaults, target characters per slot (`sample_library` character
# scores), synth fallback parameters, stock FX chains (`fx_chains.CHAINS`) and a one-bar
# check pattern on a 16-step grid. Drum steps are `(step, velocity)`; 808 steps are
# `(step, length_steps, scale_degree)` with degree 0 = the key's root.
KIT_STYLES: dict[str, dict[str, Any]] = {
    "trap": {
        "label": "Trap", "bpm": 140.0, "default_key": "F", "scale": "minor", "insert_offset": 1,
        "color": "#B83A3A", "tags": ("trap",),
        "characters": {"kick": "punchy", "snare": "bright", "clap": "bright", "hihat_closed": "short",
                       "hihat_open": "bright", "perc": "short", "808": "subby", "riser": "long", "impact": "long"},
        "synth": {
            "kick": {"style": "trap", "pitch_hz": 52.0, "punch": 0.85, "duration_sec": 0.4},
            "snare": {"style": "trap", "tone_hz": 200.0, "snap": 0.8, "duration_sec": 0.24},
            "clap": {"style": "house", "tone_hz": 520.0, "snap": 0.97, "duration_sec": 0.2},
            "hihat_closed": {"brightness": 0.8, "duration_sec": 0.06},
            "hihat_open": {"brightness": 0.75, "duration_sec": 0.45},
            "perc": {"style": "trap", "tone_hz": 420.0, "snap": 0.35, "duration_sec": 0.12},
            "808": {"duration_sec": 1.6, "punch": 0.75, "grit": 0.35, "decay_ms": 1100.0},
            "riser": {"duration_bars": 2.0, "style": "noise_sweep"},
            "impact": {"duration_sec": 2.5},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "clap": "snare_crack", "808": "sub_mono_tight"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (7, 0.8), (10, 0.9)],
            "snare": [(8, 0.95)], "clap": [(8, 0.8)],
            "hihat_closed": [*_eighths()[:7], (14, 0.6), (14.5, 0.5), (15, 0.6), (15.5, 0.7)],
            "hihat_open": [(6, 0.6)], "perc": [(11, 0.5)],
            "808": [(0, 6, 0), (7, 3, 0), (10, 6, -3)],
        },
    },
    "dark_trap": {
        "label": "Dark Trap", "bpm": 145.0, "default_key": "C#", "scale": "phrygian", "insert_offset": 1,
        "color": "#5A2A6E", "tags": ("dark",),
        "characters": {"kick": "subby", "snare": "dark", "clap": "dark", "hihat_closed": "short",
                       "hihat_open": "dark", "perc": "dark", "808": "subby", "riser": "long", "impact": "dark"},
        "synth": {
            "kick": {"style": "trap", "pitch_hz": 46.0, "punch": 0.75, "duration_sec": 0.5},
            "snare": {"style": "trap", "tone_hz": 165.0, "snap": 0.65, "duration_sec": 0.3},
            "clap": {"style": "trap", "tone_hz": 380.0, "snap": 0.9, "duration_sec": 0.24},
            "hihat_closed": {"brightness": 0.55, "duration_sec": 0.05},
            "hihat_open": {"brightness": 0.5, "duration_sec": 0.5},
            "perc": {"style": "boom_bap", "tone_hz": 300.0, "snap": 0.3, "duration_sec": 0.18},
            "808": {"duration_sec": 2.2, "punch": 0.6, "grit": 0.55, "decay_ms": 1600.0, "glide_semitones": 0.0},
            "riser": {"duration_bars": 2.0, "style": "sub_swell"},
            "impact": {"duration_sec": 3.5},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "808": "sub_mono_tight"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (3, 0.75), (10, 0.9)],
            "snare": [(8, 1.0)], "clap": [(8, 0.6)],
            "hihat_closed": [(0, 0.8), (2, 0.55), (3, 0.45), (4, 0.7), (6, 0.55), (8, 0.8), (10, 0.55),
                             (11, 0.45), (12, 0.7), (13, 0.5), (13.5, 0.5), (14, 0.6)],
            "hihat_open": [], "perc": [(14, 0.45)],
            "808": [(0, 3, 0), (3, 7, 0), (10, 6, 1)],
        },
    },
    "house": {
        "label": "House", "bpm": 124.0, "default_key": "A", "scale": "minor", "insert_offset": 1,
        "color": "#2F8FCE", "tags": ("house",),
        "characters": {"kick": "punchy", "snare": "bright", "clap": "bright", "hihat_closed": "short",
                       "hihat_open": "bright", "perc": "tonal", "808": "subby", "riser": "long", "impact": "long"},
        "synth": {
            "kick": {"style": "house", "pitch_hz": 55.0, "punch": 0.8, "duration_sec": 0.35},
            "snare": {"style": "house", "tone_hz": 210.0, "snap": 0.7, "duration_sec": 0.2},
            "clap": {"style": "house", "tone_hz": 560.0, "snap": 0.98, "duration_sec": 0.22},
            "hihat_closed": {"brightness": 0.85, "duration_sec": 0.05},
            "hihat_open": {"brightness": 0.8, "duration_sec": 0.3},
            "perc": {"style": "house", "tone_hz": 480.0, "snap": 0.3, "duration_sec": 0.1},
            "808": {"duration_sec": 0.6, "punch": 0.5, "grit": 0.15, "decay_ms": 350.0},
            "riser": {"duration_bars": 4.0, "style": "noise_sweep"},
            "impact": {"duration_sec": 2.0},
        },
        "fx_chains": {"kick": "kick_punch", "clap": "snare_crack", "808": "bass_control"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (4, 1.0), (8, 1.0), (12, 1.0)],
            "snare": [(4, 0.55), (12, 0.55)], "clap": [(4, 0.9), (12, 0.9)],
            "hihat_closed": [(s, 0.5 if s % 2 else 0.35) for s in (0.0, 1.0, 3.0, 4.0, 5.0, 7.0, 8.0, 9.0,
                                                                   11.0, 12.0, 13.0, 15.0)],
            "hihat_open": [(2, 0.7), (6, 0.7), (10, 0.7), (14, 0.7)], "perc": [(7, 0.45), (13, 0.4)],
            "808": [(2, 2, 0), (6, 2, 0), (10, 2, 0), (14, 2, 4)],
        },
    },
    "dnb": {
        "label": "Drum & Bass", "bpm": 174.0, "default_key": "E", "scale": "minor", "insert_offset": 1,
        "color": "#2FAE7A", "tags": ("dnb",),
        "characters": {"kick": "punchy", "snare": "bright", "clap": "bright", "hihat_closed": "short",
                       "hihat_open": "bright", "perc": "short", "808": "subby", "riser": "long", "impact": "long"},
        "synth": {
            "kick": {"style": "dnb", "pitch_hz": 58.0, "punch": 0.9, "duration_sec": 0.28},
            "snare": {"style": "dnb", "tone_hz": 230.0, "snap": 0.85, "duration_sec": 0.22},
            "clap": {"style": "dnb", "tone_hz": 500.0, "snap": 0.95, "duration_sec": 0.18},
            "hihat_closed": {"brightness": 0.9, "duration_sec": 0.04},
            "hihat_open": {"brightness": 0.85, "duration_sec": 0.3},
            "perc": {"style": "dnb", "tone_hz": 450.0, "snap": 0.4, "duration_sec": 0.1},
            "808": {"duration_sec": 1.0, "punch": 0.6, "grit": 0.4, "decay_ms": 700.0},
            "riser": {"duration_bars": 4.0, "style": "pitch_up"},
            "impact": {"duration_sec": 2.0},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "808": "sub_mono_tight"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (10, 0.9)],
            "snare": [(4, 1.0), (12, 1.0)], "clap": [(12, 0.5)],
            "hihat_closed": _eighths(0.7, 0.5), "hihat_open": [(14, 0.55)], "perc": [(7, 0.4)],
            "808": [(0, 8, 0), (10, 6, -2)],
        },
    },
    "boom_bap": {
        "label": "Boom Bap", "bpm": 90.0, "default_key": "D", "scale": "minor", "insert_offset": 1,
        "color": "#A8743A", "tags": ("boom", "bap"),
        "characters": {"kick": "punchy", "snare": "punchy", "clap": "dark", "hihat_closed": "short",
                       "hihat_open": "dark", "perc": "tonal", "808": "subby", "riser": "long", "impact": "dark"},
        "synth": {
            "kick": {"style": "boom_bap", "pitch_hz": 60.0, "punch": 0.7, "duration_sec": 0.3},
            "snare": {"style": "boom_bap", "tone_hz": 185.0, "snap": 0.65, "duration_sec": 0.26},
            "clap": {"style": "boom_bap", "tone_hz": 420.0, "snap": 0.85, "duration_sec": 0.2},
            "hihat_closed": {"brightness": 0.55, "duration_sec": 0.07},
            "hihat_open": {"brightness": 0.5, "duration_sec": 0.35},
            "perc": {"style": "boom_bap", "tone_hz": 360.0, "snap": 0.3, "duration_sec": 0.14},
            "808": {"duration_sec": 0.9, "punch": 0.55, "grit": 0.25, "decay_ms": 600.0},
            "riser": {"duration_bars": 2.0, "style": "noise_sweep"},
            "impact": {"duration_sec": 2.0},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "808": "bass_control"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (7, 0.7), (10, 0.85)],
            "snare": [(4, 1.0), (12, 1.0)], "clap": [],
            "hihat_closed": _eighths(0.75, 0.55), "hihat_open": [(14, 0.5)], "perc": [(15, 0.35)],
            "808": [(0, 6, 0), (10, 4, 0)],
        },
    },
    "rnb": {
        "label": "R&B", "bpm": 72.0, "default_key": "Eb", "scale": "dorian", "insert_offset": 1,
        "color": "#C2557F", "tags": ("rnb",),
        "characters": {"kick": "subby", "snare": "short", "clap": "bright", "hihat_closed": "short",
                       "hihat_open": "bright", "perc": "tonal", "808": "tonal", "riser": "long", "impact": "long"},
        "synth": {
            "kick": {"style": "boom_bap", "pitch_hz": 50.0, "punch": 0.65, "duration_sec": 0.45},
            "snare": {"style": "house", "tone_hz": 220.0, "snap": 0.6, "duration_sec": 0.18},
            "clap": {"style": "house", "tone_hz": 540.0, "snap": 0.95, "duration_sec": 0.24},
            "hihat_closed": {"brightness": 0.65, "duration_sec": 0.05},
            "hihat_open": {"brightness": 0.6, "duration_sec": 0.4},
            "perc": {"style": "house", "tone_hz": 520.0, "snap": 0.25, "duration_sec": 0.12},
            "808": {"duration_sec": 1.8, "punch": 0.45, "grit": 0.1, "decay_ms": 1300.0},
            "riser": {"duration_bars": 2.0, "style": "sub_swell"},
            "impact": {"duration_sec": 2.5},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "clap": "snare_crack", "808": "bass_control"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (7, 0.75), (9, 0.6)],
            "snare": [(8, 0.85)], "clap": [(8, 0.75)],
            "hihat_closed": _sixteenths(0.6, 0.35), "hihat_open": [(14, 0.45)], "perc": [(11, 0.35)],
            "808": [(0, 6, 0), (7, 8, -2)],
        },
    },
    "pop": {
        "label": "Pop", "bpm": 110.0, "default_key": "C", "scale": "major", "insert_offset": 1,
        "color": "#E0A030", "tags": ("pop",),
        "characters": {"kick": "punchy", "snare": "bright", "clap": "bright", "hihat_closed": "bright",
                       "hihat_open": "bright", "perc": "bright", "808": "subby", "riser": "long", "impact": "long"},
        "synth": {
            "kick": {"style": "house", "pitch_hz": 56.0, "punch": 0.8, "duration_sec": 0.32},
            "snare": {"style": "house", "tone_hz": 215.0, "snap": 0.8, "duration_sec": 0.22},
            "clap": {"style": "house", "tone_hz": 580.0, "snap": 0.98, "duration_sec": 0.22},
            "hihat_closed": {"brightness": 0.85, "duration_sec": 0.05},
            "hihat_open": {"brightness": 0.8, "duration_sec": 0.35},
            "perc": {"style": "house", "tone_hz": 500.0, "snap": 0.35, "duration_sec": 0.1},
            "808": {"duration_sec": 1.0, "punch": 0.6, "grit": 0.2, "decay_ms": 650.0},
            "riser": {"duration_bars": 4.0, "style": "pitch_up"},
            "impact": {"duration_sec": 2.0},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "clap": "snare_crack", "808": "bass_control"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (6, 0.7), (8, 0.95)],
            "snare": [(4, 0.95), (12, 0.95)], "clap": [(4, 0.7), (12, 0.7)],
            "hihat_closed": _eighths(0.7, 0.5), "hihat_open": [(14, 0.5)], "perc": [(10, 0.35)],
            "808": [(0, 6, 0), (6, 2, 0), (8, 8, 4)],
        },
    },
    "techno": {
        "label": "Techno", "bpm": 130.0, "default_key": "G", "scale": "minor", "insert_offset": 1,
        "color": "#55606E", "tags": ("techno",),
        "characters": {"kick": "subby", "snare": "short", "clap": "dark", "hihat_closed": "short",
                       "hihat_open": "bright", "perc": "tonal", "808": "subby", "riser": "long", "impact": "dark"},
        "synth": {
            "kick": {"style": "house", "pitch_hz": 48.0, "punch": 0.9, "duration_sec": 0.45},
            "snare": {"style": "dnb", "tone_hz": 240.0, "snap": 0.6, "duration_sec": 0.15},
            "clap": {"style": "house", "tone_hz": 480.0, "snap": 0.92, "duration_sec": 0.25},
            "hihat_closed": {"brightness": 0.75, "duration_sec": 0.04},
            "hihat_open": {"brightness": 0.7, "duration_sec": 0.28},
            "perc": {"style": "dnb", "tone_hz": 380.0, "snap": 0.3, "duration_sec": 0.1},
            "808": {"duration_sec": 0.5, "punch": 0.4, "grit": 0.5, "decay_ms": 300.0},
            "riser": {"duration_bars": 4.0, "style": "noise_sweep"},
            "impact": {"duration_sec": 3.0},
        },
        "fx_chains": {"kick": "kick_punch", "clap": "snare_crack", "808": "sub_mono_tight"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (4, 1.0), (8, 1.0), (12, 1.0)],
            "snare": [], "clap": [(4, 0.8), (12, 0.8)],
            "hihat_closed": [(s, 0.4) for s in (1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0)],
            "hihat_open": [(2, 0.65), (6, 0.65), (10, 0.65), (14, 0.65)], "perc": [(3, 0.4), (11, 0.4)],
            "808": [(1, 1, 0), (2, 1, 0), (5, 1, 0), (6, 1, 0), (9, 1, 0), (10, 1, 0), (13, 1, 0), (14, 1, 0)],
        },
    },
    "uk_drill": {
        "label": "UK Drill", "bpm": 142.0, "default_key": "A", "scale": "minor", "insert_offset": 1,
        "color": "#2E3B59", "tags": ("drill", "uk_drill", "uk"),
        "characters": {"kick": "punchy", "snare": "bright", "clap": "bright", "hihat_closed": "short",
                       "hihat_open": "bright", "perc": "short", "808": "subby", "riser": "long", "impact": "dark"},
        "synth": {
            "kick": {"style": "trap", "pitch_hz": 50.0, "punch": 0.9, "duration_sec": 0.36},
            "snare": {"style": "trap", "tone_hz": 205.0, "snap": 0.85, "duration_sec": 0.22},
            "clap": {"style": "trap", "tone_hz": 490.0, "snap": 0.94, "duration_sec": 0.2},
            "hihat_closed": {"brightness": 0.78, "duration_sec": 0.05},
            "hihat_open": {"brightness": 0.72, "duration_sec": 0.35},
            "perc": {"style": "trap", "tone_hz": 460.0, "snap": 0.45, "duration_sec": 0.11},
            "808": {"duration_sec": 1.8, "punch": 0.72, "grit": 0.5, "decay_ms": 1300.0, "glide_semitones": 0.0},
            "riser": {"duration_bars": 2.0, "style": "sub_swell"},
            "impact": {"duration_sec": 3.0},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "clap": "snare_crack", "808": "sub_mono_tight"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (10, 0.9)],
            "snare": [(8, 0.98), (14, 0.55)], "clap": [(8, 0.72)],
            "hihat_closed": [(0, 0.84), (3, 0.68), (6, 0.74), (8, 0.82), (11, 0.68), (12, 0.72),
                             (14, 0.76), (14.5, 0.58), (15, 0.66)],
            "hihat_open": [(10, 0.58)], "perc": [(6, 0.48), (13, 0.46)],
            # 4th tuple element emits an octave (+12st) FL native slide note on the UK Drill turnaround 808.
            "808": [(0, 6, 0), (10, 6, 0, 12)],
        },
    },
    "lofi": {
        "label": "Lo-Fi", "bpm": 82.0, "default_key": "D", "scale": "dorian", "insert_offset": 1,
        "color": "#8C6D53", "tags": ("lofi", "lo_fi", "dusty", "boom"),
        "characters": {"kick": "dark", "snare": "dark", "clap": "dark", "hihat_closed": "short",
                       "hihat_open": "dark", "perc": "tonal", "808": "subby", "riser": "long", "impact": "dark"},
        "synth": {
            "kick": {"style": "boom_bap", "pitch_hz": 55.0, "punch": 0.62, "duration_sec": 0.34},
            "snare": {"style": "boom_bap", "tone_hz": 175.0, "snap": 0.55, "duration_sec": 0.24},
            "clap": {"style": "boom_bap", "tone_hz": 390.0, "snap": 0.72, "duration_sec": 0.2},
            "hihat_closed": {"brightness": 0.42, "duration_sec": 0.07},
            "hihat_open": {"brightness": 0.4, "duration_sec": 0.36},
            "perc": {"style": "boom_bap", "tone_hz": 340.0, "snap": 0.28, "duration_sec": 0.13},
            "808": {"duration_sec": 1.1, "punch": 0.42, "grit": 0.14, "decay_ms": 750.0, "glide_semitones": 0.0},
            "riser": {"duration_bars": 2.0, "style": "noise_sweep"},
            "impact": {"duration_sec": 2.0},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "808": "bass_control"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 0.95), (7.2, 0.68), (10, 0.84)],
            "snare": [(4.05, 0.9), (12.05, 0.92)], "clap": [(12.05, 0.42)],
            "hihat_closed": [(0, 0.68), (2.15, 0.48), (4, 0.64), (6.15, 0.48),
                             (8, 0.68), (10.15, 0.48), (12, 0.64), (14.15, 0.48)],
            "hihat_open": [(14.15, 0.45)], "perc": [(3.15, 0.38), (15.1, 0.35)],
            "808": [(0, 6, 0), (10, 5, 0)],
        },
    },
    "amapiano": {
        "label": "Amapiano", "bpm": 113.0, "default_key": "F#", "scale": "minor", "insert_offset": 1,
        "color": "#D4882A", "tags": ("amapiano", "log", "shaker", "afro"),
        "characters": {"kick": "subby", "snare": "short", "clap": "short", "hihat_closed": "bright",
                       "hihat_open": "bright", "perc": "short", "808": "punchy", "riser": "long", "impact": "long"},
        "synth_kinds": {"808": "log_drum", "hihat_closed": "shaker", "perc": "shaker"},
        "synth": {
            "kick": {"style": "amapiano", "pitch_hz": 48.0, "punch": 0.65, "duration_sec": 0.38},
            "snare": {"style": "rim", "tone_hz": 420.0, "snap": 0.65, "duration_sec": 0.14},
            "clap": {"style": "house", "tone_hz": 520.0, "snap": 0.82, "duration_sec": 0.18},
            "hihat_closed": {"brightness": 0.78, "tightness": 0.70, "duration_sec": 0.12},
            "hihat_open": {"brightness": 0.72, "duration_sec": 0.34},
            "perc": {"brightness": 0.62, "tightness": 0.55, "duration_sec": 0.15},
            "808": {"duration_sec": 0.55, "knock": 0.82, "warmth": 0.60, "decay_ms": 340.0},
            "riser": {"duration_bars": 4.0, "style": "noise_sweep"},
            "impact": {"duration_sec": 2.2},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "808": "bass_control"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 0.95), (4, 0.90), (8, 0.95), (12, 0.90)],
            "snare": [(6, 0.62), (14, 0.68)], "clap": [(4, 0.55), (12, 0.60)],
            "hihat_closed": _sixteenths(0.74, 0.42),
            "hihat_open": [(14, 0.45)],
            "perc": [(2, 0.58), (6, 0.52), (10, 0.60), (14, 0.54)],
            "808": [(0, 3, 0), (3, 3, 0), (7, 2, 4), (10, 3, 0), (13, 3, 7)],
        },
    },
    "afrobeats": {
        "label": "Afrobeats", "bpm": 105.0, "default_key": "A", "scale": "minor", "insert_offset": 1,
        "color": "#E06D2F", "tags": ("afrobeats", "afro", "shaker", "rim"),
        "characters": {"kick": "punchy", "snare": "short", "clap": "short", "hihat_closed": "bright",
                       "hihat_open": "bright", "perc": "short", "808": "tonal", "riser": "long", "impact": "long"},
        "synth_kinds": {"perc": "shaker"},
        "synth": {
            "kick": {"style": "house", "pitch_hz": 54.0, "punch": 0.78, "duration_sec": 0.34},
            "snare": {"style": "rim", "tone_hz": 460.0, "snap": 0.75, "duration_sec": 0.13},
            "clap": {"style": "house", "tone_hz": 540.0, "snap": 0.85, "duration_sec": 0.18},
            "hihat_closed": {"brightness": 0.72, "duration_sec": 0.05},
            "hihat_open": {"brightness": 0.70, "duration_sec": 0.30},
            "perc": {"brightness": 0.74, "tightness": 0.68, "duration_sec": 0.13},
            "808": {"duration_sec": 0.9, "punch": 0.60, "grit": 0.22, "decay_ms": 550.0},
            "riser": {"duration_bars": 2.0, "style": "noise_sweep"},
            "impact": {"duration_sec": 2.0},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "808": "bass_control"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (6, 0.84), (10, 0.92)],
            "snare": [(3, 0.88), (6, 0.70), (11, 0.90), (14, 0.74)], "clap": [(11, 0.55)],
            "hihat_closed": _eighths(0.68, 0.48),
            "hihat_open": [(14, 0.48)],
            "perc": _sixteenths(0.72, 0.44),
            "808": [(0, 6, 0), (6, 4, 0), (10, 6, -2)],
        },
    },
    "uk_garage": {
        "label": "UK Garage", "bpm": 132.0, "default_key": "G", "scale": "minor", "insert_offset": 1,
        "color": "#3A78C9", "tags": ("uk_garage", "ukg", "2step", "garage"),
        "characters": {"kick": "punchy", "snare": "bright", "clap": "bright", "hihat_closed": "short",
                       "hihat_open": "bright", "perc": "short", "808": "subby", "riser": "long", "impact": "long"},
        "synth": {
            "kick": {"style": "uk_garage", "pitch_hz": 56.0, "punch": 0.86, "duration_sec": 0.28},
            "snare": {"style": "rim", "tone_hz": 310.0, "snap": 0.86, "duration_sec": 0.16},
            "clap": {"style": "house", "tone_hz": 580.0, "snap": 0.94, "duration_sec": 0.18},
            "hihat_closed": {"brightness": 0.84, "duration_sec": 0.045},
            "hihat_open": {"brightness": 0.82, "duration_sec": 0.26},
            "perc": {"style": "rim", "tone_hz": 520.0, "snap": 0.55, "duration_sec": 0.10},
            "808": {"duration_sec": 0.75, "punch": 0.68, "grit": 0.28, "decay_ms": 480.0},
            "riser": {"duration_bars": 4.0, "style": "pitch_up"},
            "impact": {"duration_sec": 2.0},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "clap": "snare_crack", "808": "sub_mono_tight"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (7.28, 0.74), (10, 0.92)],
            "snare": [(4, 0.96), (9.28, 0.42), (12, 0.96), (15.28, 0.40)],
            "clap": [(4, 0.75), (12, 0.75)],
            "hihat_closed": [(0, 0.80), (3.28, 0.58), (4, 0.72), (6, 0.64),
                             (8, 0.80), (11.28, 0.58), (12, 0.72), (14, 0.64)],
            "hihat_open": [(2, 0.62), (10, 0.62)],
            "perc": [(7.28, 0.48), (15.28, 0.46)],
            "808": [(0, 3, 0), (3, 3, 2), (7, 3, 0), (10, 4, 4), (14, 2, 2)],
        },
    },
    "melodic_techno": {
        "label": "Melodic Techno", "bpm": 126.0, "default_key": "F", "scale": "minor", "insert_offset": 1,
        "color": "#384E77", "tags": ("melodic_techno", "techno", "afterlife", "acid"),
        "characters": {"kick": "punchy", "snare": "short", "clap": "dark", "hihat_closed": "short",
                       "hihat_open": "bright", "perc": "tonal", "808": "subby", "riser": "long", "impact": "dark"},
        "synth": {
            "kick": {"style": "melodic_techno", "pitch_hz": 50.0, "punch": 0.90, "duration_sec": 0.40},
            "snare": {"style": "dnb", "tone_hz": 230.0, "snap": 0.68, "duration_sec": 0.16},
            "clap": {"style": "house", "tone_hz": 490.0, "snap": 0.92, "duration_sec": 0.24},
            "hihat_closed": {"brightness": 0.82, "duration_sec": 0.04},
            "hihat_open": {"brightness": 0.86, "duration_sec": 0.30},
            "perc": {"style": "house", "tone_hz": 440.0, "snap": 0.35, "duration_sec": 0.11},
            "808": {"duration_sec": 0.55, "punch": 0.52, "grit": 0.42, "decay_ms": 320.0},
            "riser": {"duration_bars": 4.0, "style": "noise_sweep"},
            "impact": {"duration_sec": 3.0},
        },
        "fx_chains": {"kick": "kick_punch", "clap": "snare_crack", "808": "sub_mono_tight"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (4, 1.0), (8, 1.0), (12, 1.0)],
            "snare": [], "clap": [(4, 0.78), (12, 0.78)],
            "hihat_closed": [(s, 0.52 if s % 2 else 0.36) for s in (0.0, 1.0, 3.0, 4.0, 5.0, 7.0,
                                                                     8.0, 9.0, 11.0, 12.0, 13.0, 15.0)],
            "hihat_open": [(2, 0.76), (6, 0.76), (10, 0.76), (14, 0.76)],
            "perc": [(3, 0.44), (11, 0.44)],
            "808": [(1, 1, 0), (2, 1, 0), (3, 1, 0), (5, 1, 0), (6, 1, 0), (7, 1, 0),
                    (9, 1, 0), (10, 1, 0), (11, 1, 0), (13, 1, 0), (14, 1, 0), (15, 1, 4)],
        },
    },
    "rnb_neosoul": {
        "label": "R&B / Neo-Soul", "bpm": 84.0, "default_key": "D", "scale": "dorian", "insert_offset": 1,
        "color": "#9B4D7A", "tags": ("neosoul", "neo_soul", "rnb", "soul", "dilla"),
        "characters": {"kick": "subby", "snare": "dark", "clap": "dark", "hihat_closed": "short",
                       "hihat_open": "dark", "perc": "tonal", "808": "tonal", "riser": "long", "impact": "dark"},
        "synth": {
            "kick": {"style": "boom_bap", "pitch_hz": 52.0, "punch": 0.62, "duration_sec": 0.42},
            "snare": {"style": "boom_bap", "tone_hz": 182.0, "snap": 0.58, "duration_sec": 0.24},
            "clap": {"style": "boom_bap", "tone_hz": 430.0, "snap": 0.80, "duration_sec": 0.22},
            "hihat_closed": {"brightness": 0.50, "duration_sec": 0.06},
            "hihat_open": {"brightness": 0.48, "duration_sec": 0.36},
            "perc": {"style": "rim", "tone_hz": 380.0, "snap": 0.42, "duration_sec": 0.12},
            "808": {"duration_sec": 1.6, "punch": 0.42, "grit": 0.14, "decay_ms": 1150.0},
            "riser": {"duration_bars": 2.0, "style": "sub_swell"},
            "impact": {"duration_sec": 2.4},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "clap": "snare_crack", "808": "bass_control"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 0.96), (6.22, 0.68), (9.18, 0.82)],
            "snare": [(4.12, 0.90), (12.14, 0.92)],
            "clap": [(12.14, 0.48)],
            "hihat_closed": [(0, 0.68), (2.22, 0.46), (4.06, 0.64), (6.22, 0.46),
                             (8, 0.68), (10.22, 0.46), (12.06, 0.64), (14.22, 0.48)],
            "hihat_open": [(14.22, 0.44)],
            "perc": [(3.22, 0.38), (11.22, 0.40)],
            "808": [(0, 6, 0), (6, 3, 2), (9, 5, 4), (14, 2, 2)],
        },
    },
    "phonk": {
        "label": "Phonk", "bpm": 142.0, "default_key": "C#", "scale": "phrygian", "insert_offset": 1,
        "color": "#7B1E3C", "tags": ("phonk", "memphis", "cowbell", "drift"),
        "characters": {"kick": "punchy", "snare": "bright", "clap": "bright", "hihat_closed": "short",
                       "hihat_open": "bright", "perc": "tonal", "808": "subby", "riser": "long", "impact": "dark"},
        "synth_kinds": {"perc": "cowbell"},
        "synth": {
            "kick": {"style": "phonk", "pitch_hz": 50.0, "punch": 0.92, "duration_sec": 0.34},
            "snare": {"style": "phonk", "tone_hz": 195.0, "snap": 0.88, "duration_sec": 0.22},
            "clap": {"style": "trap", "tone_hz": 470.0, "snap": 0.92, "duration_sec": 0.20},
            "hihat_closed": {"brightness": 0.80, "duration_sec": 0.045},
            "hihat_open": {"brightness": 0.74, "duration_sec": 0.32},
            "perc": {"duration_sec": 0.32, "decay_ms": 210.0, "grit": 0.55},
            "808": {"duration_sec": 1.6, "punch": 0.82, "grit": 0.82, "decay_ms": 1150.0},
            "riser": {"duration_bars": 2.0, "style": "sub_swell"},
            "impact": {"duration_sec": 2.8},
        },
        "fx_chains": {"kick": "kick_punch", "snare": "snare_crack", "clap": "snare_crack", "808": "sub_mono_tight"},
        "bus_chain": "drum_bus",
        "pattern": {
            "kick": [(0, 1.0), (6, 0.84), (10, 0.94)],
            "snare": [(8, 1.0)], "clap": [(8, 0.82)],
            "hihat_closed": [*_eighths(0.76, 0.56)[:6], (12, 0.74), (13, 0.58), (13.5, 0.62),
                             (14, 0.72), (14.5, 0.64), (15, 0.74), (15.5, 0.78)],
            "hihat_open": [(6, 0.56)],
            "perc": [(0, 0.86), (3, 0.78), (6, 0.82), (8, 0.74), (11, 0.84), (14, 0.80)],
            "808": [(0, 6, 0), (6, 4, 1), (10, 6, 0)],
        },
    },
}

_STYLE_ALIASES = {
    "darktrap": "dark_trap", "dark": "dark_trap",
    "drill": "uk_drill", "ukdrill": "uk_drill",
    "drum_and_bass": "dnb", "drum_n_bass": "dnb", "drumandbass": "dnb", "jungle": "dnb",
    "boombap": "boom_bap", "hiphop": "boom_bap", "hip_hop": "boom_bap",
    "lo_fi": "lofi", "lofi_hip_hop": "lofi", "lo_fi_hip_hop": "lofi", "chillhop": "lofi", "chill_hop": "lofi",
    "r&b": "rnb", "r_n_b": "rnb", "randb": "rnb", "soul": "rnb",
    "deep_house": "house", "tech_house": "house", "edm": "pop",
    "afrobeat": "afrobeats", "afro": "afrobeats",
    "ukg": "uk_garage", "2step": "uk_garage", "2_step": "uk_garage", "garage": "uk_garage", "ukg_2step": "uk_garage",
    "afterlife": "melodic_techno", "acid_techno": "melodic_techno", "melodic_tech": "melodic_techno",
    "neosoul": "rnb_neosoul", "neo_soul": "rnb_neosoul", "neo_rnb": "rnb_neosoul", "rnb_neo_soul": "rnb_neosoul",
    "drift_phonk": "phonk", "memphis": "phonk", "memphis_phonk": "phonk",
}
STYLE_ALIASES = _STYLE_ALIASES

_NOTE_PCS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_KEY_RE = re.compile(r"^\s*([A-Ga-g])\s*([#♯b♭]?)\s*(.*?)\s*$")
_PREVIEW_RATE = 44100
_PREVIEW_PEAK = 10.0 ** (-1.0 / 20.0)
_MAX_PREVIEW_SOURCE_SEC = 3.0
_KSDATAFORMAT_SUBTYPE_PCM = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def list_styles() -> list[dict[str, Any]]:
    """Every kit style with its defaults (for docs and pickers)."""
    return [
        {"style": name, "label": bp["label"], "bpm": bp["bpm"], "default_key": bp["default_key"],
         "scale": bp["scale"], "fx_chains": dict(bp["fx_chains"]), "bus_chain": bp.get("bus_chain")}
        for name, bp in KIT_STYLES.items()
    ]


def resolve_style(style: str) -> str:
    key = str(style or "").strip().lower().replace("-", "_").replace(" ", "_")
    key = _STYLE_ALIASES.get(key, key)
    if key not in KIT_STYLES:
        raise ValueError(f"Unknown kit style {style!r}; choose from {', '.join(KIT_STYLES)}")
    return key


def parse_key(key: str | None, scale: str | None = None) -> tuple[str | None, str | None]:
    """`("F#", "minor")` from text such as "F#m", "Gb minor", "c", "A major".

    Returns `(None, scale)` for an empty key. A scale named in `key` wins over `scale`.
    """
    if key is None or not str(key).strip():
        return None, _norm_scale(scale)
    m = _KEY_RE.match(str(key))
    if not m:
        raise ValueError(f"Could not parse key {key!r} (e.g. 'F#', 'Gb minor', 'Am')")
    letter, acc, rest = m.group(1).upper(), m.group(2), m.group(3).strip().lower()
    pc = _NOTE_PCS[letter]
    if acc in ("#", "♯"):
        pc += 1
    elif acc in ("b", "♭"):
        pc -= 1
    root = _SHARP_NAMES[pc % 12]
    named: str | None = None
    if rest in ("m", "min", "minor", "-", "mi", "aeolian"):
        named = "minor"
    elif rest in ("maj", "major", "ma", "ionian"):
        named = "major"
    elif rest:
        named = _norm_scale(rest)
        if named not in SCALES:
            raise ValueError(f"Could not parse key {key!r}: unknown scale {rest!r}")
    return root, named or _norm_scale(scale)


def _norm_scale(scale: str | None) -> str | None:
    if scale is None or not str(scale).strip():
        return None
    s = str(scale).strip().lower().replace(" ", "_").replace("-", "_")
    return {"min": "minor", "aeolian": "minor", "maj": "major", "ionian": "major",
            "natural_minor": "minor", "harmonic": "harmonic_minor"}.get(s, s)


def _normalize_root(note: Any) -> str | None:
    """Normalize a pitch-class or note label (e.g. 'Bb', 'Eb2', 'F♯', 'db') to `_SHARP_NAMES`, or None."""
    if note is None:
        return None
    text = str(note).strip()
    if not text:
        return None
    m = re.match(r"^([A-Ga-g])\s*([#♯b♭]?)(?:-?\d+)?$", text)
    if not m:
        return None
    pc = _NOTE_PCS[m.group(1).upper()]
    acc = m.group(2)
    if acc in ("#", "♯"):
        pc += 1
    elif acc in ("b", "♭"):
        pc -= 1
    return _SHARP_NAMES[pc % 12]


def root_note_for_808(root: str) -> str:
    """Scientific-pitch 808 root in the 40–80 Hz sweet spot: E1..D#2 (C2 = 65.4 Hz)."""
    norm = _normalize_root(root)
    if norm is None:
        raise ValueError(f"Unknown root note {root!r}")
    pc = _SHARP_NAMES.index(norm)
    octave = 1 if pc >= 4 else 2
    return f"{norm}{octave}"


def _note_name_to_midi(note: str) -> int:
    """Convert scientific-pitch note name (e.g. 'F#1', 'C2', 'Bb1') to MIDI 0..127."""
    m = re.fullmatch(r"\s*([A-Ga-g][#♯b♭]?)(-?\d+)\s*", str(note))
    if not m:
        raise ValueError(f"Invalid note name {note!r}")
    norm = _normalize_root(m.group(1))
    if norm is None:
        raise ValueError(f"Invalid note name {note!r}")
    octave = int(m.group(2))
    return max(0, min(127, (octave + 1) * 12 + _SHARP_NAMES.index(norm)))


def _degree_semitones(degree: int, scale: str) -> int:
    steps = SCALES.get(scale, SCALES["minor"])
    octave, idx = divmod(int(degree), len(steps))
    return steps[idx] + 12 * octave


def _check_flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _default_output_dir(style: str, project_path: Path | None) -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if project_path is not None:
        return project_path.parent / "fLMCP Kits" / f"{project_path.stem}-{style}-{stamp}"
    from . import paths

    return paths.user_data_dir() / "fLMCP Kits" / f"{style}-{stamp}"


def _unique_path(folder: Path, stem: str, suffix: str = ".wav") -> Path:
    candidate = folder / f"{stem}{suffix}"
    n = 2
    while candidate.exists():
        candidate = folder / f"{stem}_{n}{suffix}"
        n += 1
    return candidate


# ---------------------------------------------------------------------------
# Slot filling
# ---------------------------------------------------------------------------


def _name_ok(item: dict[str, Any], info: dict[str, Any]) -> bool:
    hay = f"{item.get('filename', '')} {item.get('folder', '')}".casefold().replace("-", "_")
    if any(word in hay for word in info.get("exclude", ())):
        return False
    required = info.get("require")
    return not required or any(word in hay for word in required)


class _SampleSearch:
    """`sample_library.search_samples` with one 'index missing' note instead of one per slot."""

    def __init__(self, db_path: str | Path | None, warnings: list[str]) -> None:
        self.db_path = Path(db_path).expanduser() if db_path else None
        self.warnings = warnings
        self.disabled = False

    def __call__(self, **kwargs: Any) -> list[dict[str, Any]]:
        if self.disabled:
            return []
        try:
            from . import sample_library

            res = sample_library.search_samples(db_path=self.db_path, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a broken index must not stop the kit
            self.disabled = True
            self.warnings.append(f"Sample library search failed ({exc}); using presets/synthesis instead.")
            return []
        if not res.get("ok"):
            self.disabled = True
            self.warnings.append(str(res.get("error") or "Sample library unavailable")
                                 + " Synthesizing or using presets instead.")
            return []
        return list(res.get("results") or [])


def _search_slot(search: _SampleSearch, slot: str, blueprint: dict[str, Any], *,
                 root: str | None, need_key: bool) -> dict[str, Any] | None:
    info = SLOT_INFO[slot]
    character = blueprint["characters"].get(slot)
    attempts: list[dict[str, Any]] = []
    for tag in blueprint.get("tags", ()):
        attempts.append({"query": tag, "character": character})
    attempts.append({"query": "", "character": character})
    for attempt in attempts:
        kwargs: dict[str, Any] = {"category": info["category"], "limit": 25, **attempt}
        if need_key:
            if root is None:
                return None
            kwargs["key"] = root
        if slot not in ("riser", "impact"):
            kwargs["duration_max"] = 4.0 if slot == "808" else 2.5
        for item in search(**kwargs):
            if not _name_ok(item, info):
                continue
            item_path = item.get("path")
            if not item_path:
                continue
            try:
                from . import path_guard

                path_guard.guard_path(str(item_path), mode="read", purpose="kit sample", allow_missing=True)
            except ValueError:
                continue
            return item
        if search.disabled:
            return None
    return None


def _search_patch_808(query_db: str | Path | None, warnings: list[str]) -> dict[str, Any] | None:
    try:
        from . import patch_mine
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Patch Mine unavailable ({exc}).")
        return None
    attempts = ({"query": "808", "role": "bass"}, {"query": "", "role": "808"}, {"query": "808"},
                {"query": "", "role": "bass"})
    missing_on_disk = 0
    for attempt in attempts:
        try:
            res = patch_mine.search_patches(kind="generator", limit=10, db_path=query_db, **attempt)
        except Exception as exc:  # noqa: BLE001 - a corrupt index is a warning, not a failure
            warnings.append(f"Patch Mine search failed ({exc}).")
            return None
        for row in res.get("results") or []:
            src = str(row.get("source_path") or "")
            if not src.lower().endswith((".fst", ".flp")):
                continue
            try:
                from . import path_guard

                guarded = path_guard.guard_path(src, mode="read", purpose="808 patch", allow_missing=True)
            except ValueError:
                continue
            if not guarded.is_file():
                missing_on_disk += 1
                continue
            return {
                "id": row.get("id"),
                "name": row.get("name"),
                "plugin": row.get("plugin"),
                "origin": row.get("origin"),
                "source_kind": row.get("source_kind"),
                "source_path": src,
                "channel_index": row.get("channel_index"),
                "role_tags": row.get("role_tags") or [],
            }
    if missing_on_disk:
        warnings.append(
            f"Patch Mine returned {missing_on_disk} 808 candidate(s), but none exist on disk; re-index Patch Mine."
        )
    return None


class _Synth:
    """`audio_synth.synthesize_one_shot` that gives up after the first missing-dependency error."""

    def __init__(self, warnings: list[str]) -> None:
        self.warnings = warnings
        self.unavailable: str | None = None

    def __call__(self, kind: str, path: Path, params: dict[str, Any]) -> dict[str, Any] | None:
        if self.unavailable:
            return None
        try:
            from . import audio_synth

            return audio_synth.synthesize_one_shot(kind, path, **params)
        except (ImportError, RuntimeError) as exc:
            text = str(exc)
            if isinstance(exc, ImportError) or "numpy" in text or "pip install" in text:
                self.unavailable = text or type(exc).__name__
                self.warnings.append(
                    "One-shot synthesis needs the audio extra (pip install \"flmcp-studio[audio]\"); "
                    f"unfilled slots stay empty ({self.unavailable})."
                )
                return None
            self.warnings.append(f"Synthesizing {kind} failed: {exc}")
            return None
        except (ValueError, OSError) as exc:
            self.warnings.append(f"Synthesizing {kind} failed: {exc}")
            return None


def _synth_kind(slot: str, blueprint: dict[str, Any]) -> str:
    override = (blueprint.get("synth_kinds") or {}).get(slot)
    return str(override) if override else str(SLOT_INFO[slot]["synth_kind"])


def _synth_params(slot: str, blueprint: dict[str, Any], *, root: str, bpm: float) -> dict[str, Any]:
    params = dict(blueprint["synth"].get(slot) or {})
    if slot == "808":
        params["root_note"] = root_note_for_808(root)
    elif slot == "riser":
        params["bpm"] = max(40.0, min(300.0, float(bpm)))
        if params.get("style") == "sub_swell":
            params.setdefault("root_note", root_note_for_808(root))
        elif params.get("style") == "pitch_up":
            params.setdefault("root_note", f"{root}2")
    elif slot == "impact":
        params.setdefault("root_note", f"{root}1")
    return params


# ---------------------------------------------------------------------------
# Stdlib WAV preview
# ---------------------------------------------------------------------------


def _read_wav_frames(path: Path, max_sec: float = _MAX_PREVIEW_SOURCE_SEC) -> tuple[list[float], list[float], int]:
    """Decode a PCM (8/16/24/32-bit) or float WAV into two float channel lists.

    Streams only the chunk headers and up to `max_sec` seconds of sample data so
    large stems are never loaded into RAM. Raises ValueError for compressed or
    malformed WAVs.
    """
    if isinstance(max_sec, bool) or not math.isfinite(max_sec) or max_sec <= 0.0:
        raise ValueError("max_sec must be a positive finite number")
    fmt: tuple[int, int, int, int] | None = None
    data_info: tuple[int, int] | None = None
    with open(path, "rb") as fh:
        file_size = fh.seek(0, os.SEEK_END)
        fh.seek(0)
        riff_hdr = fh.read(12)
        if len(riff_hdr) < 12 or riff_hdr[:4] != b"RIFF" or riff_hdr[8:12] != b"WAVE":
            raise ValueError("not a RIFF/WAVE file")
        pos = 12
        while pos + 8 <= file_size:
            fh.seek(pos)
            chunk_hdr = fh.read(8)
            if len(chunk_hdr) < 8:
                break
            cid = chunk_hdr[:4]
            size = struct.unpack_from("<I", chunk_hdr, 4)[0]
            data_start = pos + 8
            if cid == b"fmt " and fmt is None:
                body = fh.read(min(size, 64))
                if len(body) >= 16:
                    tag, channels, rate, _byte_rate, _align, bits = struct.unpack_from("<HHIIHH", body, 0)
                    if tag == 0xFFFE:
                        if len(body) < 40:
                            raise ValueError("truncated WAVE_FORMAT_EXTENSIBLE fmt chunk")
                        subformat = body[24:40]
                        if subformat == _KSDATAFORMAT_SUBTYPE_PCM:
                            tag = 1
                        elif subformat == _KSDATAFORMAT_SUBTYPE_IEEE_FLOAT:
                            tag = 3
                        else:
                            raise ValueError("unsupported WAVE_FORMAT_EXTENSIBLE SubFormat GUID")
                    fmt = (tag, channels, rate, bits)
            elif cid == b"data" and data_info is None:
                data_info = (data_start, min(size, max(0, file_size - data_start)))
            if fmt is not None and data_info is not None:
                break
            next_pos = data_start + size + (size & 1)
            if next_pos <= pos or next_pos > file_size:
                break
            pos = next_pos

        if fmt is None or data_info is None:
            raise ValueError("WAV has no fmt/data chunk")
        tag, channels, rate, bits = fmt
        if channels < 1 or channels > 64 or rate < 1000 or rate > 768000:
            raise ValueError("unsupported WAV layout")
        width = bits // 8
        if (tag, bits) not in ((1, 8), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64)):
            raise ValueError(f"unsupported WAV encoding (format {tag}, {bits}-bit)")
        frame_bytes = width * channels
        data_offset, avail_bytes = data_info
        frames = min(avail_bytes // frame_bytes, int(max_sec * rate))
        fh.seek(data_offset)
        payload = fh.read(frames * frame_bytes)
        frames = len(payload) // frame_bytes
        payload = payload[:frames * frame_bytes]

    if tag == 3:
        samples = array.array("f" if bits == 32 else "d")
        samples.frombytes(payload)
        if sys.byteorder != "little":
            samples.byteswap()
        left = [samples[i * channels] if math.isfinite(samples[i * channels]) else 0.0 for i in range(frames)]
        right = left if channels == 1 else [
            samples[i * channels + 1] if math.isfinite(samples[i * channels + 1]) else 0.0 for i in range(frames)
        ]
        return left, right, rate
    if bits == 8:
        values: Any = [b - 128 for b in payload]
        scale = 1.0 / 128.0
    elif bits == 16:
        values = array.array("h")
        values.frombytes(payload)
        if sys.byteorder != "little":
            values.byteswap()
        scale = 1.0 / 32768.0
    elif bits == 24:
        values = [int.from_bytes(payload[i:i + 3], "little", signed=True) for i in range(0, len(payload), 3)]
        scale = 1.0 / 8388608.0
    else:
        values = array.array("i")
        values.frombytes(payload)
        if sys.byteorder != "little":
            values.byteswap()
        scale = 1.0 / 2147483648.0
    left = [values[i * channels] * scale for i in range(frames)]
    right = left if channels == 1 else [values[i * channels + 1] * scale for i in range(frames)]
    return left, right, rate


def _resample(x: list[float], ratio: float) -> list[float]:
    """Linear-interpolated resample by `ratio` (output length = len / ratio)."""
    if abs(ratio - 1.0) < 1e-9 or len(x) < 2:
        return list(x)
    n_out = max(1, int(len(x) / ratio))
    out = [0.0] * n_out
    last = len(x) - 1
    for i in range(n_out):
        t = i * ratio
        j = int(t)
        if j >= last:
            out[i] = x[last]
            continue
        frac = t - j
        out[i] = x[j] + (x[j + 1] - x[j]) * frac
    return out


def render_kit_preview(
    slots: dict[str, str | Path],
    *,
    pattern: dict[str, list[Any]],
    bpm: float,
    output_path: str | Path,
    scale: str = "minor",
    bars: int = 1,
    tail_sec: float = 0.6,
) -> dict[str, Any]:
    """Mix a short audition of a kit with the stdlib only (no numpy).

    `slots` maps slot names to WAV paths; `pattern` is a style's 16-step check pattern.
    Pitched (808) hits are resampled to their scale degree and cut by the next 808 hit.
    Writes a 16-bit stereo 44.1 kHz WAV peak-normalized to -1 dBFS.
    """
    if isinstance(bpm, bool) or not math.isfinite(bpm) or not 20.0 <= bpm <= 400.0:
        raise ValueError("bpm must be between 20 and 400")
    if (isinstance(tail_sec, bool) or not isinstance(tail_sec, (int, float))
            or not math.isfinite(tail_sec) or tail_sec < 0.0 or tail_sec > 60.0):
        raise ValueError("tail_sec must be a finite number between 0 and 60")
    bars = max(1, min(4, int(bars)))
    sr = _PREVIEW_RATE
    step_sec = 60.0 / bpm / 4.0
    total = int((bars * 16 * step_sec + tail_sec) * sr)
    left = [0.0] * total
    right = [0.0] * total
    used: list[str] = []
    skipped: dict[str, str] = {}
    for slot, src in slots.items():
        hits = pattern.get(slot) or []
        gain = float(SLOT_INFO.get(slot, {}).get("gain", 0.5))
        if not hits or gain <= 0.0:
            continue
        try:
            l_src, r_src, rate = _read_wav_frames(Path(src))
        except (OSError, ValueError) as exc:
            skipped[slot] = str(exc)
            continue
        if rate != sr:
            l_src, r_src = _resample(l_src, rate / sr), _resample(r_src, rate / sr)
        events: list[tuple[float, float, int | None, float]] = []  # start_sec, vel, max_frames, ratio
        if slot in PITCHED_SLOTS:
            ordered = sorted(hits, key=lambda h: h[0])
            starts = [float(h[0]) + 16.0 * b for b in range(bars) for h in ordered]
            info = [(h[1], h[2]) for _b in range(bars) for h in ordered]
            for i, start in enumerate(starts):
                length_steps, degree = info[i]
                nxt = starts[i + 1] if i + 1 < len(starts) else None
                end = start + float(length_steps)
                if nxt is not None:
                    end = min(end, nxt)
                ratio = 2.0 ** (_degree_semitones(int(degree), scale) / 12.0)
                events.append((start * step_sec, 0.9, int((end - start) * step_sec * sr), ratio))
        else:
            for b in range(bars):
                for step, vel in hits:
                    events.append(((float(step) + 16.0 * b) * step_sec, float(vel), None, 1.0))
        cache: dict[float, tuple[list[float], list[float]]] = {}
        for start_sec, vel, max_frames, ratio in events:
            if ratio not in cache:
                cache[ratio] = (_resample(l_src, ratio), _resample(r_src, ratio))
            l_hit, r_hit = cache[ratio]
            n = len(l_hit) if max_frames is None else min(len(l_hit), max_frames)
            begin = int(start_sec * sr)
            n = min(n, total - begin)
            if n <= 0:
                continue
            fade = min(n, int(0.006 * sr)) if max_frames is not None else 0
            g = gain * vel
            for k in range(n):
                w = g
                if fade and k >= n - fade:
                    w *= (n - k) / fade
                left[begin + k] += l_hit[k] * w
                right[begin + k] += r_hit[k] * w
        used.append(slot)
    if not used:
        raise ValueError("No readable WAV one-shots to preview" + (f": {skipped}" if skipped else ""))
    peak = max(
        max((abs(v) for v in left if math.isfinite(v)), default=0.0),
        max((abs(v) for v in right if math.isfinite(v)), default=0.0),
        1e-9,
    )
    norm = _PREVIEW_PEAK / peak
    pcm = array.array("h", bytes(4 * total))
    for i in range(total):
        lv = left[i] * norm * 32767 if math.isfinite(left[i]) else 0.0
        rv = right[i] * norm * 32767 if math.isfinite(right[i]) else 0.0
        pcm[2 * i] = int(max(-32767, min(32767, round(lv if math.isfinite(lv) else 0.0))))
        pcm[2 * i + 1] = int(max(-32767, min(32767, round(rv if math.isfinite(rv) else 0.0))))
    if sys.byteorder != "little":
        pcm.byteswap()
    out = Path(output_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    moved = False
    try:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp, out)
        moved = True
    finally:
        if not moved:
            try:
                tmp.unlink()
            except OSError:
                pass
    return {"ok": True, "path": str(out), "duration_sec": round(total / sr, 3), "bars": bars,
            "bpm": bpm, "slots": used, "skipped": skipped}


# ---------------------------------------------------------------------------
# FLP staging
# ---------------------------------------------------------------------------


def _default_tx_manager() -> Any:
    """The `project_tx_*` tools' manager when available, so a staged kit can be committed there."""
    try:
        from .tools.project import get_tx_manager

        return get_tx_manager()
    except Exception:  # noqa: BLE001 - tools layer missing (tests, embedded use)
        global _FALLBACK_TX
        if _FALLBACK_TX is None:
            from . import flp_transaction

            _FALLBACK_TX = flp_transaction.FlpTransactionManager()
        return _FALLBACK_TX


_FALLBACK_TX: Any = None


def _free_mixer_tracks(info: dict[str, Any], count: int, offset: int) -> list[int | None]:
    """`count` sequential inserts from `offset` that no channel routes to and no FX slot uses."""
    used: set[int] = set()
    for ch in info.get("channels") or []:
        mt = ch.get("mixer_track")
        if isinstance(mt, int) and mt > 0:
            used.add(mt)
    mixer = info.get("mixer_tracks") or []
    for track in mixer:
        if track.get("slots") or (track.get("name") and not re.fullmatch(r"(?i)insert \d+", str(track["name"]))):
            used.add(int(track["index"]))
    # FL 2026 projects may have only 16 inserts; leave Master (0) and the hidden "Current" track alone.
    limit = len(mixer) - 2 if len(mixer) >= 3 else 125
    limit = max(1, min(125, limit))
    out: list[int | None] = []
    track = max(1, int(offset))
    while len(out) < count:
        while track <= limit and track in used:
            track += 1
        if track > limit:
            out.append(None)
            continue
        out.append(track)
        used.add(track)
        track += 1
    return out


def _planned_tracks(count: int, offset: int) -> list[int]:
    start = max(1, int(offset))
    return [min(125, start + i) for i in range(count)]


def _pattern_notes(slot: str, channel: int, pattern: dict[str, list[Any]], scale: str,
                   bars: int = 1, base_midi: int = 60) -> list[dict[str, Any]]:
    notes: list[dict[str, Any]] = []
    hits = pattern.get(slot) or []
    for b in range(bars):
        if slot in PITCHED_SLOTS:
            ordered = sorted(hits, key=lambda h: h[0])
            for i, hit in enumerate(ordered):
                step, length, degree = hit[0], hit[1], hit[2]
                slide_st = hit[3] if len(hit) >= 4 else None
                nxt = ordered[i + 1][0] if i + 1 < len(ordered) else 16
                length = min(float(length), float(nxt) - float(step)) or float(length)
                midi = max(0, min(127, int(base_midi) + _degree_semitones(int(degree), scale)))
                start_bar = b + float(step) / 16.0
                length_bars = length / 16.0
                notes.append({"channel": channel, "midi": midi,
                              "start_bar": start_bar, "length_bars": length_bars,
                              "velocity": 0.85})
                if slide_st:
                    slide_midi = max(0, min(127, midi + int(slide_st)))
                    slide_start = start_bar + length_bars * 0.55
                    slide_len = max(1.0 / 32.0, length_bars * 0.35)
                    notes.append({"channel": channel, "midi": slide_midi,
                                  "start_bar": slide_start, "length_bars": slide_len,
                                  "velocity": 0.82, "slide": True})
        else:
            for step, vel in hits:
                notes.append({"channel": channel, "midi": 60, "start_bar": b + float(step) / 16.0,
                              "length_bars": 1.0 / 16.0, "velocity": round(float(vel), 3)})
    return notes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def build_kit(
    *,
    style: str = "trap",
    key: str | None = None,
    scale: str = "minor",
    bpm: float | None = None,
    project_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    include_808: bool = True,
    prefer_local_samples: bool = True,
    synthesize_missing: bool = True,
    use_patch_mine: bool = True,
    preview_wav: bool = True,
    commit: bool = False,
    reopen: bool = False,
    db_path: str | Path | None = None,
    include_fx_slots: bool = False,
    graft_808_patch: bool = False,
    insert_offset: int | None = None,
    patch_db_path: str | Path | None = None,
    tx_manager: Any = None,
    check_changed_fn: Callable[[], Any] | None = None,
    reopen_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Assemble a style-matched kit and optionally stage it into a saved `.flp`.

    `style` is one of `KIT_STYLES`. `key` ("F#", "Gb minor", "Am") tunes the 808; with
    `project_path` and no `key`/`bpm`, both come from the project's memory (and the
    project's own tempo). `include_fx_slots` adds the riser and impact slots. `db_path` is
    the sample index, `patch_db_path` the Patch Mine index. Without `project_path`
    nothing touches a project. With it, the kit is staged in an `flp_transaction` and
    previewed; `commit=True` writes it (archiving the previous version) and
    `reopen=True` asks FL to reload it. `tx_manager`, `check_changed_fn` and `reopen_fn`
    override the shared project-transaction plumbing (mainly for tests).
    """
    for flag, value in (("include_808", include_808), ("prefer_local_samples", prefer_local_samples),
                        ("synthesize_missing", synthesize_missing), ("use_patch_mine", use_patch_mine),
                        ("preview_wav", preview_wav), ("commit", commit), ("reopen", reopen),
                        ("include_fx_slots", include_fx_slots), ("graft_808_patch", graft_808_patch)):
        _check_flag(flag, value)
    style_key = resolve_style(style)
    bp = KIT_STYLES[style_key]
    warnings: list[str] = []
    inherited: dict[str, Any] = {}

    project: Path | None = None
    project_info: dict[str, Any] | None = None
    if project_path is not None:
        project = Path(project_path).expanduser()
        if project.suffix.lower() != ".flp":
            raise ValueError("project_path must be a saved .flp file")
        if not project.is_file():
            raise ValueError(f"Project file not found: {project}")
        project = project.resolve()

    if project is not None and (key is None or bpm is None):
        try:
            from . import project_memory

            ctx = (project_memory.load_memory(flp_path=project) or {}).get("musical_context") or {}
        except Exception as exc:  # noqa: BLE001 - memory is a convenience
            warnings.append(f"Project memory unavailable ({exc}).")
            ctx = {}
        if key is None and ctx.get("key"):
            key = str(ctx["key"])
            inherited["key"] = key
            if ctx.get("scale"):
                scale = str(ctx["scale"])
                inherited["scale"] = scale
        if bpm is None and ctx.get("bpm"):
            bpm = float(ctx["bpm"])
            inherited["bpm"] = bpm
    if project is not None:
        from . import flp_parser

        project_info = flp_parser.inspect_flp(project)
        if not project_info.get("ok"):
            raise ValueError(f"Project can't be parsed as an FLP: {project_info.get('error')}")
        if bpm is None and project_info.get("tempo"):
            bpm = float(project_info["tempo"])
            inherited["bpm"] = bpm
            inherited["bpm_source"] = "project_tempo"

    root, scale_name = parse_key(key, scale)
    if root is None:
        root, style_scale = parse_key(bp["default_key"], bp["scale"])
        # `scale` defaults to "minor"; only an explicit other scale overrides the style's own.
        if not inherited.get("scale") and (scale_name or "minor") == "minor":
            scale_name = style_scale
        inherited["key_source"] = "style_default"
    assert root is not None
    scale_name = scale_name or "minor"
    if scale_name not in SCALES:
        warnings.append(f"Unknown scale {scale_name!r}; 808 check notes use natural minor.")
    if bpm is None:
        bpm = float(bp["bpm"])
    bpm = float(bpm)
    if not math.isfinite(bpm) or not 20.0 <= bpm <= 400.0:
        raise ValueError("bpm must be between 20 and 400")

    out_dir = Path(output_dir).expanduser() if output_dir is not None else _default_output_dir(style_key, project)
    slot_names = [s for s in CORE_SLOTS if include_808 or s != "808"]
    if include_fx_slots:
        slot_names.extend(OPTIONAL_SLOTS)

    search = _SampleSearch(db_path, warnings)
    synth = _Synth(warnings)
    slots: list[dict[str, Any]] = []
    for slot in slot_names:
        info = SLOT_INFO[slot]
        entry: dict[str, Any] = {
            "slot": slot, "source": None, "path": None,
            "color": info["color"],
        }
        fx_chain = bp["fx_chains"].get(slot)
        if fx_chain:
            entry["fx_chain"] = fx_chain
        pitched = slot in PITCHED_SLOTS
        if pitched:
            entry["root_note"] = root_note_for_808(root)
            entry["key"] = f"{root} {scale_name}"
        off_key: dict[str, Any] | None = None
        if pitched and graft_808_patch:
            if not use_patch_mine:
                warnings.append(
                    "graft_808_patch=True requested, but use_patch_mine=False; falling back to samples/synthesis."
                )
            else:
                cand = _search_patch_808(patch_db_path, warnings)
                if cand is not None:
                    entry["patch_candidate"] = cand
                    entry["source"] = "patch_mine"
                else:
                    warnings.append(
                        "graft_808_patch=True requested, but no valid 808 patch candidate is available; "
                        "falling back to samples/synthesis."
                    )
        if entry["source"] is None and prefer_local_samples:
            found = _search_slot(search, slot, bp, root=root, need_key=pitched)
            if found is None and pitched:
                off_key = _search_slot(search, slot, bp, root=None, need_key=False)
            if found is not None:
                entry.update(source="library", path=found["path"], sample=found)
        if pitched and use_patch_mine and not graft_808_patch:
            cand = _search_patch_808(patch_db_path, warnings)
            if cand is not None:
                entry["patch_candidate"] = cand
        if entry["source"] is None and synthesize_missing:
            out_dir.mkdir(parents=True, exist_ok=True)
            target = _unique_path(out_dir, f"{style_key}_{slot}" + (f"_{root.replace('#', 's')}" if pitched else ""))
            params = _synth_params(slot, bp, root=root, bpm=bpm)
            slot_synth_kind = _synth_kind(slot, bp)
            rendered = synth(slot_synth_kind, target, params)
            if rendered is not None:
                synth_meta: dict[str, Any] = {"subtype": rendered.get("subtype")}
                if pitched or slot_synth_kind != info["synth_kind"]:
                    synth_meta["kind"] = slot_synth_kind
                    synth_meta["params"] = params
                if rendered.get("fundamental_hz") is not None:
                    synth_meta["fundamental_hz"] = rendered.get("fundamental_hz")
                entry.update(source="synth", path=rendered.get("path", str(target)), synth=synth_meta)
        if entry["source"] is None and off_key is not None:
            entry.update(source="library", path=off_key["path"], sample=off_key)
            sample_root = _normalize_root(off_key.get("root_note"))
            if sample_root:
                shift = (_SHARP_NAMES.index(root) - _SHARP_NAMES.index(sample_root)) % 12
                entry["retune_semitones"] = shift - 12 if shift > 6 else shift
            entry.setdefault("notes", []).append("No in-key 808 sample found; retune it in the Sampler.")
        if entry["source"] is None and entry.get("patch_candidate"):
            entry["source"] = "patch_mine"
        if entry["source"] is None:
            warnings.append(f"Slot {slot!r} could not be filled.")
        slots.append(entry)

    filled = [s for s in slots if s["source"] is not None]

    # Mixer inserts: the project's free tracks, or a sequential plan.
    offset = int(insert_offset if insert_offset is not None else bp["insert_offset"])
    if offset < 1:
        raise ValueError("insert_offset must be >= 1 (0 is the Master track)")
    if project_info is not None:
        tracks = _free_mixer_tracks(project_info, len(filled), offset)
        if any(t is None for t in tracks):
            warnings.append("Not enough free mixer inserts; some kit channels stay on Master.")
    else:
        tracks = list(_planned_tracks(len(filled), offset))
    for entry, track in zip(filled, tracks):
        entry["mixer_track"] = track

    result: dict[str, Any] = {
        "ok": True,
        "style": style_key,
        "label": bp["label"],
        "key": root,
        "scale": scale_name,
        "bpm": round(bpm, 3),
        "inherited": inherited,
        "output_dir": str(out_dir),
        "slots": slots,
        "filled": len(filled),
        "missing": [s["slot"] for s in slots if s["source"] is None],
        "bus_chain": bp.get("bus_chain"),
        "warnings": warnings,
    }

    # Audition.
    media: list[dict[str, Any]] = []
    if preview_wav:
        audio_slots = {s["slot"]: s["path"] for s in filled
                       if s["source"] in ("library", "synth") and s.get("path")
                       and str(s["path"]).lower().endswith(".wav")}
        if audio_slots:
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                prev = render_kit_preview(audio_slots, pattern=bp["pattern"], bpm=bpm,
                                          output_path=_unique_path(out_dir, f"{style_key}_kit_preview"),
                                          scale=scale_name if scale_name in SCALES else "minor")
                result["preview"] = prev
                from . import mcp_ux

                media.append(mcp_ux.make_media_entry(
                    "audio", prev["path"], label=f"{bp['label']} kit preview ({root} {scale_name}, {bpm:g} BPM)"))
                if prev.get("skipped"):
                    warnings.append(f"Preview skipped unreadable files: {sorted(prev['skipped'])}")
            except (OSError, ValueError) as exc:
                warnings.append(f"Kit preview failed: {exc}")
        else:
            warnings.append("No WAV one-shots to preview.")
    if media:
        result["_media"] = media

    # Live FX plan: stock chains on each kit insert once FL has the project open.
    result["live_fx_plan"] = [
        {"tool": "mixer_apply_chain", "slot": s["slot"],
         "args": {"track": s["mixer_track"], "chain": s["fx_chain"], "dry_run": False}}
        for s in filled if s.get("fx_chain") and s.get("mixer_track")
    ]

    if project is not None and project_info is not None:
        tx_res = _stage_project(
            project, project_info, filled, bp, style_key, scale_name, root=root, commit=commit, reopen=reopen,
            tx_manager=tx_manager, check_changed_fn=check_changed_fn, reopen_fn=reopen_fn,
            warnings=warnings,
        )
        result["transaction"] = tx_res
        if tx_res.get("tx_id"):
            result["tx_id"] = tx_res["tx_id"]
        if tx_res.get("ok") is False:
            result["ok"] = False
    elif commit:
        warnings.append("commit=True needs project_path; nothing was written to a project.")

    result["next_steps"] = _next_steps(result, project is not None, commit)
    return result


def _stage_project(
    project: Path,
    info: dict[str, Any],
    filled: list[dict[str, Any]],
    bp: dict[str, Any],
    style_key: str,
    scale_name: str,
    *,
    root: str = "C",
    commit: bool,
    reopen: bool,
    tx_manager: Any,
    check_changed_fn: Callable[[], Any] | None,
    reopen_fn: Callable[[str], Any] | None,
    warnings: list[str],
) -> dict[str, Any]:
    mgr = tx_manager if tx_manager is not None else _default_tx_manager()
    used_fallback_tx = tx_manager is None and _FALLBACK_TX is not None and mgr is _FALLBACK_TX
    base_channels = max((int(c["index"]) for c in info.get("channels") or []), default=-1) + 1
    used_patterns = [int(p["index"]) for p in info.get("patterns") or [] if isinstance(p.get("index"), int)]
    pattern_index = max(used_patterns, default=0) + 1
    if pattern_index > 999:
        return {"ok": False, "error": "The project has no free pattern number for the kit check pattern."}

    began = mgr.begin(project, label=f"kit:{style_key}")
    tx_id = began["tx_id"]
    notes: list[dict[str, Any]] = []
    channels_out: list[dict[str, Any]] = []
    try:
        for i, entry in enumerate(filled):
            channel_index = base_channels + i
            slot_label = entry.get("label") or SLOT_INFO[entry["slot"]]["label"]
            name = f"{bp['label']} {slot_label}"
            mixer_track = entry.get("mixer_track")
            if entry["source"] == "patch_mine":
                cand = entry["patch_candidate"]
                payload: dict[str, Any] = {"patch_path": cand["source_path"], "name": name, "color": entry["color"]}
                if cand.get("channel_index") is not None and cand["source_path"].lower().endswith(".flp"):
                    payload["patch_channel_index"] = int(cand["channel_index"])
                if mixer_track is not None:
                    payload["mixer_track"] = mixer_track
                mgr.queue(tx_id, "graft_channel", **payload)
                kind = "graft"
            else:
                spec: dict[str, Any] = {"name": name, "kind": "sampler", "sample_path": str(entry["path"]),
                                        "color": entry["color"]}
                if entry["slot"] == "kick":
                    spec["cut_self"] = True
                elif entry["slot"] == "hihat_closed":
                    spec["cut_group"] = 4
                    spec["cut_by"] = 4
                elif entry["slot"] == "hihat_open":
                    spec["cut_group"] = 5
                    spec["cut_by"] = 4
                elif entry["slot"] in PITCHED_SLOTS:
                    spec["cut_self"] = True
                    if entry.get("root_note"):
                        spec["root_note"] = entry["root_note"]
                if mixer_track is not None:
                    spec["mixer_track"] = mixer_track
                mgr.queue(tx_id, "add_channels", channels=[spec])
                kind = "sampler"
            entry["channel_index"] = channel_index
            channels_out.append({"slot": entry["slot"], "channel": channel_index, "kind": kind, "name": name,
                                 "mixer_track": mixer_track})
            base_midi = 60
            if entry["slot"] in PITCHED_SLOTS:
                note_name = entry.get("root_note") or root_note_for_808(root)
                base_midi = _note_name_to_midi(str(note_name))
            notes.extend(_pattern_notes(entry["slot"], channel_index, bp["pattern"], scale_name
                                        if scale_name in SCALES else "minor", base_midi=base_midi))
        kick_track = next(
            (e.get("mixer_track") for e in filled if e["slot"] == "kick" and isinstance(e.get("mixer_track"), int)),
            None,
        )
        sub_track = next(
            (e.get("mixer_track") for e in filled if e["slot"] == "808" and isinstance(e.get("mixer_track"), int)),
            None,
        )
        if kick_track and sub_track and kick_track > 0 and sub_track > 0 and kick_track != sub_track:
            mgr.queue(tx_id, "set_mixer_routing", routes=[{"src": kick_track, "dst": sub_track, "sidechain": True}])
        pattern_name = f"{bp['label']} Kit Check"
        if notes:
            mgr.queue(tx_id, "add_patterns", patterns=[{"index": pattern_index, "name": pattern_name,
                                                        "notes": notes}])
        preview = mgr.preview(tx_id)
    except Exception as exc:  # noqa: BLE001 - report and drop the transaction
        try:
            mgr.abort(tx_id)
        except ValueError:
            pass
        log.warning("Kit transaction failed: %s", exc)
        return {"ok": False, "error": f"Staging the kit failed: {exc}", "tx_id": tx_id}

    raw_diff = preview.get("diff") or {}
    diff_summary: dict[str, Any] = {
        "channels_added": len((raw_diff.get("channels") or {}).get("added") or ()),
        "patterns_added": len((raw_diff.get("patterns") or {}).get("added") or ()),
        "identical": bool(raw_diff.get("identical", False)),
    }
    raw_ver = preview.get("verified") or {}
    compact_verified = (
        {k: raw_ver[k] for k in ("ok", "channel_count", "pattern_count", "note_count", "tempo") if k in raw_ver}
        if isinstance(raw_ver, dict)
        else raw_ver
    )
    out: dict[str, Any] = {
        "ok": True,
        "tx_id": tx_id,
        "channels_added": len(channels_out),
        "pattern": {"index": pattern_index, "name": f"{bp['label']} Kit Check", "note_count": len(notes)}
        if notes else None,
        "preview": {
            "verified": compact_verified or bool(raw_ver),
            "bytes": preview.get("bytes"),
            "op_count": len(preview.get("ops") or ()),
            "diff_summary": diff_summary,
        },
        "committed": False,
    }
    if preview.get("base_changed_on_disk"):
        out["preview"]["base_changed_on_disk"] = True
    if not commit:
        out["hint"] = f"Staged as {tx_id}; commit with project_tx_commit."
        return out

    if check_changed_fn is None:
        if used_fallback_tx:
            msg = (
                "Refusing unsafe commit=True: default transaction manager fell back without a live "
                "FL changed-flag guard. Pass check_changed_fn explicitly or commit via project_tx_commit."
            )
            warnings.append(msg)
            out["ok"] = False
            out["error"] = msg
            out["hint"] = (f"Transaction {tx_id} remains staged. Save/close FL Studio and commit with "
                           "project_tx_commit or an explicit check_changed_fn.")
            return out
        try:
            from .tools import project as project_tools

            check_changed_fn = project_tools._changed_flag_check()
        except Exception as exc:  # noqa: BLE001
            msg = (
                f"Refusing unsafe commit=True: live FL changed-flag guard unavailable ({exc}). "
                "Pass check_changed_fn explicitly once FL Studio is saved or closed."
            )
            warnings.append(msg)
            out["ok"] = False
            out["error"] = msg
            out["hint"] = f"Transaction {tx_id} remains staged."
            return out
        if check_changed_fn is None:
            msg = "Refusing unsafe commit=True: live FL changed-flag guard returned None."
            warnings.append(msg)
            out["ok"] = False
            out["error"] = msg
            out["hint"] = f"Transaction {tx_id} remains staged."
            return out
    if reopen and reopen_fn is None:
        try:
            from .tools import project as project_tools

            reopen_fn = project_tools._reopen_fn(True)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Live FL reopen unavailable ({exc}); project will not be reopened automatically.")
    committed = mgr.commit(tx_id, check_changed_fn=check_changed_fn, reopen_fn=reopen_fn if reopen else None)
    compact_commit: dict[str, Any] = {
        k: committed[k]
        for k in ("ok", "version_id", "parent_version_id", "path", "reloaded", "reload_note", "error", "reason", "hint")
        if k in committed
    }
    out["commit"] = compact_commit
    out["committed"] = bool(committed.get("ok"))
    if not committed.get("ok"):
        out["ok"] = False
        out["error"] = committed.get("error")
    return out


def _next_steps(result: dict[str, Any], has_project: bool, commit: bool) -> list[str]:
    steps: list[str] = []
    if result.get("missing"):
        steps.append("Index samples (audio_index_samples) or install the audio extra to fill: "
                      + ", ".join(result["missing"]))
    tx = result.get("transaction") or {}
    if has_project and tx.get("ok") and not tx.get("committed"):
        steps.append(f"Commit transaction {tx.get('tx_id')} to write the kit into the project.")
    if result.get("live_fx_plan"):
        steps.append("After FL reopens the project, run each live_fx_plan entry (mixer_apply_chain).")
    if not has_project:
        steps.append("Pass project_path to stage the kit into a saved .flp (channels, mixer routing, check pattern).")
    return steps


__all__ = [
    "CORE_SLOTS",
    "KIT_STYLES",
    "OPTIONAL_SLOTS",
    "SLOT_INFO",
    "SLOT_ORDER",
    "STYLE_ALIASES",
    "build_kit",
    "list_styles",
    "parse_key",
    "render_kit_preview",
    "resolve_style",
    "root_note_for_808",
]
