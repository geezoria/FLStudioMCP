"""Reference Blueprint Song Arranger & Audio Structure Extractor.

Turns a 4–8 bar FL Studio sketch `.flp` into a full multi-section arrangement
using either:
- Built-in genre templates (`ARRANGEMENT_TEMPLATES`: `pop_standard`,
  `trap_banger`, `house_club`, `dnb_roller`, `edm_festival`)
- A structural blueprint extracted from a reference audio track via
  `extract_audio_structure(...)`
- A caller-supplied custom `blueprint` dict

Arrangements run through real `flp_transaction` transactions (previewed by
default with `commit=False`, or committed when `commit=True`), cloning and
thinning source patterns per section (preserving originals), adding optional
1-bar drum transition fills via `compose_context.compose_companion`, optional
tempo-synced riser & impact Audio Clips via `audio_synth`, optional filter-sweep
/ energy automation clips, section markers, and Playlist lane names.

All heavy audio libraries (`numpy`, `scipy`, `soundfile`, `librosa`) are
imported lazily inside functions so importing this module has zero audio
dependencies (`tests/test_lazy_imports.py`). Never prints to stdout.
"""

from __future__ import annotations

import copy
import logging
import math
import re
import struct
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import compose_context, flp_builder, flp_parser, flp_transaction, project_memory
from .flp_writer._diff import summarize_diff

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Built-in arrangement templates
# ---------------------------------------------------------------------------

ARRANGEMENT_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "pop_standard": [
        {
            "name": "Intro", "bars": 4, "density": 0.35, "energy_target": 0.30,
            "active_roles": ["pad", "chords", "arp"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Verse 1", "bars": 8, "density": 0.55, "energy_target": 0.50,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Pre-Chorus 1", "bars": 4, "density": 0.72, "energy_target": 0.68,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "pad", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Chorus 1", "bars": 8, "density": 0.95, "energy_target": 0.95,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 2", "bars": 8, "density": 0.60, "energy_target": 0.55,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "arp", "vocal"],
            "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Pre-Chorus 2", "bars": 4, "density": 0.76, "energy_target": 0.72,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "pad", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Chorus 2", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Bridge", "bars": 8, "density": 0.45, "energy_target": 0.42,
            "active_roles": ["pad", "chords", "vocal"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Final Chorus", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.30, "energy_target": 0.25,
            "active_roles": ["pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "trap_banger": [
        {
            "name": "Intro", "bars": 4, "density": 0.35, "energy_target": 0.32,
            "active_roles": ["pad", "chords", "lead"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Hook 1", "bars": 8, "density": 0.95, "energy_target": 0.95,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "lead", "pad", "chords", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 1", "bars": 12, "density": 0.65, "energy_target": 0.62,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "pad", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Pre-Hook", "bars": 4, "density": 0.50, "energy_target": 0.55,
            "active_roles": ["hats", "pad", "lead", "chords"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Hook 2", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "lead", "pad", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 2", "bars": 8, "density": 0.70, "energy_target": 0.68,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "pad", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Hook 3", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "lead", "pad", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.30, "energy_target": 0.25,
            "active_roles": ["pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "house_club": [
        {
            "name": "Intro", "bars": 8, "density": 0.40, "energy_target": 0.38,
            "active_roles": ["kick", "hats", "drums"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Groove", "bars": 8, "density": 0.65, "energy_target": 0.62,
            "active_roles": ["kick", "snare", "hats", "drums", "bass"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Build 1", "bars": 8, "density": 0.75, "energy_target": 0.72,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "pad", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 16, "density": 0.95, "energy_target": 0.95,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Breakdown", "bars": 8, "density": 0.40, "energy_target": 0.35,
            "active_roles": ["pad", "chords", "vocal"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 2", "bars": 4, "density": 0.80, "energy_target": 0.78,
            "active_roles": ["snare", "hats", "chords", "lead", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 12, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 8, "density": 0.35, "energy_target": 0.30,
            "active_roles": ["kick", "hats"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "dnb_roller": [
        {
            "name": "Intro", "bars": 8, "density": 0.35, "energy_target": 0.30,
            "active_roles": ["pad", "chords", "fx"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 1", "bars": 8, "density": 0.70, "energy_target": 0.68,
            "active_roles": ["hats", "drums", "pad", "arp", "lead"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 16, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Roller", "bars": 8, "density": 0.85, "energy_target": 0.85,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Breakdown", "bars": 8, "density": 0.38, "energy_target": 0.32,
            "active_roles": ["pad", "chords", "vocal"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 2", "bars": 4, "density": 0.78, "energy_target": 0.75,
            "active_roles": ["snare", "hats", "drums", "lead", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 12, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 8, "density": 0.35, "energy_target": 0.28,
            "active_roles": ["hats", "drums", "pad"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "edm_festival": [
        {
            "name": "Intro", "bars": 8, "density": 0.40, "energy_target": 0.35,
            "active_roles": ["kick", "pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Breakdown 1", "bars": 8, "density": 0.50, "energy_target": 0.48,
            "active_roles": ["pad", "chords", "lead", "vocal"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Build 1", "bars": 8, "density": 0.80, "energy_target": 0.78,
            "active_roles": ["snare", "hats", "drums", "chords", "lead", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 16, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Breakdown 2", "bars": 8, "density": 0.42, "energy_target": 0.38,
            "active_roles": ["pad", "chords", "vocal"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 2", "bars": 4, "density": 0.85, "energy_target": 0.82,
            "active_roles": ["snare", "hats", "drums", "lead", "arp"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 12, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.30, "energy_target": 0.25,
            "active_roles": ["pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
}

EXTRA_ARRANGEMENT_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    "uk_drill_banger": [
        {
            "name": "Intro", "bars": 4, "density": 0.35, "energy_target": 0.30,
            "active_roles": ["pad", "chords", "lead"], "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Hook 1", "bars": 8, "density": 0.95, "energy_target": 0.95,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "pad", "chords", "lead", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 1", "bars": 16, "density": 0.68, "energy_target": 0.65,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "pad", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Pre-Hook", "bars": 4, "density": 0.48, "energy_target": 0.52,
            "active_roles": ["hats", "pad", "chords", "lead"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Hook 2", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "pad", "chords", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 2", "bars": 12, "density": 0.72, "energy_target": 0.70,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "pad", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Hook 3", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "pad", "chords", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.30, "energy_target": 0.25,
            "active_roles": ["pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "amapiano": [
        {
            "name": "Intro", "bars": 8, "density": 0.38, "energy_target": 0.35,
            "active_roles": ["hats", "pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Groove", "bars": 8, "density": 0.62, "energy_target": 0.58,
            "active_roles": ["kick", "hats", "snare", "chords", "pad"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Build 1", "bars": 4, "density": 0.74, "energy_target": 0.72,
            "active_roles": ["kick", "hats", "chords", "pad", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 16, "density": 0.95, "energy_target": 0.95,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "pad", "lead", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Breakdown", "bars": 8, "density": 0.42, "energy_target": 0.38,
            "active_roles": ["hats", "pad", "chords", "vocal"],
            "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 2", "bars": 4, "density": 0.78, "energy_target": 0.75,
            "active_roles": ["hats", "snare", "chords", "lead", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 16, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "pad", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 8, "density": 0.35, "energy_target": 0.30,
            "active_roles": ["hats", "pad", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "afrobeats": [
        {
            "name": "Intro", "bars": 4, "density": 0.40, "energy_target": 0.36,
            "active_roles": ["hats", "chords", "arp"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Verse 1", "bars": 8, "density": 0.62, "energy_target": 0.58,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Pre-Chorus 1", "bars": 4, "density": 0.74, "energy_target": 0.70,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "pad", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Chorus 1", "bars": 8, "density": 0.96, "energy_target": 0.95,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 2", "bars": 8, "density": 0.66, "energy_target": 0.62,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "arp", "vocal"],
            "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Chorus 2", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Bridge", "bars": 8, "density": 0.48, "energy_target": 0.45,
            "active_roles": ["hats", "chords", "pad", "vocal"],
            "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Final Chorus", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.34, "energy_target": 0.28,
            "active_roles": ["hats", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "uk_garage": [
        {
            "name": "Intro", "bars": 8, "density": 0.42, "energy_target": 0.38,
            "active_roles": ["hats", "chords", "pad"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Groove", "bars": 8, "density": 0.68, "energy_target": 0.64,
            "active_roles": ["kick", "snare", "hats", "drums", "chords"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Build 1", "bars": 4, "density": 0.78, "energy_target": 0.75,
            "active_roles": ["snare", "hats", "chords", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 16, "density": 0.96, "energy_target": 0.95,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Breakdown", "bars": 8, "density": 0.40, "energy_target": 0.36,
            "active_roles": ["pad", "chords", "vocal"],
            "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 2", "bars": 4, "density": 0.82, "energy_target": 0.80,
            "active_roles": ["snare", "hats", "chords", "lead", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 12, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 8, "density": 0.36, "energy_target": 0.30,
            "active_roles": ["kick", "hats", "chords"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "melodic_techno": [
        {
            "name": "Intro", "bars": 8, "density": 0.38, "energy_target": 0.35,
            "active_roles": ["kick", "hats", "pad"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Groove", "bars": 8, "density": 0.64, "energy_target": 0.60,
            "active_roles": ["kick", "hats", "bass", "arp"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Build 1", "bars": 8, "density": 0.78, "energy_target": 0.76,
            "active_roles": ["kick", "hats", "bass", "arp", "pad", "chords"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 16, "density": 0.98, "energy_target": 0.96,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "arp", "lead", "pad", "chords"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Breakdown", "bars": 12, "density": 0.42, "energy_target": 0.36,
            "active_roles": ["pad", "chords", "arp", "vocal"],
            "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Build 2", "bars": 8, "density": 0.84, "energy_target": 0.82,
            "active_roles": ["snare", "hats", "arp", "lead", "pad", "chords"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 16, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "arp", "lead", "pad", "chords", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 8, "density": 0.34, "energy_target": 0.28,
            "active_roles": ["kick", "hats", "pad"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "rnb_neosoul": [
        {
            "name": "Intro", "bars": 4, "density": 0.36, "energy_target": 0.32,
            "active_roles": ["chords", "pad"], "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Verse 1", "bars": 8, "density": 0.58, "energy_target": 0.52,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Pre-Chorus 1", "bars": 4, "density": 0.72, "energy_target": 0.66,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "pad", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Chorus 1", "bars": 8, "density": 0.92, "energy_target": 0.92,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "pad", "lead", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 2", "bars": 8, "density": 0.62, "energy_target": 0.58,
            "active_roles": ["kick", "snare", "hats", "bass", "chords", "arp", "vocal"],
            "transition_in": None, "filter_sweep": False,
        },
        {
            "name": "Bridge", "bars": 8, "density": 0.46, "energy_target": 0.44,
            "active_roles": ["chords", "pad", "bass", "vocal"],
            "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Final Chorus", "bars": 8, "density": 1.0, "energy_target": 0.98,
            "active_roles": ["kick", "snare", "hats", "drums", "bass", "808", "chords", "pad", "lead", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.30, "energy_target": 0.26,
            "active_roles": ["chords", "pad"], "transition_in": None, "filter_sweep": False,
        },
    ],
    "phonk": [
        {
            "name": "Intro", "bars": 4, "density": 0.38, "energy_target": 0.35,
            "active_roles": ["lead", "chords", "pad", "vocal"],
            "transition_in": None, "filter_sweep": True,
        },
        {
            "name": "Drop 1", "bars": 8, "density": 0.98, "energy_target": 0.96,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "lead", "chords", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 1", "bars": 8, "density": 0.72, "energy_target": 0.68,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "pad", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Bridge", "bars": 4, "density": 0.48, "energy_target": 0.50,
            "active_roles": ["hats", "lead", "pad", "vocal"],
            "transition_in": "riser", "filter_sweep": True,
        },
        {
            "name": "Drop 2", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Verse 2", "bars": 8, "density": 0.75, "energy_target": 0.72,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "chords", "vocal"],
            "transition_in": "fill", "filter_sweep": False,
        },
        {
            "name": "Final Drop", "bars": 8, "density": 1.0, "energy_target": 1.0,
            "active_roles": ["kick", "808", "bass", "snare", "hats", "drums", "lead", "chords", "arp", "vocal"],
            "transition_in": "impact", "filter_sweep": False,
        },
        {
            "name": "Outro", "bars": 4, "density": 0.30, "energy_target": 0.25,
            "active_roles": ["lead", "pad"], "transition_in": None, "filter_sweep": False,
        },
    ],
}

TEMPLATE_ALIASES: dict[str, str] = {
    "amapiano_groove": "amapiano",
    "afrobeat": "afrobeats",
    "afro": "afrobeats",
    "ukg": "uk_garage",
    "2step": "uk_garage",
    "2_step": "uk_garage",
    "garage": "uk_garage",
    "ukg_2step": "uk_garage",
    "afterlife": "melodic_techno",
    "acid_techno": "melodic_techno",
    "melodic_tech": "melodic_techno",
    "neosoul": "rnb_neosoul",
    "neo_soul": "rnb_neosoul",
    "rnb": "rnb_neosoul",
    "r&b": "rnb_neosoul",
    "soul": "rnb_neosoul",
    "drift_phonk": "phonk",
    "memphis": "phonk",
    "memphis_phonk": "phonk",
    "uk_drill": "uk_drill_banger",
    "drill": "uk_drill_banger",
}

ALL_ARRANGEMENT_TEMPLATES: dict[str, list[dict[str, Any]]] = {
    **ARRANGEMENT_TEMPLATES,
    **EXTRA_ARRANGEMENT_TEMPLATES,
}

_ROLE_EXPANSIONS: dict[str, tuple[str, ...]] = {
    **project_memory.ROLE_FAMILIES,
    "808": ("808", "bass"),
    "piano": ("chords", "pad"),
    "keys": ("chords", "pad"),
    "strings": ("pad", "chords"),
    "guitar": ("chords", "lead", "arp"),
    "synth": ("lead", "pad", "chords", "arp"),
}

_BUILD_SECTION_RE = re.compile(r"build|pre[\s_-]?(?:chorus|hook|drop)", re.IGNORECASE)
_HIGH_ENERGY_SECTION_RE = re.compile(
    r"(?<!pre)(?<!pre-)(?<!pre_)(?<!pre )(?:drop|chorus|hook)",
    re.IGNORECASE,
)
_PEAK_SECTION_RE = re.compile(
    r"final|(?<!pre)(?<!pre-)(?<!pre_)(?<!pre )(?:chorus|hook|drop)\s*[2-9]",
    re.IGNORECASE,
)
_DRUM_ROLES = frozenset({"kick", "snare", "hats", "drums"})
_DRUM_SUB_ROLES = frozenset({"kick", "snare", "hats"})
_HAT_NAME_RE = re.compile(r"hi[\s_-]?hat|hihat|\bhats?\b|\bhh\b|\boh\b|\bch\b|shaker|\bride\b|cymbal|tambourine", re.IGNORECASE)
_SNARE_NAME_RE = re.compile(r"snare|\bsnr\b", re.IGNORECASE)
_MELODIC_ROLES = frozenset({"lead", "pad", "chords", "arp", "vocal"})
_FX_CLIP_VOLUME = 0.40  # -8.0 dB trim so risers & impacts blend cleanly without clipping or drowning Kick


def _is_high_energy_section(name: str) -> bool:
    """True for genuine Drop/Chorus/Hook sections; NEVER for Pre-Chorus/Pre-Hook/Pre-Drop/Build."""
    return bool(_HIGH_ENERGY_SECTION_RE.search(name)) and not bool(_BUILD_SECTION_RE.search(name))


def _is_polyphonic_notes(notes: list[dict[str, Any]]) -> bool:
    """True when notes contain at least 2 simultaneously sounding voices (chords/poly pad)."""
    if len(notes) < 2:
        return False
    events: list[tuple[int, int]] = []
    for n in notes:
        t0 = int(n.get("position_ticks", 0))
        t1 = t0 + max(1, int(n.get("length_ticks", 1)))
        events.append((t0, 1))
        events.append((t1, -1))
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    for _t, delta in events:
        active += delta
        if active >= 2:
            return True
    return False


def _strip_stale_loop_marker(data: bytes) -> bytes:
    """Remove a stale bar-1 'Loop' marker from arrangement 0 when other section markers exist."""
    from .flp_writer._events import _MARKER_GROUP_BOUNDARY, _PATTERN_CONTEXT_END

    if len(data) < 22 or data[:4] != b"FLhd" or data[14:18] != b"FLdt":
        return data
    info = flp_parser._inspect(data)
    if not info.get("ok"):
        return data
    arr0 = next((a for a in (info.get("arrangements") or ()) if a.get("index") == 0), None)
    if not arr0:
        return data
    arr_markers = arr0.get("markers") or ()
    has_loop_at_0 = any(
        int(m.get("position_ticks", -1)) == 0
        and str(m.get("name") or "").strip().casefold() == "loop"
        and m.get("numerator") is None
        and m.get("denominator") is None
        for m in arr_markers
    )
    has_other_marker = any(
        str(m.get("name") or "").strip().casefold() != "loop"
        for m in arr_markers
    )
    if not (has_loop_at_0 and has_other_marker):
        return data

    ver_str = info.get("fl_version") or ""
    ver = tuple(int(v) for v in re.findall(r"\d+", ver_str)[:3])
    unicode_str = ver >= (11, 5)
    events = list(flp_parser._iter_raw_events(memoryview(data)[22:]))
    has_arr = any(k == 99 for k, _, _ in events)
    cur_arr: int | None = None if has_arr else 0
    in_pattern = False
    groups: list[tuple[int, int]] = []
    group_open = False
    for i, (key, payload, _raw) in enumerate(events):
        if group_open:
            if key not in _MARKER_GROUP_BOUNDARY:
                groups[-1] = (groups[-1][0], i + 1)
                continue
            group_open = False
        if key == 99:
            cur_arr = int.from_bytes(payload, "little")
            in_pattern = False
            continue
        if key == 65:
            in_pattern = True
        elif key in _PATTERN_CONTEXT_END:
            in_pattern = False
        if cur_arr == 0 and key in (103, 204, 236):
            cur_arr = None
        if cur_arr == 0 and key == 148 and not in_pattern:
            groups.append((i, i + 1))
            group_open = True

    drop_indices: set[int] = set()
    for start, end in groups:
        raw_pos = int.from_bytes(events[start][1], "little")
        action_flags = (raw_pos >> 24) & 0xFF
        ticks = raw_pos & 0x00FFFFFF
        if ticks != 0 or action_flags != 0:
            # Never strip typed markers (e.g., 0x08 time signature, Start/Loop/Skip/Punch markers).
            continue
        # Never strip a marker carrying time-signature events (33/34) or any non-label metadata events.
        if any(events[j][0] != 205 for j in range(start + 1, end)):
            continue
        name = ""
        for j in range(start + 1, end):
            if events[j][0] == 205:
                name = flp_parser._string(events[j][1], unicode_str)
                break
        if name.strip().casefold() == "loop":
            drop_indices.update(range(start, end))

    if not drop_indices:
        return data
    body = b"".join(bytes(ev[2]) for i, ev in enumerate(events) if i not in drop_indices)
    rebuilt = data[:18] + struct.pack("<I", len(body)) + body
    checked = flp_parser._inspect(rebuilt)
    if not checked.get("ok") or checked.get("warnings"):
        return data
    return rebuilt


def _maybe_strip_stale_loop_marker(ops: list[dict[str, Any]], data: bytes) -> bytes:
    """Strip a stale bar-1 'Loop' marker when queued `add_markers` places a non-Loop bar-1 marker."""
    new_bar1_non_loop = False
    explicit_loop = False
    for entry in ops:
        if entry.get("op") != "add_markers":
            continue
        for m in (entry.get("payload") or {}).get("markers") or ():
            if not isinstance(m, dict):
                continue
            name_low = str(m.get("name") or "").strip().casefold()
            is_bar1 = m.get("position_ticks") == 0 or (
                isinstance(m.get("bar"), (int, float)) and abs(float(m["bar"]) - 1.0) < 1e-6
            )
            if name_low == "loop":
                explicit_loop = True
            elif is_bar1 and name_low:
                new_bar1_non_loop = True
    if new_bar1_non_loop and not explicit_loop:
        return _strip_stale_loop_marker(data)
    return data


# ---------------------------------------------------------------------------
# Audio Structure Extraction (lazy numpy / soundfile / librosa)
# ---------------------------------------------------------------------------

def _load_mono_audio(path: Path, target_sr: int = 22050) -> tuple[Any, int]:
    """Load mono float32 audio lazily via librosa, soundfile, or stdlib wave."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            'Audio structure extraction requires numpy. Install with: pip install "flmcp-studio[audio]"'
        ) from exc

    arr: Any = None
    sr = 0

    try:
        from . import audio_analysis
        y, sr_a = audio_analysis.load_audio(path, target_sr=target_sr)
        arr, sr = np.asarray(y, dtype=np.float32), int(sr_a)
    except Exception:
        arr = None

    if arr is None:
        try:
            import soundfile as sf
            data, sr_sf = sf.read(str(path), dtype="float32", always_2d=True)
            arr, sr = np.asarray(data.mean(axis=1), dtype=np.float32), int(sr_sf)
        except Exception:
            arr = None

    if arr is None and path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as wf:
                sr = int(wf.getframerate())
                ch = int(wf.getnchannels())
                sw = int(wf.getsampwidth())
                raw = wf.readframes(wf.getnframes())
        except (wave.Error, EOFError, OSError) as exc:
            raise ValueError(f"Corrupt or unreadable WAV file {path.name}: {exc}") from exc
        if sr <= 0 or ch <= 0:
            raise ValueError(f"Corrupt WAV header in {path.name}: sample_rate={sr}, channels={ch}")
        if sw == 2:
            frame_bytes = ch * 2
            raw = raw[: len(raw) - (len(raw) % frame_bytes)]
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 1:
            frame_bytes = ch
            raw = raw[: len(raw) - (len(raw) % frame_bytes)]
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise RuntimeError(f"Unsupported WAV sample width {sw} without soundfile/librosa")
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)

    if arr is None:
        raise RuntimeError(
            f"Could not decode {path.name}; install audio extras with: pip install \"flmcp-studio[audio]\""
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError("Audio contains non-finite (NaN/Inf) samples")
    return arr, int(sr)


def _detect_spectral_flux_onsets(y: Any, sr: int) -> list[float]:
    """Fast pure-numpy half-wave rectified spectral-flux onset timestamps (seconds)."""
    import numpy as np

    n_fft = 1024
    hop = 512
    n = len(y)
    if n < n_fft:
        return []
    n_frames = 1 + (n - n_fft) // hop
    if n_frames < 3:
        return []

    win = np.hanning(n_fft).astype(np.float32)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = y[idx] * win
    mag = np.abs(np.fft.rfft(frames, axis=1))
    diff = np.maximum(0.0, np.diff(mag, axis=0))
    flux = diff.sum(axis=1)

    global_peak = float(flux.max()) if flux.size else 0.0
    if global_peak <= 1e-6:
        return []

    # Moving-average local threshold over ~0.5 s window.
    win_frames = max(3, int(round(0.5 * sr / hop)))
    kernel = np.ones(win_frames, dtype=np.float64) / float(win_frames)
    local_mean = np.convolve(flux, kernel, mode="same")
    thresh = np.maximum(local_mean + 0.45 * float(np.std(flux)), 0.06 * global_peak)

    min_gap_frames = max(1, int(round(0.05 * sr / hop)))
    onsets_sec: list[float] = []
    last_frame = -min_gap_frames
    for i in range(1, len(flux) - 1):
        if i - last_frame < min_gap_frames:
            continue
        if flux[i] > thresh[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
            onsets_sec.append(((i + 1) * hop) / float(sr))
            last_frame = i
    return onsets_sec


def _bar_spectral_brightness(seg: Any, sr: int) -> float:
    """Normalized log-frequency spectral centroid in [0, 1] (150 Hz -> 0.0, 8 kHz -> 1.0)."""
    import numpy as np

    if len(seg) < 64:
        return 0.0
    n_fft = min(4096, 1 << max(6, int(math.floor(math.log2(len(seg))))))
    hop = max(64, n_fft // 2)
    n_frames = max(1, 1 + (len(seg) - n_fft) // hop)
    win = np.hanning(n_fft).astype(np.float64)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = seg[idx].astype(np.float64) * win
    mag = np.abs(np.fft.rfft(frames, axis=1)).mean(axis=0)
    total = float(mag.sum())
    if total <= 1e-12:
        return 0.0
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    centroid_hz = float((freqs * mag).sum() / total)
    lo_hz, hi_hz = 150.0, min(8000.0, 0.45 * sr)
    if hi_hz <= lo_hz:
        return 0.5
    norm = math.log2(max(centroid_hz, lo_hz) / lo_hz) / math.log2(hi_hz / lo_hz)
    return max(0.0, min(1.0, norm))


def _label_extracted_sections(raw_sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign musical section labels, active_roles_hint, transitions, and filter_sweep flags."""
    count = len(raw_sections)
    base_labels: list[str] = []
    seen_high_energy = False

    for i, sec in enumerate(raw_sections):
        rel_e = float(sec["energy_target"])
        dens = float(sec["density"])
        bright = float(sec["brightness"])
        slope = float(sec["_slope"])
        next_e = float(raw_sections[i + 1]["energy_target"]) if i + 1 < count else rel_e
        prev_e = float(raw_sections[i - 1]["energy_target"]) if i > 0 else rel_e

        if count == 1:
            label = "Chorus" if (rel_e >= 0.65 and dens >= 0.45) else "Verse"
        elif i == 0:
            if rel_e >= 0.78 and next_e < rel_e - 0.12:
                label = "Drop" if dens >= 0.6 else "Chorus"
            else:
                label = "Intro"
        elif i == count - 1:
            if rel_e <= 0.60 or rel_e < prev_e - 0.10:
                label = "Outro"
            else:
                label = "Drop" if dens >= 0.6 else "Chorus"
        else:
            if rel_e >= 0.72:
                label = "Drop" if (dens >= 0.60 and bright >= 0.40) else "Chorus"
            elif next_e >= 0.72 and rel_e < next_e - 0.10 and (slope > 0.04 or rel_e >= 0.35):
                label = "Build" if slope > 0.08 or bright >= 0.45 else "Pre-Chorus"
            elif rel_e <= 0.42 and seen_high_energy:
                label = "Breakdown"
            elif rel_e <= 0.38 and prev_e > rel_e + 0.15:
                label = "Breakdown"
            else:
                label = "Verse"

        if rel_e >= 0.72:
            seen_high_energy = True
        base_labels.append(label)

    # Disambiguate repeated labels (e.g. Drop 1, Drop 2).
    totals: dict[str, int] = defaultdict(int)
    for lbl in base_labels:
        totals[lbl] += 1
    running: dict[str, int] = defaultdict(int)

    out: list[dict[str, Any]] = []
    for i, (sec, base_lbl) in enumerate(zip(raw_sections, base_labels)):
        running[base_lbl] += 1
        name = f"{base_lbl} {running[base_lbl]}" if totals[base_lbl] > 1 else base_lbl
        rel_e = float(sec["energy_target"])
        dens = float(sec["density"])
        bright = float(sec["brightness"])

        if base_lbl in ("Drop", "Chorus"):
            roles = ["kick", "808", "bass", "snare", "hats", "drums", "lead", "chords", "pad", "arp", "vocal"]
            transition_in: str | None = "impact" if i > 0 else None
            filter_sweep = False
        elif base_lbl in ("Build", "Pre-Chorus"):
            roles = ["snare", "hats", "drums", "chords", "pad", "arp", "lead", "vocal"]
            if rel_e >= 0.55:
                roles.insert(0, "kick")
            transition_in = "riser" if i > 0 else None
            filter_sweep = True
        elif base_lbl == "Verse":
            roles = ["kick", "snare", "hats", "bass", "chords", "vocal"]
            if bright >= 0.50:
                roles.append("arp")
            transition_in = "fill" if i > 0 else None
            filter_sweep = False
        else:  # Intro / Breakdown / Outro
            roles = ["pad", "chords"]
            if dens >= 0.25:
                roles.append("arp")
            if bright >= 0.55:
                roles.append("hats")
            if dens >= 0.38:
                roles.append("vocal")
            transition_in = None
            filter_sweep = base_lbl == "Breakdown"

        out.append({
            "name": name,
            "start_bar": int(sec["start_bar"]),
            "end_bar": int(sec["end_bar"]),
            "bars": int(sec["bars"]),
            "energy_lufs": round(float(sec["energy_lufs"]), 2),
            "energy_target": round(rel_e, 3),
            "density": round(dens, 3),
            "brightness": round(bright, 3),
            "active_roles_hint": list(roles),
            "active_roles": list(roles),
            "transition_in": transition_in,
            "filter_sweep": filter_sweep,
        })
    return out


def extract_audio_structure(
    audio_path: str | Path,
    *,
    bpm: float | None = None,
    min_section_bars: int = 4,
    max_sections: int = 16,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Segment a reference audio track into labeled musical sections and a Session Console energy curve.

    Detects BPM via `audio_analysis` when `bpm` is omitted, computes bar-aligned RMS
    energy, spectral centroid brightness, and onset density, finds structural novelty
    boundaries at multiples of `min_section_bars`, and returns an arrangement blueprint.
    """
    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")
    if isinstance(min_section_bars, bool) or not isinstance(min_section_bars, int) or min_section_bars < 1:
        raise ValueError("min_section_bars must be an integer >= 1")
    if isinstance(max_sections, bool) or not isinstance(max_sections, int) or max_sections < 1:
        raise ValueError("max_sections must be an integer >= 1")
    if (isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float))
            or not math.isfinite(beats_per_bar) or not 0.25 <= float(beats_per_bar) <= 32.0):
        raise ValueError("beats_per_bar must be between 0.25 and 32")
    if bpm is not None:
        if (isinstance(bpm, bool) or not isinstance(bpm, (int, float))
                or not math.isfinite(bpm) or not 20.0 <= float(bpm) <= 300.0):
            raise ValueError("bpm must be between 20 and 300")

    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            'Audio structure extraction requires numpy. Install with: pip install "flmcp-studio[audio]"'
        ) from exc

    warnings: list[str] = []
    eff_bpm: float
    if bpm is not None:
        eff_bpm = float(bpm)
    else:
        try:
            from . import audio_analysis
            analysis = audio_analysis.analyze_audio(path, extract_melody=False)
            detected = float(analysis.tempo_bpm)
            if math.isfinite(detected) and 20.0 <= detected <= 300.0:
                eff_bpm = detected
            else:
                eff_bpm = 120.0
                warnings.append("BPM detection returned an out-of-range value; defaulted to 120.0 BPM")
        except Exception as exc:  # noqa: BLE001 - degrade cleanly if librosa unavailable
            eff_bpm = 120.0
            warnings.append(f"Automatic BPM detection failed ({exc}); defaulted to 120.0 BPM")

    y, sr = _load_mono_audio(path, target_sr=22050)
    if y.size == 0 or sr <= 0:
        raise ValueError(f"Audio file is empty: {path}")

    duration_sec = len(y) / float(sr)
    sec_per_bar = float(beats_per_bar) * 60.0 / eff_bpm
    total_bars = max(1, int(round(duration_sec / sec_per_bar)))

    onsets_sec = _detect_spectral_flux_onsets(y, sr)
    bar_onset_counts = [0] * total_bars
    for t_sec in onsets_sec:
        b_idx = int(t_sec / sec_per_bar)
        if 0 <= b_idx < total_bars:
            bar_onset_counts[b_idx] += 1

    bar_rms: list[float] = []
    bar_lufs: list[float] = []
    bar_bright: list[float] = []
    for b in range(total_bars):
        i0 = int(round(b * sec_per_bar * sr))
        i1 = min(len(y), int(round((b + 1) * sec_per_bar * sr)))
        seg = y[i0:i1]
        if seg.size == 0:
            rms = 0.0
            bright = 0.0
        else:
            rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
            bright = _bar_spectral_brightness(seg, sr)
        lufs = max(-70.0, 20.0 * math.log10(max(rms, 1e-7)) - 0.691)
        bar_rms.append(rms)
        bar_lufs.append(lufs)
        bar_bright.append(bright)

    peak_rms = max(bar_rms) if bar_rms else 0.0
    hi_lufs = max(bar_lufs) if bar_lufs else -70.0
    lo_lufs = min(bar_lufs) if bar_lufs else -70.0
    lufs_span = max(12.0, hi_lufs - lo_lufs)
    bar_rel_energy = [
        max(0.0, min(1.0, (val - (hi_lufs - lufs_span)) / lufs_span))
        for val in bar_lufs
    ]

    onset_arr = np.asarray(bar_onset_counts, dtype=np.float64)
    onset_scale = max(4.0, float(np.percentile(onset_arr, 95)) if onset_arr.size else 4.0)
    bar_density: list[float] = []
    for b in range(total_bars):
        raw_d = min(1.0, bar_onset_counts[b] / onset_scale)
        # Gate silence and allow loud sustained sections a modest non-zero density floor.
        activity = (bar_rms[b] / peak_rms) if peak_rms > 1e-7 else 0.0
        if activity < 0.05:
            d = raw_d * (activity / 0.05)
        else:
            d = max(raw_d, 0.25 * bar_rel_energy[b])
        bar_density.append(max(0.0, min(1.0, d)))

    # Structural novelty at bar multiples of `min_section_bars`.
    candidates = list(range(min_section_bars, total_bars - min_section_bars + 1, min_section_bars))
    scored_cuts: list[tuple[float, int]] = []
    for c in candidates:
        w = min(min_section_bars, c, total_bars - c)
        left_e = sum(bar_rel_energy[c - w:c]) / w
        right_e = sum(bar_rel_energy[c:c + w]) / w
        left_b = sum(bar_bright[c - w:c]) / w
        right_b = sum(bar_bright[c:c + w]) / w
        left_d = sum(bar_density[c - w:c]) / w
        right_d = sum(bar_density[c:c + w]) / w
        novelty = math.sqrt(
            1.5 * (right_e - left_e) ** 2
            + 1.0 * (right_b - left_b) ** 2
            + 1.0 * (right_d - left_d) ** 2
        )
        if novelty >= 0.25:
            scored_cuts.append((novelty, c))

    scored_cuts.sort(key=lambda item: (-item[0], item[1]))
    chosen_cuts: list[int] = []
    max_cuts = max(0, max_sections - 1)
    for _score, c in scored_cuts:
        if len(chosen_cuts) >= max_cuts:
            break
        if all(abs(c - existing) >= min_section_bars for existing in chosen_cuts):
            chosen_cuts.append(c)
    chosen_cuts.sort()

    boundaries = [0, *chosen_cuts, total_bars]
    raw_sections: list[dict[str, Any]] = []
    for s0, s1 in zip(boundaries[:-1], boundaries[1:]):
        n_bars = s1 - s0
        if n_bars <= 0:
            continue
        seg_lufs = sum(bar_lufs[s0:s1]) / n_bars
        seg_rel = sum(bar_rel_energy[s0:s1]) / n_bars
        seg_dens = sum(bar_density[s0:s1]) / n_bars
        seg_bright = sum(bar_bright[s0:s1]) / n_bars
        mid = s0 + max(1, n_bars // 2)
        first_half = sum(bar_rel_energy[s0:mid]) / max(1, mid - s0)
        second_half = sum(bar_rel_energy[mid:s1]) / max(1, s1 - mid) if mid < s1 else first_half
        raw_sections.append({
            "start_bar": s0 + 1,   # 1-based FL Playlist bar index
            "end_bar": s1 + 1,     # half-open: end_bar - start_bar == bars
            "bars": n_bars,
            "energy_lufs": seg_lufs,
            "energy_target": seg_rel,
            "density": seg_dens,
            "brightness": seg_bright,
            "_slope": second_half - first_half,
        })

    sections = _label_extracted_sections(raw_sections)

    # Session Console compatible energy_curve (0-based bar x-axis matching session_console.py).
    ref_points = [{"bar": float(b), "lufs": round(bar_lufs[b], 2)} for b in range(total_bars)]
    ref_points.append({"bar": float(total_bars), "lufs": round(bar_lufs[-1], 2)})
    energy_curve = {
        "sections": [
            {
                "name": s["name"],
                "start_bar": float(s["start_bar"] - 1),
                "end_bar": float(s["end_bar"] - 1),
            }
            for s in sections
        ],
        "reference": ref_points,
        "current": [],
        "axis_unit": "bar",
    }

    return {
        "ok": True,
        "source": "audio_reference",
        "audio_path": str(path.resolve()),
        "bpm": round(eff_bpm, 2),
        "beats_per_bar": float(beats_per_bar),
        "total_bars": int(total_bars),
        "duration_sec": round(duration_sec, 3),
        "sections": sections,
        "energy_curve": energy_curve,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Blueprint normalization & Arrangement Engine
# ---------------------------------------------------------------------------

def _template_to_blueprint(template_name: str, *, bpm: float, beats_per_bar: float) -> dict[str, Any]:
    raw_key = str(template_name or "").strip().lower().replace("-", "_").replace(" ", "_")
    key = TEMPLATE_ALIASES.get(raw_key, raw_key)
    if key not in ALL_ARRANGEMENT_TEMPLATES:
        available = ", ".join(sorted(ALL_ARRANGEMENT_TEMPLATES))
        raise ValueError(f"Unknown arrangement template {template_name!r}; choose from: {available}")
    raw = copy.deepcopy(ALL_ARRANGEMENT_TEMPLATES[key])
    cursor = 1
    sections: list[dict[str, Any]] = []
    ref_points: list[dict[str, Any]] = []
    for item in raw:
        bars = int(item["bars"])
        e_target = float(item["energy_target"])
        lufs = round(-24.0 + 16.0 * max(0.0, min(1.0, e_target)), 2)
        sec = {
            "name": str(item["name"]),
            "start_bar": cursor,
            "end_bar": cursor + bars,
            "bars": bars,
            "density": float(item["density"]),
            "energy_target": e_target,
            "energy_lufs": lufs,
            "active_roles": list(item["active_roles"]),
            "transition_in": item.get("transition_in"),
            "filter_sweep": bool(item.get("filter_sweep", False)),
        }
        sections.append(sec)
        ref_points.append({"bar": float(cursor - 1), "lufs": lufs})
        ref_points.append({"bar": float(cursor + bars - 1), "lufs": lufs})
        cursor += bars
    total_bars = cursor - 1
    return {
        "ok": True,
        "source": "template",
        "template": key,
        "bpm": float(bpm),
        "beats_per_bar": float(beats_per_bar),
        "total_bars": total_bars,
        "sections": sections,
        "energy_curve": {
            "sections": [
                {"name": s["name"], "start_bar": float(s["start_bar"] - 1), "end_bar": float(s["end_bar"] - 1)}
                for s in sections
            ],
            "reference": ref_points,
            "current": [],
            "axis_unit": "bar",
        },
    }


def _normalize_blueprint(blueprint: dict[str, Any], *, bpm: float, beats_per_bar: float) -> dict[str, Any]:
    if not isinstance(blueprint, dict):
        raise ValueError("blueprint must be a dict containing a non-empty 'sections' list")
    raw_sections = blueprint.get("sections")
    if not isinstance(raw_sections, list) or not raw_sections:
        raise ValueError("blueprint['sections'] must be a non-empty list")

    cursor = 1
    sections: list[dict[str, Any]] = []
    for i, item in enumerate(raw_sections):
        if not isinstance(item, dict):
            raise ValueError(f"blueprint['sections'][{i}] must be a dict")
        name = str(item.get("name") or f"Section {i + 1}").strip()
        if "bars" in item and item["bars"] is not None:
            bars = int(round(float(item["bars"])))
        elif "start_bar" in item and "end_bar" in item:
            bars = int(round(float(item["end_bar"]) - float(item["start_bar"])))
        else:
            bars = 4
        if bars < 1:
            raise ValueError(f"Section {name!r} must have bars >= 1")
        density = max(0.0, min(1.0, float(item.get("density", 0.75))))
        energy_target = max(0.0, min(1.0, float(item.get("energy_target", density))))
        energy_lufs = item.get("energy_lufs")
        if energy_lufs is None or not math.isfinite(float(energy_lufs)):
            energy_lufs = round(-24.0 + 16.0 * energy_target, 2)
        else:
            energy_lufs = round(float(energy_lufs), 2)
        roles_raw = item.get("active_roles") or item.get("active_roles_hint") or []
        active_roles = [str(r).strip().lower() for r in roles_raw if str(r).strip()]
        if not active_roles:
            active_roles = ["kick", "snare", "hats", "drums", "bass", "808", "chords", "lead", "pad", "arp", "vocal"]
        transition_in = item.get("transition_in")
        if transition_in is not None:
            transition_in = str(transition_in).strip().lower()
            if transition_in not in ("riser", "fill", "impact"):
                raise ValueError(f"Section {name!r} has invalid transition_in {transition_in!r}")
        filter_sweep = bool(item.get("filter_sweep", bool(_BUILD_SECTION_RE.search(name))))
        sections.append({
            "name": name,
            "start_bar": cursor,
            "end_bar": cursor + bars,
            "bars": bars,
            "density": density,
            "energy_target": energy_target,
            "energy_lufs": energy_lufs,
            "active_roles": active_roles,
            "transition_in": transition_in,
            "filter_sweep": filter_sweep,
        })
        cursor += bars

    total_bars = cursor - 1
    out = dict(blueprint)
    out.setdefault("source", "custom_blueprint")
    out["bpm"] = float(blueprint.get("bpm") or bpm)
    out["beats_per_bar"] = float(blueprint.get("beats_per_bar") or beats_per_bar)
    out["total_bars"] = total_bars
    out["sections"] = sections
    return out


def _expand_roles(roles: list[str]) -> set[str]:
    norm_roles = [role.strip().lower() for role in roles if str(role).strip()]
    explicit_drum_subs = any(r in _DRUM_SUB_ROLES for r in norm_roles)
    expanded: set[str] = set()
    for r in norm_roles:
        expanded.add(r)
        # Do NOT expand wildcard "drums" into "kick"/"snare"/"hats" when the section already
        # specifies individual drum sub-roles (e.g. dnb_roller Build 1 excludes "kick"!).
        if r == "drums" and explicit_drum_subs:
            continue
        for member in _ROLE_EXPANSIONS.get(r, ()):
            expanded.add(member)
    return expanded


def _musical_loop_bars(notes: list[dict[str, Any]], ticks_per_bar: float) -> int:
    """Round a pattern's bar span to a clean musical power-of-2 bar multiple (1, 2, 4, 8, 16, ...)."""
    if not notes or ticks_per_bar <= 0:
        return 1
    max_start = max(int(n["position_ticks"]) for n in notes)
    max_end = max(int(n["position_ticks"]) + max(1, int(n["length_ticks"])) for n in notes)
    bars_by_start = int(math.floor(max_start / ticks_per_bar)) + 1
    bars_by_end = max(1, int(math.ceil((max_end - 1e-6) / ticks_per_bar)))
    # Ignore tiny overhang tails (<= 1/8th bar) past the final note's barline
    if bars_by_end > bars_by_start and (max_end / ticks_per_bar) - bars_by_start <= 0.125:
        raw_bars = bars_by_start
    else:
        raw_bars = max(bars_by_start, bars_by_end)
    p = 1
    while p < raw_bars:
        p *= 2
    return p


def _metrical_priority(
    pos_ticks: int,
    ticks_per_bar: float,
    role: str,
    beats_per_bar: float = 4.0,
) -> float:
    """Rank a note's musical anchor importance inside a bar (higher = keep first)."""
    if ticks_per_bar <= 0:
        return 0.5
    bpb = float(beats_per_bar) if (beats_per_bar and math.isfinite(beats_per_bar) and beats_per_bar > 0) else 4.0
    in_bar = (pos_ticks % ticks_per_bar) / ticks_per_bar
    beat_pos = in_bar * bpb
    downbeat_tol = min(0.06, 0.02 * bpb)
    beat_tol = min(0.10, 0.03 * bpb)
    # Snap near-bar-end wraparound back to downbeat 0.0.
    if beat_pos < downbeat_tol or (bpb - beat_pos) < downbeat_tol:
        return 1.0
    nearest_beat = round(beat_pos)
    on_beat = 1 <= nearest_beat < bpb - 1e-6 and abs(beat_pos - nearest_beat) < beat_tol
    # Backbeats (beats 2 & 4 in 4/4, beat 2 in 3/4, beats 2 & 4 in 5/4) and half-time beat 3
    # are top anchors for snare/clap.
    if role == "snare":
        if on_beat and nearest_beat % 2 == 1:
            return 0.98
        if abs(bpb - round(bpb)) > 1e-6 and bpb >= 1.5:
            mid_eighth = round(bpb) * 0.5
            if abs(beat_pos - mid_eighth) < beat_tol:
                return 0.98
    if on_beat:
        # Secondary strong beat: exact half-bar when on a whole beat (beat 3 in 4/4, beat 4 in 6/4),
        # or nearest whole beat to half-bar in larger odd meters (e.g. beat 3 in 5/4 or 7/8).
        if abs(bpb / 2.0 - nearest_beat) < 1e-6:
            return 0.85
        if bpb >= 3.5 and nearest_beat == int(round(bpb / 2.0)):
            return 0.85
        return 0.70
    # Eighth-note pulse (2 subdivisions per quarter note).
    if abs((beat_pos * 2.0) - round(beat_pos * 2.0)) < 0.12:
        return 0.50
    return 0.30


def _thin_notes(
    notes: list[dict[str, Any]],
    *,
    density: float,
    energy_target: float,
    role: str,
    ticks_per_bar: float,
    beats_per_bar: float = 4.0,
) -> list[dict[str, Any]]:
    """Create a bar-preserving, musically thinned copy of `notes`.

    Guarantees:
    - `vocal` preserves 100% of notes (never chops vocal phrases).
    - `chords` / `pad` NEVER leave any originally-populated bar empty; thins off-beat
      subdivisions and upper octave doublings while keeping every bar's chord downbeat.
    - `snare` NEVER deletes backbeat snares in any bar (only thins ghost/extra hits).
    - `kick` / `808` / `bass` / `hats` / `lead` / `arp` thin symmetrically per bar so
      every bar keeps its musical pulse and kick/808 sync stays locked.
    """
    if not notes:
        return []

    eff_tpb = float(ticks_per_bar) if (ticks_per_bar and ticks_per_bar > 0) else 384.0
    eff_energy = max(0.0, min(1.0, float(energy_target)))
    eff_density = max(0.0, min(1.0, float(density)))
    vel_scale = (0.90 + 0.10 * eff_energy) if role == "vocal" else (0.78 + 0.22 * eff_energy)

    # Vocal channels preserve 100% of notes untouched (only subtle velocity scaling).
    if role == "vocal" or eff_density >= 0.90 or len(notes) <= 1:
        kept = [dict(n) for n in notes]
    else:
        by_bar: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for n in notes:
            bar_idx = int(max(0, int(n["position_ticks"])) // eff_tpb)
            by_bar[bar_idx].append(dict(n))

        kept = []
        onset_bucket_ticks = max(1.0, eff_tpb / 32.0)

        for bar_idx in sorted(by_bar):
            bar_notes = by_bar[bar_idx]
            if not bar_notes:
                continue

            if role in ("chords", "pad"):
                # Group simultaneous chord notes by quantized onset inside the bar.
                strikes: dict[int, list[dict[str, Any]]] = defaultdict(list)
                for n in bar_notes:
                    bkt = int(round(int(n["position_ticks"]) / onset_bucket_ticks))
                    strikes[bkt].append(n)

                strike_items = []
                for bkt, grp in strikes.items():
                    rep_pos = min(int(x["position_ticks"]) for x in grp)
                    prio = _metrical_priority(rep_pos, eff_tpb, role, beats_per_bar=beats_per_bar)
                    strike_items.append((prio, -rep_pos, bkt, grp))
                strike_items.sort(key=lambda item: (item[0], item[1]), reverse=True)

                # Always keep at least the primary downbeat chord strike in every bar!
                keep_strikes_n = max(1, int(round(len(strike_items) * max(0.20, eff_density))))
                chosen_strikes = sorted(strike_items[:keep_strikes_n], key=lambda item: -item[1])
                bar_end_tick = int(round((bar_idx + 1) * eff_tpb))

                for s_i, (_, _, _, grp) in enumerate(chosen_strikes):
                    grp_sorted = sorted(grp, key=lambda x: int(x["midi"]))
                    # If single sustained chord per bar at low density, drop upper octave doublings
                    # while always keeping >= 3 core chord tones (never stripping a triad!).
                    if len(strike_items) == 1 and eff_density < 0.65 and len(grp_sorted) > 3:
                        seen_pcs: set[int] = set()
                        core: list[dict[str, Any]] = []
                        doublings: list[dict[str, Any]] = []
                        for x in grp_sorted:
                            pc = int(x["midi"]) % 12
                            if pc not in seen_pcs:
                                seen_pcs.add(pc)
                                core.append(x)
                            else:
                                doublings.append(x)
                        if len(core) >= 3:
                            grp_kept = core
                        else:
                            grp_kept = core + doublings[: max(0, 3 - len(core))]
                    else:
                        grp_kept = grp_sorted

                    # Extend chord sustain cleanly when off-beat rhythmic subdivisions were thinned away.
                    if len(chosen_strikes) < len(strike_items):
                        next_pos = (
                            min(int(x["position_ticks"]) for x in chosen_strikes[s_i + 1][3])
                            if s_i + 1 < len(chosen_strikes)
                            else bar_end_tick
                        )
                        for x in grp_kept:
                            span = max(int(x.get("length_ticks", 24)), int((next_pos - int(x["position_ticks"])) * 0.95))
                            x["length_ticks"] = max(1, span)
                    kept.extend(grp_kept)

            elif role == "snare":
                # ALWAYS preserve every backbeat / half-time snare in every bar; thin only ghosts/extras.
                scored = [
                    (
                        _metrical_priority(int(n["position_ticks"]), eff_tpb, "snare", beats_per_bar=beats_per_bar),
                        float(n.get("velocity", 0.78)),
                        idx,
                        n,
                    )
                    for idx, n in enumerate(bar_notes)
                ]
                anchors = [item for item in scored if item[0] >= 0.84]
                if not anchors:
                    # Half-time or offbeat primary snare: keep loudest/highest-priority hit in the bar.
                    best = max(scored, key=lambda item: (item[0], item[1]))
                    anchors = [best]
                anchor_idxs = {item[2] for item in anchors}
                extras = [item for item in scored if item[2] not in anchor_idxs]
                extras.sort(key=lambda item: (item[0] + 0.25 * item[1], -int(item[3]["position_ticks"])), reverse=True)
                target_total = max(len(anchors), int(round(len(bar_notes) * eff_density)))
                extra_keep = max(0, target_total - len(anchors))
                chosen_idxs = anchor_idxs | {item[2] for item in extras[:extra_keep]}
                kept.extend(bar_notes[i] for i in sorted(chosen_idxs))

            elif role == "drums":
                # Multi-pitch drum kit (e.g. FPC): preserve downbeat kick & backbeat snare per bar.
                scored = [
                    (
                        _metrical_priority(
                            int(n["position_ticks"]),
                            eff_tpb,
                            "snare" if int(n["midi"]) in (38, 39, 40) else "kick",
                            beats_per_bar=beats_per_bar,
                        ),
                        float(n.get("velocity", 0.78)),
                        idx,
                        n,
                    )
                    for idx, n in enumerate(bar_notes)
                ]
                anchor_idxs: set[int] = set()
                for prio, _vel, idx, n in scored:
                    midi_val = int(n["midi"])
                    if midi_val in (35, 36) and prio >= 0.95:
                        anchor_idxs.add(idx)
                    elif midi_val in (38, 39, 40) and prio >= 0.84:
                        anchor_idxs.add(idx)
                target_total = max(max(1, len(anchor_idxs)), int(round(len(bar_notes) * max(0.20, eff_density))))
                extras = [item for item in scored if item[2] not in anchor_idxs]
                extras.sort(key=lambda item: (item[0] + 0.15 * item[1], -int(item[3]["position_ticks"])), reverse=True)
                chosen_idxs = anchor_idxs | {item[2] for item in extras[: max(0, target_total - len(anchor_idxs))]}
                kept.extend(bar_notes[i] for i in sorted(chosen_idxs))

            else:
                # Symmetrical per-bar thinning for kick, bass, 808, hats, lead, arp, fx, other.
                scored = [
                    (
                        _metrical_priority(int(n["position_ticks"]), eff_tpb, role, beats_per_bar=beats_per_bar)
                        + 0.15 * float(n.get("velocity", 0.78)),
                        -int(n["position_ticks"]),
                        idx,
                        n,
                    )
                    for idx, n in enumerate(bar_notes)
                ]
                scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
                bar_target = max(1, int(round(len(bar_notes) * max(0.15, eff_density))))
                if eff_density < 0.70 and len(bar_notes) > 1:
                    bar_target = min(bar_target, len(bar_notes) - 1)
                chosen_idxs = {item[2] for item in scored[:bar_target]}
                kept.extend(bar_notes[i] for i in sorted(chosen_idxs))

    out: list[dict[str, Any]] = []
    for n in kept:
        item = dict(n)
        base_vel = float(item.get("velocity", 0.78))
        item["velocity"] = round(max(0.15, min(1.0, base_vel * vel_scale)), 3)
        item["length_ticks"] = max(1, int(item.get("length_ticks", 24)))
        item["position_ticks"] = max(0, int(item.get("position_ticks", 0)))
        out.append(item)
    out.sort(key=lambda item: (int(item["position_ticks"]), int(item["midi"])))
    return out


def _apply_section_lift(
    notes: list[dict[str, Any]],
    *,
    role: str,
    section_name: str,
    energy_target: float,
    ticks_per_bar: float,
) -> list[dict[str, Any]]:
    """Apply genuine Chorus / Final Chorus / Drop register & energy lift (>= +2 st top-voice lift)."""
    if not notes or energy_target < 0.85 or not _is_high_energy_section(section_name):
        return notes

    is_peak = bool(_PEAK_SECTION_RE.search(section_name)) or energy_target >= 0.99
    lifted = [dict(n) for n in notes]

    if role in ("chords", "pad"):
        bucket_ticks = max(1.0, float(ticks_per_bar) / 32.0)
        strikes: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for n in lifted:
            bkt = int(round(int(n["position_ticks"]) / bucket_ticks))
            strikes[bkt].append(n)
        additions: list[dict[str, Any]] = []
        for grp in strikes.values():
            grp_sorted = sorted(grp, key=lambda x: int(x["midi"]))
            existing_midis = {int(x["midi"]) for x in grp_sorted}
            top_midi = max(existing_midis)
            # Add upper octave doubling above the current top voice (+3..+12 semitones lift!)
            candidates = [
                x for x in grp_sorted
                if int(x["midi"]) + 12 > top_midi and int(x["midi"]) + 12 <= 92
                and (int(x["midi"]) + 12) not in existing_midis
            ]
            max_adds = 2 if is_peak else 1
            for src_n in candidates[:max_adds]:
                doubled = dict(src_n)
                doubled["midi"] = int(src_n["midi"]) + 12
                doubled["velocity"] = round(min(1.0, float(src_n.get("velocity", 0.78)) * 0.96), 3)
                additions.append(doubled)
            for x in grp:
                x["velocity"] = round(min(1.0, float(x.get("velocity", 0.78)) * 1.05), 3)
        lifted.extend(additions)
        lifted.sort(key=lambda item: (int(item["position_ticks"]), int(item["midi"])))
        return lifted

    if role in ("lead", "arp"):
        midis = sorted(int(n["midi"]) for n in lifted)
        med_midi = midis[len(midis) // 2]
        max_midi = midis[-1]
        if max_midi <= 84 and med_midi <= 76:
            # Clean monophonic upper-octave lift (+12 semitones) in Chorus / Hook / Drop!
            for n in lifted:
                n["midi"] = min(96, int(n["midi"]) + 12)
                n["velocity"] = round(min(1.0, float(n.get("velocity", 0.8)) * 1.05), 3)
        else:
            for n in lifted:
                n["velocity"] = round(min(1.0, float(n.get("velocity", 0.8)) * 1.06), 3)
        return lifted

    return lifted


def _extract_channel_sources(
    inspected: dict[str, Any],
    inferred_roles: dict[str, dict[str, Any]],
    *,
    ppq: int,
    beats_per_bar: float,
) -> tuple[dict[int, dict[str, Any]], set[int]]:
    """Collect each channel's richest source loop notes, role, musical power-of-2 loop length, and all source pattern IDs."""
    ticks_per_bar = ppq * beats_per_bar
    ch_meta: dict[int, dict[str, Any]] = {int(c["index"]): c for c in inspected.get("channels") or []}
    candidates: dict[int, list[tuple[int, int, str | None, list[dict[str, Any]], int]]] = defaultdict(list)
    all_source_pattern_ids: set[int] = set()

    for pat in inspected.get("patterns") or []:
        pat_notes = pat.get("notes") or []
        if not pat_notes:
            continue
        pat_idx = int(pat["index"])
        all_source_pattern_ids.add(pat_idx)
        by_ch: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for n in pat_notes:
            by_ch[int(n["channel"])].append(dict(n))
        for ch_idx, notes in by_ch.items():
            loop_bars = _musical_loop_bars(notes, ticks_per_bar)
            candidates[ch_idx].append((len(notes), loop_bars, pat.get("name"), notes, pat_idx))

    sources: dict[int, dict[str, Any]] = {}
    for ch_idx in sorted(candidates):
        best_count, loop_bars, pat_name, notes, pat_idx = max(candidates[ch_idx], key=lambda item: item[0])
        meta = ch_meta.get(ch_idx, {})
        role_info = inferred_roles.get(str(ch_idx)) or {}
        role = str(role_info.get("role") or "other")
        if role == "other" and pat_name:
            pat_role, _conf = project_memory.infer_role(pat_name)
            if pat_role != "other":
                role = pat_role
        name = str(meta.get("name") or role_info.get("name") or f"Channel {ch_idx + 1}")
        sources[ch_idx] = {
            "channel": ch_idx,
            "name": name,
            "role": role,
            "mixer_track": meta.get("mixer_track"),
            "source_pattern": pat_idx,
            "loop_bars": loop_bars,
            "notes": sorted(notes, key=lambda item: (int(item["position_ticks"]), int(item["midi"]))),
        }
    return sources, all_source_pattern_ids


def _pick_fill_snare_source(drum_sources: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the dedicated Snare channel for drum transition fills (NEVER Closed Hat!)."""
    snare_role = [s for s in drum_sources if s["role"] == "snare" and not _HAT_NAME_RE.search(s["name"])]
    if snare_role:
        exact_snare = [s for s in snare_role if _SNARE_NAME_RE.search(s["name"])]
        return exact_snare[0] if exact_snare else snare_role[0]
    non_hat_drums = [s for s in drum_sources if s["role"] == "drums" and not _HAT_NAME_RE.search(s["name"])]
    if non_hat_drums:
        return non_hat_drums[0]
    kicks = [s for s in drum_sources if s["role"] == "kick" and not _HAT_NAME_RE.search(s["name"])]
    if kicks:
        return kicks[0]
    return None


def _build_drum_fill_notes(
    sources: dict[int, dict[str, Any]],
    *,
    ppq: int,
    beats_per_bar: float,
    pre_drop_cutout_bars: float = 0.0,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Build a 1-bar (or pre-drop cutout) Snare-targeted drum transition fill (NEVER Closed Hat!).

    Computes fill starts and step spacings strictly in **beats** (16th = 0.25 beat,
    32nd = 0.125 beat, NOT 4/4 bar fractions!) so `4/4`, `5/4`, `7/8`, and `6/8`
    drum fills land strictly on the exact 16th/32nd tick grid.

    Returns `(flp_notes_for_1_bar, participating_drum_channels)`.
    """
    drum_sources = [src for src in sources.values() if src["role"] in _DRUM_ROLES]
    if not drum_sources:
        return [], []

    bar_beats = float(beats_per_bar)
    beat_ticks = float(ppq)
    ticks_per_bar = beat_ticks * bar_beats
    ticks_per_bar_int = max(1, int(round(ticks_per_bar)))
    cutout_beats = max(0.0, min(bar_beats * 0.5, float(pre_drop_cutout_bars) * bar_beats))
    # Snap cutout boundary cleanly to the 16th-note beat grid (0.25 beats) when very close.
    if abs(cutout_beats * 4.0 - round(cutout_beats * 4.0)) < 1e-4:
        cutout_beats = round(cutout_beats * 4.0) / 4.0
    active_end_beats = max(0.5, bar_beats - cutout_beats)
    # 1-beat accelerating fill window (or half the active bar on very short meters like 2/8).
    fill_window_beats = min(1.0, max(0.5, active_end_beats * 0.5))
    fill_start_beats = max(0.25, active_end_beats - fill_window_beats)
    # Align fill_start_beats onto the 16th-note beat grid (0.25 beats) whenever possible.
    grid_start = round(fill_start_beats * 4.0) / 4.0
    if 0.25 <= grid_start < active_end_beats:
        fill_start_beats = grid_start

    # Beat-based accelerating snare crescendo (16ths = 0.25 beat -> 32nds = 0.125 beat).
    fill_steps_beats_kit = (
        (0.0,   0.25,  0.54),
        (0.25,  0.25,  0.68),
        (0.50,  0.125, 0.78),
        (0.625, 0.125, 0.86),
        (0.75,  0.125, 0.94),
        (0.875, 0.125, 1.00),
    )
    fill_steps_beats_snare = (
        (0.0,   0.25,  0.52),
        (0.25,  0.25,  0.66),
        (0.50,  0.125, 0.76),
        (0.625, 0.125, 0.85),
        (0.75,  0.125, 0.93),
        (0.875, 0.125, 1.00),
    )

    # Build musical context from melodic notes (or any project notes, else default C minor).
    melodic_notes = [n for src in sources.values() if src["role"] in _MELODIC_ROLES for n in src["notes"]]
    context_seed = melodic_notes or [n for src in sources.values() for n in src["notes"]]
    if context_seed:
        ctx = compose_context.analyze_musical_context(
            context_seed, bars=4, ppq=ppq, beats_per_bar=beats_per_bar,
        )
    else:
        ctx = {
            "bars": 4,
            "key": {"root": "C", "root_pc": 0, "scale": "minor"},
            "chords": [
                {"bar": b, "chord": "Cm", "root": "C", "root_pc": 0, "quality": "min", "pcs": [0, 3, 7]}
                for b in range(4)
            ],
            "groove": {"offsets_bars": [0.0] * 16},
        }

    # Case 1: Multi-pitch drum kit channel (e.g. FPC). Target GM Snare (38), never Closed Hat (42).
    kit_src = next((s for s in drum_sources if len({int(n["midi"]) for n in s["notes"]}) >= 2), None)
    if kit_src is not None:
        pitches = sorted({int(n["midi"]) for n in kit_src["notes"]})
        snare_midi = 38 if 38 in pitches else (40 if 40 in pitches else pitches[0])
        is_odd_meter = abs(bar_beats - 4.0) > 1e-6
        fill_notes: list[dict[str, Any]] = []

        if cutout_beats > 1e-6 or is_odd_meter:
            # Keep front-of-bar groove strictly before `fill_start_beats` (excluding hats in fill zone),
            # then emit beat-exact 16th->32nd snare fill steps on `snare_midi`!
            for n in kit_src["notes"]:
                pos_t = int(n["position_ticks"])
                if pos_t >= ticks_per_bar_int:
                    continue
                local_beats = pos_t / beat_ticks
                if local_beats < fill_start_beats - 1e-4:
                    if cutout_beats > 1e-6 and int(n["midi"]) in (42, 44):
                        continue
                    fill_notes.append({
                        "channel": kit_src["channel"],
                        "midi": int(n["midi"]),
                        "position_ticks": max(0, pos_t),
                        "length_ticks": max(1, int(n.get("length_ticks", max(1, ppq // 4)))),
                        "velocity": round(float(n.get("velocity", 0.85)), 3),
                    })
            for off_b, dur_b, vel in fill_steps_beats_kit:
                hit_b = fill_start_beats + off_b
                if hit_b >= active_end_beats - 1e-5:
                    break
                pos_ticks = max(0, int(round(hit_b * beat_ticks)))
                len_ticks = max(1, int(round(min(dur_b, active_end_beats - hit_b) * beat_ticks)))
                fill_notes.append({
                    "channel": kit_src["channel"],
                    "midi": snare_midi,
                    "position_ticks": pos_ticks,
                    "length_ticks": len_ticks,
                    "velocity": vel,
                })
        else:
            norm_kit = compose_context.normalize_notes(kit_src["notes"], ppq=ppq, beats_per_bar=beats_per_bar)
            comp = compose_context.compose_companion(
                ctx, role="drum_variation", drum_notes=norm_kit, bars=4, seed=42,
            )
            hat_cutoff_beats = max(0.5, fill_start_beats - 0.5)
            for n in comp["notes"]:
                t_bar = float(n["time_bars"])
                if 3.0 <= t_bar < 4.0:
                    local_beats = (t_bar - 3.0) * bar_beats
                    # Never let Closed Hat (42/44) dominate the snare fill window
                    if local_beats >= hat_cutoff_beats - 1e-4 and int(n["midi"]) in (40, 41, 42, 44):
                        continue
                    pos_ticks = max(0, int(round(local_beats * beat_ticks)))
                    len_ticks = max(1, int(round(float(n["duration_bars"]) * ticks_per_bar)))
                    fill_notes.append({
                        "channel": kit_src["channel"],
                        "midi": int(n["midi"]),
                        "position_ticks": pos_ticks,
                        "length_ticks": len_ticks,
                        "velocity": round(float(n["velocity"]), 3),
                    })
        fill_notes.sort(key=lambda x: (int(x["position_ticks"]), int(x["midi"])))
        return fill_notes, [kit_src["channel"]]

    # Case 2: Separate single-pitch drum sampler channels.
    # Strictly target the Snare channel (never Closed Hat!) for the dynamic snare crescendo fill!
    snare_src = _pick_fill_snare_source(drum_sources)
    if snare_src is None:
        return [], []

    kick_src = next((s for s in drum_sources if s["role"] == "kick" and s["channel"] != snare_src["channel"]), None)
    snare_ch = snare_src["channel"]
    snare_orig_midi = int(snare_src["notes"][0]["midi"]) if snare_src["notes"] else 60
    participating = [src["channel"] for src in drum_sources]

    fill_notes = []

    # Preserve kick/snare pocket in the front portion of the fill bar (strictly before fill_start_beats).
    for src in (kick_src, snare_src):
        if src is None:
            continue
        for n in src["notes"]:
            pos_t = int(n["position_ticks"])
            if pos_t >= ticks_per_bar_int:
                continue
            local_ticks = pos_t % ticks_per_bar_int
            local_beats = local_ticks / beat_ticks
            if local_beats < fill_start_beats - 1e-4:
                fill_notes.append({
                    "channel": src["channel"],
                    "midi": int(n["midi"]),
                    "position_ticks": max(0, local_ticks),
                    "length_ticks": max(1, int(n.get("length_ticks", max(1, ppq // 4)))),
                    "velocity": round(float(n.get("velocity", 0.85)), 3),
                })

    # Dynamic accelerating Snare crescendo build fill (16ths -> 32nds in beats) strictly on `snare_ch`!
    for off_b, dur_b, vel in fill_steps_beats_snare:
        hit_b = fill_start_beats + off_b
        if hit_b >= active_end_beats - 1e-5:
            break
        pos_ticks = max(0, int(round(hit_b * beat_ticks)))
        len_ticks = max(1, int(round(min(dur_b, active_end_beats - hit_b) * beat_ticks)))
        fill_notes.append({
            "channel": snare_ch,
            "midi": snare_orig_midi,
            "position_ticks": pos_ticks,
            "length_ticks": len_ticks,
            "velocity": vel,
        })

    fill_notes.sort(key=lambda x: (int(x["position_ticks"]), int(x["channel"]), int(x["midi"])))
    return fill_notes, participating


def _get_tx_manager() -> flp_transaction.FlpTransactionManager:
    """Return the shared process-wide FLP transaction manager."""
    from .tools.project import get_tx_manager
    return get_tx_manager()


def _commit_helpers(reopen: bool) -> tuple[Any, Any]:
    """Resolve `(check_changed_fn, reopen_fn)` for `commit=True` without blocking offline runs."""
    reopen_fn = None
    check_changed_fn = None
    if reopen:
        from . import fl_render
        from .tools import project as project_tools

        reopen_fn = project_tools._reopen_fn(True)
        if fl_render.fl_instance_count() > 0:
            check_changed_fn = project_tools._changed_flag_check()
    return check_changed_fn, reopen_fn


def _detect_project_root_note(
    sources: dict[int, dict[str, Any]],
    mem: dict[str, Any] | None,
    *,
    ppq: int,
    beats_per_bar: float,
) -> tuple[str, str]:
    """Detect the project's musical key and return `(root_note_for_fx, key_label)` (e.g. `('A1', 'A minor')`)."""
    melodic_and_bass = [
        n
        for src in sources.values()
        if src["role"] in (_MELODIC_ROLES | {"bass", "808"})
        for n in src["notes"]
    ]
    if melodic_and_bass:
        ctx = compose_context.analyze_musical_context(
            melodic_and_bass, bars=4, ppq=ppq, beats_per_bar=beats_per_bar,
        )
        key_info = ctx.get("key") or {}
        root = str(key_info.get("root") or "C").strip()
        scale = str(key_info.get("scale") or "minor").strip()
        if root:
            return f"{root}1", f"{root} {scale}"

    mem_key = ((mem or {}).get("musical_context") or {}).get("key")
    if isinstance(mem_key, str) and mem_key.strip():
        m = re.match(r"^\s*([A-Ga-g][#b]?)", mem_key.strip())
        if m:
            root = m.group(1)[0].upper() + m.group(1)[1:]
            mem_scale = ((mem or {}).get("musical_context") or {}).get("scale") or "minor"
            return f"{root}1", f"{root} {mem_scale}"

    return "C1", "C minor"


def _synthesize_transition_wavs(
    assets_root: Path,
    *,
    need_riser: bool,
    riser_bars: float = 4.0,
    riser_bars_list: list[float] | None = None,
    need_impact: bool,
    bpm: float,
    beats_per_bar: float,
    root_note: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Synthesize tempo-synced, key-matched per-duration riser and impact WAVs via `audio_synth`, degrading gracefully."""
    warnings: list[str] = []
    paths_out: dict[str, Any] = {}
    durations = (
        sorted({round(float(d), 4) for d in riser_bars_list if float(d) > 0})
        if riser_bars_list is not None
        else ([round(float(riser_bars), 4)] if need_riser else [])
    )
    if not durations and not need_impact:
        return paths_out, warnings

    try:
        from . import audio_synth
    except Exception as exc:  # noqa: BLE001
        warnings.append(
            f"Transition FX audio synthesis unavailable ({exc}); skipped riser/impact Audio Clips."
        )
        return paths_out, warnings

    synth_fn = getattr(audio_synth, "synthesize_one_shot", None) or getattr(audio_synth, "synthesize_oneshot", None)
    if synth_fn is None:
        warnings.append("audio_synth.synthesize_one_shot unavailable; skipped riser/impact Audio Clips.")
        return paths_out, warnings

    eff_bpm = max(40.0, min(300.0, float(bpm)))
    eff_root = root_note or "C1"
    try:
        assets_root.mkdir(parents=True, exist_ok=True)
        if need_riser and durations:
            risers_map: dict[float, str] = {}
            max_44_bars = 55.0 * eff_bpm / 240.0
            for r_bars in durations:
                # `synthesize_riser` computes seconds as `duration_bars * 4 * 60 / bpm`;
                # scale by `beats_per_bar / 4` so odd meters stay tempo-synced!
                riser_44_bars = max(0.25, min(16.0, float(r_bars) * float(beats_per_bar) / 4.0))
                riser_44_bars = min(riser_44_bars, max_44_bars)
                riser_path = assets_root / f"riser_{int(round(eff_bpm))}bpm_{r_bars:g}bars.wav"
                riser_kwargs = {
                    "duration_bars": riser_44_bars,
                    "bpm": eff_bpm,
                    "style": "noise_sweep",
                    "overwrite": True,
                }
                try:
                    synth_fn("riser", riser_path, root_note=eff_root, **riser_kwargs)
                except (TypeError, ValueError) as exc:
                    if "root_note" in str(exc) or "unknown parameter" in str(exc):
                        synth_fn("riser", riser_path, **riser_kwargs)
                    else:
                        raise
                risers_map[r_bars] = str(riser_path.resolve())
            paths_out["risers"] = risers_map
            paths_out["riser"] = risers_map[durations[-1]]
        if need_impact:
            impact_sec = max(1.0, min(4.0, float(beats_per_bar) * 60.0 / eff_bpm))
            impact_path = assets_root / "impact.wav"
            synth_fn(
                "impact",
                impact_path,
                root_note=eff_root,
                duration_sec=impact_sec,
                overwrite=True,
            )
            paths_out["impact"] = str(impact_path.resolve())
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        warnings.append(
            f"Transition FX audio synthesis skipped ({exc}); install \"flmcp-studio[audio]\" for riser/impact WAVs."
        )
        return {}, warnings

    return paths_out, warnings


def arrange_song_from_blueprint(
    project_path: str | Path,
    *,
    blueprint: dict[str, Any] | None = None,
    reference_path: str | Path | None = None,
    template: str = "pop_standard",
    include_fills: bool = True,
    include_transitions: bool = True,
    include_automation: bool = True,
    assets_dir: str | Path | None = None,
    beats_per_bar: float | None = None,
    commit: bool = False,
    reopen: bool = False,
) -> dict[str, Any]:
    """Arrange a saved FL Studio `.flp` sketch into a full song following a template or audio blueprint.

    Queues bar-preserving cloned/thinned section pattern variations (preserving originals,
    vocals, existing Audio Clips, user automation clips, non-source pattern clips, and existing
    Playlist track names), Chorus/Final Chorus register & energy lift, 1-beat pre-drop silence
    cutouts, optional Snare-targeted 1-bar drum transition fills, optional tempo-synced
    key-matched per-duration riser/impact Audio Clips, optional filter-sweep / energy
    automation clips, section markers, and Playlist placements inside an `flp_transaction`.
    Previews by default (`commit=False`); pass `commit=True` to write & version-archive.
    """
    if beats_per_bar is not None:
        if (isinstance(beats_per_bar, bool) or not isinstance(beats_per_bar, (int, float))
                or not math.isfinite(beats_per_bar) or not 0.25 <= float(beats_per_bar) <= 32.0):
            raise ValueError("beats_per_bar must be between 0.25 and 32")

    proj_path = Path(project_path).expanduser().resolve()
    inspected = flp_parser.inspect_flp(proj_path)
    if not inspected.get("ok"):
        raise ValueError(f"Could not inspect FLP project {proj_path}: {inspected.get('error')}")

    if beats_per_bar is None:
        eff_bpb = flp_builder.derive_beats_per_bar(inspected, default=4.0)
    else:
        eff_bpb = float(beats_per_bar)

    raw_bytes = flp_builder._read_flp_bytes(proj_path)
    ppq = max(1, int(round(flp_builder.effective_quarter_ppq(raw_bytes))))
    project_bpm = float(inspected.get("tempo") or 128.0)
    ticks_per_bar = ppq * eff_bpb
    cutout_unit_bars = 1.0 / eff_bpb  # 1 beat (0.25 bar in 4/4)

    mem = project_memory.load_memory(proj_path)
    inferred_roles = project_memory.infer_channel_roles(inspected.get("channels") or [], existing=mem)
    sources, all_source_pattern_ids = _extract_channel_sources(
        inspected, inferred_roles, ppq=ppq, beats_per_bar=eff_bpb,
    )
    detected_root_note, detected_key_label = _detect_project_root_note(
        sources, mem, ppq=ppq, beats_per_bar=eff_bpb,
    )

    warnings: list[str] = []
    if blueprint is not None:
        bp = _normalize_blueprint(blueprint, bpm=project_bpm, beats_per_bar=eff_bpb)
    elif reference_path is not None:
        bp = extract_audio_structure(reference_path, beats_per_bar=eff_bpb)
        warnings.extend(bp.get("warnings") or [])
    else:
        bp = _template_to_blueprint(template, bpm=project_bpm, beats_per_bar=eff_bpb)

    bp_sections: list[dict[str, Any]] = bp["sections"]
    if not sources:
        warnings.append(
            "Project has no source pattern notes; queueing section markers and arrangement scaffolding only."
        )

    existing_ch_count = max((int(c["index"]) for c in inspected.get("channels") or []), default=-1) + 1
    existing_pat_ids = {int(p["index"]) for p in inspected.get("patterns") or []}
    next_pat_idx = max(existing_pat_ids, default=0) + 1

    # Preserve existing Audio Clips, Automation Clips, non-source clips, and user track names
    # while replacing ALL pre-existing source sketch clips cleanly (0 orphaned sketch clips!).
    ver_nums = tuple(int(v) for v in re.findall(r"\d+", inspected.get("fl_version") or "")[:3])
    max_playlist_tracks = 500 if (not ver_nums or ver_nums >= (12, 9, 1)) else 199
    arr0 = (inspected.get("arrangements") or [{}])[0]
    existing_clips = list(arr0.get("clips") or [])
    source_pat_ids_on_playlist = sorted({
        int(c["pattern"])
        for c in existing_clips
        if c.get("kind") == "pattern" and c.get("pattern") in all_source_pattern_ids
    })
    preserved_existing_clips = [
        c for c in existing_clips
        if not (c.get("kind") == "pattern" and c.get("pattern") in all_source_pattern_ids)
    ]
    max_existing_clip_track = max(
        (int(c["track"]) for c in preserved_existing_clips if isinstance(c.get("track"), int)),
        default=0,
    )
    max_named_track = max(
        (int(t["index"]) for t in (arr0.get("tracks") or []) if t.get("name")),
        default=0,
    )
    lane_offset = max(max_existing_clip_track, max_named_track)

    ordered_channels = sorted(sources)
    ch_to_lane: dict[int, int] = {}
    track_names: dict[str, str] = {}
    next_lane = lane_offset + 1
    for ch_idx in ordered_channels:
        if next_lane > max_playlist_tracks:
            warnings.append(
                f"Playlist track ceiling ({max_playlist_tracks}) reached; skipping lane for {sources[ch_idx]['name']!r}."
            )
            break
        ch_to_lane[ch_idx] = next_lane
        track_names[str(next_lane)] = sources[ch_idx]["name"]
        next_lane += 1

    # Decide which sections get a 1-bar Snare-targeted drum fill (and which are pre-drop cutouts).
    normal_fill_bars: list[float] = []
    pre_drop_fill_bars: list[float] = []
    fill_notes: list[dict[str, Any]] = []
    pre_drop_fill_notes: list[dict[str, Any]] = []
    fill_drum_channels: set[int] = set()
    if include_fills:
        if sources:
            fill_notes, drum_chs = _build_drum_fill_notes(
                sources, ppq=ppq, beats_per_bar=eff_bpb, pre_drop_cutout_bars=0.0,
            )
            pre_drop_fill_notes, _ = _build_drum_fill_notes(
                sources, ppq=ppq, beats_per_bar=eff_bpb, pre_drop_cutout_bars=cutout_unit_bars,
            )
            fill_drum_channels = set(drum_chs)
            if not fill_notes:
                warnings.append("No drum channels detected in project; skipped 1-bar drum transition fills.")
            else:
                for i, sec in enumerate(bp_sections):
                    if i == 0 or sec["start_bar"] < 2:
                        continue
                    is_drop = _is_high_energy_section(sec["name"])
                    wants_fill = sec.get("transition_in") in ("fill", "impact") or is_drop
                    if wants_fill:
                        fb = float(sec["start_bar"] - 1)
                        if is_drop:
                            pre_drop_fill_bars.append(fb)
                        else:
                            normal_fill_bars.append(fb)
        else:
            warnings.append("No drum channels detected in project; skipped 1-bar drum transition fills.")
    fill_bar_set = set(normal_fill_bars) | set(pre_drop_fill_bars)

    # Alias polyphonic "pad" channels to fulfill ("pad", "chords") when no dedicated "chords" channel exists.
    has_chords_channel = any(src["role"] == "chords" for src in sources.values())
    channel_role_sets: dict[int, set[str]] = {}
    for ch_idx, src in sources.items():
        r_set = {src["role"]}
        if not has_chords_channel and src["role"] == "pad" and _is_polyphonic_notes(src["notes"]):
            r_set.add("chords")
        channel_role_sets[ch_idx] = r_set

    # Plan section patterns & Playlist placements (preserving all original patterns!).
    new_patterns: list[dict[str, Any]] = []
    placements: list[dict[str, Any]] = []
    section_active_counts: list[int] = []
    pattern_cache: dict[tuple[int, str], int] = {}
    hit_pattern_ceiling = False
    pre_drop_cutouts_applied = 0

    for sec_idx, sec in enumerate(bp_sections):
        expanded = _expand_roles(sec.get("active_roles") or sec.get("active_roles_hint") or [])
        sec_density = float(sec["density"])
        sec_energy = float(sec["energy_target"])
        sec_start = float(sec["start_bar"])
        sec_bars = float(sec["bars"])
        next_sec = bp_sections[sec_idx + 1] if sec_idx + 1 < len(bp_sections) else None
        has_pre_drop_cutout = bool(
            next_sec is not None
            and _is_high_energy_section(next_sec["name"])
            and sec_bars > cutout_unit_bars + 1e-6
        )
        if has_pre_drop_cutout:
            pre_drop_cutouts_applied += 1

        active_chs = [
            ch_idx for ch_idx in ordered_channels
            if ch_idx in ch_to_lane and (
                bool(channel_role_sets[ch_idx] & expanded)
                or (sources[ch_idx]["role"] == "other" and (sec_density >= 0.55 or sec_energy >= 0.55))
            )
        ]
        # Graceful fallback: never leave a section empty if the project has notes.
        if not active_chs and ch_to_lane:
            melodic_or_bass = [
                ch_idx for ch_idx in ordered_channels
                if ch_idx in ch_to_lane and sources[ch_idx]["role"] in (_MELODIC_ROLES | {"bass", "808"})
            ]
            active_chs = melodic_or_bass[:2] if melodic_or_bass else [c for c in ordered_channels if c in ch_to_lane][:1]
        section_active_counts.append(len(active_chs))

        for ch_idx in active_chs:
            src = sources[ch_idx]
            # If a 1-bar drum fill replaces the final bar of this section, trim (or replace for 1-bar
            # sections) regular drum clips BEFORE allocating a pattern so clips never overlap.
            effective_bars = sec_bars
            last_bar = sec_start + sec_bars - 1.0
            replaced_by_fill = (
                ch_idx in fill_drum_channels
                and last_bar in fill_bar_set
                and bool(fill_notes)
                and next_pat_idx <= 999
            )
            if replaced_by_fill:
                effective_bars = sec_bars - 1.0
            elif has_pre_drop_cutout and src["role"] != "vocal":
                # 1-beat pre-drop silence cutout before Drop / Chorus / Hook (exempt vocal pickup phrases!)
                effective_bars = sec_bars - cutout_unit_bars
            if effective_bars <= 1e-6:
                continue

            src_notes_for_sec = src["notes"]
            # If a combined drum kit ("drums") plays in a Build section where "kick" is excluded
            # (e.g. dnb_roller Build 1), strip GM kick notes (35, 36) so drop kick stays out!
            if (
                src["role"] == "drums"
                and "kick" not in expanded
                and _BUILD_SECTION_RE.search(sec["name"])
            ):
                no_kick = [n for n in src_notes_for_sec if int(n["midi"]) not in (35, 36)]
                if no_kick:
                    src_notes_for_sec = no_kick

            thinned = _thin_notes(
                src_notes_for_sec,
                density=sec_density,
                energy_target=sec_energy,
                role=src["role"],
                ticks_per_bar=ticks_per_bar,
                beats_per_bar=eff_bpb,
            )
            if not thinned:
                continue

            # Apply true Chorus / Final Chorus / Drop register & energy lift on chords/pad/lead/arp.
            thinned = _apply_section_lift(
                thinned,
                role=src["role"],
                section_name=sec["name"],
                energy_target=sec_energy,
                ticks_per_bar=ticks_per_bar,
            )

            # Clamp note tails cleanly inside the musical power-of-2 pattern loop length.
            loop_bars = float(src["loop_bars"])
            loop_ticks = int(round(loop_bars * ticks_per_bar))
            for n in thinned:
                pos_t = int(n["position_ticks"])
                if pos_t < loop_ticks and pos_t + int(n["length_ticks"]) > loop_ticks:
                    n["length_ticks"] = max(1, loop_ticks - pos_t)

            # Reuse an already-cloned pattern if we approach FL's 999 pattern limit.
            sig = repr([(n["position_ticks"], n["length_ticks"], n["midi"], n["velocity"]) for n in thinned])
            if next_pat_idx > 950 and (ch_idx, sig) in pattern_cache:
                pat_idx = pattern_cache[(ch_idx, sig)]
            elif next_pat_idx > 999:
                if not hit_pattern_ceiling:
                    warnings.append(
                        "Reached FL Studio's 999-pattern ceiling; skipped remaining uncached section patterns."
                    )
                    hit_pattern_ceiling = True
                if not pattern_cache:
                    break
                continue
            else:
                pat_idx = next_pat_idx
                next_pat_idx += 1
                new_patterns.append({
                    "index": pat_idx,
                    "name": f"{sec['name']} - {src['name']}",
                    "notes": thinned,
                })
                pattern_cache[(ch_idx, sig)] = pat_idx

            cur = sec_start
            rem = effective_bars
            lane = ch_to_lane[ch_idx]
            while rem > 1e-6:
                clip_len = min(loop_bars, rem)
                placements.append({
                    "pattern": pat_idx,
                    "track": lane,
                    "start_bar": cur,
                    "length_bars": clip_len,
                })
                cur += clip_len
                rem -= clip_len

        if hit_pattern_ceiling and not pattern_cache:
            break

    # Add Snare-targeted drum transition fill pattern(s) & placements.
    fills_added = 0
    if (fill_notes or pre_drop_fill_notes) and (normal_fill_bars or pre_drop_fill_bars) and next_pat_idx <= 999:
        fill_lane: int | None = None
        if len(fill_drum_channels) == 1:
            sole_drum = next(iter(fill_drum_channels))
            fill_lane = ch_to_lane.get(sole_drum)
        if fill_lane is None and next_lane <= max_playlist_tracks:
            fill_lane = next_lane
            track_names[str(fill_lane)] = "Drum Fills"
            next_lane += 1
        if fill_lane is not None:
            if normal_fill_bars and fill_notes and next_pat_idx <= 999:
                fill_pat_idx = next_pat_idx
                next_pat_idx += 1
                new_patterns.append({
                    "index": fill_pat_idx,
                    "name": "Drum Transition Fill",
                    "notes": fill_notes,
                })
                for fb in normal_fill_bars:
                    placements.append({
                        "pattern": fill_pat_idx,
                        "track": fill_lane,
                        "start_bar": fb,
                        "length_bars": 1.0,
                    })
                    fills_added += 1
            if pre_drop_fill_bars and pre_drop_fill_notes and next_pat_idx <= 999:
                pd_fill_pat_idx = next_pat_idx
                next_pat_idx += 1
                pd_name = "Drum Transition Fill (Pre-Drop)" if normal_fill_bars else "Drum Transition Fill"
                new_patterns.append({
                    "index": pd_fill_pat_idx,
                    "name": pd_name,
                    "notes": pre_drop_fill_notes,
                })
                fill_clip_len = max(0.25, 1.0 - cutout_unit_bars)
                for fb in pre_drop_fill_bars:
                    placements.append({
                        "pattern": pd_fill_pat_idx,
                        "track": fill_lane,
                        "start_bar": fb,
                        "length_bars": fill_clip_len,
                    })
                    fills_added += 1

    # Plan & synthesize key-matched transition riser + impact Audio Clips.
    riser_spots: list[tuple[float, float]] = []  # (start_bar, length_bars)
    impact_spots: list[tuple[float, float]] = []
    if include_transitions:
        for i, sec in enumerate(bp_sections):
            t_in = sec.get("transition_in")
            next_sec = bp_sections[i + 1] if i + 1 < len(bp_sections) else None
            if i > 0:
                prev = bp_sections[i - 1]
                # Never stack two back-to-back risers across Verse -> Pre-Chorus/Pre-Hook -> Chorus/Hook:
                # a Build/Pre-Chorus/Pre-Hook preceding a Drop/Chorus/Hook builds *out of* itself into the Drop,
                # NOT *into* itself from the preceding Verse!
                is_build_before_drop = bool(
                    _BUILD_SECTION_RE.search(sec["name"])
                    and next_sec is not None
                    and (_is_high_energy_section(next_sec["name"]) or next_sec.get("transition_in") == "impact")
                )
                wants_riser = (
                    (t_in == "riser" and not is_build_before_drop)
                    or (
                        t_in == "impact"
                        and (prev.get("filter_sweep") or bool(_BUILD_SECTION_RE.search(prev["name"])))
                    )
                )
                if wants_riser and prev["bars"] >= 1:
                    r_span = min(4.0, float(prev["bars"]))
                    r_start = float(sec["start_bar"]) - r_span
                    # Shorten pre-drop FX risers by cutout_unit_bars (e.g. 4.0 -> 3.75 bars) so beat 4 is genuinely silent!
                    if _is_high_energy_section(sec["name"]) and r_span > cutout_unit_bars + 0.25:
                        r_len = round(r_span - cutout_unit_bars, 4)
                    else:
                        r_len = round(r_span, 4)
                    if r_start >= 1.0 and r_len >= 0.25:
                        # Avoid back-to-back stacked risers in custom blueprints: prefer the drop riser.
                        if riser_spots and abs((riser_spots[-1][0] + riser_spots[-1][1]) - r_start) < 0.35:
                            riser_spots[-1] = (r_start, r_len)
                        else:
                            riser_spots.append((r_start, r_len))
            if t_in == "impact":
                impact_spots.append((float(sec["start_bar"]), min(2.0, float(sec["bars"]))))

    extra_channels: list[dict[str, Any]] = []
    transitions_added = 0
    if include_transitions and (riser_spots or impact_spots):
        wav_dir = (
            Path(assets_dir).expanduser().resolve()
            if assets_dir is not None
            else proj_path.parent / f"{proj_path.stem}_assets"
        )
        riser_durations = sorted({round(length, 4) for _, length in riser_spots})
        synth_wavs, synth_warns = _synthesize_transition_wavs(
            wav_dir,
            need_riser=bool(riser_spots),
            riser_bars_list=riser_durations,
            need_impact=bool(impact_spots),
            bpm=project_bpm,
            beats_per_bar=eff_bpb,
            root_note=detected_root_note,
        )
        warnings.extend(synth_warns)

        if synth_wavs and next_lane <= max_playlist_tracks:
            fx_lane = next_lane
            track_names[str(fx_lane)] = "Transitions FX"
            next_lane += 1
            routed_tracks = [
                int(c["mixer_track"])
                for c in inspected.get("channels") or []
                if isinstance(c.get("mixer_track"), int) and int(c["mixer_track"]) > 0
            ]
            fx_mixer = min(125, max(routed_tracks, default=0) + 1)

            riser_wavs: dict[float, str] = synth_wavs.get("risers") or {}
            if riser_wavs:
                riser_ch_by_len: dict[float, int] = {}
                for r_bars in sorted(riser_wavs):
                    riser_ch_idx = existing_ch_count + len(extra_channels)
                    extra_channels.append({
                        "name": f"FX Riser ({r_bars:g} bar)",
                        "kind": "audio_clip",
                        "sample_path": riser_wavs[r_bars],
                        "mixer_track": fx_mixer,
                        "volume": _FX_CLIP_VOLUME,
                        "color": "cyan",
                    })
                    riser_ch_by_len[r_bars] = riser_ch_idx
                for r_start, r_len in riser_spots:
                    r_key = round(r_len, 4)
                    if r_key in riser_ch_by_len:
                        placements.append({
                            "channel": riser_ch_by_len[r_key],
                            "track": fx_lane,
                            "start_bar": r_start,
                            "length_bars": r_len,
                        })
                        transitions_added += 1

            if "impact" in synth_wavs:
                impact_ch_idx = existing_ch_count + len(extra_channels)
                extra_channels.append({
                    "name": "FX Impact",
                    "kind": "audio_clip",
                    "sample_path": synth_wavs["impact"],
                    "mixer_track": fx_mixer,
                    "volume": _FX_CLIP_VOLUME,
                    "color": "red",
                })
                for imp_start, imp_len in impact_spots:
                    placements.append({
                        "channel": impact_ch_idx,
                        "track": fx_lane,
                        "start_bar": imp_start,
                        "length_bars": imp_len,
                    })
                    transitions_added += 1

    # Plan build-up filter-sweep / energy automation clips.
    auto_ops: list[dict[str, Any]] = []
    target_supported = flp_builder.automation_target_supported()
    if include_automation and next_lane <= max_playlist_tracks:
        auto_lane = next_lane
        track_names[str(auto_lane)] = "Arrangement Automation"
        next_lane += 1

        # Choose a sensible typed target if this build supports ev 227 parameter linking.
        # Target pad/chords/arp/lead first; NEVER auto-target role=="vocal" for lowpass filter sweeps!
        auto_target: dict[str, Any] | None = None
        if target_supported:
            target_ch: int | None = None
            for pref_role in ("pad", "chords", "arp", "lead"):
                target_ch = next(
                    (ch for ch in ordered_channels if sources[ch]["role"] == pref_role),
                    None,
                )
                if target_ch is not None:
                    break
            if target_ch is None:
                target_ch = next(
                    (ch for ch in ordered_channels if sources[ch]["role"] != "vocal"),
                    None,
                )
            if target_ch is not None:
                auto_target = {"kind": "channel_cutoff", "channel": target_ch}
            else:
                auto_target = {"kind": "master_volume"}

        # Cap fallback master_volume curves at <= 0.8 (0 dB unity; 1.0 would boost +5.6 dB).
        is_master_vol = bool(auto_target and auto_target.get("kind") == "master_volume")
        max_auto_val = 0.8 if is_master_vol else 1.0

        sweep_sections = [s for s in bp_sections if s.get("filter_sweep")]
        if sweep_sections:
            for sec in sweep_sections:
                bars_f = float(sec["bars"])
                points = [
                    {"bar": 0.0, "value": round(0.25 * max_auto_val, 3), "mode": "single_curve", "tension": 0.0},
                    {"bar": round(bars_f * 0.75, 4), "value": round(0.78 * max_auto_val, 3), "mode": "single_curve", "tension": 0.25},
                    {"bar": bars_f, "value": round(1.0 * max_auto_val, 3), "mode": "single_curve", "tension": 0.35},
                ]
                op_payload: dict[str, Any] = {
                    "name": f"Filter Sweep - {sec['name']}",
                    "points": points,
                    "color": "purple",
                    "track": auto_lane,
                    "start_bar": float(sec["start_bar"]),
                }
                if auto_target is not None:
                    op_payload["target"] = dict(auto_target)
                auto_ops.append(op_payload)
        else:
            # Fallback: full-song energy contour clip following blueprint energy_target.
            energy_pts: list[dict[str, Any]] = []
            for sec in bp_sections:
                s0 = float(sec["start_bar"] - 1)
                s1 = float(sec["end_bar"] - 1)
                val = round(0.2 + (max_auto_val - 0.2) * float(sec["energy_target"]), 3)
                if not energy_pts:
                    energy_pts.append({"bar": 0.0, "value": val, "mode": "single_curve", "tension": 0.0})
                else:
                    step_bar = s0 if s0 > energy_pts[-1]["bar"] else min(s1, round(s0 + 1e-4, 6))
                    energy_pts.append({"bar": step_bar, "value": val, "mode": "single_curve", "tension": 0.0})
                energy_pts.append({"bar": s1, "value": val, "mode": "single_curve", "tension": 0.0})
            op_payload = {
                "name": "Arrangement Energy",
                "points": energy_pts,
                "color": "purple",
                "track": auto_lane,
                "start_bar": 1.0,
            }
            if auto_target is not None:
                op_payload["target"] = dict(auto_target)
            auto_ops.append(op_payload)

        if auto_ops and not target_supported:
            warnings.append(
                "Automation clips created unlinked (flp_builder.automation_target_supported() is False in this "
                "build); link them to a filter cutoff or bus volume in FL Studio."
            )

    markers = [{"name": sec["name"], "bar": float(sec["start_bar"])} for sec in bp_sections]

    # Open a real flp_transaction and queue in strict order:
    # delete_clips (all source sketch patterns) -> add_channels -> add_patterns ->
    # add_placements -> add_automation_clip -> add_markers -> set_track_names
    mgr = _get_tx_manager()
    tx_label = (
        f"Arrange song ({bp.get('template') or bp.get('source') or 'blueprint'}, "
        f"{len(bp_sections)} sections, {bp['total_bars']} bars)"
    )
    tx_info = mgr.begin(proj_path, label=tx_label, beats_per_bar=eff_bpb)
    tx_id = tx_info["tx_id"]

    try:
        if source_pat_ids_on_playlist and placements:
            mgr.queue(tx_id, "delete_clips", pattern=source_pat_ids_on_playlist)
        if extra_channels:
            mgr.queue(tx_id, "add_channels", channels=extra_channels)
        if new_patterns:
            mgr.queue(tx_id, "add_patterns", patterns=new_patterns)
        if placements:
            mgr.queue(tx_id, "add_placements", placements=placements)
        for auto_payload in auto_ops:
            mgr.queue(tx_id, "add_automation_clip", **auto_payload)
        if markers:
            mgr.queue(tx_id, "add_markers", markers=markers)
        if track_names:
            mgr.queue(tx_id, "set_track_names", track_names=track_names)
        raw_preview = mgr.preview(tx_id)
    except Exception:
        try:
            mgr.abort(tx_id)
        except Exception:  # noqa: BLE001
            pass
        raise

    raw_diff = raw_preview.get("diff") if isinstance(raw_preview, dict) else None
    preview: dict[str, Any] = {
        "ok": bool(raw_preview.get("ok")) if isinstance(raw_preview, dict) else False,
        "tx_id": tx_id,
        "bytes": raw_preview.get("bytes") if isinstance(raw_preview, dict) else None,
        "op_count": len(raw_preview.get("ops") or ()) if isinstance(raw_preview, dict) else 0,
        "verified": raw_preview.get("verified") if isinstance(raw_preview, dict) else None,
        "diff": summarize_diff(raw_diff) if isinstance(raw_diff, dict) else raw_diff,
        "base_changed_on_disk": bool(raw_preview.get("base_changed_on_disk", False)) if isinstance(raw_preview, dict) else False,
    }

    committed = False
    commit_res: dict[str, Any] | None = None
    if commit:
        check_fn, reopen_fn = _commit_helpers(reopen)
        commit_res = mgr.commit(tx_id, check_changed_fn=check_fn, reopen_fn=reopen_fn)
        committed = bool(commit_res.get("ok"))
        if committed and isinstance(commit_res.get("diff"), dict):
            commit_res = {**commit_res, "diff": summarize_diff(commit_res["diff"])}
        if not committed:
            warnings.append(f"Transaction commit did not complete: {commit_res.get('error')}")

    # Build Session Console compatible planned_energy_curve with clean stepped transitions.
    total_ch = max(1, len(ordered_channels))
    ref_curve = list((bp.get("energy_curve") or {}).get("reference") or [])
    ref_lufs_vals = [float(p["lufs"]) for p in ref_curve if isinstance(p, dict) and isinstance(p.get("lufs"), (int, float))]
    lo_lufs = min(ref_lufs_vals) if ref_lufs_vals else -24.0
    hi_lufs = max(ref_lufs_vals) if ref_lufs_vals else -8.0
    if hi_lufs - lo_lufs < 4.0:
        lo_lufs, hi_lufs = -24.0, -8.0

    current_points: list[dict[str, Any]] = []
    for sec, active_cnt in zip(bp_sections, section_active_counts):
        s0 = float(sec["start_bar"] - 1)
        s1 = float(sec["end_bar"] - 1)
        ch_frac = active_cnt / float(total_ch) if ordered_channels else float(sec["energy_target"])
        planned_rel = max(0.0, min(1.0, 0.45 * ch_frac + 0.35 * float(sec["density"]) + 0.20 * float(sec["energy_target"])))
        planned_lufs = round(lo_lufs + planned_rel * (hi_lufs - lo_lufs), 2)
        start_x = s0 if (not current_points or s0 > current_points[-1]["bar"]) else min(s1, round(s0 + 1e-4, 6))
        current_points.append({"bar": start_x, "lufs": planned_lufs})
        current_points.append({"bar": s1, "lufs": planned_lufs})

    planned_energy_curve = {
        "sections": [
            {
                "name": s["name"],
                "start_bar": float(s["start_bar"] - 1),
                "end_bar": float(s["end_bar"] - 1),
            }
            for s in bp_sections
        ],
        "current": current_points,
        "reference": ref_curve,
        "axis_unit": "bar",
    }

    compact_bp = {k: v for k, v in bp.items() if k != "energy_curve"}
    compact_roles = {
        k: {rk: rv for rk, rv in v.items() if rk in ("name", "role", "confidence", "mixer_track")}
        for k, v in inferred_roles.items()
    }

    return {
        "ok": True,
        "tx_id": tx_id,
        "committed": committed,
        "project_path": str(proj_path),
        "blueprint": compact_bp,
        "planned_energy_curve": planned_energy_curve,
        "channel_roles": compact_roles,
        "summary": {
            "sections": len(bp_sections),
            "total_bars": bp["total_bars"],
            "new_patterns": len(new_patterns),
            "placements": len(placements) + len(auto_ops),
            "fills_added": fills_added,
            "pre_drop_cutouts": pre_drop_cutouts_applied,
            "transitions_added": transitions_added,
            "detected_key": detected_key_label,
            "fx_root_note": detected_root_note,
            "automation_clips_added": len(auto_ops),
            "automation_linked": bool(auto_ops and target_supported),
            "markers_added": len(markers),
        },
        "preview": preview,
        "commit": commit_res,
        "warnings": warnings,
    }


__all__ = [
    "ALL_ARRANGEMENT_TEMPLATES",
    "ARRANGEMENT_TEMPLATES",
    "EXTRA_ARRANGEMENT_TEMPLATES",
    "TEMPLATE_ALIASES",
    "arrange_song_from_blueprint",
    "extract_audio_structure",
]
