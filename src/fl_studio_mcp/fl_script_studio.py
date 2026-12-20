"""FL Studio 2026 VFX & Piano-Roll Script Studio.

Generates, AST-audits, deterministically simulates offline, and safely installs
custom FL Studio 2025/2026 Patcher VFX Scripts (``flvfx`` Python API, with
backwards-compatible ``vfx`` / ``flfx`` support) and Piano Roll ``.pyscript``
generators/processors (``flpianoroll`` API).

Every script is validated through a strict Python AST sandbox auditor before it
can ever be simulated or written to FL Studio's script folders.

Pure standard library at import time (Python 3.10+). Never prints to stdout.
"""

from __future__ import annotations

import ast
import copy
import json
import logging
import math
import os
import random as _stdlib_random
import re
import subprocess
import sys
import tempfile
import time as _stdlib_time
import types
from pathlib import Path
from typing import Any, Literal

from . import path_guard, paths

log = logging.getLogger(__name__)

ScriptKind = Literal["vfx", "piano_roll"]
VALID_KINDS: frozenset[str] = frozenset({"vfx", "piano_roll"})

# Modules allowed inside FL Studio's sandboxed VFX / Piano Roll script runtimes.
ALLOWED_IMPORTS: frozenset[str] = frozenset({
    "math",
    "random",
    "flpianoroll",
    "flfx",
    "flvfx",
    "vfx",
    "time",
})

# Explicitly dangerous modules (reported with specific security messages).
FORBIDDEN_IMPORTS: frozenset[str] = frozenset({
    "os",
    "sys",
    "subprocess",
    "socket",
    "urllib",
    "http",
    "pathlib",
    "ctypes",
    "shutil",
    "importlib",
    "builtins",
    "pickle",
    "tempfile",
    "io",
    "glob",
    "multiprocessing",
    "threading",
    "signal",
    "code",
    "inspect",
    "gc",
    "marshal",
    "shelve",
    "webbrowser",
    "ftplib",
    "smtplib",
    "ssl",
})

# Dangerous builtin / reflection calls forbidden inside FL scripts.
FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "memoryview",
    "delattr",
    "setattr",
    "format",
})

# Any identifier reference (not only direct calls) to these symbols is forbidden.
FORBIDDEN_NAMES: frozenset[str] = FORBIDDEN_CALLS | frozenset({
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "type",
    "object",
    "dir",
    "vars",
    "globals",
    "locals",
    "super",
    "classmethod",
    "staticmethod",
    "property",
    "format",
    "breakpoint",
    "input",
    "memoryview",
    "__build_class__",
    "__builtins__",
})

# Frame, code, generator, coroutine, traceback, cell, and function introspection attributes.
_FORBIDDEN_ATTR_PREFIXES: tuple[str, ...] = (
    "gi_",
    "cr_",
    "ag_",
    "tb_",
    "f_",
    "co_",
    "func_",
    "im_",
)

_FORBIDDEN_ATTR_NAMES: frozenset[str] = frozenset({
    "cell_contents",
    "format",
    "format_map",
})

# Reflection / sandbox-escape dunder names forbidden as attribute, name, or subscript target.
FORBIDDEN_DUNDERS: frozenset[str] = frozenset({
    "__subclasses__",
    "__builtins__",
    "__globals__",
    "__class__",
    "__bases__",
    "__base__",
    "__mro__",
    "__code__",
    "__closure__",
    "__dict__",
    "__import__",
    "__loader__",
    "__spec__",
    "__getattribute__",
    "__setattr__",
    "__delattr__",
    "__reduce__",
    "__reduce_ex__",
    "__init_subclass__",
    "__func__",
    "__self__",
    "__module__",
    "__traceback__",
})

# Dialog control registration methods recognized in both flpianoroll (PascalCase) & vfx (camelCase).
_CONTROL_METHOD_MAP: dict[str, str] = {
    "addinput": "float",
    "addinputknob": "knob",
    "addinputknobint": "knob_int",
    "addinputcombo": "combo",
    "addinputcheckbox": "checkbox",
    "addinputtext": "text",
    "addinputsurface": "surface",
}

_PROTECTED_FILENAMES: frozenset[str] = frozenset({
    "composewithllm.pyscript",
})

_WIN_RESERVED_STEMS: frozenset[str] = frozenset({
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
})

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,95}$")

_SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "pentatonic_minor": (0, 3, 5, 7, 10),
    "pentatonic_major": (0, 2, 4, 7, 9),
    "blues": (0, 3, 5, 6, 7, 10),
}

_ROOT_NAMES: tuple[str, ...] = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
)

_MAX_SIM_NOTES = 4096
_MAX_SIM_VOICES = 4096
_MAX_SCRIPT_CHARS = 256_000
_SIM_TIMEOUT_SEC = 5.0
_MAX_WORKER_STDOUT_BYTES = 16 * 1024 * 1024


# ---------------------------------------------------------------------------
# Template Builders (10 VFX + 8 Piano Roll = 18 production FL 2026 templates)
# ---------------------------------------------------------------------------

def _render_vfx_euclidean_arp(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

Real-time Euclidean rhythmic arpeggiator across held MIDI chord voices.
"""

import math
import flvfx as vfx

_held_voices = []
_active_outputs = []
_step_index = 0
_last_step_tick = -1


def _euclidean_pattern(steps, pulses, rotation):
    steps = max(1, int(steps))
    pulses = max(0, min(steps, int(pulses)))
    rot = int(rotation) % steps
    if pulses == 0:
        return [0] * steps
    pattern = []
    bucket = 0
    for _ in range(steps):
        bucket += pulses
        if bucket >= steps:
            bucket -= steps
            pattern.append(1)
        else:
            pattern.append(0)
    return pattern[rot:] + pattern[:rot]


def createDialog():
    form = vfx.ScriptDialog("{title}", "Real-time Euclidean arpeggiator over held notes.")
    form.addInputKnobInt("Steps", {int(p["steps"])}, 2, 32)
    form.addInputKnobInt("Pulses", {int(p["pulses"])}, 1, 32)
    form.addInputKnobInt("Rotation", {int(p["rotation"])}, 0, 31)
    form.addInputKnobInt("Rate Ticks", {int(p["rate_ticks"])}, 1, 48)
    form.addInputKnobInt("Octave Span", {int(p["octave_span"])}, 1, 4)
    form.addInputKnob("Gate", {float(p["gate"]):.2f}, 0.1, 1.0)
    return form


def onTriggerVoice(incomingVoice):
    _held_voices.append(incomingVoice)
    _held_voices.sort(key=lambda voice: voice.note)


def onReleaseVoice(incomingVoice):
    if incomingVoice in _held_voices:
        _held_voices.remove(incomingVoice)
    if not _held_voices:
        for out_v in list(_active_outputs):
            out_v.release()
        _active_outputs.clear()


def onTick():
    global _step_index, _last_step_tick
    if not _held_voices:
        return
    form = vfx.context.form
    steps = max(1, int(form.getInputValue("Steps")))
    pulses = max(1, min(steps, int(form.getInputValue("Pulses"))))
    rotation = int(form.getInputValue("Rotation"))
    rate = max(1, int(form.getInputValue("Rate Ticks")))
    oct_span = max(1, int(form.getInputValue("Octave Span")))
    gate = max(0.1, min(1.0, float(form.getInputValue("Gate"))))

    tick = int(vfx.context.ticks)
    if tick % rate != 0 or tick == _last_step_tick:
        return
    _last_step_tick = tick

    for out_v in list(_active_outputs):
        out_v.release()
    _active_outputs.clear()

    pattern = _euclidean_pattern(steps, pulses, rotation)
    slot = _step_index % steps
    _step_index += 1
    if not pattern[slot]:
        return

    total_notes = len(_held_voices) * oct_span
    idx = (slot % total_notes)
    base = _held_voices[idx % len(_held_voices)]
    oct_offset = (idx // len(_held_voices)) * 12

    out = vfx.Voice(base)
    out.note = max(0, min(127, int(base.note) + oct_offset))
    accent = 1.08 if slot == 0 else 0.96
    out.velocity = max(0.05, min(1.0, float(base.velocity) * accent))
    out.length = max(1, int(math.floor(rate * gate)))
    out.trigger()
    _active_outputs.append(out)
'''


def _render_vfx_chord_strummer(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

Schedules micro-timed chord strums across simultaneous incoming voices.
"""

import random
import flvfx as vfx

_pending_batch = []
_scheduled = []
_active = []


def createDialog():
    form = vfx.ScriptDialog("{title}", "Real-time chord strummer with velocity ramp.")
    form.addInputKnobInt("Strum Ticks", {int(p["strum_ticks"])}, 1, 24)
    form.addInputCombo("Direction", ["Up", "Down", "Alternate"], {int(p["direction"])})
    form.addInputKnob("Vel Curve", {float(p["vel_curve"]):.2f}, -0.5, 0.5)
    form.addInputKnob("Humanize", {float(p["humanize"]):.2f}, 0.0, 0.25)
    return form


def onTriggerVoice(incomingVoice):
    _pending_batch.append(incomingVoice)


def onReleaseVoice(incomingVoice):
    for voice in list(_active):
        if voice.parentVoice is incomingVoice:
            voice.release()
            _active.remove(voice)


def onTick():
    tick = int(vfx.context.ticks)
    form = vfx.context.form
    strum = max(1, int(form.getInputValue("Strum Ticks")))
    direction = int(form.getInputValue("Direction"))
    vel_curve = float(form.getInputValue("Vel Curve"))
    humanize = max(0.0, min(0.25, float(form.getInputValue("Humanize"))))

    if _pending_batch:
        ordered = sorted(_pending_batch, key=lambda voice: voice.note)
        if direction == 1 or (direction == 2 and (tick % 2 == 1)):
            ordered.reverse()
        count = max(1, len(ordered) - 1)
        for idx, src in enumerate(ordered):
            frac = idx / float(count) if len(ordered) > 1 else 0.0
            jitter = (random.random() * 2.0 - 1.0) * humanize
            vel = max(0.05, min(1.0, float(src.velocity) * (1.0 + vel_curve * frac + jitter)))
            _scheduled.append((tick + idx * strum, src, vel))
        _pending_batch.clear()

    still_waiting = []
    for due_tick, src, vel in _scheduled:
        if tick >= due_tick:
            out = vfx.Voice(src)
            out.velocity = vel
            out.trigger()
            _active.append(out)
        else:
            still_waiting.append((due_tick, src, vel))
    _scheduled[:] = still_waiting
'''


def _render_vfx_scale_harmonizer(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

Generates diatonic scale-locked harmony voices for every triggered MIDI note.
"""

import flvfx as vfx

_SCALES = [
    [0, 2, 3, 5, 7, 8, 10],  # Minor
    [0, 2, 4, 5, 7, 9, 11],  # Major
    [0, 2, 3, 5, 7, 9, 10],  # Dorian
    [0, 1, 3, 5, 7, 8, 10],  # Phrygian
    [0, 2, 4, 6, 7, 9, 11],  # Lydian
]
_children = {{}}


def _diatonic_shift(midi_note, root_pc, scale, degree_offset):
    if degree_offset == 0:
        return int(midi_note)
    rel = int(midi_note) - root_pc
    octave = rel // 12
    pc = rel % 12
    nearest = min(range(len(scale)), key=lambda i: abs(scale[i] - pc))
    target_deg = nearest + int(degree_offset)
    oct_shift = target_deg // len(scale)
    deg_mod = target_deg % len(scale)
    return max(0, min(127, (octave + oct_shift) * 12 + root_pc + scale[deg_mod]))


def createDialog():
    form = vfx.ScriptDialog("{title}", "Diatonic scale-aware harmony generator.")
    form.addInputCombo("Root", ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"], {int(p["root_key"])})
    form.addInputCombo("Scale", ["Minor", "Major", "Dorian", "Phrygian", "Lydian"], {int(p["scale"])})
    form.addInputKnobInt("Interval 1 (deg)", {int(p["interval_1"])}, -7, 7)
    form.addInputKnobInt("Interval 2 (deg)", {int(p["interval_2"])}, -7, 7)
    form.addInputKnob("Harmony Vel", {float(p["harmony_vel"]):.2f}, 0.2, 1.0)
    return form


def onTriggerVoice(incomingVoice):
    form = vfx.context.form
    root_pc = int(form.getInputValue("Root")) % 12
    scale_idx = int(form.getInputValue("Scale")) % len(_SCALES)
    scale = _SCALES[scale_idx]
    deg1 = int(form.getInputValue("Interval 1 (deg)"))
    deg2 = int(form.getInputValue("Interval 2 (deg)"))
    h_vel = max(0.1, min(1.0, float(form.getInputValue("Harmony Vel"))))

    emitted = []
    lead = vfx.Voice(incomingVoice)
    lead.trigger()
    emitted.append(lead)

    for deg in (deg1, deg2):
        if deg == 0:
            continue
        harm = vfx.Voice(incomingVoice)
        harm.note = _diatonic_shift(incomingVoice.note, root_pc, scale, deg)
        harm.velocity = max(0.05, min(1.0, float(incomingVoice.velocity) * h_vel))
        harm.trigger()
        emitted.append(harm)

    _children[id(incomingVoice)] = emitted


def onReleaseVoice(incomingVoice):
    for voice in _children.pop(id(incomingVoice), []):
        voice.release()
'''


def _render_vfx_velocity_humanizer(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

Adds organic velocity and fine-pitch micro-variations to incoming voices.
"""

import random
import flvfx as vfx

_active = {{}}
_rng = random.Random({int(p["seed"])})


def createDialog():
    form = vfx.ScriptDialog("{title}", "Organic velocity & fine-pitch humanizer.")
    form.addInputKnob("Vel Amount", {float(p["vel_amount"]):.2f}, 0.0, 0.5)
    form.addInputKnob("Pitch Cents", {float(p["pitch_cents"]):.1f}, 0.0, 25.0)
    form.addInputKnob("Min Vel", {float(p["min_vel"]):.2f}, 0.05, 0.9)
    form.addInputKnob("Max Vel", {float(p["max_vel"]):.2f}, 0.1, 1.0)
    form.addInputKnobInt("Seed", {int(p["seed"])}, 1, 9999)
    return form


def onTriggerVoice(incomingVoice):
    form = vfx.context.form
    vel_amt = max(0.0, min(0.5, float(form.getInputValue("Vel Amount"))))
    pitch_cents = max(0.0, min(25.0, float(form.getInputValue("Pitch Cents"))))
    min_v = max(0.01, min(0.99, float(form.getInputValue("Min Vel"))))
    max_v = max(min_v, min(1.0, float(form.getInputValue("Max Vel"))))

    out = vfx.Voice(incomingVoice)
    vel_delta = (_rng.random() * 2.0 - 1.0) * vel_amt
    out.velocity = max(min_v, min(max_v, float(incomingVoice.velocity) + vel_delta))
    pitch_delta = (_rng.random() * 2.0 - 1.0) * (pitch_cents / 100.0)
    out.finePitch = float(incomingVoice.finePitch) + pitch_delta
    out.trigger()
    _active[id(incomingVoice)] = out


def onReleaseVoice(incomingVoice):
    out = _active.pop(id(incomingVoice), None)
    if out is not None:
        out.release()
'''


def _render_vfx_probability_gate(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

Probabilistic note gate with optional soft ghost-note fallback for groove variation.
"""

import random
import flvfx as vfx

_active = {{}}
_rng = random.Random({int(p["seed"])})


def createDialog():
    form = vfx.ScriptDialog("{title}", "Stochastic note probability gate with ghost notes.")
    form.addInputKnob("Probability", {float(p["probability"]):.2f}, 0.0, 1.0)
    form.addInputKnob("Ghost Prob", {float(p["ghost_prob"]):.2f}, 0.0, 1.0)
    form.addInputKnob("Ghost Vel Scale", {float(p["ghost_vel_scale"]):.2f}, 0.15, 0.75)
    form.addInputKnobInt("Seed", {int(p["seed"])}, 1, 9999)
    return form


def onTriggerVoice(incomingVoice):
    form = vfx.context.form
    prob = max(0.0, min(1.0, float(form.getInputValue("Probability"))))
    ghost_prob = max(0.0, min(1.0, float(form.getInputValue("Ghost Prob"))))
    ghost_scale = max(0.1, min(0.85, float(form.getInputValue("Ghost Vel Scale"))))

    roll = _rng.random()
    if roll <= prob:
        out = vfx.Voice(incomingVoice)
        out.trigger()
        _active[id(incomingVoice)] = out
    elif _rng.random() <= ghost_prob:
        ghost = vfx.Voice(incomingVoice)
        ghost.velocity = max(0.05, min(1.0, float(incomingVoice.velocity) * ghost_scale))
        ghost.trigger()
        _active[id(incomingVoice)] = ghost


def onReleaseVoice(incomingVoice):
    out = _active.pop(id(incomingVoice), None)
    if out is not None:
        out.release()
'''


def _render_vfx_octave_doubler(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

Layers an octave-shifted and optional sub-octave doubled voice with stereo spread.
"""

import flvfx as vfx

_children = {{}}


def createDialog():
    form = vfx.ScriptDialog("{title}", "Stereo octave and sub-bass voice doubler.")
    form.addInputKnobInt("Octave Shift", {int(p["oct_shift"])}, -2, 2)
    form.addInputCheckbox("Sub Enable", {1 if p["sub_enable"] else 0})
    form.addInputKnob("Pan Spread", {float(p["pan_spread"]):.2f}, 0.0, 0.8)
    form.addInputKnob("Layer Vel", {float(p["vel_scale"]):.2f}, 0.2, 1.0)
    form.addInputKnobInt("Split Note", {int(p["split_note"])}, 24, 96)
    return form


def onTriggerVoice(incomingVoice):
    form = vfx.context.form
    oct_shift = int(form.getInputValue("Octave Shift"))
    sub_on = bool(form.getInputValue("Sub Enable"))
    spread = max(0.0, min(0.8, float(form.getInputValue("Pan Spread"))))
    vel_scale = max(0.1, min(1.0, float(form.getInputValue("Layer Vel"))))
    split_note = int(form.getInputValue("Split Note"))

    emitted = []
    main = vfx.Voice(incomingVoice)
    main.pan = max(-1.0, min(1.0, float(incomingVoice.pan) - spread * 0.5))
    main.trigger()
    emitted.append(main)

    if oct_shift != 0 and int(incomingVoice.note) >= split_note:
        dbl = vfx.Voice(incomingVoice)
        dbl.note = max(0, min(127, int(incomingVoice.note) + oct_shift * 12))
        dbl.velocity = max(0.05, min(1.0, float(incomingVoice.velocity) * vel_scale))
        dbl.pan = max(-1.0, min(1.0, float(incomingVoice.pan) + spread * 0.5))
        dbl.trigger()
        emitted.append(dbl)

    if sub_on and int(incomingVoice.note) >= 36:
        sub = vfx.Voice(incomingVoice)
        sub.note = max(0, int(incomingVoice.note) - 12)
        sub.velocity = max(0.05, min(1.0, float(incomingVoice.velocity) * (vel_scale * 0.85)))
        sub.pan = 0.0
        sub.trigger()
        emitted.append(sub)

    _children[id(incomingVoice)] = emitted


def onReleaseVoice(incomingVoice):
    for voice in _children.pop(id(incomingVoice), []):
        voice.release()
'''


def _render_pr_euclidean_rhythm(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Piano Roll Script.

Generates a Euclidean rhythmic pattern across one or more bars.
"""

import flpianoroll as flp


def _euclidean_steps(steps, pulses, rotation):
    steps = max(1, int(steps))
    pulses = max(0, min(steps, int(pulses)))
    rot = int(rotation) % steps
    if pulses == 0:
        return [0] * steps
    out = []
    acc = 0
    for _ in range(steps):
        acc += pulses
        if acc >= steps:
            acc -= steps
            out.append(1)
        else:
            out.append(0)
    return out[rot:] + out[:rot]


def createDialog():
    form = flp.ScriptDialog("{title}", "Generate a Euclidean rhythm in the Piano Roll.")
    form.AddInputKnobInt("Steps", {int(p["steps"])}, 2, 32)
    form.AddInputKnobInt("Pulses", {int(p["pulses"])}, 1, 32)
    form.AddInputKnobInt("Rotation", {int(p["rotation"])}, 0, 31)
    form.AddInputKnobInt("MIDI Note", {int(p["midi_note"])}, 24, 96)
    form.AddInputKnobInt("Bars", {int(p["bars"])}, 1, 8)
    form.AddInputKnob("Velocity", {float(p["velocity"]):.2f}, 0.1, 1.0)
    form.AddInputKnob("Accent", {float(p["accent"]):.2f}, 0.0, 0.35)
    return form


def apply(form):
    steps = max(1, int(form.GetInputValue("Steps")))
    pulses = max(1, min(steps, int(form.GetInputValue("Pulses"))))
    rotation = int(form.GetInputValue("Rotation"))
    midi_note = max(0, min(127, int(form.GetInputValue("MIDI Note"))))
    bars = max(1, int(form.GetInputValue("Bars")))
    base_vel = max(0.05, min(1.0, float(form.GetInputValue("Velocity"))))
    accent = max(0.0, min(0.35, float(form.GetInputValue("Accent"))))

    ppq = int(flp.score.PPQ)
    bar_ticks = ppq * 4
    step_ticks = max(1, bar_ticks // steps)
    note_len = max(1, int(step_ticks * 0.8))
    pattern = _euclidean_steps(steps, pulses, rotation)

    flp.score.clearNotes()
    for bar_idx in range(bars):
        bar_offset = bar_idx * bar_ticks
        for idx, hit in enumerate(pattern):
            if not hit:
                continue
            note = flp.Note()
            note.number = midi_note
            note.time = bar_offset + idx * step_ticks
            note.length = note_len
            note.velocity = min(1.0, base_vel + (accent if idx % 4 == 0 else 0.0))
            flp.score.addNote(note)
'''


def _render_pr_chord_strum(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Piano Roll Script.

Strums simultaneous chord tones with configurable direction and velocity ramp.
"""

import flpianoroll as flp


def createDialog():
    form = flp.ScriptDialog("{title}", "Strum chords in the Piano Roll with velocity slope.")
    form.AddInputKnobInt("Strum Ticks", {int(p["strum_ticks"])}, 1, 48)
    form.AddInputCombo("Direction", ["Up", "Down", "Alternate"], {int(p["direction"])})
    form.AddInputKnob("Vel Ramp", {float(p["vel_ramp"]):.2f}, -0.4, 0.4)
    form.AddInputCheckbox("Preserve End", {1 if p["preserve_end"] else 0})
    return form


def apply(form):
    strum_ticks = max(1, int(form.GetInputValue("Strum Ticks")))
    direction = int(form.GetInputValue("Direction"))
    vel_ramp = float(form.GetInputValue("Vel Ramp"))
    preserve_end = bool(form.GetInputValue("Preserve End"))

    groups = {{}}
    for i in range(flp.score.noteCount):
        note = flp.score.getNote(i)
        key = int(note.time)
        groups.setdefault(key, []).append(note)

    for chord_idx, start_time in enumerate(sorted(groups.keys())):
        chord = groups[start_time]
        if len(chord) < 2:
            continue
        chord.sort(key=lambda n: n.number)
        if direction == 1 or (direction == 2 and chord_idx % 2 == 1):
            chord.reverse()
        denom = float(len(chord) - 1)
        for pos, note in enumerate(chord):
            shift = pos * strum_ticks
            end_time = note.time + note.length
            note.time = start_time + shift
            if preserve_end:
                note.length = max(1, end_time - note.time)
            frac = pos / denom
            note.velocity = max(0.05, min(1.0, float(note.velocity) + vel_ramp * (frac - 0.5)))
'''


def _render_pr_scale_quantize_humanize(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Piano Roll Script.

Snaps notes to a musical scale and applies subtle timing and velocity humanization.
"""

import random
import flpianoroll as flp

_SCALES = [
    [0, 2, 3, 5, 7, 8, 10],  # Minor
    [0, 2, 4, 5, 7, 9, 11],  # Major
    [0, 2, 3, 5, 7, 9, 10],  # Dorian
    [0, 3, 5, 7, 10],        # Minor Pentatonic
    [0, 2, 3, 5, 7, 8, 11],  # Harmonic Minor
]


def _snap_to_scale(midi_num, root_pc, intervals):
    best_note = int(midi_num)
    best_dist = 999
    for candidate in range(max(0, int(midi_num) - 6), min(127, int(midi_num) + 7)):
        if (candidate - root_pc) % 12 in intervals:
            dist = abs(candidate - int(midi_num))
            if dist < best_dist:
                best_dist = dist
                best_note = candidate
    return best_note


def createDialog():
    form = flp.ScriptDialog("{title}", "Quantize pitches to scale and humanize groove.")
    form.AddInputCombo("Root", ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"], {int(p["root"])})
    form.AddInputCombo("Scale", ["Minor", "Major", "Dorian", "Pentatonic", "Harmonic Minor"], {int(p["scale"])})
    form.AddInputKnobInt("Timing Jitter", {int(p["timing_ticks"])}, 0, 24)
    form.AddInputKnob("Vel Jitter", {float(p["vel_jitter"]):.2f}, 0.0, 0.35)
    form.AddInputKnobInt("Seed", {int(p["seed"])}, 1, 9999)
    return form


def apply(form):
    root_pc = int(form.GetInputValue("Root")) % 12
    scale_idx = int(form.GetInputValue("Scale")) % len(_SCALES)
    intervals = _SCALES[scale_idx]
    timing_jitter = max(0, int(form.GetInputValue("Timing Jitter")))
    vel_jitter = max(0.0, min(0.35, float(form.GetInputValue("Vel Jitter"))))
    rng = random.Random(int(form.GetInputValue("Seed")))

    for i in range(flp.score.noteCount):
        note = flp.score.getNote(i)
        note.number = _snap_to_scale(note.number, root_pc, intervals)
        if timing_jitter > 0:
            offset = rng.randint(-timing_jitter, timing_jitter)
            note.time = max(0, int(note.time) + offset)
        if vel_jitter > 0.0:
            delta = (rng.random() * 2.0 - 1.0) * vel_jitter
            note.velocity = max(0.08, min(1.0, float(note.velocity) + delta))
'''


def _render_pr_bass_slide_generator(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Piano Roll Script.

Adds FL Studio native slide notes between bass transitions and optional octave jumps.
"""

import flpianoroll as flp


def createDialog():
    form = flp.ScriptDialog("{title}", "Insert FL Studio native 808/bass slide notes.")
    form.AddInputKnobInt("Slide Length", {int(p["slide_length_ticks"])}, 6, 96)
    form.AddInputCheckbox("Octave Jump", {1 if p["octave_jump"] else 0})
    form.AddInputKnob("Slide Vel Scale", {float(p["slide_vel_scale"]):.2f}, 0.4, 1.0)
    form.AddInputKnobInt("Min Gap Ticks", {int(p["min_gap_ticks"])}, 12, 192)
    return form


def apply(form):
    slide_len = max(6, int(form.GetInputValue("Slide Length")))
    octave_jump = bool(form.GetInputValue("Octave Jump"))
    vel_scale = max(0.3, min(1.0, float(form.GetInputValue("Slide Vel Scale"))))
    min_gap = max(12, int(form.GetInputValue("Min Gap Ticks")))

    existing = [flp.score.getNote(i) for i in range(flp.score.noteCount)]
    existing.sort(key=lambda n: (n.time, n.number))
    new_slides = []

    for idx in range(len(existing)):
        cur = existing[idx]
        nxt = existing[idx + 1] if idx + 1 < len(existing) else None
        if nxt is not None and (nxt.time - cur.time) >= min_gap and nxt.number != cur.number:
            glide = flp.Note()
            glide.number = max(0, min(127, int(nxt.number) + (12 if octave_jump else 0)))
            glide.time = max(cur.time + 1, cur.time + cur.length - slide_len)
            glide.length = min(slide_len, max(4, cur.length // 2))
            glide.velocity = max(0.1, min(1.0, float(cur.velocity) * vel_scale))
            glide.slide = True
            glide.color = cur.color
            new_slides.append(glide)
        elif octave_jump and cur.length >= slide_len * 2:
            jump = flp.Note()
            jump.number = min(127, int(cur.number) + 12)
            jump.time = cur.time + cur.length - slide_len
            jump.length = slide_len
            jump.velocity = max(0.1, min(1.0, float(cur.velocity) * vel_scale))
            jump.slide = True
            jump.color = cur.color
            new_slides.append(jump)

    for s_note in new_slides:
        flp.score.addNote(s_note)
'''


def _render_pr_velocity_crescendo(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Piano Roll Script.

Shapes note velocities across a phrase with linear, exponential, or S-curve swells.
"""

import math
import flpianoroll as flp


def _shape(t, curve_mode):
    t = max(0.0, min(1.0, float(t)))
    if curve_mode == 1:
        return t * t
    if curve_mode == 2:
        return 0.5 - 0.5 * math.cos(math.pi * t)
    return t


def createDialog():
    form = flp.ScriptDialog("{title}", "Apply velocity crescendo/decrescendo across notes.")
    form.AddInputKnob("Start Vel", {float(p["start_vel"]):.2f}, 0.05, 1.0)
    form.AddInputKnob("End Vel", {float(p["end_vel"]):.2f}, 0.05, 1.0)
    form.AddInputCombo("Curve", ["Linear", "Exponential", "S-Curve"], {int(p["curve"])})
    form.AddInputCheckbox("Accent Downbeats", {1 if p["accent_downbeats"] else 0})
    return form


def apply(form):
    start_v = max(0.05, min(1.0, float(form.GetInputValue("Start Vel"))))
    end_v = max(0.05, min(1.0, float(form.GetInputValue("End Vel"))))
    curve_mode = int(form.GetInputValue("Curve"))
    accent_downbeats = bool(form.GetInputValue("Accent Downbeats"))

    count = flp.score.noteCount
    if count == 0:
        return
    notes = [flp.score.getNote(i) for i in range(count)]
    t_min = min(n.time for n in notes)
    t_max = max(n.time for n in notes)
    span = max(1, t_max - t_min)
    bar_ticks = max(1, int(flp.score.PPQ) * 4)

    for note in notes:
        frac = (note.time - t_min) / float(span) if t_max > t_min else 1.0
        curved = _shape(frac, curve_mode)
        vel = start_v + (end_v - start_v) * curved
        if accent_downbeats and (int(note.time) % bar_ticks == 0):
            vel = min(1.0, vel + 0.08)
        note.velocity = max(0.05, min(1.0, vel))
'''


def _render_pr_call_response_echo(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Piano Roll Script.

Generates rhythmic MIDI call-and-response echoes with velocity decay and pan ping-pong.
"""

import flpianoroll as flp


def createDialog():
    form = flp.ScriptDialog("{title}", "Create MIDI call-and-response delay echoes.")
    form.AddInputKnobInt("Repeats", {int(p["repeats"])}, 1, 6)
    form.AddInputKnob("Delay Beats", {float(p["delay_beats"]):.2f}, 0.25, 4.0)
    form.AddInputKnob("Vel Decay", {float(p["vel_decay"]):.2f}, 0.25, 0.9)
    form.AddInputKnobInt("Transpose", {int(p["transpose"])}, -12, 12)
    form.AddInputKnob("Pan Ping-Pong", {float(p["pan_pingpong"]):.2f}, 0.0, 0.5)
    return form


def apply(form):
    repeats = max(1, min(6, int(form.GetInputValue("Repeats"))))
    delay_beats = max(0.25, float(form.GetInputValue("Delay Beats")))
    vel_decay = max(0.2, min(0.95, float(form.GetInputValue("Vel Decay"))))
    transpose = int(form.GetInputValue("Transpose"))
    pingpong = max(0.0, min(0.5, float(form.GetInputValue("Pan Ping-Pong"))))

    delay_ticks = max(1, int(round(delay_beats * float(flp.score.PPQ))))
    originals = [flp.score.getNote(i) for i in range(flp.score.noteCount)]
    echoes = []

    for rep in range(1, repeats + 1):
        gain = vel_decay ** rep
        pan_shift = pingpong if (rep % 2 == 1) else -pingpong
        for src in originals:
            copy_note = src.clone()
            copy_note.time = int(src.time) + delay_ticks * rep
            copy_note.number = max(0, min(127, int(src.number) + transpose * rep))
            copy_note.velocity = max(0.05, min(1.0, float(src.velocity) * gain))
            copy_note.pan = max(0.0, min(1.0, float(src.pan) + pan_shift))
            echoes.append(copy_note)

    for echo in echoes:
        flp.score.addNote(echo)
'''


def _render_vfx_sidechain_lfo(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

Tempo-synced Patcher sidechain ducking LFO output controller ("Duck Out").
Wire the red "Duck Out" controller cable to Fruity Balance Volume or a filter.
"""

import math
import flvfx as vfx

_RATES_BEATS = [1.0, 2.0, 0.5, 4.0]  # 1/4, 1/2, 1/8, 1 Bar
_active = {{}}


def _curve_shape(u, mode):
    u = max(0.0, min(1.0, float(u)))
    if mode == 1:
        # Punchy exponential EDM recovery curve
        return 1.0 - ((1.0 - u) ** 2.2)
    if mode == 2:
        # Smooth S-curve recovery
        return 0.5 - 0.5 * math.cos(math.pi * u)
    return u


def createDialog():
    form = vfx.ScriptDialog("{title}", "Beat-locked Patcher sidechain ducking controller.")
    form.addGroup("Sidechain")
    form.addInputKnob("Depth", {float(p["depth"]):.2f}, 0.0, 1.0, hint="Ducking attenuation depth")
    form.addInputKnob("Release", {float(p["release"]):.2f}, 0.1, 0.95, hint="Recovery length as beat fraction")
    form.addInputCombo("Curve", ["Linear", "Exponential", "S-Curve"], {int(p["curve"])}, hint="Recovery curve shape")
    form.addInputCombo("Rate", ["1/4", "1/2", "1/8", "1 Bar"], {int(p["rate"])}, hint="Pump cycle division")
    form.addInputKnob("Floor", {float(p["floor"]):.2f}, 0.0, 0.5, hint="Minimum ducked controller floor")
    form.endGroup()
    vfx.addOutputController("Duck Out", 1.0)
    return form


def onTriggerVoice(incomingVoice):
    out = vfx.Voice(incomingVoice)
    out.trigger()
    _active[id(incomingVoice)] = out


def onReleaseVoice(incomingVoice):
    out = _active.pop(id(incomingVoice), None)
    if out is not None:
        out.release()


def onTick():
    form = vfx.context.form
    depth = max(0.0, min(1.0, float(form.getInputValue("Sidechain: Depth"))))
    release = max(0.05, min(0.99, float(form.getInputValue("Sidechain: Release"))))
    curve = int(form.getInputValue("Sidechain: Curve"))
    rate_idx = int(form.getInputValue("Sidechain: Rate")) % len(_RATES_BEATS)
    floor_val = max(0.0, min(0.5, float(form.getInputValue("Sidechain: Floor"))))

    ppq = max(1, int(vfx.context.PPQ))
    period = max(1, int(round(ppq * _RATES_BEATS[rate_idx])))
    tick = int(vfx.context.ticks)
    phase = (tick % period) / float(period)

    progress = min(1.0, phase / release)
    shaped = _curve_shape(progress, curve)
    duck_val = max(floor_val, min(1.0, 1.0 - depth * (1.0 - shaped)))
    vfx.setOutputController("Duck Out", duck_val)
'''


def _render_vfx_trance_gate_ctrl(p: dict[str, Any], title: str) -> str:
    pattern_str = re.sub(r"[^01]", "", str(p["steps_pattern"]))[:32] or "1011011010111010"
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

16-step programmable Patcher trance-gate output controller ("Gate Out").
"""

import flvfx as vfx

_RATE_DIVS = [0.25, 0.5, 1.0 / 3.0, 0.125]  # 1/16, 1/8, 1/8T, 1/32
_active = {{}}
_smoothed = None


def _parse_steps(raw):
    bits = [1 if ch == "1" else 0 for ch in str(raw) if ch in ("0", "1")]
    return bits if bits else [1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0]


def createDialog():
    form = vfx.ScriptDialog("{title}", "16-step programmable Patcher trance gate controller.")
    form.addGroup("Trance Gate")
    form.addInputText("Step Pattern", "{pattern_str}", hint="16-step binary gate mask (1=open, 0=closed)")
    form.addInputCombo("Rate", ["1/16", "1/8", "1/8T", "1/32"], {int(p["rate"])}, hint="Step clock rate")
    form.addInputKnob("Depth", {float(p["depth"]):.2f}, 0.0, 1.0, hint="Gate attenuation depth")
    form.addInputKnob("Smoothing", {float(p["smoothing"]):.2f}, 0.0, 0.9, hint="Anti-click envelope smoothing")
    form.addInputKnob("Gate Length", {float(p["gate_len"]):.2f}, 0.15, 1.0, hint="Active step open duty ratio")
    form.endGroup()
    vfx.addOutputController("Gate Out", 1.0)
    return form


def onTriggerVoice(incomingVoice):
    out = vfx.Voice(incomingVoice)
    out.trigger()
    _active[id(incomingVoice)] = out


def onReleaseVoice(incomingVoice):
    out = _active.pop(id(incomingVoice), None)
    if out is not None:
        out.release()


def onTick():
    global _smoothed
    form = vfx.context.form
    steps = _parse_steps(form.getInputValue("Trance Gate: Step Pattern"))
    rate_idx = int(form.getInputValue("Trance Gate: Rate")) % len(_RATE_DIVS)
    depth = max(0.0, min(1.0, float(form.getInputValue("Trance Gate: Depth"))))
    smoothing = max(0.0, min(0.95, float(form.getInputValue("Trance Gate: Smoothing"))))
    gate_len = max(0.1, min(1.0, float(form.getInputValue("Trance Gate: Gate Length"))))

    ppq = max(1, int(vfx.context.PPQ))
    step_ticks = max(1, int(round(ppq * _RATE_DIVS[rate_idx])))
    tick = int(vfx.context.ticks)
    step_idx = (tick // step_ticks) % len(steps)
    step_phase = (tick % step_ticks) / float(step_ticks)

    is_open = bool(steps[step_idx]) and (step_phase < gate_len)
    target = 1.0 if is_open else max(0.0, 1.0 - depth)
    if _smoothed is None:
        _smoothed = target
    else:
        alpha = max(0.05, 1.0 - smoothing * 0.85)
        _smoothed = _smoothed + (target - _smoothed) * alpha
    vfx.setOutputController("Gate Out", max(0.0, min(1.0, _smoothed)))
'''


def _render_vfx_macro_morph(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

One-knob Patcher performance macro fanning out to 4 scaled/inverted controllers:
Cutoff, FM, Detune, and Reverb.
"""

import math
import flvfx as vfx

_active = {{}}


def _shape_macro(x, mode):
    x = max(0.0, min(1.0, float(x)))
    if mode == 1:
        return x * x
    if mode == 2:
        return 0.5 - 0.5 * math.cos(math.pi * x)
    return x


def _fan_value(m, scale, base_pos, base_inv):
    scale = max(-1.0, min(1.0, float(scale)))
    if scale >= 0.0:
        return max(0.0, min(1.0, base_pos + (1.0 - base_pos) * m * scale))
    return max(0.0, min(1.0, base_inv + base_inv * m * scale))


def createDialog():
    form = vfx.ScriptDialog("{title}", "1-knob Patcher performance macro morpher (4 outputs).")
    form.addGroup("Performance Macro")
    form.addInputKnob("Macro", {float(p["macro"]):.2f}, 0.0, 1.0, hint="Master performance morph knob")
    form.addInputCombo("Curve", ["Linear", "Exponential", "S-Curve"], {int(p["curve"])}, hint="Macro transfer curve")
    form.endGroup()
    form.addGroup("Output Scaling")
    form.addInputKnob("Cutoff Scale", {float(p["cutoff_scale"]):.2f}, -1.0, 1.0, hint="Cutoff modulation depth (negative=invert)")
    form.addInputKnob("FM Scale", {float(p["fm_scale"]):.2f}, -1.0, 1.0, hint="FM index depth (negative=invert)")
    form.addInputKnob("Detune Scale", {float(p["detune_scale"]):.2f}, -1.0, 1.0, hint="Detune spread depth (negative=invert)")
    form.addInputKnob("Reverb Scale", {float(p["reverb_scale"]):.2f}, -1.0, 1.0, hint="Reverb depth (negative dries on drop)")
    form.endGroup()
    vfx.addOutputController("Cutoff", 0.5)
    vfx.addOutputController("FM", 0.0)
    vfx.addOutputController("Detune", 0.2)
    vfx.addOutputController("Reverb", 0.35)
    return form


def onTriggerVoice(incomingVoice):
    out = vfx.Voice(incomingVoice)
    out.trigger()
    _active[id(incomingVoice)] = out


def onReleaseVoice(incomingVoice):
    out = _active.pop(id(incomingVoice), None)
    if out is not None:
        out.release()


def onTick():
    form = vfx.context.form
    raw_macro = float(form.getInputValue("Performance Macro: Macro"))
    curve = int(form.getInputValue("Performance Macro: Curve"))
    m = _shape_macro(raw_macro, curve)

    cutoff_s = float(form.getInputValue("Output Scaling: Cutoff Scale"))
    fm_s = float(form.getInputValue("Output Scaling: FM Scale"))
    detune_s = float(form.getInputValue("Output Scaling: Detune Scale"))
    reverb_s = float(form.getInputValue("Output Scaling: Reverb Scale"))

    vfx.setOutputController("Cutoff", _fan_value(m, cutoff_s, 0.15, 0.85))
    vfx.setOutputController("FM", _fan_value(m, fm_s, 0.0, 0.80))
    vfx.setOutputController("Detune", _fan_value(m, detune_s, 0.10, 0.75))
    vfx.setOutputController("Reverb", _fan_value(m, reverb_s, 0.10, 0.75))
'''


def _render_vfx_wobble_lfo(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Patcher VFX Script.

Tempo-synced multi-shape wobble LFO output controller ("LFO Out") from 1/1 to 1/32T.
"""

import math
import flvfx as vfx

_RATE_BEATS = [
    4.0,          # 1/1
    2.0,          # 1/2
    4.0 / 3.0,    # 1/2T
    1.0,          # 1/4
    2.0 / 3.0,    # 1/4T
    0.5,          # 1/8
    1.0 / 3.0,    # 1/8T
    0.25,         # 1/16
    1.0 / 6.0,    # 1/16T
    0.125,        # 1/32
    1.0 / 12.0,   # 1/32T
]
_active = {{}}
_phase_origin = 0


def _eval_wave(phase, shape_idx):
    phase = float(phase) % 1.0
    if shape_idx == 1:
        # Triangle
        return (2.0 * phase) if phase < 0.5 else (2.0 * (1.0 - phase))
    if shape_idx == 2:
        # Downward EDM wobble saw
        return 1.0 - phase
    if shape_idx == 3:
        # Square
        return 1.0 if phase < 0.5 else 0.0
    # Sine (starts at trough, peaks cleanly at half-cycle)
    return 0.5 - 0.5 * math.cos(2.0 * math.pi * phase)


def createDialog():
    form = vfx.ScriptDialog("{title}", "Tempo-synced multi-shape wobble LFO controller.")
    form.addGroup("Wobble LFO")
    form.addInputCombo("Shape", ["Sine", "Tri", "Saw", "Square"], {int(p["shape"])}, hint="LFO waveform shape")
    form.addInputCombo(
        "Rate",
        ["1/1", "1/2", "1/2T", "1/4", "1/4T", "1/8", "1/8T", "1/16", "1/16T", "1/32", "1/32T"],
        {int(p["rate"])},
        hint="Tempo-synced LFO division",
    )
    form.addInputKnob("Depth", {float(p["depth"]):.2f}, 0.0, 1.0, hint="Modulation depth around center")
    form.addInputKnob("Center", {float(p["center"]):.2f}, 0.0, 1.0, hint="Baseline controller offset")
    form.addInputKnob("Phase", {float(p["phase"]):.2f}, 0.0, 1.0, hint="Phase offset (0..1 cycle)")
    form.addInputCheckbox("Retrigger", {1 if p["retrigger"] else 0}, hint="Reset LFO phase on note trigger")
    form.endGroup()
    vfx.addOutputController("LFO Out", {float(p["center"]):.2f})
    return form


def onTriggerVoice(incomingVoice):
    global _phase_origin
    form = vfx.context.form
    if bool(form.getInputValue("Wobble LFO: Retrigger")):
        _phase_origin = int(vfx.context.ticks)
    out = vfx.Voice(incomingVoice)
    out.trigger()
    _active[id(incomingVoice)] = out


def onReleaseVoice(incomingVoice):
    out = _active.pop(id(incomingVoice), None)
    if out is not None:
        out.release()


def onTick():
    form = vfx.context.form
    shape = int(form.getInputValue("Wobble LFO: Shape")) % 4
    rate_idx = int(form.getInputValue("Wobble LFO: Rate")) % len(_RATE_BEATS)
    depth = max(0.0, min(1.0, float(form.getInputValue("Wobble LFO: Depth"))))
    center = max(0.0, min(1.0, float(form.getInputValue("Wobble LFO: Center"))))
    phase_ofs = float(form.getInputValue("Wobble LFO: Phase"))

    ppq = max(1, int(vfx.context.PPQ))
    period = max(1.0, ppq * _RATE_BEATS[rate_idx])
    elapsed = max(0, int(vfx.context.ticks) - _phase_origin)
    phase = ((elapsed / period) + phase_ofs) % 1.0

    raw_wave = _eval_wave(phase, shape)
    val = max(0.0, min(1.0, center + (raw_wave - 0.5) * depth))
    vfx.setOutputController("LFO Out", val)
'''


def _render_pr_buildup_snare_roll(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Piano Roll Script.

Generates an accelerating EDM buildup snare roll (1/4 -> 1/8 -> 1/16 -> 1/32)
with exponential velocity ramp and configurable pre-drop beat cutout.
"""

import math
import flpianoroll as flp


def _vel_curve(t, mode):
    t = max(0.0, min(1.0, float(t)))
    if mode == 1:
        return t
    if mode == 2:
        return 0.5 - 0.5 * math.cos(math.pi * t)
    # Exponential EDM riser tension
    return t ** 1.8


def createDialog():
    form = flp.ScriptDialog("{title}", "Accelerating EDM snare roll with pre-drop cutout.")
    form.AddInputKnobInt("Bars", {int(p["bars"])}, 2, 16, hint="Total buildup length in bars")
    form.AddInputKnobInt("MIDI Note", {int(p["midi_note"])}, 24, 96, hint="Target snare MIDI note")
    form.AddInputKnob("Start Vel", {float(p["start_vel"]):.2f}, 0.1, 0.85, hint="Opening hit velocity")
    form.AddInputKnob("End Vel", {float(p["end_vel"]):.2f}, 0.4, 1.0, hint="Peak buildup velocity")
    form.AddInputKnob("Pre-Drop Cutout Beats", {float(p["pre_drop_cutout_beats"]):.2f}, 0.0, 2.0, hint="Silent gap before drop")
    form.AddInputCombo("Curve", ["Exponential", "Linear", "S-Curve"], {int(p["curve"])}, hint="Velocity ramp shape")
    return form


def apply(form):
    bars = max(2, min(16, int(form.GetInputValue("Bars"))))
    midi_note = max(0, min(127, int(form.GetInputValue("MIDI Note"))))
    start_vel = max(0.05, min(1.0, float(form.GetInputValue("Start Vel"))))
    end_vel = max(start_vel, min(1.0, float(form.GetInputValue("End Vel"))))
    cutout_beats = max(0.0, min(2.0, float(form.GetInputValue("Pre-Drop Cutout Beats"))))
    curve_mode = int(form.GetInputValue("Curve"))

    ppq = max(1, int(flp.score.PPQ))
    bar_ticks = ppq * 4
    total_ticks = bars * bar_ticks
    cutout_ticks = int(round(cutout_beats * ppq))
    active_end = max(ppq, total_ticks - cutout_ticks)

    stage_len = max(ppq, total_ticks // 4)
    stage_steps = [ppq, max(1, ppq // 2), max(1, ppq // 4), max(1, ppq // 8)]

    flp.score.clearNotes()
    for stage_idx, step_ticks in enumerate(stage_steps):
        st_start = stage_idx * stage_len
        st_end = total_ticks if stage_idx == 3 else (stage_idx + 1) * stage_len
        limit = min(st_end, active_end)
        t = st_start
        while t < limit:
            frac = t / float(max(1, active_end - 1))
            vel = start_vel + (end_vel - start_vel) * _vel_curve(frac, curve_mode)
            note = flp.Note()
            note.number = midi_note
            note.time = int(t)
            note.length = max(1, min(limit - int(t), int(step_ticks * 0.75)))
            note.velocity = max(0.05, min(1.0, vel))
            flp.score.addNote(note)
            t += step_ticks
'''


def _render_pr_chord_arp_progression(p: dict[str, Any], title: str) -> str:
    return f'''"""{title} — FL Studio 2026 Piano Roll Script.

Arpeggiates multi-bar held chords with configurable rate, gate, accent pulse,
and octave bounce pattern.
"""

import flpianoroll as flp

_RATE_BEATS = [0.25, 0.5, 1.0 / 3.0, 1.0]  # 1/16, 1/8, 1/8T, 1/4


def _expand_sequence(pitches, octave_span, pattern_mode):
    base = sorted(set(pitches))
    if not base:
        return [60]
    if pattern_mode == 3:
        # Octave Bounce: interleave each chord tone with +12 (and +24 for span=3)
        seq = []
        for pitch in base:
            for oct_i in range(octave_span):
                seq.append(max(0, min(127, pitch + 12 * oct_i)))
        return seq
    expanded = []
    for oct_i in range(octave_span):
        for pitch in base:
            expanded.append(max(0, min(127, pitch + 12 * oct_i)))
    if pattern_mode == 1:
        return list(reversed(expanded))
    if pattern_mode == 2 and len(expanded) > 2:
        return expanded + list(reversed(expanded[1:-1]))
    return expanded


def createDialog():
    form = flp.ScriptDialog("{title}", "Multi-bar held-chord arpeggiator with octave bounce.")
    form.AddInputCombo("Rate", ["1/16", "1/8", "1/8T", "1/4"], {int(p["rate"])}, hint="Arp note clock division")
    form.AddInputCombo("Pattern", ["Up", "Down", "Up-Down", "Octave Bounce"], {int(p["pattern"])}, hint="Pitch traversal order")
    form.AddInputKnob("Gate", {float(p["gate"]):.2f}, 0.15, 1.0, hint="Note gate ratio")
    form.AddInputKnobInt("Octave Span", {int(p["octave_span"])}, 1, 3, hint="Number of octaves to traverse")
    form.AddInputKnob("Accent Boost", {float(p["accent_boost"]):.2f}, 0.0, 0.3, hint="Velocity boost on accent steps")
    form.AddInputKnobInt("Accent Every", {int(p["accent_every"])}, 2, 8, hint="Accent step interval (e.g. 3 for 3+3+2)")
    return form


def apply(form):
    rate_idx = int(form.GetInputValue("Rate")) % len(_RATE_BEATS)
    pattern_mode = int(form.GetInputValue("Pattern")) % 4
    gate = max(0.15, min(1.0, float(form.GetInputValue("Gate"))))
    octave_span = max(1, min(3, int(form.GetInputValue("Octave Span"))))
    accent_boost = max(0.0, min(0.3, float(form.GetInputValue("Accent Boost"))))
    accent_every = max(2, min(8, int(form.GetInputValue("Accent Every"))))

    ppq = max(1, int(flp.score.PPQ))
    bar_ticks = ppq * 4
    step_ticks = max(1, int(round(ppq * _RATE_BEATS[rate_idx])))

    chords = []
    if flp.score.noteCount == 0:
        # Fallback 4-bar minor progression (Cm - Ab - Eb - Bb)
        prog = [[60, 63, 67], [56, 60, 63], [63, 67, 70], [58, 62, 65]]
        for idx, tones in enumerate(prog):
            chords.append((idx * bar_ticks, (idx + 1) * bar_ticks, tones, 0.78))
    else:
        raw = [flp.score.getNote(i) for i in range(flp.score.noteCount)]
        raw.sort(key=lambda n: (int(n.time), int(n.number)))
        tol = max(1, ppq // 8)
        groups = []
        for n in raw:
            if not groups or abs(int(n.time) - groups[-1][0]) > tol:
                groups.append([int(n.time), [n]])
            else:
                groups[-1][1].append(n)
        for _start, members in groups:
            span_start = min(int(m.time) for m in members)
            span_end = max(int(m.time) + max(1, int(m.length)) for m in members)
            tones = [int(m.number) for m in members]
            avg_vel = sum(float(m.velocity) for m in members) / float(len(members))
            chords.append((span_start, span_end, tones, avg_vel))

    flp.score.clearNotes()
    for span_start, span_end, tones, base_vel in chords:
        seq = _expand_sequence(tones, octave_span, pattern_mode)
        t = span_start
        step_i = 0
        while t < span_end:
            midi = seq[step_i % len(seq)]
            rem = span_end - t
            n_len = max(1, min(rem, int(round(step_ticks * gate))))
            vel = base_vel + (accent_boost if (step_i % accent_every == 0) else 0.0)
            note = flp.Note()
            note.number = max(0, min(127, int(midi)))
            note.time = int(t)
            note.length = n_len
            note.velocity = max(0.05, min(1.0, vel))
            flp.score.addNote(note)
            t += step_ticks
            step_i += 1
'''


# ---------------------------------------------------------------------------
# Curated Template Catalog (18 templates: 10 VFX + 8 Piano Roll)
# ---------------------------------------------------------------------------

_TEMPLATE_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "vfx_euclidean_arp",
        "name": "Euclidean Arpeggiator",
        "kind": "vfx",
        "category": "arpeggiator",
        "description": "Real-time Euclidean rhythmic arpeggiator over held Patcher chord voices.",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice", "onTick"],
        "builder": _render_vfx_euclidean_arp,
        "parameters": [
            {"name": "steps", "type": "int", "default": 8, "min": 2, "max": 32, "description": "Total pattern steps"},
            {"name": "pulses", "type": "int", "default": 5, "min": 1, "max": 32, "description": "Active hits distributed across steps"},
            {"name": "rotation", "type": "int", "default": 0, "min": 0, "max": 31, "description": "Step rotation offset"},
            {"name": "rate_ticks", "type": "int", "default": 2, "min": 1, "max": 48, "description": "Ticks per arp step"},
            {"name": "octave_span", "type": "int", "default": 2, "min": 1, "max": 4, "description": "Octave cycling span"},
            {"name": "gate", "type": "float", "default": 0.75, "min": 0.1, "max": 1.0, "description": "Note gate ratio"},
        ],
    },
    {
        "id": "vfx_chord_strummer",
        "name": "Chord Strummer",
        "kind": "vfx",
        "category": "articulation",
        "description": "Micro-timed real-time strum delay and velocity slope across chord voices.",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice", "onTick"],
        "builder": _render_vfx_chord_strummer,
        "parameters": [
            {"name": "strum_ticks", "type": "int", "default": 2, "min": 1, "max": 24, "description": "Ticks between chord notes"},
            {"name": "direction", "type": "int", "default": 0, "min": 0, "max": 2, "choices": ["Up", "Down", "Alternate"], "description": "Strum direction"},
            {"name": "vel_curve", "type": "float", "default": 0.12, "min": -0.5, "max": 0.5, "description": "Velocity ramp across strum"},
            {"name": "humanize", "type": "float", "default": 0.05, "min": 0.0, "max": 0.25, "description": "Subtle velocity humanization"},
        ],
    },
    {
        "id": "vfx_scale_harmonizer",
        "name": "Scale Harmonizer",
        "kind": "vfx",
        "category": "harmony",
        "description": "Diatonic scale-locked voice harmonizer generating 3rds, 5ths, or custom intervals.",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice"],
        "builder": _render_vfx_scale_harmonizer,
        "parameters": [
            {"name": "root_key", "type": "int", "default": 0, "min": 0, "max": 11, "choices": list(_ROOT_NAMES), "description": "Scale root pitch class"},
            {"name": "scale", "type": "int", "default": 0, "min": 0, "max": 4, "choices": ["Minor", "Major", "Dorian", "Phrygian", "Lydian"], "description": "Scale mode"},
            {"name": "interval_1", "type": "int", "default": 2, "min": -7, "max": 7, "description": "First harmony degree offset (2 = 3rd)"},
            {"name": "interval_2", "type": "int", "default": 4, "min": -7, "max": 7, "description": "Second harmony degree offset (4 = 5th)"},
            {"name": "harmony_vel", "type": "float", "default": 0.78, "min": 0.2, "max": 1.0, "description": "Harmony velocity scaling"},
        ],
    },
    {
        "id": "vfx_velocity_humanizer",
        "name": "Velocity & Pitch Humanizer",
        "kind": "vfx",
        "category": "expression",
        "description": "Deterministic organic velocity and fine-pitch micro-variations for MIDI voices.",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice"],
        "builder": _render_vfx_velocity_humanizer,
        "parameters": [
            {"name": "vel_amount", "type": "float", "default": 0.14, "min": 0.0, "max": 0.5, "description": "Velocity randomization depth"},
            {"name": "pitch_cents", "type": "float", "default": 6.0, "min": 0.0, "max": 25.0, "description": "Fine-pitch drift in cents"},
            {"name": "min_vel", "type": "float", "default": 0.2, "min": 0.05, "max": 0.9, "description": "Velocity floor"},
            {"name": "max_vel", "type": "float", "default": 0.98, "min": 0.1, "max": 1.0, "description": "Velocity ceiling"},
            {"name": "seed", "type": "int", "default": 42, "min": 1, "max": 9999, "description": "Deterministic RNG seed"},
        ],
    },
    {
        "id": "vfx_probability_gate",
        "name": "Probability Gate & Ghost Notes",
        "kind": "vfx",
        "category": "generative",
        "description": "Probabilistic voice gate with quiet ghost-note fallback for evolving grooves.",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice"],
        "builder": _render_vfx_probability_gate,
        "parameters": [
            {"name": "probability", "type": "float", "default": 0.75, "min": 0.0, "max": 1.0, "description": "Main note pass probability"},
            {"name": "ghost_prob", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "description": "Ghost-note fallback probability"},
            {"name": "ghost_vel_scale", "type": "float", "default": 0.4, "min": 0.15, "max": 0.75, "description": "Ghost-note velocity multiplier"},
            {"name": "seed", "type": "int", "default": 108, "min": 1, "max": 9999, "description": "Deterministic RNG seed"},
        ],
    },
    {
        "id": "vfx_octave_doubler",
        "name": "Stereo Octave & Sub Doubler",
        "kind": "vfx",
        "category": "layering",
        "description": "Adds octave-shifted and sub-octave doubled voices with stereo pan spread.",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice"],
        "builder": _render_vfx_octave_doubler,
        "parameters": [
            {"name": "oct_shift", "type": "int", "default": 1, "min": -2, "max": 2, "description": "Octave shift for upper/lower layer"},
            {"name": "sub_enable", "type": "bool", "default": True, "description": "Enable centered sub-octave layer"},
            {"name": "pan_spread", "type": "float", "default": 0.35, "min": 0.0, "max": 0.8, "description": "Stereo pan width"},
            {"name": "vel_scale", "type": "float", "default": 0.72, "min": 0.2, "max": 1.0, "description": "Doubled layer velocity scale"},
            {"name": "split_note", "type": "int", "default": 48, "min": 24, "max": 96, "description": "Minimum MIDI note for octave doubling"},
        ],
    },
    {
        "id": "vfx_sidechain_lfo",
        "name": "Sidechain Ducking LFO",
        "kind": "vfx",
        "category": "modulation",
        "description": "Tempo-synced Patcher 'Duck Out' output controller with beat-locked sidechain curve and depth/release knobs.",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice", "onTick"],
        "builder": _render_vfx_sidechain_lfo,
        "parameters": [
            {"name": "depth", "type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "description": "Ducking depth (1.0 = full beat downbeat duck)"},
            {"name": "release", "type": "float", "default": 0.55, "min": 0.1, "max": 0.95, "description": "Recovery length as fraction of cycle"},
            {"name": "curve", "type": "int", "default": 1, "min": 0, "max": 2, "choices": ["Linear", "Exponential", "S-Curve"], "description": "Ducking recovery curve shape"},
            {"name": "rate", "type": "int", "default": 0, "min": 0, "max": 3, "choices": ["1/4", "1/2", "1/8", "1 Bar"], "description": "Sidechain pump cycle division"},
            {"name": "floor", "type": "float", "default": 0.0, "min": 0.0, "max": 0.5, "description": "Minimum ducked output floor"},
        ],
    },
    {
        "id": "vfx_trance_gate_ctrl",
        "name": "16-Step Trance Gate Controller",
        "kind": "vfx",
        "category": "modulation",
        "description": "16-step programmable Patcher 'Gate Out' output controller with depth, smoothing, and gate-length controls.",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice", "onTick"],
        "builder": _render_vfx_trance_gate_ctrl,
        "parameters": [
            {"name": "steps_pattern", "type": "str", "default": "1011011010111010", "description": "16-step binary gate mask (1=open, 0=closed)"},
            {"name": "rate", "type": "int", "default": 0, "min": 0, "max": 3, "choices": ["1/16", "1/8", "1/8T", "1/32"], "description": "Step clock division"},
            {"name": "depth", "type": "float", "default": 0.95, "min": 0.0, "max": 1.0, "description": "Gate attenuation depth"},
            {"name": "smoothing", "type": "float", "default": 0.20, "min": 0.0, "max": 0.9, "description": "Anti-click one-pole smoothing"},
            {"name": "gate_len", "type": "float", "default": 0.75, "min": 0.15, "max": 1.0, "description": "Duty ratio of active steps"},
        ],
    },
    {
        "id": "vfx_macro_morph",
        "name": "Performance Macro Morpher",
        "kind": "vfx",
        "category": "modulation",
        "description": "One-knob Patcher performance macro fanning out to 4 scaled/inverted controllers (Cutoff, FM, Detune, Reverb).",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice", "onTick"],
        "builder": _render_vfx_macro_morph,
        "parameters": [
            {"name": "macro", "type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "description": "Master performance macro position"},
            {"name": "curve", "type": "int", "default": 2, "min": 0, "max": 2, "choices": ["Linear", "Exponential", "S-Curve"], "description": "Macro response curve"},
            {"name": "cutoff_scale", "type": "float", "default": 0.85, "min": -1.0, "max": 1.0, "description": "Cutoff scaling (-1..1, negative=invert)"},
            {"name": "fm_scale", "type": "float", "default": 0.70, "min": -1.0, "max": 1.0, "description": "FM amount scaling (-1..1)"},
            {"name": "detune_scale", "type": "float", "default": 0.55, "min": -1.0, "max": 1.0, "description": "Detune scaling (-1..1)"},
            {"name": "reverb_scale", "type": "float", "default": -0.60, "min": -1.0, "max": 1.0, "description": "Reverb scaling (-1..1, negative dries on drop)"},
        ],
    },
    {
        "id": "vfx_wobble_lfo",
        "name": "Tempo-Synced Wobble LFO",
        "kind": "vfx",
        "category": "modulation",
        "description": "Tempo-synced multi-shape Patcher 'LFO Out' controller (Sine/Tri/Saw/Square) with rate selector from 1/1 to 1/32T.",
        "entrypoints": ["createDialog", "onTriggerVoice", "onReleaseVoice", "onTick"],
        "builder": _render_vfx_wobble_lfo,
        "parameters": [
            {"name": "shape", "type": "int", "default": 0, "min": 0, "max": 3, "choices": ["Sine", "Tri", "Saw", "Square"], "description": "LFO waveform shape"},
            {"name": "rate", "type": "int", "default": 5, "min": 0, "max": 10, "choices": ["1/1", "1/2", "1/2T", "1/4", "1/4T", "1/8", "1/8T", "1/16", "1/16T", "1/32", "1/32T"], "description": "Tempo-synced LFO division"},
            {"name": "depth", "type": "float", "default": 0.85, "min": 0.0, "max": 1.0, "description": "Modulation depth around center"},
            {"name": "center", "type": "float", "default": 0.50, "min": 0.0, "max": 1.0, "description": "Baseline controller center"},
            {"name": "phase", "type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "description": "Phase offset (0..1 cycle)"},
            {"name": "retrigger", "type": "bool", "default": False, "description": "Reset LFO phase on note-on"},
        ],
    },
    {
        "id": "pr_euclidean_rhythm",
        "name": "Euclidean Rhythm Generator",
        "kind": "piano_roll",
        "category": "rhythm",
        "description": "Generates accented Euclidean percussion or melodic rhythms in the Piano Roll.",
        "entrypoints": ["createDialog", "apply"],
        "builder": _render_pr_euclidean_rhythm,
        "parameters": [
            {"name": "steps", "type": "int", "default": 16, "min": 2, "max": 32, "description": "Steps per bar"},
            {"name": "pulses", "type": "int", "default": 5, "min": 1, "max": 32, "description": "Hits per bar"},
            {"name": "rotation", "type": "int", "default": 0, "min": 0, "max": 31, "description": "Pattern rotation"},
            {"name": "midi_note", "type": "int", "default": 60, "min": 24, "max": 96, "description": "Target MIDI note number"},
            {"name": "bars", "type": "int", "default": 2, "min": 1, "max": 8, "description": "Number of bars to generate"},
            {"name": "velocity", "type": "float", "default": 0.78, "min": 0.1, "max": 1.0, "description": "Base velocity"},
            {"name": "accent", "type": "float", "default": 0.15, "min": 0.0, "max": 0.35, "description": "Downbeat velocity boost"},
        ],
    },
    {
        "id": "pr_chord_strum",
        "name": "Piano Roll Chord Strummer",
        "kind": "piano_roll",
        "category": "articulation",
        "description": "Spreads simultaneous Piano Roll chord notes with velocity ramp and end preservation.",
        "entrypoints": ["createDialog", "apply"],
        "builder": _render_pr_chord_strum,
        "parameters": [
            {"name": "strum_ticks", "type": "int", "default": 6, "min": 1, "max": 48, "description": "Ticks between chord voices"},
            {"name": "direction", "type": "int", "default": 0, "min": 0, "max": 2, "choices": ["Up", "Down", "Alternate"], "description": "Strum direction"},
            {"name": "vel_ramp", "type": "float", "default": 0.15, "min": -0.4, "max": 0.4, "description": "Velocity slope across chord"},
            {"name": "preserve_end", "type": "bool", "default": True, "description": "Keep original chord release alignment"},
        ],
    },
    {
        "id": "pr_scale_quantize_humanize",
        "name": "Scale Quantize & Humanize",
        "kind": "piano_roll",
        "category": "editing",
        "description": "Snaps Piano Roll notes to a musical scale with natural timing and velocity feel.",
        "entrypoints": ["createDialog", "apply"],
        "builder": _render_pr_scale_quantize_humanize,
        "parameters": [
            {"name": "root", "type": "int", "default": 0, "min": 0, "max": 11, "choices": list(_ROOT_NAMES), "description": "Scale root pitch class"},
            {"name": "scale", "type": "int", "default": 0, "min": 0, "max": 4, "choices": ["Minor", "Major", "Dorian", "Pentatonic", "Harmonic Minor"], "description": "Scale preset"},
            {"name": "timing_ticks", "type": "int", "default": 4, "min": 0, "max": 24, "description": "Max timing jitter in ticks"},
            {"name": "vel_jitter", "type": "float", "default": 0.1, "min": 0.0, "max": 0.35, "description": "Max velocity jitter"},
            {"name": "seed", "type": "int", "default": 77, "min": 1, "max": 9999, "description": "Deterministic RNG seed"},
        ],
    },
    {
        "id": "pr_bass_slide_generator",
        "name": "808 & Bass Slide Generator",
        "kind": "piano_roll",
        "category": "bass",
        "description": "Inserts native FL Studio slide notes and octave glides between bass notes.",
        "entrypoints": ["createDialog", "apply"],
        "builder": _render_pr_bass_slide_generator,
        "parameters": [
            {"name": "slide_length_ticks", "type": "int", "default": 24, "min": 6, "max": 96, "description": "Slide note duration in ticks"},
            {"name": "octave_jump", "type": "bool", "default": True, "description": "Add +12 semitone drill/trap slide jumps"},
            {"name": "slide_vel_scale", "type": "float", "default": 0.85, "min": 0.4, "max": 1.0, "description": "Slide note velocity multiplier"},
            {"name": "min_gap_ticks", "type": "int", "default": 48, "min": 12, "max": 192, "description": "Minimum gap between notes for glide"},
        ],
    },
    {
        "id": "pr_velocity_crescendo",
        "name": "Velocity Crescendo & Swell",
        "kind": "piano_roll",
        "category": "dynamics",
        "description": "Applies linear, exponential, or S-curve velocity swells across Piano Roll notes.",
        "entrypoints": ["createDialog", "apply"],
        "builder": _render_pr_velocity_crescendo,
        "parameters": [
            {"name": "start_vel", "type": "float", "default": 0.35, "min": 0.05, "max": 1.0, "description": "Phrase start velocity"},
            {"name": "end_vel", "type": "float", "default": 0.95, "min": 0.05, "max": 1.0, "description": "Phrase end velocity"},
            {"name": "curve", "type": "int", "default": 2, "min": 0, "max": 2, "choices": ["Linear", "Exponential", "S-Curve"], "description": "Velocity interpolation curve"},
            {"name": "accent_downbeats", "type": "bool", "default": True, "description": "Boost bar downbeats by +0.08"},
        ],
    },
    {
        "id": "pr_call_response_echo",
        "name": "Call & Response MIDI Echo",
        "kind": "piano_roll",
        "category": "melody",
        "description": "Duplicates phrases into decaying, transposed, ping-pong panned MIDI echoes.",
        "entrypoints": ["createDialog", "apply"],
        "builder": _render_pr_call_response_echo,
        "parameters": [
            {"name": "repeats", "type": "int", "default": 2, "min": 1, "max": 6, "description": "Number of echo repeats"},
            {"name": "delay_beats", "type": "float", "default": 0.75, "min": 0.25, "max": 4.0, "description": "Echo delay in beats"},
            {"name": "vel_decay", "type": "float", "default": 0.65, "min": 0.25, "max": 0.9, "description": "Velocity decay per repeat"},
            {"name": "transpose", "type": "int", "default": 0, "min": -12, "max": 12, "description": "Semitone shift per repeat"},
            {"name": "pan_pingpong", "type": "float", "default": 0.2, "min": 0.0, "max": 0.5, "description": "Stereo pan alternation amount"},
        ],
    },
    {
        "id": "pr_buildup_snare_roll",
        "name": "EDM Buildup Snare Roll",
        "kind": "piano_roll",
        "category": "rhythm",
        "description": "Accelerating EDM snare build (1/4 -> 1/8 -> 1/16 -> 1/32) with exponential velocity ramp and configurable pre-drop beat cutout.",
        "entrypoints": ["createDialog", "apply"],
        "builder": _render_pr_buildup_snare_roll,
        "parameters": [
            {"name": "bars", "type": "int", "default": 4, "min": 2, "max": 16, "description": "Total buildup length in bars"},
            {"name": "midi_note", "type": "int", "default": 38, "min": 24, "max": 96, "description": "Target snare MIDI note number"},
            {"name": "start_vel", "type": "float", "default": 0.35, "min": 0.1, "max": 0.85, "description": "Opening snare hit velocity"},
            {"name": "end_vel", "type": "float", "default": 0.98, "min": 0.4, "max": 1.0, "description": "Peak buildup hit velocity"},
            {"name": "pre_drop_cutout_beats", "type": "float", "default": 1.0, "min": 0.0, "max": 2.0, "description": "Silent pre-drop gap in beats"},
            {"name": "curve", "type": "int", "default": 0, "min": 0, "max": 2, "choices": ["Exponential", "Linear", "S-Curve"], "description": "Velocity ramp curve"},
        ],
    },
    {
        "id": "pr_chord_arp_progression",
        "name": "Chord Progression Arpeggiator",
        "kind": "piano_roll",
        "category": "arpeggiator",
        "description": "Multi-bar held-chord arpeggiator with configurable gate, accent pulse, and octave bounce.",
        "entrypoints": ["createDialog", "apply"],
        "builder": _render_pr_chord_arp_progression,
        "parameters": [
            {"name": "rate", "type": "int", "default": 0, "min": 0, "max": 3, "choices": ["1/16", "1/8", "1/8T", "1/4"], "description": "Arpeggio step clock division"},
            {"name": "pattern", "type": "int", "default": 3, "min": 0, "max": 3, "choices": ["Up", "Down", "Up-Down", "Octave Bounce"], "description": "Arpeggio traversal pattern"},
            {"name": "gate", "type": "float", "default": 0.70, "min": 0.15, "max": 1.0, "description": "Arpeggio note gate ratio"},
            {"name": "octave_span", "type": "int", "default": 2, "min": 1, "max": 3, "description": "Octave cycling span"},
            {"name": "accent_boost", "type": "float", "default": 0.14, "min": 0.0, "max": 0.3, "description": "Accent velocity boost"},
            {"name": "accent_every", "type": "int", "default": 3, "min": 2, "max": 8, "description": "Accent interval in steps"},
        ],
    },
)

_TEMPLATES_BY_ID: dict[str, dict[str, Any]] = {spec["id"]: spec for spec in _TEMPLATE_SPECS}


def _validate_kind(kind: str) -> ScriptKind:
    if not isinstance(kind, str) or kind not in VALID_KINDS:
        raise ValueError(f"kind must be one of {sorted(VALID_KINDS)}, got {kind!r}")
    return kind  # type: ignore[return-value]


def list_script_templates(kind: str | None = None) -> list[dict[str, Any]]:
    """Return curated FL Studio 2026 VFX and Piano-Roll script templates."""
    filter_kind = _validate_kind(kind) if kind is not None else None
    out: list[dict[str, Any]] = []
    for spec in _TEMPLATE_SPECS:
        if filter_kind is not None and spec["kind"] != filter_kind:
            continue
        out.append({
            "id": spec["id"],
            "name": spec["name"],
            "kind": spec["kind"],
            "category": spec["category"],
            "description": spec["description"],
            "entrypoints": list(spec["entrypoints"]),
            "parameters": copy.deepcopy(spec["parameters"]),
        })
    return out


def _resolve_combo_choice(raw: Any, choices: list[str], param_name: str) -> int:
    """Resolve an integer index or string label (exact, normalized, prefix, or unique substring) into a combo index."""
    if not choices:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"Parameter {param_name!r} must be an integer, got {raw!r}")
        return int(raw)
    if isinstance(raw, bool):
        raise ValueError(f"Parameter {param_name!r} must be an integer or choice label, got {raw!r}")
    if isinstance(raw, int):
        return max(0, min(len(choices) - 1, raw))
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError(f"Parameter {param_name!r} choice label cannot be empty")
        low = text.lower()
        norm = re.sub(r"[^a-z0-9/]+", "", low)
        # 1. Exact case-insensitive match
        for idx, ch in enumerate(choices):
            if str(ch).strip().lower() == low:
                return idx
        # 2. Exact normalized match (e.g. "s_curve" -> "S-Curve", "harmonic_minor" -> "Harmonic Minor")
        if norm:
            for idx, ch in enumerate(choices):
                if re.sub(r"[^a-z0-9/]+", "", str(ch).strip().lower()) == norm:
                    return idx
        # 3. Unambiguous prefix match (e.g. "exp" -> "Exponential", "tri" -> "Tri")
        pref_hits = [
            idx for idx, ch in enumerate(choices)
            if str(ch).strip().lower().startswith(low)
            or (norm and re.sub(r"[^a-z0-9/]+", "", str(ch).strip().lower()).startswith(norm))
        ]
        if len(pref_hits) == 1:
            return pref_hits[0]
        # 4. Unambiguous substring match (e.g. "bounce" -> "Octave Bounce")
        sub_hits = [
            idx for idx, ch in enumerate(choices)
            if low in str(ch).strip().lower()
            or (norm and norm in re.sub(r"[^a-z0-9/]+", "", str(ch).strip().lower()))
        ]
        if len(sub_hits) == 1:
            return sub_hits[0]
        # 5. Plain non-negative integer string fallback
        if text.isdigit():
            idx = int(text)
            if 0 <= idx < len(choices):
                return idx
        raise ValueError(
            f"Parameter {param_name!r} value {raw!r} did not match any choice in {choices}"
        )
    raise ValueError(f"Parameter {param_name!r} must be an integer or choice label, got {raw!r}")


def _coerce_param(spec: dict[str, Any], raw: Any) -> Any:
    ptype = spec["type"]
    name = spec["name"]
    choices = spec.get("choices")
    if ptype == "bool":
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, int) and raw in (0, 1):
            return bool(raw)
        raise ValueError(f"Parameter {name!r} must be a boolean, got {raw!r}")
    if ptype == "int":
        if choices and isinstance(raw, str):
            val = _resolve_combo_choice(raw, [str(c) for c in choices], name)
        elif isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"Parameter {name!r} must be an integer, got {raw!r}")
        else:
            val = raw
        lo = spec.get("min")
        hi = spec.get("max")
        if lo is not None:
            val = max(int(lo), val)
        if hi is not None:
            val = min(int(hi), val)
        return val
    if ptype == "float":
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            raise ValueError(f"Parameter {name!r} must be a finite number, got {raw!r}")
        val = float(raw)
        lo = spec.get("min")
        hi = spec.get("max")
        if lo is not None:
            val = max(float(lo), val)
        if hi is not None:
            val = min(float(hi), val)
        return val
    if ptype == "str":
        if not isinstance(raw, str):
            raise ValueError(f"Parameter {name!r} must be a string, got {raw!r}")
        cleaned = re.sub(r'["\\\r\n\t\x00-\x1f]+', "", raw).strip()
        return cleaned or str(spec.get("default", ""))
    return str(raw)


def _sanitize_title(raw: str) -> str:
    cleaned = re.sub(r'["\\\r\n\t\x00-\x1f]+', " ", raw).strip()
    return cleaned[:80] or "FL Script"


def generate_fl_script(
    template_id: str,
    *,
    params: dict[str, Any] | None = None,
    custom_name: str | None = None,
) -> dict[str, Any]:
    """Generate a documented FL Studio 2026 VFX or Piano-Roll script from a template."""
    if not isinstance(template_id, str) or template_id not in _TEMPLATES_BY_ID:
        available = ", ".join(sorted(_TEMPLATES_BY_ID))
        raise ValueError(f"Unknown template_id {template_id!r}. Available: {available}")
    spec = _TEMPLATES_BY_ID[template_id]
    if params is not None and not isinstance(params, dict):
        raise ValueError("params must be a dict or None")

    merged: dict[str, Any] = {}
    spec_by_name = {p["name"]: p for p in spec["parameters"]}
    if params:
        unknown = sorted(set(params) - set(spec_by_name))
        if unknown:
            raise ValueError(
                f"Unknown parameter(s) for {template_id!r}: {unknown}. "
                f"Valid parameters: {sorted(spec_by_name)}"
            )
    for p_spec in spec["parameters"]:
        pname = p_spec["name"]
        raw_val = params[pname] if (params and pname in params) else p_spec["default"]
        merged[pname] = _coerce_param(p_spec, raw_val)

    title = _sanitize_title(custom_name if (isinstance(custom_name, str) and custom_name.strip()) else spec["name"])
    code = spec["builder"](merged, title)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_") or template_id
    filename = f"{slug}.pyscript"

    return {
        "ok": True,
        "template_id": template_id,
        "name": title,
        "kind": spec["kind"],
        "filename_suggestion": filename,
        "params": merged,
        "entrypoints": list(spec["entrypoints"]),
        "code": code,
    }


# ---------------------------------------------------------------------------
# Strict Python AST Sandbox Auditor
# ---------------------------------------------------------------------------

def _extract_const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _is_forbidden_attr(attr: str) -> bool:
    if attr.startswith("_"):
        return True
    if attr in FORBIDDEN_DUNDERS or attr in _FORBIDDEN_ATTR_NAMES:
        return True
    return any(attr.startswith(prefix) for prefix in _FORBIDDEN_ATTR_PREFIXES)


def _is_forbidden_name(name: str) -> bool:
    if name in FORBIDDEN_NAMES or name in FORBIDDEN_DUNDERS:
        return True
    return name.startswith("__")


_FORBIDDEN_ASYNC_GEN_NODES: tuple[type[ast.AST], ...] = (
    ast.Yield,
    ast.YieldFrom,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.AsyncFor,
    ast.AsyncWith,
)

_MATCH_NODES: tuple[type[ast.AST], ...] = tuple(
    cls for cls in (getattr(ast, "Match", None), getattr(ast, "MatchClass", None)) if cls is not None
)


def validate_fl_script(
    code: str,
    *,
    kind: ScriptKind = "piano_roll",
) -> dict[str, Any]:
    """Audit FL Studio Python script source via AST before simulation or installation."""
    norm_kind = _validate_kind(kind)
    if not isinstance(code, str) or not code.strip():
        return {
            "ok": False,
            "kind": norm_kind,
            "errors": ["Script source code must be a non-empty string."],
            "warnings": [],
            "entrypoints": [],
            "controls_detected": [],
        }
    if len(code) > _MAX_SCRIPT_CHARS:
        return {
            "ok": False,
            "kind": norm_kind,
            "errors": [f"Script source exceeds maximum allowed size ({_MAX_SCRIPT_CHARS} chars)."],
            "warnings": [],
            "entrypoints": [],
            "controls_detected": [],
        }

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        line = f"line {exc.lineno}" if exc.lineno is not None else "unknown line"
        return {
            "ok": False,
            "kind": norm_kind,
            "errors": [f"SyntaxError at {line}: {exc.msg}"],
            "warnings": [],
            "entrypoints": [],
            "controls_detected": [],
        }

    errors: list[str] = []
    warnings: list[str] = []
    controls_detected: list[dict[str, str]] = []
    top_level_funcs: list[str] = [
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    ]

    for node in ast.walk(tree):
        lineno = getattr(node, "lineno", 0)
        if isinstance(node, _FORBIDDEN_ASYNC_GEN_NODES):
            errors.append(
                f"Line {lineno}: Generator/async syntax ({type(node).__name__}) is forbidden in FL script sandbox."
            )
            continue
        if _MATCH_NODES and isinstance(node, _MATCH_NODES):
            errors.append(
                f"Line {lineno}: Structural pattern matching ({type(node).__name__}) is forbidden in FL script sandbox."
            )
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod not in ALLOWED_IMPORTS or "." in alias.name:
                    tag = "Forbidden" if root_mod in FORBIDDEN_IMPORTS else "Disallowed"
                    errors.append(
                        f"Line {node.lineno}: {tag} import {alias.name!r} "
                        f"(allowed modules: {', '.join(sorted(ALLOWED_IMPORTS))})."
                    )
                if alias.asname is not None and (alias.asname.startswith("_") or _is_forbidden_name(alias.asname)):
                    errors.append(
                        f"Line {node.lineno}: Forbidden import alias {alias.asname!r}."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append(f"Line {node.lineno}: Relative imports are not allowed in FL scripts.")
                continue
            mod_name = node.module or ""
            root_mod = mod_name.split(".", 1)[0]
            if root_mod not in ALLOWED_IMPORTS or "." in mod_name:
                tag = "Forbidden" if root_mod in FORBIDDEN_IMPORTS else "Disallowed"
                errors.append(
                    f"Line {node.lineno}: {tag} import from {mod_name!r} "
                    f"(allowed modules: {', '.join(sorted(ALLOWED_IMPORTS))})."
                )
            for alias in node.names:
                if alias.name == "*":
                    errors.append(f"Line {node.lineno}: Wildcard import '*' from {mod_name!r} is forbidden.")
                elif alias.name.startswith("_") or _is_forbidden_name(alias.name):
                    errors.append(
                        f"Line {node.lineno}: Importing private or forbidden symbol {alias.name!r} "
                        f"from {mod_name!r} is forbidden."
                    )
                if alias.asname is not None and (alias.asname.startswith("_") or _is_forbidden_name(alias.asname)):
                    errors.append(
                        f"Line {node.lineno}: Forbidden import alias {alias.asname!r}."
                    )
        elif isinstance(node, ast.FunctionDef):
            if _is_forbidden_name(node.name):
                errors.append(f"Line {node.lineno}: Defining forbidden function name {node.name!r} is not allowed.")
        elif isinstance(node, ast.ClassDef):
            if _is_forbidden_name(node.name):
                errors.append(f"Line {node.lineno}: Defining forbidden class name {node.name!r} is not allowed.")
            for kw in node.keywords:
                if kw.arg == "metaclass":
                    errors.append(f"Line {node.lineno}: Custom metaclasses are forbidden in FL script sandbox.")
        elif isinstance(node, ast.arg):
            if _is_forbidden_name(node.arg):
                errors.append(f"Line {lineno}: Forbidden parameter name {node.arg!r}.")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for sym in node.names:
                if _is_forbidden_name(sym):
                    errors.append(f"Line {node.lineno}: Forbidden symbol {sym!r} in global/nonlocal declaration.")
        elif isinstance(node, ast.Name):
            if _is_forbidden_name(node.id):
                errors.append(f"Line {node.lineno}: Reference to forbidden symbol {node.id!r} is not allowed.")
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if _is_forbidden_attr(attr):
                errors.append(f"Line {node.lineno}: Access to forbidden attribute '.{attr}' is not allowed.")
        elif isinstance(node, ast.Subscript):
            s_val = _extract_const_str(node.slice)
            if s_val is not None and (
                s_val in FORBIDDEN_DUNDERS
                or s_val.startswith("__")
                or s_val in _FORBIDDEN_ATTR_NAMES
                or any(s_val.startswith(prefix) for prefix in _FORBIDDEN_ATTR_PREFIXES)
            ):
                errors.append(f"Line {node.lineno}: Subscript access to forbidden key {s_val!r} is not allowed.")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in FORBIDDEN_CALLS:
                    errors.append(f"Line {node.lineno}: Forbidden call to {fname!r}.")
            elif isinstance(node.func, ast.Attribute):
                method_name = node.func.attr
                if method_name in FORBIDDEN_CALLS or _is_forbidden_attr(method_name):
                    errors.append(f"Line {node.lineno}: Forbidden method call '.{method_name}()'.")
                ctrl_kind = _CONTROL_METHOD_MAP.get(method_name.lower())
                if ctrl_kind is not None:
                    label = _extract_const_str(node.args[0]) if node.args else None
                    controls_detected.append({
                        "type": ctrl_kind,
                        "method": method_name,
                        "name": label or "<unnamed>",
                    })

    # Entrypoint checks per script kind
    if norm_kind == "piano_roll":
        if "apply" not in top_level_funcs:
            errors.append("Missing required piano_roll entrypoint: def apply(form):")
        if "createDialog" not in top_level_funcs:
            warnings.append("No createDialog() function defined; script will run without UI controls.")
    else:
        if "onTriggerVoice" not in top_level_funcs and "onTick" not in top_level_funcs:
            errors.append("Missing required vfx entrypoint: def onTriggerVoice(...) or def onTick().")
        if "createDialog" not in top_level_funcs:
            warnings.append("No createDialog() function defined; VFX script will expose no Patcher knobs.")

    return {
        "ok": len(errors) == 0,
        "kind": norm_kind,
        "errors": errors,
        "warnings": warnings,
        "entrypoints": top_level_funcs,
        "controls_detected": controls_detected,
    }


# ---------------------------------------------------------------------------
# Restricted Sandbox Execution & Faithful FL Mock Runtimes
# ---------------------------------------------------------------------------

def _norm_control_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


class _MockScriptDialog:
    """Faithful mock of FL Studio's ``ScriptDialog`` supporting Piano Roll & VFX APIs."""

    def __init__(self, title: str = "", description: str = "", form_values: dict[str, Any] | None = None) -> None:
        self.title = str(title)
        self.description = str(description)
        self._overrides = dict(form_values) if isinstance(form_values, dict) else {}
        self._norm_overrides = {_norm_control_key(k): v for k, v in self._overrides.items()}
        self._group_stack: list[str] = []
        self._controls: list[dict[str, Any]] = []
        self._values: dict[str, Any] = {}

    def _lookup_override(self, key: str, full_key: str | None) -> tuple[bool, Any]:
        if full_key and full_key in self._overrides:
            return True, self._overrides[full_key]
        if key in self._overrides:
            return True, self._overrides[key]
        if full_key:
            nk_full = _norm_control_key(full_key)
            if nk_full in self._norm_overrides:
                return True, self._norm_overrides[nk_full]
        nk = _norm_control_key(key)
        if nk in self._norm_overrides:
            return True, self._norm_overrides[nk]
        return False, None

    def _register(
        self,
        ctrl_type: str,
        name: str,
        default: Any,
        *,
        hint: str = "",
        **extra: Any,
    ) -> None:
        key = str(name)
        group_prefix = ": ".join(g for g in self._group_stack if g)
        full_key = f"{group_prefix}: {key}" if group_prefix else None
        has_override, override_val = self._lookup_override(key, full_key)
        if has_override:
            if ctrl_type == "combo" and "choices" in extra:
                val: Any = _resolve_combo_choice(override_val, extra["choices"], key)
            elif ctrl_type == "checkbox":
                val = bool(override_val)
            else:
                val = override_val
        else:
            val = default
        entry: dict[str, Any] = {"name": key, "type": ctrl_type, "default": default, "value": val}
        if group_prefix:
            entry["group"] = group_prefix
            entry["full_name"] = full_key
        if hint:
            entry["hint"] = str(hint)
        entry.update(extra)
        self._controls.append(entry)
        if full_key:
            self._values[full_key] = val
            if key not in self._values:
                self._values[key] = val
        else:
            self._values[key] = val

    def AddGroup(self, name: str = "") -> None:
        self._group_stack.append(str(name))

    def EndGroup(self) -> None:
        if self._group_stack:
            self._group_stack.pop()

    # Piano Roll (PascalCase) & VFX (camelCase) methods
    def AddInput(self, name: str, value: float = 0.0, hint: str = "") -> None:
        self._register("float", name, float(value), hint=hint)

    def AddInputKnob(
        self,
        name: str,
        value: float,
        min_val: float,
        max_val: float,
        hint: str = "",
    ) -> None:
        self._register("knob", name, float(value), hint=hint, min=float(min_val), max=float(max_val))

    def AddInputKnobInt(
        self,
        name: str,
        value: int,
        min_val: int,
        max_val: int,
        hint: str = "",
    ) -> None:
        self._register("knob_int", name, int(value), hint=hint, min=int(min_val), max=int(max_val))

    def AddInputCombo(
        self,
        name: str,
        value_list: Any,
        value: int | str = 0,
        hint: str = "",
    ) -> None:
        choices = (
            [s.strip() for s in value_list.split(",")]
            if isinstance(value_list, str)
            else [str(x) for x in value_list]
        )
        default_idx = _resolve_combo_choice(value, choices, str(name))
        self._register("combo", name, default_idx, hint=hint, choices=choices)

    def AddInputCheckbox(self, name: str, value: Any = 0, hint: str = "") -> None:
        self._register("checkbox", name, bool(value), hint=hint)

    def AddInputText(self, name: str, value: str = "", hint: str = "") -> None:
        self._register("text", name, str(value), hint=hint)

    def AddInputSurface(self, name: str, value: float = 0.0, hint: str = "") -> None:
        self._register("surface", name, float(value), hint=hint)

    def GetInputValue(self, name: str) -> Any:
        key = str(name)
        if key in self._values:
            return self._values[key]
        if key in self._overrides:
            return self._overrides[key]
        if ": " in key:
            leaf = key.rsplit(": ", 1)[-1]
            if leaf in self._values:
                return self._values[leaf]
        raise KeyError(f"Unknown ScriptDialog control {key!r}")

    # camelCase aliases used by Patcher VFX Script
    addGroup = AddGroup
    endGroup = EndGroup
    addInput = AddInput
    addInputKnob = AddInputKnob
    addInputKnobInt = AddInputKnobInt
    addInputCombo = AddInputCombo
    addInputCheckbox = AddInputCheckbox
    addInputText = AddInputText
    addInputSurface = AddInputSurface
    getInputValue = GetInputValue

    def snapshot_controls(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._controls)


class _MockPRNote:
    """Faithful mock of ``flpianoroll.Note``."""

    def __init__(self) -> None:
        self.number: int = 60
        self.time: int = 0
        self.length: int = 96
        self.group: int = 0
        self.pan: float = 0.5
        self.velocity: float = 0.8
        self.release: float = 0.5
        self.color: int = 0
        self.fcut: float = 0.5
        self.fres: float = 0.5
        self.pitchofs: int = 0
        self.slide: bool = False
        self.porta: bool = False
        self.muted: bool = False
        self.selected: bool = True
        self.repeats: int = 0

    def clone(self) -> _MockPRNote:
        dup = _MockPRNote()
        dup.number = self.number
        dup.time = self.time
        dup.length = self.length
        dup.group = self.group
        dup.pan = self.pan
        dup.velocity = self.velocity
        dup.release = self.release
        dup.color = self.color
        dup.fcut = self.fcut
        dup.fres = self.fres
        dup.pitchofs = self.pitchofs
        dup.slide = self.slide
        dup.porta = self.porta
        dup.muted = self.muted
        dup.selected = self.selected
        dup.repeats = self.repeats
        return dup

    def to_dict(self) -> dict[str, Any]:
        return {
            "midi": max(0, min(127, int(self.number))),
            "time": max(0, int(self.time)),
            "length": max(1, int(self.length)),
            "velocity": round(max(0.0, min(1.0, float(self.velocity))), 4),
            "pan": round(max(0.0, min(1.0, float(self.pan))), 4),
            "color": max(0, min(15, int(self.color))),
            "pitchofs": int(self.pitchofs),
            "slide": bool(self.slide),
            "porta": bool(self.porta),
            "muted": bool(self.muted),
            "selected": bool(self.selected),
        }


class _MockPRScore:
    """Faithful mock of ``flpianoroll.score``."""

    def __init__(self, *, ppq: int = 96, notes: list[_MockPRNote] | None = None) -> None:
        self.PPQ: int = int(ppq)
        self.tsnum: int = 4
        self.tsden: int = 4
        self._notes: list[_MockPRNote] = list(notes or [])

    @property
    def noteCount(self) -> int:  # noqa: N802
        return len(self._notes)

    @property
    def length(self) -> int:
        if not self._notes:
            return 0
        return max(int(n.time) + max(1, int(n.length)) for n in self._notes)

    def getNote(self, index: int) -> _MockPRNote:  # noqa: N802
        return self._notes[int(index)]

    def addNote(self, note: _MockPRNote) -> None:  # noqa: N802
        if len(self._notes) >= _MAX_SIM_NOTES:
            raise RuntimeError(f"Simulation note cap exceeded ({_MAX_SIM_NOTES})")
        self._notes.append(note)

    def deleteNote(self, index: int) -> None:  # noqa: N802
        del self._notes[int(index)]

    def clearNotes(self, all_notes: bool = False) -> None:  # noqa: N802
        if all_notes:
            self._notes.clear()
        else:
            self._notes.clear()

    clear = clearNotes


def _safe_builtins(allowed_modules: dict[str, Any]) -> dict[str, Any]:
    def _safe_import(
        name: str,
        globals_: Any = None,
        locals_: Any = None,
        fromlist: Any = (),
        level: int = 0,
    ) -> Any:
        if level != 0:
            raise ImportError("Relative imports are disabled in sandbox")
        if "." in name or name not in allowed_modules:
            raise ImportError(f"Module {name!r} is not allowed in FL script sandbox")
        if fromlist:
            for item in fromlist:
                if not isinstance(item, str) or item == "*" or item.startswith("_"):
                    raise ImportError(f"Import of {item!r} from {name!r} is disabled in sandbox")
        return allowed_modules[name]

    def _noop_print(*_args: Any, **_kwargs: Any) -> None:
        # Never write to stdout from simulated scripts.
        return None

    return {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "chr": chr,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "id": id,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "ord": ord,
        "pow": pow,
        "print": _noop_print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "RuntimeError": RuntimeError,
        "StopIteration": StopIteration,
        "ZeroDivisionError": ZeroDivisionError,
        "True": True,
        "False": False,
        "None": None,
    }


def _make_safe_math_module() -> types.ModuleType:
    """Return a clean ``math`` module copy containing only public numeric callables & constants."""
    mod = types.ModuleType("math")
    for name in dir(math):
        if name.startswith("_"):
            continue
        val = getattr(math, name)
        if callable(val) or isinstance(val, (int, float)):
            setattr(mod, name, val)
    return mod


class _SafeRandom:
    """Safe wrapper around stdlib PRNG without exposing raw ``random.Random`` globals."""

    def __init__(self, seed: Any = None) -> None:
        rng = _stdlib_random.Random(seed)
        self.seed = rng.seed
        self.random = rng.random
        self.uniform = rng.uniform
        self.randint = rng.randint
        self.randrange = rng.randrange
        self.choice = rng.choice
        self.choices = rng.choices
        self.sample = rng.sample
        self.shuffle = rng.shuffle
        self.gauss = rng.gauss
        self.triangular = rng.triangular
        self.getrandbits = rng.getrandbits


def _make_safe_random_module(seed: int = 12345) -> types.ModuleType:
    mod = types.ModuleType("random")
    rng = _SafeRandom(seed)
    mod.Random = _SafeRandom
    mod.seed = rng.seed
    mod.random = rng.random
    mod.uniform = rng.uniform
    mod.randint = rng.randint
    mod.randrange = rng.randrange
    mod.choice = rng.choice
    mod.choices = rng.choices
    mod.sample = rng.sample
    mod.shuffle = rng.shuffle
    mod.gauss = rng.gauss
    mod.triangular = rng.triangular
    mod.getrandbits = rng.getrandbits
    return mod


def _make_safe_time_module() -> types.ModuleType:
    mod = types.ModuleType("time")
    mod.time = _stdlib_time.time
    mod.monotonic = _stdlib_time.monotonic
    mod.perf_counter = _stdlib_time.perf_counter
    return mod


def _clean_worker_env() -> dict[str, str]:
    """Minimal environment for the isolated simulation subprocess (zero host secrets)."""
    allowed = ("SYSTEMROOT", "WINDIR", "COMSPEC", "LANG", "LC_ALL", "LC_CTYPE")
    env = {key: os.environ[key] for key in allowed if key in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _validate_sim_timeout(timeout_sec: float) -> float:
    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, (int, float))
        or not math.isfinite(float(timeout_sec))
        or not (0.1 <= float(timeout_sec) <= 30.0)
    ):
        raise ValueError(f"timeout_sec must be a finite number 0.1..30.0, got {timeout_sec!r}")
    return float(timeout_sec)


_SIM_WORKER_CODE = r'''
import copy
import inspect
import io
import json
import math
import random as _stdlib_random
import re
import sys
import time as _stdlib_time
import types

_REAL_STDOUT = sys.stdout
_REAL_STDIN = sys.stdin

_MAX_SIM_NOTES = 4096
_MAX_SIM_VOICES = 4096


def _norm_key(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _resolve_combo_choice(raw, choices, param_name):
    if not choices:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"Parameter {param_name!r} must be an integer, got {raw!r}")
        return int(raw)
    if isinstance(raw, bool):
        raise ValueError(f"Parameter {param_name!r} must be an integer or choice label, got {raw!r}")
    if isinstance(raw, int):
        return max(0, min(len(choices) - 1, raw))
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError(f"Parameter {param_name!r} choice label cannot be empty")
        low = text.lower()
        norm = re.sub(r"[^a-z0-9/]+", "", low)
        for idx, ch in enumerate(choices):
            if str(ch).strip().lower() == low:
                return idx
        if norm:
            for idx, ch in enumerate(choices):
                if re.sub(r"[^a-z0-9/]+", "", str(ch).strip().lower()) == norm:
                    return idx
        pref_hits = [
            idx for idx, ch in enumerate(choices)
            if str(ch).strip().lower().startswith(low)
            or (norm and re.sub(r"[^a-z0-9/]+", "", str(ch).strip().lower()).startswith(norm))
        ]
        if len(pref_hits) == 1:
            return pref_hits[0]
        sub_hits = [
            idx for idx, ch in enumerate(choices)
            if low in str(ch).strip().lower()
            or (norm and norm in re.sub(r"[^a-z0-9/]+", "", str(ch).strip().lower()))
        ]
        if len(sub_hits) == 1:
            return sub_hits[0]
        if text.isdigit():
            idx = int(text)
            if 0 <= idx < len(choices):
                return idx
        raise ValueError(f"Parameter {param_name!r} value {raw!r} did not match choices {choices}")
    raise ValueError(f"Parameter {param_name!r} must be an integer or choice label, got {raw!r}")


class _MockScriptDialog:
    def __init__(self, title="", description="", form_values=None):
        self.title = str(title)[:200]
        self.description = str(description)[:400]
        self._overrides = dict(form_values) if isinstance(form_values, dict) else {}
        self._norm_overrides = {_norm_key(k): v for k, v in self._overrides.items()}
        self._group_stack = []
        self._controls = []
        self._values = {}

    def _lookup_override(self, key, full_key):
        if full_key and full_key in self._overrides:
            return True, self._overrides[full_key]
        if key in self._overrides:
            return True, self._overrides[key]
        if full_key:
            nk_full = _norm_key(full_key)
            if nk_full in self._norm_overrides:
                return True, self._norm_overrides[nk_full]
        nk = _norm_key(key)
        if nk in self._norm_overrides:
            return True, self._norm_overrides[nk]
        return False, None

    def _register(self, ctrl_type, name, default, hint="", **extra):
        key = str(name)[:120]
        group_prefix = ": ".join(g for g in self._group_stack if g)
        full_key = f"{group_prefix}: {key}" if group_prefix else None
        has_override, override_val = self._lookup_override(key, full_key)
        if has_override:
            if ctrl_type == "combo" and "choices" in extra:
                val = _resolve_combo_choice(override_val, extra["choices"], key)
            elif ctrl_type == "checkbox":
                val = bool(override_val)
            else:
                val = override_val
        else:
            val = default
        entry = {"name": key, "type": ctrl_type, "default": default, "value": val}
        if group_prefix:
            entry["group"] = group_prefix
            entry["full_name"] = full_key
        if hint:
            entry["hint"] = str(hint)[:240]
        entry.update(extra)
        if len(self._controls) < 256:
            self._controls.append(entry)
        if full_key:
            self._values[full_key] = val
            if key not in self._values:
                self._values[key] = val
        else:
            self._values[key] = val

    def AddGroup(self, name=""):
        self._group_stack.append(str(name)[:120])

    def EndGroup(self):
        if self._group_stack:
            self._group_stack.pop()

    def AddInput(self, name, value=0.0, hint=""):
        self._register("float", name, float(value), hint=hint)

    def AddInputKnob(self, name, value, min_val, max_val, hint=""):
        self._register("knob", name, float(value), hint=hint, min=float(min_val), max=float(max_val))

    def AddInputKnobInt(self, name, value, min_val, max_val, hint=""):
        self._register("knob_int", name, int(value), hint=hint, min=int(min_val), max=int(max_val))

    def AddInputCombo(self, name, value_list, value=0, hint=""):
        choices = (
            [s.strip() for s in value_list.split(",")]
            if isinstance(value_list, str)
            else [str(x) for x in value_list]
        )
        default_idx = _resolve_combo_choice(value, choices, str(name))
        self._register("combo", name, default_idx, hint=hint, choices=choices)

    def AddInputCheckbox(self, name, value=0, hint=""):
        self._register("checkbox", name, bool(value), hint=hint)

    def AddInputText(self, name, value="", hint=""):
        self._register("text", name, str(value), hint=hint)

    def AddInputSurface(self, name, value=0.0, hint=""):
        self._register("surface", name, float(value), hint=hint)

    def GetInputValue(self, name):
        key = str(name)
        if key in self._values:
            return self._values[key]
        if key in self._overrides:
            return self._overrides[key]
        if ": " in key:
            leaf = key.rsplit(": ", 1)[-1]
            if leaf in self._values:
                return self._values[leaf]
        raise KeyError(f"Unknown ScriptDialog control {key!r}")

    addGroup = AddGroup
    endGroup = EndGroup
    addInput = AddInput
    addInputKnob = AddInputKnob
    addInputKnobInt = AddInputKnobInt
    addInputCombo = AddInputCombo
    addInputCheckbox = AddInputCheckbox
    addInputText = AddInputText
    addInputSurface = AddInputSurface
    getInputValue = GetInputValue

    def snapshot_controls(self):
        return copy.deepcopy(self._controls)


class _MockPRNote:
    def __init__(self):
        self.number = 60
        self.time = 0
        self.length = 96
        self.group = 0
        self.pan = 0.5
        self.velocity = 0.8
        self.release = 0.5
        self.color = 0
        self.fcut = 0.5
        self.fres = 0.5
        self.pitchofs = 0
        self.slide = False
        self.porta = False
        self.muted = False
        self.selected = True
        self.repeats = 0

    def clone(self):
        dup = _MockPRNote()
        dup.number = self.number
        dup.time = self.time
        dup.length = self.length
        dup.group = self.group
        dup.pan = self.pan
        dup.velocity = self.velocity
        dup.release = self.release
        dup.color = self.color
        dup.fcut = self.fcut
        dup.fres = self.fres
        dup.pitchofs = self.pitchofs
        dup.slide = self.slide
        dup.porta = self.porta
        dup.muted = self.muted
        dup.selected = self.selected
        dup.repeats = self.repeats
        return dup

    def to_dict(self):
        return {
            "midi": max(0, min(127, int(self.number))),
            "time": max(0, int(self.time)),
            "length": max(1, int(self.length)),
            "velocity": round(max(0.0, min(1.0, float(self.velocity))), 4),
            "pan": round(max(0.0, min(1.0, float(self.pan))), 4),
            "color": max(0, min(15, int(self.color))),
            "pitchofs": int(self.pitchofs),
            "slide": bool(self.slide),
            "porta": bool(self.porta),
            "muted": bool(self.muted),
            "selected": bool(self.selected),
        }


class _MockPRScore:
    def __init__(self, ppq=96, notes=None):
        self.PPQ = int(ppq)
        self.tsnum = 4
        self.tsden = 4
        self._notes = list(notes or [])

    @property
    def noteCount(self):
        return len(self._notes)

    @property
    def length(self):
        if not self._notes:
            return 0
        return max(int(n.time) + max(1, int(n.length)) for n in self._notes)

    def getNote(self, index):
        return self._notes[int(index)]

    def addNote(self, note):
        if len(self._notes) >= _MAX_SIM_NOTES:
            raise RuntimeError(f"Simulation note cap exceeded ({_MAX_SIM_NOTES})")
        self._notes.append(note)

    def deleteNote(self, index):
        del self._notes[int(index)]

    def clearNotes(self, all_notes=False):
        self._notes.clear()

    clear = clearNotes


class _SafeRandom:
    def __init__(self, seed=None):
        rng = _stdlib_random.Random(seed)
        self.seed = rng.seed
        self.random = rng.random
        self.uniform = rng.uniform
        self.randint = rng.randint
        self.randrange = rng.randrange
        self.choice = rng.choice
        self.choices = rng.choices
        self.sample = rng.sample
        self.shuffle = rng.shuffle
        self.gauss = rng.gauss
        self.triangular = rng.triangular
        self.getrandbits = rng.getrandbits


def _make_safe_math():
    mod = types.ModuleType("math")
    for name in dir(math):
        if name.startswith("_"):
            continue
        val = getattr(math, name)
        if callable(val) or isinstance(val, (int, float)):
            setattr(mod, name, val)
    return mod


def _make_safe_random(seed=12345):
    mod = types.ModuleType("random")
    rng = _SafeRandom(seed)
    mod.Random = _SafeRandom
    mod.seed = rng.seed
    mod.random = rng.random
    mod.uniform = rng.uniform
    mod.randint = rng.randint
    mod.randrange = rng.randrange
    mod.choice = rng.choice
    mod.choices = rng.choices
    mod.sample = rng.sample
    mod.shuffle = rng.shuffle
    mod.gauss = rng.gauss
    mod.triangular = rng.triangular
    mod.getrandbits = rng.getrandbits
    return mod


def _make_safe_time():
    mod = types.ModuleType("time")
    mod.time = _stdlib_time.time
    mod.monotonic = _stdlib_time.monotonic
    mod.perf_counter = _stdlib_time.perf_counter
    return mod


def _safe_builtins(allowed_modules):
    def _safe_import(name, globals_=None, locals_=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports are disabled in sandbox")
        if "." in name or name not in allowed_modules:
            raise ImportError(f"Module {name!r} is not allowed in FL script sandbox")
        if fromlist:
            for item in fromlist:
                if not isinstance(item, str) or item == "*" or item.startswith("_"):
                    raise ImportError(f"Import of {item!r} from {name!r} is disabled in sandbox")
        return allowed_modules[name]

    def _noop_print(*_args, **_kwargs):
        return None

    return {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "chr": chr,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "id": id,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "ord": ord,
        "pow": pow,
        "print": _noop_print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "IndexError": IndexError,
        "KeyError": KeyError,
        "RuntimeError": RuntimeError,
        "StopIteration": StopIteration,
        "ZeroDivisionError": ZeroDivisionError,
        "True": True,
        "False": False,
        "None": None,
    }


def _run_piano_roll(req):
    code = req["code"]
    ppq = int(req["ppq"])
    form_values = req.get("form_values")
    raw_notes = req["input_notes"]

    pr_notes = []
    for item in raw_notes:
        n = _MockPRNote()
        n.number = item["midi"]
        n.time = item["time"]
        n.length = item["length"]
        n.velocity = item["velocity"]
        n.pan = item["pan"]
        n.color = item["color"]
        n.slide = item["slide"]
        n.porta = item["porta"]
        n.muted = item["muted"]
        n.selected = item["selected"]
        pr_notes.append(n)

    score = _MockPRScore(ppq=ppq, notes=pr_notes)
    dialogs = []

    def _dialog_factory(title="", description=""):
        dlg = _MockScriptDialog(title, description, form_values=form_values)
        dialogs.append(dlg)
        return dlg

    flp_mod = types.ModuleType("flpianoroll")
    flp_mod.Note = _MockPRNote
    flp_mod.ScriptDialog = _dialog_factory
    flp_mod.score = score

    allowed_mods = {
        "math": _make_safe_math(),
        "random": _make_safe_random(),
        "time": _make_safe_time(),
        "flpianoroll": flp_mod,
    }
    env = {"__builtins__": _safe_builtins(allowed_mods)}

    try:
        compiled = compile(code, "<fl_piano_roll_script>", "exec")
        exec(compiled, env, env)

        form = None
        if callable(env.get("createDialog")):
            res_dlg = env["createDialog"]()
            if isinstance(res_dlg, _MockScriptDialog):
                form = res_dlg
        if form is None:
            form = dialogs[-1] if dialogs else _MockScriptDialog("Default", "", form_values=form_values)

        apply_fn = env["apply"]
        sig = inspect.signature(apply_fn)
        if len(sig.parameters) == 0:
            apply_fn()
        else:
            apply_fn(form)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "input_count": len(raw_notes),
            "output_count": score.noteCount,
            "output_notes": [],
            "dialog_controls": dialogs[-1].snapshot_controls() if dialogs else [],
        }

    output_notes = [score.getNote(i).to_dict() for i in range(score.noteCount)]
    output_notes.sort(key=lambda item: (item["time"], item["midi"]))
    return {
        "ok": True,
        "ppq": ppq,
        "input_count": len(raw_notes),
        "output_count": len(output_notes),
        "output_notes": output_notes,
        "dialog_controls": form.snapshot_controls(),
    }


def _run_vfx(req):
    code = req["code"]
    ticks = int(req["ticks"])
    form_values = req.get("form_values")
    raw_voices = req["trigger_voices"]

    emitted_log = []
    dialogs = []

    class _MockVfxContext:
        def __init__(self):
            self.ticks = 0
            self.PPQ = 96
            self.tempo = 128.0
            self.isPlaying = True
            self.form = _MockScriptDialog("VFX", "", form_values=form_values)
            self.voices = []

    ctx = _MockVfxContext()

    class _MockVoice:
        def __init__(self, incoming_voice=None):
            self.note = 60
            self.velocity = 0.8
            self.pan = 0.0
            self.finePitch = 0.0
            self.fcut = 0.0
            self.fres = 0.0
            self.color = 0
            self.length = 8
            self.output = 0
            self.parentVoice = incoming_voice
            self._triggered = False
            self._released = False
            if incoming_voice is not None:
                self.copyFrom(incoming_voice)

        def copyFrom(self, other):
            self.note = int(getattr(other, "note", 60))
            self.velocity = float(getattr(other, "velocity", 0.8))
            self.pan = float(getattr(other, "pan", 0.0))
            self.finePitch = float(getattr(other, "finePitch", 0.0))
            self.fcut = float(getattr(other, "fcut", 0.0))
            self.fres = float(getattr(other, "fres", 0.0))
            self.color = int(getattr(other, "color", 0))
            self.length = int(getattr(other, "length", 8))
            self.output = int(getattr(other, "output", 0))

        def trigger(self):
            if len(emitted_log) >= _MAX_SIM_VOICES:
                raise RuntimeError(f"Simulation voice cap exceeded ({_MAX_SIM_VOICES})")
            self._triggered = True
            self._released = False
            if self not in ctx.voices:
                ctx.voices.append(self)
            emitted_log.append({
                "tick": int(ctx.ticks),
                "note": max(0, min(127, int(self.note))),
                "velocity": round(max(0.0, min(1.0, float(self.velocity))), 4),
                "pan": round(max(-1.0, min(1.0, float(self.pan))), 4),
                "finePitch": round(float(self.finePitch), 4),
                "color": int(self.color),
                "length": max(1, int(self.length)),
                "output": int(self.output),
            })

        def release(self):
            self._released = True
            if self in ctx.voices:
                ctx.voices.remove(self)

    def _dialog_factory(title="", description=""):
        dlg = _MockScriptDialog(title, description, form_values=form_values)
        dialogs.append(dlg)
        return dlg

    controllers_reg = {}

    def _add_output_controller(name, default_value=0.0):
        cname = str(name)[:120]
        if isinstance(default_value, bool) or not isinstance(default_value, (int, float)):
            raise ValueError(f"Output controller {cname!r} default must be numeric, got {default_value!r}")
        dval = float(default_value)
        if not math.isfinite(dval):
            raise ValueError(f"Output controller {cname!r} default must be finite, got {default_value!r}")
        if cname not in controllers_reg:
            if len(controllers_reg) >= 128:
                raise RuntimeError("Output controller cap exceeded (128)")
            controllers_reg[cname] = {"default": dval, "by_tick": {}, "set_calls": 0}

    def _set_output_controller(name, value):
        cname = str(name)[:120]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Output controller {cname!r} value must be numeric, got {value!r}")
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Output controller {cname!r} value must be finite, got {value!r}")
        if cname not in controllers_reg:
            if len(controllers_reg) >= 128:
                raise RuntimeError("Output controller cap exceeded (128)")
            controllers_reg[cname] = {"default": 0.0, "by_tick": {}, "set_calls": 0}
        rec = controllers_reg[cname]
        rec["by_tick"][int(ctx.ticks)] = val
        rec["set_calls"] += 1

    def _summarize_controllers():
        out = {}
        for cname, rec in controllers_reg.items():
            by_tick = rec["by_tick"]
            last_v = rec["default"]
            series = []
            for t_i in range(ticks):
                if t_i in by_tick:
                    last_v = by_tick[t_i]
                series.append(last_v)
            if len(series) <= 512:
                preview = [round(v, 4) for v in series]
            else:
                step = (len(series) - 1) / 255.0
                preview = [round(series[int(round(i * step))], 4) for i in range(256)]
            if series:
                duty = sum(1 for v in series if v >= 0.5) / float(len(series))
                lo_v = min(series)
                hi_v = max(series)
            else:
                duty = 1.0 if rec["default"] >= 0.5 else 0.0
                lo_v = rec["default"]
                hi_v = rec["default"]
            out[cname] = {
                "default": round(rec["default"], 6),
                "min": round(lo_v, 6),
                "max": round(hi_v, 6),
                "samples_count": int(rec["set_calls"]),
                "duty_cycle": round(duty, 4),
                "waveform_preview": preview,
            }
        return out

    ctx.addOutputController = _add_output_controller
    ctx.setOutputController = _set_output_controller

    vfx_mod = types.ModuleType("vfx")
    vfx_mod.Voice = _MockVoice
    vfx_mod.ScriptDialog = _dialog_factory
    vfx_mod.context = ctx
    vfx_mod.addOutputController = _add_output_controller
    vfx_mod.setOutputController = _set_output_controller

    allowed_mods = {
        "math": _make_safe_math(),
        "random": _make_safe_random(),
        "time": _make_safe_time(),
        "vfx": vfx_mod,
        "flfx": vfx_mod,
        "flvfx": vfx_mod,
    }
    env = {"__builtins__": _safe_builtins(allowed_mods)}

    incoming_objects = []
    normalized_inputs = []
    for raw in raw_voices:
        v = _MockVoice()
        v.note = raw["note"]
        v.velocity = raw["velocity"]
        v.pan = raw["pan"]
        v.finePitch = raw["finePitch"]
        v.color = raw["color"]
        v.length = raw["length"]
        start_tick = raw["tick"]
        end_tick = start_tick + v.length
        incoming_objects.append((v, start_tick, end_tick))
        normalized_inputs.append({
            "tick": start_tick,
            "note": v.note,
            "velocity": round(v.velocity, 4),
            "pan": round(v.pan, 4),
            "length": v.length,
        })

    try:
        compiled = compile(code, "<fl_vfx_script>", "exec")
        exec(compiled, env, env)

        if callable(env.get("createDialog")):
            res_dlg = env["createDialog"]()
            if isinstance(res_dlg, _MockScriptDialog):
                ctx.form = res_dlg
        elif dialogs:
            ctx.form = dialogs[-1]

        on_trigger = env.get("onTriggerVoice")
        on_release = env.get("onReleaseVoice")
        on_tick = env.get("onTick")

        for current_tick in range(ticks):
            ctx.ticks = current_tick
            if callable(on_trigger):
                for voice_obj, st_tick, _end_tick in incoming_objects:
                    if st_tick == current_tick:
                        on_trigger(voice_obj)
            if callable(on_tick):
                on_tick()
            if callable(on_release):
                for voice_obj, _st_tick, end_tick in incoming_objects:
                    if end_tick == current_tick:
                        on_release(voice_obj)

        if callable(on_release):
            ctx.ticks = ticks
            for voice_obj, _st_tick, end_tick in incoming_objects:
                if end_tick >= ticks:
                    on_release(voice_obj)
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "input_voices": normalized_inputs,
            "emitted_voices": emitted_log,
            "emitted_count": len(emitted_log),
            "dialog_controls": ctx.form.snapshot_controls(),
            "controllers": _summarize_controllers(),
        }

    return {
        "ok": True,
        "ticks": ticks,
        "input_voices": normalized_inputs,
        "emitted_voices": emitted_log,
        "emitted_count": len(emitted_log),
        "dialog_controls": ctx.form.snapshot_controls(),
        "controllers": _summarize_controllers(),
    }


def _main():
    req = json.loads(_REAL_STDIN.read())
    sys.stdout = io.StringIO()
    if req.get("mode") == "piano_roll":
        res = _run_piano_roll(req)
    elif req.get("mode") == "vfx":
        res = _run_vfx(req)
    else:
        res = {"ok": False, "error": f"Unknown simulation mode: {req.get('mode')!r}"}
    _REAL_STDOUT.write(json.dumps(res, ensure_ascii=False))
    _REAL_STDOUT.flush()


_main()
'''


def _run_isolated_simulation(payload: dict[str, Any], *, timeout_sec: float) -> dict[str, Any]:
    """Execute a validated script simulation inside an isolated ``python -I`` subprocess."""
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _SIM_WORKER_CODE],
        input=encoded,
        capture_output=True,
        env=_clean_worker_env(),
        timeout=timeout_sec,
        check=False,
    )
    if len(proc.stdout) > _MAX_WORKER_STDOUT_BYTES:
        raise RuntimeError("Simulation worker output exceeded size limit")
    if proc.returncode != 0:
        stderr_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Simulation worker exited with code {proc.returncode}: {stderr_msg[:300]}")
    try:
        parsed = json.loads(proc.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"Simulation worker returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("Simulation worker returned non-dict payload")
    return parsed


def _default_pr_notes(ppq: int) -> list[dict[str, Any]]:
    return [
        {"midi": 60, "time": 0, "length": ppq, "velocity": 0.82},
        {"midi": 63, "time": 0, "length": ppq, "velocity": 0.78},
        {"midi": 67, "time": 0, "length": ppq, "velocity": 0.80},
        {"midi": 70, "time": 0, "length": ppq, "velocity": 0.76},
        {"midi": 65, "time": ppq * 2, "length": ppq, "velocity": 0.85},
    ]


def simulate_piano_roll_script(
    code: str,
    *,
    input_notes: list[dict[str, Any]] | None = None,
    form_values: dict[str, Any] | None = None,
    ppq: int = 96,
    timeout_sec: float = _SIM_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run an AST-validated Piano Roll script offline in an isolated subprocess."""
    validation = validate_fl_script(code, kind="piano_roll")
    if not validation["ok"]:
        return {
            "ok": False,
            "error": "; ".join(validation["errors"]),
            "validation": validation,
            "input_count": 0,
            "output_count": 0,
            "output_notes": [],
            "dialog_controls": [],
        }

    if isinstance(ppq, bool) or not isinstance(ppq, int) or not (24 <= ppq <= 960):
        raise ValueError(f"ppq must be an integer 24..960, got {ppq!r}")
    if form_values is not None and not isinstance(form_values, dict):
        raise ValueError("form_values must be a dict or None")
    timeout = _validate_sim_timeout(timeout_sec)

    raw_notes = _default_pr_notes(ppq) if input_notes is None else list(input_notes)
    if len(raw_notes) > _MAX_SIM_NOTES:
        raise ValueError(f"input_notes exceeds maximum allowed count ({_MAX_SIM_NOTES})")

    normalized_notes: list[dict[str, Any]] = []
    for item in raw_notes:
        if not isinstance(item, dict):
            raise ValueError("Each input note must be a dict")
        normalized_notes.append({
            "midi": max(0, min(127, int(item.get("midi", item.get("number", 60))))),
            "time": max(0, int(item.get("time", 0))),
            "length": max(1, int(item.get("length", ppq))),
            "velocity": max(0.0, min(1.0, float(item.get("velocity", 0.8)))),
            "pan": max(0.0, min(1.0, float(item.get("pan", 0.5)))),
            "color": max(0, min(15, int(item.get("color", 0)))),
            "slide": bool(item.get("slide", False)),
            "porta": bool(item.get("porta", False)),
            "muted": bool(item.get("muted", False)),
            "selected": bool(item.get("selected", True)),
        })

    try:
        return _run_isolated_simulation(
            {
                "mode": "piano_roll",
                "code": code,
                "ppq": ppq,
                "input_notes": normalized_notes,
                "form_values": form_values,
            },
            timeout_sec=timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"Simulation timed out after {timeout:.1f}s (infinite loop or excessive computation).",
            "timed_out": True,
            "input_count": len(normalized_notes),
            "output_count": 0,
            "output_notes": [],
            "dialog_controls": [],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "input_count": len(normalized_notes),
            "output_count": 0,
            "output_notes": [],
            "dialog_controls": [],
        }


def _default_vfx_voices(ticks: int = 16) -> list[dict[str, Any]]:
    hold = max(24, int(ticks) - 4)
    return [
        {"note": 60, "velocity": 0.85, "pan": 0.0, "finePitch": 0.0, "length": hold},
        {"note": 63, "velocity": 0.80, "pan": 0.0, "finePitch": 0.0, "length": hold},
        {"note": 67, "velocity": 0.78, "pan": 0.0, "finePitch": 0.0, "length": hold},
    ]


def simulate_vfx_script(
    code: str,
    *,
    trigger_voices: list[dict[str, Any]] | None = None,
    form_values: dict[str, Any] | None = None,
    ticks: int = 16,
    timeout_sec: float = _SIM_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run an AST-validated Patcher VFX script offline in an isolated subprocess."""
    validation = validate_fl_script(code, kind="vfx")
    if not validation["ok"]:
        return {
            "ok": False,
            "error": "; ".join(validation["errors"]),
            "validation": validation,
            "input_voices": [],
            "emitted_voices": [],
            "emitted_count": 0,
            "dialog_controls": [],
            "controllers": {},
        }

    if isinstance(ticks, bool) or not isinstance(ticks, int) or not (1 <= ticks <= 2048):
        raise ValueError(f"ticks must be an integer 1..2048, got {ticks!r}")
    if form_values is not None and not isinstance(form_values, dict):
        raise ValueError("form_values must be a dict or None")
    timeout = _validate_sim_timeout(timeout_sec)

    raw_voices = _default_vfx_voices(ticks) if trigger_voices is None else list(trigger_voices)
    if len(raw_voices) > _MAX_SIM_VOICES:
        raise ValueError(f"trigger_voices exceeds maximum allowed count ({_MAX_SIM_VOICES})")

    default_hold = max(24, ticks - 4)
    normalized_voices: list[dict[str, Any]] = []
    normalized_inputs: list[dict[str, Any]] = []
    for raw in raw_voices:
        if not isinstance(raw, dict):
            raise ValueError("Each trigger voice must be a dict")
        note_num = max(0, min(127, int(raw.get("note", raw.get("midi", 60)))))
        vel = max(0.0, min(1.0, float(raw.get("velocity", 0.8))))
        pan = max(-1.0, min(1.0, float(raw.get("pan", 0.0))))
        fine_pitch = float(raw.get("finePitch", 0.0))
        color = int(raw.get("color", 0))
        length = max(1, int(raw.get("length", default_hold)))
        start_tick = max(0, int(raw.get("tick", 0)))
        normalized_voices.append({
            "tick": start_tick,
            "note": note_num,
            "velocity": vel,
            "pan": pan,
            "finePitch": fine_pitch,
            "color": color,
            "length": length,
        })
        normalized_inputs.append({
            "tick": start_tick,
            "note": note_num,
            "velocity": round(vel, 4),
            "pan": round(pan, 4),
            "length": length,
        })

    try:
        return _run_isolated_simulation(
            {
                "mode": "vfx",
                "code": code,
                "ticks": ticks,
                "trigger_voices": normalized_voices,
                "form_values": form_values,
            },
            timeout_sec=timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"Simulation timed out after {timeout:.1f}s (infinite loop or excessive computation).",
            "timed_out": True,
            "input_voices": normalized_inputs,
            "emitted_voices": [],
            "emitted_count": 0,
            "dialog_controls": [],
            "controllers": {},
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "input_voices": normalized_inputs,
            "emitted_voices": [],
            "emitted_count": 0,
            "dialog_controls": [],
            "controllers": {},
        }


# ---------------------------------------------------------------------------
# Safe Script Installation & Inventory
# ---------------------------------------------------------------------------

def default_scripts_dir(kind: ScriptKind) -> Path:
    """Resolve FL Studio's default user folder for Piano Roll or Patcher VFX scripts."""
    norm_kind = _validate_kind(kind)
    if norm_kind == "piano_roll":
        return paths.user_data_dir() / "FL Studio" / "Settings" / "Piano roll scripts"
    return paths.user_data_dir() / "FL Studio" / "Presets" / "Plugin presets" / "Effects" / "VFX Script"


def _sanitize_script_filename(name: str) -> str:
    """Validate and normalize a script filename, preventing traversal and protected overwrites."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Script name must be a non-empty string")
    raw = name.strip()
    if any(ch in raw for ch in ("/", "\\", "\x00", ":")) or ".." in raw:
        raise ValueError(f"Script name must not contain path separators or traversal sequences: {name!r}")
    if any(ord(c) < 0x20 for c in raw):
        raise ValueError(f"Script name contains invalid control characters: {name!r}")
    if not _SAFE_NAME_RE.fullmatch(raw):
        raise ValueError(
            f"Script name {name!r} contains unsupported characters; "
            "use letters, digits, spaces, underscores, hyphens, or dots."
        )

    stem = raw
    for ext in (".pyscript", ".py"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    stem = stem.strip(" .")
    if not stem or ".." in stem:
        raise ValueError(f"Script name has an empty or invalid stem: {name!r}")
    if stem.split(".", 1)[0].casefold() in _WIN_RESERVED_STEMS:
        raise ValueError(f"Script name {name!r} conflicts with a reserved OS device name.")

    filename = f"{stem}.pyscript"
    if filename.casefold() in _PROTECTED_FILENAMES:
        raise ValueError(
            f"Refusing to overwrite protected built-in fLMCP script {filename!r}."
        )
    return filename


def _resolve_confined_target(
    filename: str,
    kind: ScriptKind,
    target_dir: str | Path | None,
) -> tuple[Path, Path]:
    base_raw = Path(target_dir) if target_dir is not None else default_scripts_dir(kind)
    guarded_dir = path_guard.guard_path(base_raw, mode="write", purpose="script directory", allow_missing=True)
    base_norm = os.path.normpath(str(guarded_dir))
    candidate = os.path.normpath(os.path.join(base_norm, filename))
    prefix = base_norm if base_norm.endswith(os.sep) else base_norm + os.sep
    if not candidate.startswith(prefix):
        raise ValueError(f"Target script path escapes directory {base_norm!r}")
    guarded_dest = path_guard.guard_path(candidate, mode="write", purpose="FL script", allow_missing=True)
    dest_norm = os.path.normpath(str(guarded_dest))
    if not dest_norm.startswith(prefix):
        raise ValueError(f"Resolved script path escapes directory {base_norm!r}")
    return guarded_dir, guarded_dest


def install_fl_script(
    code: str,
    *,
    name: str,
    kind: ScriptKind = "piano_roll",
    target_dir: str | Path | None = None,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Validate and safely install a VFX or Piano Roll ``.pyscript`` into FL Studio."""
    norm_kind = _validate_kind(kind)
    filename = _sanitize_script_filename(name)
    validation = validate_fl_script(code, kind=norm_kind)
    if not validation["ok"]:
        return {
            "ok": False,
            "installed": False,
            "dry_run": bool(dry_run),
            "kind": norm_kind,
            "filename": filename,
            "error": "Refused to install script that failed AST sandbox validation: "
            + "; ".join(validation["errors"]),
            "validation": validation,
        }

    guarded_dir, guarded_dest = _resolve_confined_target(filename, norm_kind, target_dir)
    already_exists = guarded_dest.exists()
    if already_exists and not overwrite:
        if not dry_run:
            raise ValueError(
                f"Script already exists at {guarded_dest}; pass overwrite=True to replace it."
            )
        return {
            "ok": False,
            "installed": False,
            "dry_run": True,
            "kind": norm_kind,
            "filename": filename,
            "path": str(guarded_dest),
            "exists": True,
            "error": f"Script already exists at {guarded_dest}; pass overwrite=True to replace it.",
            "validation": validation,
        }

    if dry_run:
        return {
            "ok": True,
            "installed": False,
            "dry_run": True,
            "kind": norm_kind,
            "filename": filename,
            "path": str(guarded_dest),
            "exists": already_exists,
            "bytes": len(code.encode("utf-8")),
            "validation": validation,
        }

    guarded_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-script-", suffix=".pyscript", dir=str(guarded_dir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(code)
        os.replace(tmp_name, guarded_dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            log.debug("Could not unlink temporary script %s", tmp_name, exc_info=True)
        raise

    return {
        "ok": True,
        "installed": True,
        "dry_run": False,
        "kind": norm_kind,
        "filename": filename,
        "path": str(guarded_dest),
        "overwritten": already_exists,
        "bytes": len(code.encode("utf-8")),
        "validation": validation,
    }


def list_installed_fl_scripts(
    kind: str | None = None,
    target_dir: str | Path | None = None,
) -> dict[str, Any]:
    """List installed FL Studio Piano Roll and/or Patcher VFX scripts."""
    kinds_to_scan: tuple[ScriptKind, ...]
    if kind is not None:
        kinds_to_scan = (_validate_kind(kind),)
    else:
        kinds_to_scan = ("piano_roll", "vfx")

    directories: dict[str, str] = {}
    scripts: list[dict[str, Any]] = []
    seen_dirs: set[str] = set()
    seen_paths: set[str] = set()
    for k in kinds_to_scan:
        raw_dir = Path(target_dir) if target_dir is not None else default_scripts_dir(k)
        guarded_dir = path_guard.guard_path(raw_dir, mode="read", purpose="script directory", allow_missing=True)
        directories[k] = str(guarded_dir)
        dir_key = os.path.normcase(os.path.normpath(str(guarded_dir)))
        if dir_key in seen_dirs:
            continue
        seen_dirs.add(dir_key)
        if not guarded_dir.is_dir():
            continue
        for entry in sorted(guarded_dir.iterdir(), key=lambda p: p.name.casefold()):
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in (".pyscript", ".py"):
                continue
            entry_key = os.path.normcase(os.path.normpath(str(entry)))
            if entry_key in seen_paths:
                continue
            seen_paths.add(entry_key)
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            scripts.append({
                "name": entry.name,
                "kind": k,
                "path": str(entry),
                "size_bytes": size,
                "built_in_bridge": entry.name.casefold() in _PROTECTED_FILENAMES,
            })

    return {
        "ok": True,
        "count": len(scripts),
        "directories": directories,
        "scripts": scripts,
    }


__all__ = [
    "ALLOWED_IMPORTS",
    "FORBIDDEN_CALLS",
    "FORBIDDEN_DUNDERS",
    "FORBIDDEN_IMPORTS",
    "FORBIDDEN_NAMES",
    "VALID_KINDS",
    "default_scripts_dir",
    "generate_fl_script",
    "install_fl_script",
    "list_installed_fl_scripts",
    "list_script_templates",
    "simulate_piano_roll_script",
    "simulate_vfx_script",
    "validate_fl_script",
]
