"""The drum & bass sound engine: every sound is synthesised, no samples are used.

`render(kind, **params)` returns stereo float audio peaking at -1 dBFS. The parameters, their
ranges and their meaning are in `VOICES`, which also documents the `dnb_sound` tool.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..audio_synth import note_to_hz
from . import formants
from .dsp import (
    GRID,
    SHAPE_NAMES,
    SR,
    Contour,
    bell,
    curve,
    db,
    fade,
    harmonics,
    high_cut,
    impose,
    low_cut,
    mono_below,
    moving,
    noise,
    np,
    peak_to,
    phase_of,
    samples,
    seconds_axis,
    shape,
    shelf,
    signal,
    stereo,
    width,
)

PEAK_DB = -1.0


@dataclass(frozen=True)
class Param:
    """One control of a voice: a number with a range, a note, a choice or free text."""

    default: Any
    doc: str
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()

    def describe(self) -> str:
        """`how slowly the pitch falls (0.2..2, default 1)`"""
        allowed = " | ".join(self.choices) if self.choices else f"{self.lo:g}..{self.hi:g}" if self.lo is not None and self.hi is not None else ""
        default = "" if self.default is None else f"default {self.default:g}" if isinstance(self.default, float) else f"default {self.default}"
        limits = ", ".join(filter(None, (allowed, default)))
        return f"{self.doc} ({limits})" if limits else self.doc

    def check(self, name: str, value: Any) -> Any:
        if self.choices:
            if value not in self.choices:
                raise ValueError(f"{name} must be one of {', '.join(self.choices)}, got {value!r}")
            return value
        if self.lo is None or self.hi is None:
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not self.lo <= value <= self.hi:
            raise ValueError(f"{name} must be a number {self.lo:g}..{self.hi:g}, got {value!r}")
        return float(value)


@dataclass(frozen=True)
class Voice:
    render: Callable[..., Any]
    doc: str
    params: Mapping[str, Param]
    pitched: bool = False


def _hz(note: Any) -> float:
    return note_to_hz(note)


def _notes(notes: Sequence[Any] | str, voice: str) -> list[Any]:
    out = notes.replace(",", " ").split() if isinstance(notes, str) else list(notes)
    if not out:
        raise ValueError(f"{voice} needs at least one note")
    return out


def _slide(notes: Sequence[Any], span: float, glide: float, t: Any) -> Any:
    """Pitch in Hz of a voice that moves through `notes` in equal steps over `span` seconds."""
    slot = span / len(notes)
    points: list[tuple[float, float]] = []
    for i, note in enumerate(notes):
        points += [(i * slot + (glide * slot if i else 0.0), _hz(note)), ((i + 1) * slot, _hz(note))]
    return curve(points, t, log=True)


def _room(x: Any, seconds: float, *, damp_hz: float = 5000.0, wet_db: float = -12.0, seed: int = 5,
          low_hz: float = 180.0) -> Any:
    """Add a dense stereo reverb tail (synthetic impulse response)."""
    tail = Contour.of(
        [100.0, 400.0, 1500.0, 5000.0, 14000.0],
        [(0.0, [-6.0, 0.0, 0.0, -3.0, -10.0]), (seconds, [-50.0, -60.0, -60.0, -75.0, -90.0])],
    )
    ir = noise(seconds, tail, seed=seed, spread=1.0)
    ir = high_cut(low_cut(ir, low_hz), damp_hz, 1)
    ir *= 1.0 / math.sqrt(float((ir[:, 0] ** 2).sum()) + 1e-12)
    dry = np.pad(stereo(x), ((0, len(ir)), (0, 0)))
    wet = signal.fftconvolve(dry, ir, axes=0)[: len(dry)]
    return dry + wet * db(wet_db)


# --- drums -------------------------------------------------------------------------------------


# Bands of the drum noise. The tables below are how loud each band is over time in a tight, punchy hit.
_WIDE = [330.0, 640.0, 1100.0, 1900.0, 3200.0, 5400.0, 9200.0, 15000.0]
# How far the kick has fallen from its punch to its tone (log pitch), over its length.
_KICK_FALL = ((0.0, 1.0), (0.08, 0.97), (0.17, 0.83), (0.23, 0.725), (0.33, 0.57), (0.45, 0.425), (0.54, 0.32),
              (0.69, 0.22), (0.84, 0.13), (1.0, 0.0), (2.0, -0.1))

_KICK_SNAP = Contour.of(_WIDE, [
    (0.0, [-38.0, -24.0, -20.0, -22.0, -15.0, -26.0, -24.0, -33.0]),
    (0.004, [-34.0, -29.0, -22.0, -27.0, -30.0, -34.0, -31.0, -43.0]),
    (0.009, [-46.0, -25.0, -31.0, -34.0, -45.0, -39.0, -40.0, -43.0]),
    (0.015, [-38.0, -40.0, -36.0, -43.0, -50.0, -46.0, -45.0, -52.0]),
    (0.024, [-32.0, -50.0, -40.0, -50.0, -44.0, -36.0, -36.0, -43.0]),
    (0.035, [-43.0, -70.0, -53.0, -45.0, -51.0, -42.0, -42.0, -48.0]),
    (0.053, [-90.0] * 8)])
_KICK_TRAIL = Contour.of(_WIDE, [
    (0.038, [-90.0] * 8),
    (0.046, [-39.0, -53.0, -55.0, -53.0, -42.0, -44.0, -40.0, -46.0]),
    (0.058, [-34.0, -28.0, -34.0, -29.0, -24.0, -27.0, -26.0, -27.0]),
    (0.07, [-20.0, -48.0, -34.0, -36.0, -33.0, -25.0, -25.0, -28.0]),
    (0.085, [-29.0, -31.0, -36.0, -30.0, -31.0, -24.0, -22.0, -30.0]),
    (0.1, [-33.0, -41.0, -41.0, -41.0, -36.0, -31.0, -28.0, -34.0]),
    (0.12, [-38.0, -50.0, -47.0, -44.0, -36.0, -32.0, -29.0, -36.0]),
    (0.142, [-47.0, -51.0, -50.0, -45.0, -36.0, -34.0, -31.0, -39.0]),
    (0.162, [-46.0, -47.0, -51.0, -46.0, -37.0, -31.0, -30.0, -33.0]),
    (0.19, [-90.0] * 8)])


def _kick(punch_hz: float, tone_hz: float, length_ms: float, sweep: float, click: float, trail: float,
          drive_db: float) -> Any:
    hold = length_ms / 1000.0
    end = max(hold * 1.12, 0.046 + 0.95 * hold if trail else 0.0)
    t = seconds_axis(end + 0.02)
    fall = np.interp(t / (hold * sweep), *zip(*_KICK_FALL, strict=True))
    freq = tone_hz * (punch_hz / tone_hz) ** fall
    freq *= curve([(0.0, 4.2), (0.0018, 4.0), (0.0027, 2.7), (0.0045, 1.75), (0.007, 1.08), (0.01, 1.0)], t, log=True)
    amp = curve([(0.0, 0.0), (0.001, 0.12), (0.0035, 0.75), (0.006, 1.0), (0.48 * hold, 1.0), (0.58 * hold, 0.68),
                 (0.72 * hold, 0.62), (0.85 * hold, 0.4), (hold, 0.16), (1.12 * hold, 0.0)], t)
    body = np.sin(phase_of(freq)) * amp
    level = db(12.0 * (click - 0.5) + 8.0) if click else 0.0
    snap = noise(len(t) / SR, _KICK_SNAP, seed=3, spread=0.6) * level
    if trail:
        rattle = noise(len(t) / SR, _late(_KICK_TRAIL, 0.046, hold / 0.13), seed=17, spread=0.6)
        snap = snap + rattle * db(16.0 * (trail - 0.5))
    # Clipped as a whole: the level stays flat and the punch sits in the harmonics, not in a peak.
    return shape(stereo(body) + snap, drive_db, "hard") * _tail(t, end)


def _tail(t: Any, end: float) -> Any:
    return np.clip((end + 0.018 - t) / 0.018, 0.0, 1.0)[:, None]


def _tom(tone_hz: float, length_ms: float, drive_db: float) -> Any:
    return _kick(tone_hz * 3.2, tone_hz, length_ms, 0.8, 0.35, 0.0, drive_db)


_SNARE_SNAP = Contour.of(_WIDE, [
    (0.0, [-18.0, -12.0, -2.0, -1.0, -2.0, 1.0, -24.0, -12.0]),
    (0.004, [-4.0, -3.0, -6.0, -12.0, -15.0, -24.0, -34.0, -30.0]),
    (0.009, [-9.0, -9.0, -28.0, -38.0, -52.0, -36.0, -22.0, -23.0]),
    (0.027, [-90.0] * 8)])
_SNARE_WIRES = Contour.of(_WIDE, [
    (0.007, [-90.0] * 8),
    (0.015, [-44.0, -21.0, -36.0, -65.0, -50.0, -19.0, -18.0, -17.0]),
    (0.024, [-29.0, -23.0, -65.0, -65.0, -30.0, -31.0, -27.0, -24.0]),
    (0.035, [-21.0, -48.0, -25.0, -23.0, -19.0, -19.0, -16.0, -18.0]),
    (0.046, [-27.0, -42.0, -33.0, -19.0, -22.0, -25.0, -19.0, -20.0]),
    (0.058, [-27.0, -34.0, -31.0, -31.0, -24.0, -22.0, -22.0, -21.0]),
    (0.07, [-25.0, -52.0, -30.0, -34.0, -29.0, -26.0, -23.0, -23.0]),
    (0.085, [-34.0, -36.0, -35.0, -35.0, -32.0, -27.0, -25.0, -25.0]),
    (0.1, [-35.0, -45.0, -36.0, -42.0, -32.0, -29.0, -30.0, -27.0]),
    (0.12, [-36.0, -47.0, -44.0, -39.0, -37.0, -33.0, -32.0, -34.0]),
    (0.142, [-41.0, -55.0, -47.0, -45.0, -36.0, -36.0, -33.0, -41.0]),
    (0.162, [-52.0, -54.0, -58.0, -51.0, -43.0, -34.0, -33.0, -39.0]),
    (0.19, [-90.0] * 8)])


def _late(contour: Contour, start: float, factor: float) -> Contour:
    """The contour with everything after `start` seconds stretched by `factor`: the hit stays, the tail grows."""
    after = np.maximum(contour.times - start, 0.0)
    return Contour(np.minimum(contour.times, start) + after * factor, contour.freqs, contour.level_db)


def _snare(tone_hz: float, ping_hz: float, body: float, crack: float, noise_amount: float, length_ms: float,
           stereo_width: float, drive_db: float) -> Any:
    hold = length_ms / 1000.0
    t = seconds_axis(hold + 0.06)
    freq = curve([(0.0, tone_hz * 4.2), (0.0025, tone_hz * 3.6), (0.0045, tone_hz * 2.0), (0.0075, tone_hz * 1.18),
                  (0.011, tone_hz * 1.01), (0.04, tone_hz), (1.0, tone_hz)], t, log=True)
    tone_env = curve([(0.0, 0.0), (0.0018, 0.35), (0.0035, 1.0), (0.028, 0.95), (0.036, 0.55), (0.047, 0.24),
                      (0.062, 0.07), (0.1, 0.0)], t)
    ping_env = curve([(0.0, 0.0), (0.006, 0.3), (0.011, 1.0), (0.024, 0.8), (0.036, 0.2), (0.06, 0.0)], t)
    tone = np.sin(phase_of(freq)) * tone_env + 0.4 * np.sin(phase_of(np.full(len(t), ping_hz))) * ping_env
    snap = noise(len(t) / SR, _SNARE_SNAP, seed=11, spread=0.3)
    wires = noise(len(t) / SR, _late(_SNARE_WIRES, 0.066, hold / 0.17), seed=23, spread=stereo_width * 1.6)
    out = stereo(tone * db(12.0 * (body - 0.5) + 2.5)) + snap * db(16.0 * (crack - 0.5) + 3.0) \
        + wires * db(16.0 * (noise_amount - 0.5) + 6.0)
    return shape(out, drive_db, "hard")


_TOP_LIFT = [0.0, 0.0, 1.0, 2.0, 4.0, 6.0, 9.0, 12.0]
_TOP_HISS = Contour.of(_WIDE, [
    (0.0, [-57.0, -48.0, -49.0, -42.0, -42.0, -28.0, -24.0, -28.0]),
    (0.004, [-51.0, -33.0, -35.0, -28.0, -33.0, -22.0, -21.0, -25.0]),
    (0.009, [-46.0, -19.0, -35.0, -31.0, -25.0, -26.0, -23.0, -25.0]),
    (0.015, [-39.0, -29.0, -34.0, -30.0, -26.0, -24.0, -23.0, -25.0]),
    (0.024, [-35.0, -32.0, -27.0, -32.0, -28.0, -21.0, -24.0, -26.0]),
    (0.035, [-39.0, -39.0, -37.0, -27.0, -30.0, -23.0, -25.0, -27.0]),
    (0.046, [-38.0, -31.0, -38.0, -20.0, -23.0, -26.0, -28.0, -32.0]),
    (0.058, [-43.0, -43.0, -33.0, -29.0, -28.0, -28.0, -32.0, -38.0]),
    (0.07, [-48.0, -46.0, -37.0, -40.0, -31.0, -37.0, -35.0, -45.0]),
    (0.085, [-50.0, -34.0, -45.0, -38.0, -39.0, -38.0, -38.0, -46.0]),
    (0.1, [-51.0, -41.0, -46.0, -46.0, -46.0, -42.0, -38.0, -48.0]),
    (0.12, [-60.0, -50.0, -55.0, -55.0, -47.0, -45.0, -41.0, -50.0]),
    (0.142, [-63.0, -56.0, -59.0, -61.0, -50.0, -47.0, -43.0, -54.0]),
    (0.162, [-67.0, -58.0, -60.0, -66.0, -50.0, -47.0, -44.0, -52.0]),
    (0.19, [-90.0] * 8)])

_TOP_OPEN = Contour.of(_WIDE, [
    (0.0, [-42.0, -52.0, -37.0, -47.0, -31.0, -28.0, -24.0, -29.0]),
    (0.004, [-48.0, -49.0, -36.0, -23.0, -32.0, -24.0, -22.0, -23.0]),
    (0.009, [-43.0, -37.0, -28.0, -25.0, -32.0, -26.0, -26.0, -24.0]),
    (0.015, [-41.0, -34.0, -32.0, -28.0, -27.0, -26.0, -23.0, -25.0]),
    (0.024, [-34.0, -34.0, -29.0, -31.0, -30.0, -25.0, -25.0, -25.0]),
    (0.035, [-39.0, -39.0, -39.0, -34.0, -28.0, -24.0, -23.0, -25.0]),
    (0.046, [-37.0, -33.0, -37.0, -23.0, -25.0, -27.0, -26.0, -29.0]),
    (0.058, [-40.0, -40.0, -40.0, -32.0, -29.0, -28.0, -26.0, -30.0]),
    (0.07, [-41.0, -41.0, -37.0, -40.0, -29.0, -35.0, -28.0, -34.0]),
    (0.085, [-44.0, -44.0, -42.0, -38.0, -37.0, -33.0, -31.0, -35.0]),
    (0.1, [-45.0, -40.0, -42.0, -42.0, -38.0, -34.0, -32.0, -37.0]),
    (0.12, [-53.0, -45.0, -53.0, -44.0, -44.0, -36.0, -34.0, -40.0]),
    (0.142, [-47.0, -47.0, -55.0, -49.0, -41.0, -38.0, -36.0, -41.0]),
    (0.162, [-51.0, -58.0, -61.0, -50.0, -46.0, -38.0, -38.0, -44.0]),
    (0.19, [-90.0] * 8)])


def _top(body_hz: float, body: float, bright: float, openness: float, length_ms: float, late_ms: float,
         seed: float) -> Any:
    """A break-like tick: hat first, then a small drum body, with room behind it."""
    scale = length_ms / 90.0
    total = 0.066 + 0.114 * scale
    late = _late(_TOP_HISS, 0.066, scale)
    level = late.level_db * (1.0 - openness) + _TOP_OPEN.level_db * openness
    tilted = Contour(late.times, late.freqs, level + 2.0 * (bright - 0.5) * np.array(_TOP_LIFT))
    hiss = noise(total, tilted, seed=int(seed) * 7 + 31, spread=0.55)
    t = seconds_axis(total)
    env = curve([(0.0, 0.0), (0.022, 0.05), (0.03, 0.8), (0.036, 0.5), (0.041, 1.0), (0.055, 0.75), (0.072, 0.45),
                 (0.095, 0.1), (0.13, 0.0)], t)
    freq = body_hz * curve([(0.0, 1.5), (0.03, 1.12), (0.05, 1.0), (1.0, 0.95)], t)
    knock = shape(np.sin(phase_of(freq)) * env, 8.0, "tube") * 0.1 * db(14.0 * (body - 0.5))
    out = hiss * db(9.0) + stereo(knock)
    delay = samples(late_ms / 1000.0) if late_ms > 0 else 0
    return np.pad(out, ((delay, 0), (0, 0)))


def _hat(bright: float, length_ms: float, seed: float) -> Any:
    hold = length_ms / 1000.0
    metal = Contour.of(
        [2500.0, 5000.0, 8000.0, 11000.0, 16000.0],
        [(0.0, [-34.0, -22.0, -16.0, -16.0, -20.0]), (0.012, [-40.0, -26.0, -18.0, -18.0, -22.0]),
         (hold, [-60.0, -48.0, -40.0, -40.0, -44.0]), (hold + 0.03, [-90.0] * 5)])
    out = noise(hold + 0.03, metal, seed=int(seed) * 13 + 5, spread=0.5)
    return shelf(out, 9000.0, 12.0 * (bright - 0.5), high=True)


def _crash(length_s: float, bright: float, seed: float) -> Any:
    wash = Contour.of(
        [400.0, 1200.0, 3000.0, 6000.0, 10000.0, 16000.0],
        [(0.0, [-26.0, -20.0, -15.0, -13.0, -13.0, -18.0]), (0.05, [-30.0, -23.0, -18.0, -16.0, -17.0, -22.0]),
         (0.3 * length_s, [-42.0, -32.0, -26.0, -25.0, -28.0, -34.0]), (length_s, [-80.0] * 6)])
    out = noise(length_s, wash, seed=int(seed) * 19 + 3, spread=0.9)
    return shape(shelf(out, 7000.0, 12.0 * (bright - 0.5), high=True), 6.0)


# --- bass --------------------------------------------------------------------------------------


def _sub(note: Any, length_s: float, drive_db: float, attack_harmonics: float, swell: float, detune_cents: float,
         rasp: float, rasp_hz: float, dirt: float) -> Any:
    t = seconds_axis(length_s)
    hz = _hz(note) * 2.0 ** (detune_cents / 1200.0)
    freq = np.full(len(t), hz)
    # Rounded square: third harmonic about 10 dB down, almost nothing above 300 Hz once it settles.
    core = shape(np.sin(phase_of(freq)) + 0.12 * np.sin(2.0 * phase_of(freq)), drive_db, "soft")
    core = high_cut(core, 5.5 * hz, 3)
    rough = _grain(len(t), seed=41)
    if dirt:
        # The note itself stays clean; everything above it shakes, so it is felt as weight and not heard as a chord.
        turn = np.exp(1j * phase_of(freq))
        steady = slice(len(t) // 4, None)
        above = core - np.real(2.0 * np.mean(core[steady] * np.conj(turn[steady])) * turn)
        core = core + (above + 0.1 * np.imag(turn ** 2)) * (1.2 * dirt * rough)
    burst_env = curve([(0.0, 1.0), (0.05, 0.8), (0.085, 0.3), (0.13, 0.05), (0.2, 0.0)], t)
    burst = harmonics(freq, Contour.of([hz, hz * 4.0, hz * 9.0, hz * 24.0], [(0.0, [-60.0, -34.0, -33.0, -60.0])]),
                      top_hz=1600.0) * burst_env
    amp = curve([(0.0, 1.0 - swell), (0.075, 1.0), (max(0.3, length_s), 0.86)], t)
    out = stereo(core * amp + burst * db(24.0 * (attack_harmonics - 0.5)) * (1.0 if attack_harmonics else 0.0))
    if rasp:
        shaking = 1.0 + 1.8 * dirt * _grain(len(t), seed=43)
        out += _rasp(freq, length_s, rasp_hz) * shaking[:, None] * db(24.0 * (rasp - 0.5) - 5.0)
    return fade(out, 2.0, 6.0)


def _grain(count: int, seed: int, hz: float = 38.0) -> Any:
    """Slow random shaking around zero, about 1 loud: it turns a clean harmonic into a rough one."""
    walk = high_cut(np.random.default_rng(seed).standard_normal(count + 4096), hz, 2)[4096:]
    return walk / (math.sqrt(float(np.mean(walk ** 2))) + 1e-9)


def _rasp(freq: Any, length_s: float, open_hz: float) -> Any:
    """The rough edge of a bass: detuned copies grinding above the sub, opening and closing with each note."""
    # Levels against the sub, measured on a finished record. The edge moves up and down with `open_hz`.
    ratio = open_hz / 600.0
    freqs = [100.0, 170.0, 250.0, *(hz * max(ratio, 0.5) for hz in (520.0, 800.0, 1400.0, 2800.0, 6000.0))]
    knock = [-60.0, -28.0, -31.0, -35.0, -41.0, -48.0, -58.0, -75.0]
    opened = [-60.0, -27.0, -30.0, -33.0, -40.0, -56.0, -78.0, -90.0]
    closed = [-60.0, -29.0, -34.0, -46.0, -62.0, -84.0, -95.0, -99.0]
    hold = min(0.08, 0.45 * length_s)
    env = Contour.of(freqs, [(0.0, knock), (0.02, opened), (hold, opened), (2.0 * hold, closed), (length_s + 0.01, closed)])
    out = np.zeros((len(freq), 2))
    for i, cents in enumerate((-19.0, -7.0, 6.0, 17.0)):
        copy = harmonics(freq, env, detune_cents=cents, top_hz=5000.0, phase=1.0 + 0.31 * i)
        out += copy[:, None] * ([1.0, 0.7] if i % 2 else [0.7, 1.0])
    return out


def _boom(notes: Sequence[Any] | str, length_s: float, glide: float, drive_db: float) -> Any:
    """A long sub drop that slides through `notes`."""
    t = seconds_axis(length_s)
    span = length_s * 0.75
    freq = _slide(_notes(notes, "boom"), span, glide, t)
    amp = curve([(0.0, 0.0), (0.004, 1.0), (span * 0.85, 0.95), (length_s, 0.0)], t)
    return stereo(shape(np.sin(phase_of(freq)) * amp, drive_db, "soft"))


def _growl(note: Any, say: str, say_s: float, length_s: float, like: Contour | None, bite_db: float, sharpness: float,
           throat: float, ring: float, bright_db: float, grit: float, body_db: float, stereo_width: float, bend: float,
           gate: float, shape_kind: str) -> Any:
    t = seconds_axis(length_s)
    spoken = min(say_s or length_s, length_s)
    if like is None:
        mouth = formants.say(say, spoken, sharpness=sharpness)
    else:
        mouth = like.stretched(spoken / max(1e-3, float(like.times[-1])))
    glide = curve([(0.0, bend), (0.035, 0.0), (length_s, -0.25 * bend)], t)
    hz = _hz(note) * 2.0 ** (glide / 12.0)
    # Two copies a few cents apart, one per side; the distortion then makes them fight.
    saw = Contour.of([20.0, 40.0, 9000.0], [(0.0, [0.0, 0.0, -34.0])])
    spread = 9.0 * stereo_width
    left = harmonics(hz, saw, detune_cents=-spread, top_hz=9000.0)
    right = harmonics(hz, saw, detune_cents=spread, top_hz=9000.0, phase=0.3 * stereo_width)
    rough = 1.0 + grit * (0.5 * np.sin(phase_of(hz * 0.5)) + 0.35 * np.sin(phase_of(hz * 3.01)))
    x = shape(peak_to(np.stack([left, right], axis=1) * rough[:, None], 0.0), bite_db, shape_kind)
    x += noise(length_s, Contour.of([300.0, 1000.0, 3000.0, 9000.0], [(0.0, [-38.0, -30.0, -28.0, -30.0])]),
               seed=9)[: len(x)] * grit
    # The mouth: the distorted sound keeps its texture and takes on the moving spectrum exactly.
    mouth = mouth.shifted(throat)
    x = impose(x, mouth)
    if ring:
        # The strongest resonance sings: a narrow line with its octave stands out of the noise.
        sing = phase_of(formants.voice_hz(mouth, t))
        line = np.sin(sing) + 0.3 * np.sin(2.0 * sing + 0.4)
        x += 2.0 * ring * math.sqrt(float(np.mean(x ** 2))) * line[:, None]
    x = shelf(shelf(x, 3000.0, bright_db, high=True), 300.0, body_db, high=False)
    x = shape(peak_to(x, 0.0), 6.0, "soft")
    end = max(0.03, gate * length_s)
    amp = curve([(0.0, 0.0), (0.004, 1.0), (end - 0.015, 0.95), (end, 0.25), (end + 0.015, 0.0)], t)
    return width(mono_below(low_cut(x, 70.0, 2), 200.0), 0.35 + 0.65 * stereo_width) * amp[:, None]


_CLASHES = {"half": 0.5, "same": 1.0, "fifth": 1.5, "octave": 2.0, "twelfth": 3.0, "seventh": 7.0}


def _bark(note: Any, length_s: float, gate: float, tone_hz: float, tone_db: float, second_db: float, focus: float,
          open_from: float, open_to: float, fm_from: float, fm_to: float, clash: str, swarm: float, bite_db: float, grit: float,
          fall: float, bright_db: float, low_cut_hz: float, stereo_width: float, seed: float) -> Any:
    """Seven detuned FM voices crushed into one dense block, with two resonances that stay where they are."""
    end = max(0.03, gate * length_s)
    t = seconds_axis(end + 0.06)
    part = np.clip(t / end, 0.0, 1.0)
    rng = np.random.default_rng(int(seed) + 1)
    bend = 2.0 ** (fall * part / 12.0)
    index = fm_from + (fm_to - fm_from) * part
    ratio = _CLASHES[clash]
    x = np.zeros((len(t), 2))
    for off in np.linspace(-1.0, 1.0, 7):
        cents = swarm * (off + rng.uniform(-0.1, 0.1))
        ph = phase_of(_hz(note) * bend * 2.0 ** (cents / 1200.0)) + rng.uniform(0.0, 2.0 * np.pi)
        push = np.sin(ratio * ph + rng.uniform(0.0, 2.0 * np.pi))
        voice = np.sin(ph + index * push) + 0.5 * np.sin(2.0 * ph + 1.3 * index * push + 1.0)
        pan = rng.uniform(-1.0, 1.0) * stereo_width
        x += voice[:, None] * np.array([1.0 - pan, 1.0 + pan])
    x = shape(_even(x), bite_db)
    x *= 1.0 + 3.6 * grit * signal.lfilter([0.12], [1.0, -0.88], rng.standard_normal(x.shape), axis=0)
    steps = np.linspace(0.0, 1.0, 6)
    line = tone_hz * 2.0 ** (fall * steps / 12.0)
    x = 0.5 * x + db(tone_db) * moving(x, "band", line, focus) + db(second_db) * moving(x, "band", 2.0 * line, focus)
    x = moving(x, "low", open_from * (open_to / open_from) ** steps, 0.9)
    x = shape(_even(x), 5.0)
    x = shelf(low_cut(x, low_cut_hz, 3), 2500.0, bright_db, high=True)
    # It lets go before it stops, and a little of the room stays: a block cut dead sounds like a machine gun.
    amp = curve([(0.0, 0.0), (0.004, 1.0), (0.74 * end, 0.95), (end, 0.32), (end + 0.02, 0.1), (end + 0.055, 0.0)], t)
    return x * amp[:, None]


def _even(x: Any) -> Any:
    """`x` at the level the distortion of a bark is set for."""
    return x / (1.5 * math.sqrt(float(np.mean(x ** 2))) + 1e-9)


def _shout(notes: Sequence[Any] | str, say: str, length_s: float, crowd: float, rasp: float, room: float,
           seed: float) -> Any:
    """Voices shouting a word while gliding through `notes`."""
    steps = _notes(notes, "shout")
    t = seconds_axis(length_s)
    grid = np.linspace(0.0, 1.0, max(2, len(steps)))
    melody = [(float(g) * length_s, _hz(n)) for g, n in zip(grid, steps * 2 if len(steps) == 1 else steps, strict=False)]
    base = curve(melody, t, log=True)
    rng = np.random.default_rng(int(seed))
    out = np.zeros((len(t), 2))
    voices = 1 + round(5 * crowd)
    for i in range(voices):
        drift = 0.35 * np.interp(t, np.linspace(0.0, length_s, 9), rng.standard_normal(9))
        off = 0.0 if i == 0 else rng.uniform(-0.5, 0.5)
        scoop = curve([(0.0, -3.5), (0.05, 0.0), (length_s * 0.75, 0.0), (length_s, -4.0)], t)
        freq = base * 2.0 ** ((scoop + drift + off) / 12.0)
        jitter = 1.0 + 0.35 * rasp * np.sin(phase_of(freq * 0.5))
        mouth = formants.say(say, length_s, sharpness=0.7, throat=rng.uniform(-1.5, 1.5) if i else 0.0)
        voice = harmonics(freq, mouth, top_hz=11000.0, phase=0.3) * jitter
        air = noise(length_s, Contour(mouth.times, mouth.freqs, mouth.level_db - 30.0), seed=40 + i)
        pan = 0.0 if i == 0 else rng.uniform(-0.8, 0.8)
        gain = 1.0 if i == 0 else 0.6
        out += gain * (voice[:, None] * np.array([1.0 - pan, 1.0 + pan]) * 0.5 + air * 2.0 * rasp)
    x = shape(peak_to(out, -2.0), 6.0 + 12.0 * rasp, "soft")
    amp = curve([(0.0, 0.0), (0.012, 1.0), (length_s * 0.7, 0.85), (length_s, 0.0)], t)
    x = bell(low_cut(x * amp[:, None], 110.0), 2600.0, 4.0, 0.8)
    return _room(x, 0.25 + 1.2 * room, wet_db=-22.0 + 14.0 * room) if room else x


# --- music and transitions -----------------------------------------------------------------------


def _pad(notes: Sequence[Any] | str, length_s: float, bright: float, air: float, movement: float, drive_db: float,
         stereo_width: float, room: float, stab_s: float) -> Any:
    chord = _notes(notes, "pad")
    if stab_s:
        length_s = min(length_s, stab_s)
    t = seconds_axis(length_s)
    knee = 350.0 * 2.0 ** (3.0 * bright)
    slope = np.array([60.0, knee, knee * 4.0, 14000.0])
    dark = [-3.0, 0.0, -26.0, -80.0]
    open_ = [-3.0, 0.0, -26.0 + 9.0 * movement, -72.0]
    tone = Contour.of(slope, [(0.0, dark), (length_s * 0.5, open_), (length_s, dark)])
    saw = Contour(tone.times, GRID, np.array(
        [np.interp(np.log(GRID), np.log(slope), row) - 6.0 * np.log2(GRID / 60.0) for row in tone.level_db]))
    out = np.zeros((len(t), 2))
    for i, note in enumerate(chord):
        hz = _hz(note)
        for j, cents in enumerate((-9.0, 0.0, 8.0)):
            wobble = 1.0 + 0.0016 * np.sin(2.0 * np.pi * (0.23 + 0.07 * i + 0.05 * j) * t + i + 2 * j)
            voice = harmonics(hz * wobble, saw, detune_cents=cents, top_hz=min(9000.0, knee * 9.0), phase=1.0)
            pan = 0.0 if hz < 130.0 else (-1.0, 0.0, 1.0)[j] * stereo_width
            out += voice[:, None] * np.array([1.0 - pan, 1.0 + pan]) * 0.5
    out = peak_to(out, 0.0)
    if air:
        breath = Contour.of([200.0, 700.0, 2500.0, 9000.0],
                            [(0.0, [-46.0, -38.0, -42.0, -52.0]), (length_s * 0.5, [-40.0, -32.0, -36.0, -46.0]),
                             (length_s, [-46.0, -38.0, -42.0, -52.0])])
        out += noise(length_s, breath, seed=77, spread=0.9) * 4.0 * air
    # Driven as a chord, the notes grind against each other and fill the gaps between the partials.
    out = high_cut(shape(out, drive_db, "tube"), min(16000.0, knee * 3.0), 1)
    out = low_cut(out, 45.0)
    if stab_s:
        out *= 10.0 ** (-3.0 * t[:, None] / stab_s)
    out = fade(out, 3.0 if stab_s else 25.0, 60.0)
    return _room(out, 1.2 + 2.0 * room, wet_db=-16.0 + 10.0 * room, low_hz=250.0) if room else out


def _horn(notes: Sequence[Any] | str, length_s: float, glide: float, open_s: float, bright: float, fm: float,
          drive_db: float, stereo_width: float, room: float) -> Any:
    """A foghorn: a saw with FM, a resonant low-pass that opens slowly, then heavy saturation."""
    steps = _notes(notes, "horn")
    t = seconds_axis(length_s)
    freq = _slide(steps, length_s * (0.75 if len(steps) > 1 else 1.0), glide, t)
    top = 260.0 * 2.0 ** (4.0 * bright)
    rows = []
    for part in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 3.0):
        cut = 140.0 * (top / 140.0) ** min(1.0, part ** 0.7)
        cut *= 1.0 - 0.25 * max(0.0, part - 1.0) / 2.0
        distance = np.log2(GRID / cut)
        rows.append((part * open_s, -6.0 * np.log2(GRID / 60.0) - 24.0 * np.clip(distance, 0.0, None)
                     + 9.0 * np.exp(-0.5 * (distance / 0.22) ** 2)))
    mouth = Contour(np.array([r[0] for r in rows]), GRID, np.array([r[1] for r in rows]))
    wave = 1.0 + 0.02 * fm * np.sin(2.0 * np.pi * 4.7 * t) * np.clip(t / max(0.2, open_s), 0.0, 1.0)
    sides = [harmonics(freq * wave, mouth, detune_cents=cents * stereo_width, top_hz=8000.0, phase=0.2)
             for cents in (-8.0, 8.0)]
    x = np.stack(sides, axis=1)
    x *= 0.3 / math.sqrt(float(np.mean(x ** 2)) + 1e-12)
    x *= (1.0 + 0.6 * fm * np.sin(4.0 * phase_of(freq) + 0.8))[:, None]
    x += noise(length_s, Contour.of([200.0, 900.0, 3000.0, 9000.0], [(0.0, [-50.0, -44.0, -44.0, -52.0])]),
               seed=29, spread=0.9)[: len(x)] * 2.0 * fm
    x = high_cut(shape(x, drive_db, "tube"), min(15000.0, 3500.0 * 2.0 ** (2.0 * bright)), 1)
    x = mono_below(low_cut(x, 45.0), 160.0)
    amp = curve([(0.0, 0.0), (0.02, 1.0), (length_s * 0.8, 0.9), (length_s, 0.0)], t)
    x = x * amp[:, None]
    return _room(x, 0.6 + 2.0 * room, wet_db=-18.0 + 12.0 * room, low_hz=250.0) if room else x


def _lead(note: Any, length_s: float, bright: float, hollow: float, detune: float, vibrato: float, breath: float, attack_ms: float,
          decay_s: float, drive_db: float, stereo_width: float) -> Any:
    """One voice for a tune: a filtered oscillator that speaks at once, settles and then starts to sway."""
    t = seconds_axis(length_s)
    hz = _hz(note)
    sway = np.clip((t - 0.22) / 0.35, 0.0, 1.0) * np.sin(2.0 * np.pi * 5.1 * t)
    freq = hz * 2.0 ** ((0.45 * vibrato * sway - 0.5 * np.exp(-t / 0.018)) / 12.0)
    # The filter opens with the attack and closes to where the note rests, always above the pitch itself.
    rest, top = hz * 2.0 ** (0.6 + 3.2 * bright), hz * 2.0 ** (1.8 + 4.0 * bright)
    rows = []
    for at, part in ((0.0, 0.6), (0.012, 1.0), (0.09, 0.5), (0.3, 0.15), (0.8, 0.0)):
        distance = np.log2(GRID / (rest * (top / rest) ** part))
        rows.append((at, -6.0 * np.log2(GRID / 60.0) - 14.0 * np.clip(distance, 0.0, None) + 3.0 * np.exp(-0.5 * (distance / 0.35) ** 2)))
    tone = Contour(np.array([r[0] for r in rows]), GRID, np.array([r[1] for r in rows]))
    out = np.zeros((len(t), 2))
    for cents, side in ((0.0, 0.0), (-11.0 * detune, -1.0), (11.0 * detune, 1.0))[: 3 if detune else 1]:
        pan = side * stereo_width
        voice = harmonics(freq, tone, detune_cents=cents, top_hz=12000.0, phase=0.6, odd=1.0 - hollow)
        out += voice[:, None] * np.array([1.0 - pan, 1.0 + pan]) * (0.5 if side else 0.7)
    out = peak_to(out, -3.0)
    if breath:
        air = Contour.of([400.0, 1500.0, 4000.0, 11000.0], [(0.0, [-46.0, -34.0, -32.0, -40.0]), (0.12, [-54.0, -42.0, -41.0, -48.0])])
        out += noise(length_s, air, seed=61, spread=0.8)[: len(out)] * 4.0 * breath
    out = low_cut(shape(out, drive_db, "tube"), min(200.0, 0.6 * hz))
    if decay_s:
        out = out * (10.0 ** (-3.0 * t / decay_s))[:, None]
    return fade(out, attack_ms, min(80.0, 250.0 * length_s))


def _siren(notes: Sequence[Any] | str, length_s: float, rate_hz: float, movement: str, wave: float, bright: float,
           drive_db: float) -> Any:
    """A dub siren: one oscillator whose pitch an LFO moves between two notes."""
    steps = _notes(notes, "siren")
    low, high = _hz(steps[0]), _hz(steps[-1])
    t = seconds_axis(length_s)
    turn = t * rate_hz % 1.0
    lfo = {"wail": 0.5 - 0.5 * np.cos(2.0 * np.pi * turn), "two tone": signal.lfilter([0.004], [1.0, -0.996], (turn >= 0.5) * 1.0),
           "rise": turn, "fall": 1.0 - turn}[movement]
    phase = phase_of(low * (high / low) ** lfo)
    # A sine that is driven towards a square: hollow, without the aliasing of a hard edge.
    x = np.tanh((1.0 + 7.0 * wave) * np.sin(phase)) + 0.25 * wave * np.sin(2.0 * phase)
    x = shape(low_cut(high_cut(x, 1200.0 * 2.0 ** (3.0 * bright), 2), 180.0), drive_db)
    return fade(x, 6.0, min(120.0, 300.0 * length_s))


def _riser(length_s: float, start_hz: float, end_hz: float, tone: float, seed: float) -> Any:
    rows = []
    grid = np.geomspace(120.0, 15000.0, 20)
    for part in np.linspace(0.0, 1.0, 16):
        centre = start_hz * (end_hz / start_hz) ** part
        rows.append((float(part) * length_s, -9.0 * np.abs(np.log2(grid / centre)) ** 1.3 - 42.0 + 30.0 * part ** 0.8))
    x = noise(length_s, Contour(np.array([r[0] for r in rows]), grid, np.array([r[1] for r in rows])),
              seed=int(seed) + 60, spread=0.9)
    if tone:
        t = seconds_axis(length_s)
        rise = curve([(0.0, 110.0), (length_s, 440.0)], t, log=True)
        lead = harmonics(rise, Contour.of([100.0, 1000.0, 9000.0], [(0.0, [-50.0, -56.0, -80.0]), (length_s, [-20.0, -24.0, -40.0])]))
        x[: len(lead)] += stereo(lead) * tone
    return fade(x, 20.0, 8.0)


def _downlifter(length_s: float, start_hz: float, end_hz: float, seed: float) -> Any:
    return _riser(length_s, end_hz, start_hz, 0.0, seed)[::-1].copy()


def _impact(length_s: float, tone_hz: float, room: float) -> Any:
    t = seconds_axis(length_s)
    freq = curve([(0.0, tone_hz * 5.0), (0.03, tone_hz * 1.8), (0.15, tone_hz), (length_s, tone_hz * 0.8)], t, log=True)
    amp = curve([(0.0, 0.0), (0.002, 1.0), (0.12, 0.8), (length_s * 0.6, 0.15), (length_s, 0.0)], t)
    thud = shape(np.sin(phase_of(freq)) * amp, 8.0)
    crash = noise(length_s, Contour.of(
        [200.0, 800.0, 2500.0, 7000.0, 14000.0],
        [(0.0, [-14.0, -14.0, -16.0, -18.0, -24.0]), (0.08, [-24.0, -24.0, -26.0, -28.0, -34.0]),
         (length_s, [-80.0] * 5)]), seed=91, spread=0.9)
    return _room(stereo(thud) + crash, 0.8 + 2.5 * room, wet_db=-14.0 + 10.0 * room)


_LENGTH = "seconds"
_NOTE = "pitch, e.g. F1"
VOICES: dict[str, Voice] = {
    "kick": Voice(_kick, "Punchy clipped DnB kick with a pitch sweep.", {
        "punch_hz": Param(200.0, "pitch right after the click", 100.0, 600.0),
        "tone_hz": Param(48.0, "pitch it lands on", 35.0, 110.0),
        "length_ms": Param(130.0, "length", 50.0, 400.0),
        "sweep": Param(1.0, "how slowly the pitch falls", 0.2, 2.0),
        "click": Param(0.8, "attack noise", 0.0, 1.0),
        "trail": Param(0.5, "break-like rattle that swells up behind the hit; 0 = a dry kick", 0.0, 1.0),
        "drive_db": Param(2.0, "clipping: louder and harder", 0.0, 24.0),
    }),
    "tom": Voice(_tom, "Pitched drum for fills and rolls.", {
        "tone_hz": Param(75.0, "pitch it lands on", 45.0, 300.0),
        "length_ms": Param(150.0, "length", 50.0, 500.0),
        "drive_db": Param(5.0, "clipping", 0.0, 24.0),
    }),
    "snare": Voice(_snare, "Jump-up snare: 200 Hz body, ping, crack and wires.", {
        "tone_hz": Param(202.0, "body pitch", 120.0, 320.0),
        "ping_hz": Param(650.0, "ring pitch", 300.0, 1400.0),
        "body": Param(0.7, "body level", 0.0, 1.0),
        "crack": Param(0.5, "attack noise", 0.0, 1.0),
        "noise": Param(0.5, "wires and room", 0.0, 1.0),
        "length_ms": Param(170.0, "length of the noise", 60.0, 500.0),
        "width": Param(0.6, "stereo width of the noise", 0.0, 1.0),
        "drive_db": Param(3.0, "clipping: louder and harder", 0.0, 24.0),
    }),
    "top": Voice(_top, "Break-like hat with a small drum body; carries the groove between kick and snare.", {
        "body_hz": Param(345.0, "pitch of the drum body", 150.0, 900.0),
        "body": Param(0.5, "level of the drum body", 0.0, 1.0),
        "bright": Param(0.5, "top end", 0.0, 1.0),
        "open": Param(0.0, "0 = a closed hat that dies at once, 1 = half open and washy", 0.0, 1.0),
        "length_ms": Param(90.0, "length", 40.0, 300.0),
        "late_ms": Param(0.0, "extra delay for a lazier groove", 0.0, 30.0),
        "seed": Param(1, "variation", 0, 999),
    }),
    "hat": Voice(_hat, "Tight closed or open hi-hat.", {
        "bright": Param(0.5, "top end", 0.0, 1.0),
        "length_ms": Param(45.0, "length (over 150 = open)", 15.0, 600.0),
        "seed": Param(1, "variation", 0, 999),
    }),
    "crash": Voice(_crash, "Crash cymbal.", {
        "length_s": Param(1.8, _LENGTH, 0.4, 6.0),
        "bright": Param(0.5, "top end", 0.0, 1.0),
        "seed": Param(1, "variation", 0, 999),
    }),
    "sub": Voice(_sub, "Retriggered sub bass: a clipped sine with a short burst of harmonics on each note.", {
        "note": Param("F1", _NOTE),
        "length_s": Param(2.0, _LENGTH, 0.1, 12.0),
        "drive_db": Param(12.0, "how square it gets", 0.0, 24.0),
        "attack_harmonics": Param(0.5, "audible knock at the start of each note", 0.0, 1.0),
        "swell": Param(0.35, "how much quieter the note starts", 0.0, 1.0),
        "detune_cents": Param(0.0, "fine tuning", -100.0, 100.0),
        "rasp": Param(0.5, "rough edge above the sub that opens and closes with each note; 0 = clean", 0.0, 1.0),
        "rasp_hz": Param(600.0, "how far that edge opens", 250.0, 2500.0),
        "dirt": Param(0.22, "roughness of everything above the note itself; 0 = a clean synth tone", 0.0, 1.0),
    }, pitched=True),
    "boom": Voice(_boom, "Long sub hit that slides through notes, for intros and breakdowns.", {
        "notes": Param("G#1 G1 F1", "pitches it slides through"),
        "length_s": Param(1.2, _LENGTH, 0.2, 8.0),
        "glide": Param(0.6, "0 = steps, 1 = one smooth slide", 0.0, 1.0),
        "drive_db": Param(4.0, "saturation", 0.0, 24.0),
    }),
    "growl": Voice(_growl, "Talking bass. Spell what it says, or give it the movement of a recording.", {
        "note": Param("F1", _NOTE),
        "say": Param("yao", f"word made of the letters {' '.join(formants.LETTERS)}"),
        "length_s": Param(0.2, _LENGTH, 0.05, 4.0),
        "say_s": Param(0.0, "how long the word takes, seconds; then the mouth stays put (0 = all of it)", 0.0, 4.0),
        "like": Param(None, "copies the movement of a recording instead of `say`, a shout too: {file, start_s, length_s, semitones}. ring is then 0 and gate 0.95"),
        "bite_db": Param(14.0, "distortion before the mouth: rougher, denser", 0.0, 40.0),
        "sharpness": Param(0.7, "how clearly it speaks", 0.0, 1.5),
        "ring": Param(0.35, "singing resonance on the main formant", 0.0, 1.0),
        "gate": Param(0.75, "how much of the note sounds before the gap", 0.1, 1.0),
        "throat": Param(0.0, "all formants up or down, semitones", -12.0, 12.0),
        "bright_db": Param(0.0, "top end above 3 kHz", -18.0, 18.0),
        "body_db": Param(0.0, "low mids below 300 Hz", -18.0, 24.0),
        "grit": Param(0.4, "roughness and breath", 0.0, 1.0),
        "width": Param(0.4, "stereo width", 0.0, 1.0),
        "bend": Param(2.0, "pitch drop into the note, semitones", -12.0, 12.0),
        "shape": Param("fold", "distortion type", choices=SHAPE_NAMES),
    }, pitched=True),
    "bark": Voice(_bark, "Chopped jump-up bass: a dense, almost noisy block with two fixed resonances. It hits, it doesn't sing.", {
        "note": Param("F1", _NOTE),
        "length_s": Param(0.17, _LENGTH, 0.05, 4.0),
        "gate": Param(0.6, "how much of the note sounds; the silence after it makes the rhythm", 0.1, 1.0),
        "tone_hz": Param(740.0, "the resonance it is recognised by; a second one sits an octave higher", 200.0, 2000.0),
        "tone_db": Param(14.0, "level of that resonance", -20.0, 30.0),
        "second_db": Param(6.0, "level of the second one", -20.0, 30.0),
        "focus": Param(18.0, "how narrow both are", 1.0, 40.0),
        "open_from": Param(1700.0, "low-pass at the start, Hz", 200.0, 16000.0),
        "open_to": Param(10000.0, "low-pass at the end, Hz; the movement of the hit", 200.0, 16000.0),
        "fm_from": Param(5.0, "buzz at the start", 0.0, 12.0),
        "fm_to": Param(2.0, "buzz at the end", 0.0, 12.0),
        "clash": Param("seventh", "what buzzes against the note: higher = more metallic", choices=tuple(_CLASHES)),
        "swarm": Param(35.0, "detuning of the seven voices, cents: from a tone to a swarm", 0.0, 100.0),
        "bite_db": Param(14.0, "distortion: denser", 0.0, 36.0),
        "grit": Param(0.5, "roughness", 0.0, 1.0),
        "fall": Param(-0.8, "pitch at the end against the start, semitones", -12.0, 12.0),
        "bright_db": Param(1.0, "top end above 2.5 kHz", -18.0, 18.0),
        "low_cut": Param(360.0, "leaves the room below to the sub, Hz", 60.0, 1000.0),
        "width": Param(0.5, "stereo width", 0.0, 1.0),
        "seed": Param(1, "variation", 0, 999),
    }, pitched=True),
    "shout": Voice(_shout, "Shouting voice or crowd.", {
        "notes": Param("D3 F3 C3", "pitches it glides through"),
        "say": Param("ae", f"word made of the letters {' '.join(formants.LETTERS)}"),
        "length_s": Param(0.45, _LENGTH, 0.08, 4.0),
        "crowd": Param(0.4, "0 = one voice, 1 = six", 0.0, 1.0),
        "rasp": Param(0.5, "roughness", 0.0, 1.0),
        "room": Param(0.3, "reverb", 0.0, 1.0),
        "seed": Param(1, "variation", 0, 999),
    }),
    "pad": Voice(_pad, "Dark detuned chord, held or as a stab.", {
        "notes": Param("F2 C3 D#3 G3 C4", "chord notes"),
        "length_s": Param(2.8, _LENGTH, 0.3, 12.0),
        "bright": Param(0.4, "filter", 0.0, 1.0),
        "air": Param(0.4, "breath noise", 0.0, 1.0),
        "movement": Param(0.5, "filter movement", 0.0, 1.0),
        "drive_db": Param(12.0, "saturation: 0 = clean, 18 = a wall of sound", 0.0, 30.0),
        "width": Param(0.8, "stereo width", 0.0, 1.0),
        "room": Param(0.5, "reverb", 0.0, 1.0),
        "stab_s": Param(0.0, "decay of a chord stab in seconds (0.5 = short); 0 = held", 0.0, 4.0),
    }),
    "horn": Voice(_horn, "Foghorn: a gliding, slowly opening, heavily driven bass note or siren.", {
        "notes": Param("F1", "pitches it slides through"),
        "length_s": Param(1.3, _LENGTH, 0.1, 8.0),
        "glide": Param(0.6, "0 = steps, 1 = one smooth slide", 0.0, 1.0),
        "open_s": Param(0.25, "how long the filter takes to open, seconds", 0.01, 6.0),
        "bright": Param(0.5, "how far the filter opens", 0.0, 1.0),
        "fm": Param(0.4, "growl and wobble", 0.0, 1.0),
        "drive_db": Param(16.0, "saturation", 0.0, 36.0),
        "width": Param(0.5, "stereo width above 160 Hz", 0.0, 1.0),
        "room": Param(0.25, "reverb", 0.0, 1.0),
    }),
    "lead": Voice(_lead, "Lead for a tune: plays one note at a time, held or plucked.", {
        "note": Param("A4", "pitch it is made at; the notes around it are played from the same sample"),
        "length_s": Param(1.4, _LENGTH, 0.1, 12.0),
        "bright": Param(0.4, "filter", 0.0, 1.0),
        "hollow": Param(0.5, "0 = saw, 1 = square, like a clarinet", 0.0, 1.0),
        "detune": Param(0.5, "two more voices beside it; 0 = one alone", 0.0, 1.0),
        "vibrato": Param(0.4, "sway of notes that are held", 0.0, 1.0),
        "breath": Param(0.3, "air", 0.0, 1.0),
        "attack_ms": Param(6.0, "how softly notes start", 0.5, 400.0),
        "decay_s": Param(0.0, "how fast a pluck dies away; 0 = held", 0.0, 6.0),
        "drive_db": Param(6.0, "saturation", 0.0, 30.0),
        "width": Param(0.6, "stereo width", 0.0, 1.0),
    }),
    "siren": Voice(_siren, "Dub siren: a hollow tone wailing between two notes. Give it a lot of delay.", {
        "notes": Param("G4 D5", "lowest and highest pitch"),
        "length_s": Param(1.4, _LENGTH, 0.1, 12.0),
        "rate_hz": Param(2.9, "wails per second; 2.9 = one per half-time beat at 174 BPM", 0.1, 30.0),
        "movement": Param("wail", "how the pitch moves", choices=("wail", "two tone", "rise", "fall")),
        "wave": Param(0.5, "0 = sine, 1 = almost square", 0.0, 1.0),
        "bright": Param(0.5, "filter", 0.0, 1.0),
        "drive_db": Param(4.0, "saturation", 0.0, 24.0),
    }),
    "riser": Voice(_riser, "Noise sweep into a drop.", {
        "length_s": Param(5.5, _LENGTH, 0.3, 24.0),
        "start_hz": Param(300.0, "start of the sweep", 60.0, 8000.0),
        "end_hz": Param(9000.0, "end of the sweep", 200.0, 14000.0),
        "tone": Param(0.4, "rising synth under the noise", 0.0, 1.0),
        "seed": Param(1, "variation", 0, 999),
    }),
    "downlifter": Voice(_downlifter, "Falling noise sweep out of a drop.", {
        "length_s": Param(2.7, _LENGTH, 0.3, 24.0),
        "start_hz": Param(9000.0, "start of the sweep", 200.0, 14000.0),
        "end_hz": Param(250.0, "end of the sweep", 60.0, 8000.0),
        "seed": Param(1, "variation", 0, 999),
    }),
    "impact": Voice(_impact, "Hit for the first beat of a section.", {
        "length_s": Param(1.6, _LENGTH, 0.3, 6.0),
        "tone_hz": Param(44.0, "pitch of the thud", 30.0, 120.0),
        "room": Param(0.6, "reverb", 0.0, 1.0),
    }),
}

# Python arguments whose public name would shadow something.
_ARGUMENT = {("top", "open"): "openness", ("snare", "noise"): "noise_amount", ("snare", "width"): "stereo_width",
             ("growl", "width"): "stereo_width", ("bark", "width"): "stereo_width",
             ("bark", "low_cut"): "low_cut_hz", ("pad", "width"): "stereo_width",
             ("horn", "width"): "stereo_width", ("lead", "width"): "stereo_width", ("growl", "shape"): "shape_kind"}


def check_params(kind: str, params: Mapping[str, Any]) -> dict[str, Any]:
    """Fill in the defaults of a voice and validate what was given."""
    if kind not in VOICES:
        raise ValueError(f"unknown sound {kind!r}; choose from {', '.join(VOICES)}")
    known = VOICES[kind].params
    extra = sorted(set(params) - set(known))
    if extra:
        raise ValueError(f"{kind} has no parameter {', '.join(extra)}; it takes {', '.join(known)}")
    return {name: p.check(f"{kind} {name}", params.get(name, p.default)) for name, p in known.items()}


def render(kind: str, **params: Any) -> Any:
    """Synthesise one sound as `(samples, 2)` float audio peaking at -1 dBFS."""
    values = check_params(kind, params)
    audio = VOICES[kind].render(**{_ARGUMENT.get((kind, k), k): v for k, v in values.items()})
    return peak_to(fade(stereo(audio), 0.2, 3.0), PEAK_DB)


def describe(kind: str | None = None) -> dict[str, Any]:
    """Parameters of one voice or all of them, for the tool documentation."""
    return {name: {"about": voice.doc, "params": {k: p.describe() for k, p in voice.params.items()}}
            for name, voice in VOICES.items() if kind in (None, name)}
