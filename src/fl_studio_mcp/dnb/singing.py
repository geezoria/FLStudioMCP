"""Fit a recorded voice into a track: its tempo, its key, an even level, and still the same voice.

Moments of the recording are pinned to steps of the track (`warp`). Between them the sound is laid
out again from pieces of itself that fit together (WSOLA). The start of a "t" or a "k" is copied as it
is, never doubled or left out. A change of pitch keeps the formants, so nobody turns into a chipmunk.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from . import dsp, fit, listen
from .dsp import SR, fft, np, signal
from .voices import Param

SUNG: dict[str, Param] = {
    "transpose": Param(0.0, "semitones up or down; the voice keeps its length and its character", -12.0, 12.0),
    "tune": Param(0.0, "pulls every sung note to the nearest one of `scale`: 0.5 helps, 1 is exact", 0.0, 1.0),
    "scale": Param("", "the key `tune` uses, e.g. 'F minor'"),
    "even": Param(0.0, "brings quiet words up and loud ones down", 0.0, 1.0),
}
WARP_DOC = ("[[step, seconds], ...]: which second of the recording is heard at which 16th after the start of the sound; the last pair is "
            "its end. The voice stays in time at every bpm and keeps its pitch")
_FASTEST = 4.0  # times the speed of the recording
_WINDOW, _REACH = 1024, 440  # samples of a piece, and how far around its place a better fitting one may be
_FRAME = 2048
_LIFTER = 66  # what of a spectrum's cepstrum is the mouth and not the note
_AROUND_S = 0.25  # of the recording is read on both sides
_MAX_STEPS = 512 * 16  # matches spec.MAX_BARS * STEPS, bounds RAM from malformed warps


def check(params: Mapping[str, Any], known: Mapping[str, Any]) -> dict[str, Any]:
    """`known` plus the checked `warp` of `params`, if it has one."""
    if known["tune"]:
        if not known["scale"]:
            raise ValueError("tune needs a scale such as 'F minor'")
        fit.scale_of(str(known["scale"]))
    raw = params.get("warp")
    if not raw:
        return dict(known)
    if known.get("loop_bars"):
        raise ValueError("a sample is either a loop (loop_bars) or a voice (warp)")
    if not isinstance(raw, (list, tuple)) or len(raw) < 2 or any(
            not isinstance(pair, (list, tuple)) or len(pair) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in pair) for pair in raw):
        raise ValueError(f"warp must be a list of at least two [step, seconds], got {raw!r:.80}")
    pairs = [[float(step), float(second)] for step, second in raw]
    if pairs[0][0] != 0.0 or any(b[0] <= a[0] or b[1] <= a[1] for a, b in zip(pairs, pairs[1:], strict=False)) or pairs[0][1] < 0.0:
        raise ValueError("warp must start at step 0, and its steps and seconds must rise")
    if pairs[-1][0] > _MAX_STEPS:
        raise ValueError(f"warp is too long ({pairs[-1][0]:g} steps; limit is {_MAX_STEPS})")
    return {**known, "warp": pairs}


def sings(params: Mapping[str, Any]) -> bool:
    return bool(params.get("warp") or params["transpose"] or params["tune"] or params["even"])


def render(file: str, params: Mapping[str, Any], bpm: float) -> Any:
    """The recording as `params` want it, `(samples, 2)`."""
    pairs = params.get("warp")
    if pairs:
        first = max(0.0, pairs[0][1] - _AROUND_S)
        x = dsp.read_audio(file, first, pairs[-1][1] + _AROUND_S - first)
        steps, seconds = np.array(pairs).T
        when = np.interp(np.arange(max(1, round(steps[-1] * 15.0 / bpm * SR))) * bpm / (15.0 * SR), steps, seconds - first)
        # Nobody can be understood faster than that; the rest of the phrase is late instead.
        when = np.minimum(when, when[0] + np.arange(len(when)) * _FASTEST / SR)
    else:
        x = dsp.read_audio(file)
        when = np.arange(len(x)) / SR
    semis = np.full(len(when), params["transpose"])
    if params["tune"]:
        semis = semis + params["tune"] * np.interp(when, *_corrections(x, str(params["scale"]), params["transpose"]))
    y = dsp.fade(revoice(x, when, semis), 2.0, 8.0)
    return evened(y, params["even"]) if params["even"] else y


# --- pitch --------------------------------------------------------------------------------------


def _corrections(x: Any, scale: str, transpose: float) -> tuple[Any, Any]:
    """`(seconds, semitones)`: how far every sung note is from the one of the scale it means."""
    notes = listen.sung_notes(signal.resample_poly(x.mean(axis=1), 1, 2))
    if not notes:
        return np.zeros(1), np.zeros(1)
    sung = [note.midi + transpose for note in notes]
    meant = fit.tuned(sung, [note.end - note.start for note in notes], scale).notes
    at, by = [], []
    for note, was, wanted in zip(notes, sung, meant, strict=True):
        edge = min(0.03, (note.end - note.start) / 3.0)
        at += [note.start + edge, note.end - edge]
        by += [wanted - was] * 2
    return np.array(at), np.array(by)


# --- time and pitch at once ----------------------------------------------------------------------


def revoice(x: Any, when: Any, semis: Any) -> Any:
    """`x` heard at second `when[i]` for every output sample `i`, `semis[i]` semitones higher."""
    x, when = np.asarray(x), np.asarray(when, dtype=float)
    count = len(when)
    if not count:
        return np.zeros((0, x.shape[1]), dtype=float)
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(when)) and np.all(np.isfinite(semis))):
        raise ValueError("audio and timing inputs must be finite")
    ratio = 2.0 ** (np.broadcast_to(semis, (count,)) / 12.0)
    hop = _WINDOW // 2
    if np.all(ratio == 1.0):
        return _laid_out(x, np.interp(np.arange(0, count + hop, hop), np.arange(count), when * SR))[:count]
    # A slower version is read faster: `along` says where in it every output sample is.
    along = np.concatenate([[0.0], np.cumsum(ratio)[:-1]])
    there = np.interp(np.arange(0, along[-1] + hop, hop), along, np.arange(count))
    slow = _laid_out(x, np.interp(there, np.arange(count), when * SR))[:int(along[-1]) + 2]
    if np.abs(np.log2(ratio)).max() > 0.06:
        slow = _same_mouth(slow, np.interp(np.arange(len(slow)), along, ratio))
    return _read(slow, along)


def _laid_out(x: Any, at: Any) -> Any:
    """Pieces of `x` around the samples `at`, one for every half window, each moved to where it continues the last one best."""
    size, hop, reach = _WINDOW, _WINDOW // 2, _REACH
    window = np.hanning(size + 1)[:-1, None]
    lead = size + reach + hop
    x = np.pad(x, ((lead, 2 * lead), (0, 0)))
    mono = x.mean(axis=1)
    power = np.concatenate([[0.0], np.cumsum(mono ** 2)])
    away = 0.03 * np.abs(np.arange(-reach, reach + 1)) / reach
    out = np.zeros((len(at) * hop + size, x.shape[1]))
    starts = np.round(np.clip(at, -hop, len(x) - 3 * lead + hop)).astype(int) + lead - hop
    fixed, early, late = _around_bursts(starts, _bursts(mono))
    last = None
    for i, start in enumerate(starts):
        if fixed[i] >= 0:
            start = fixed[i]
        elif last is not None:
            follows = mono[last + hop:last + hop + size]
            alike = signal.fftconvolve(mono[start - reach:start + reach + size], follows[::-1], mode="valid")
            around = power[start - reach + size:start + reach + size + 1] - power[start - reach:start + reach + 1]
            alike = alike / np.sqrt(np.maximum(around, 0.0) + 1e-6)
            alike = alike - away * np.abs(alike).max()
            first, end = max(0, early[i] - start + reach), late[i] - start + reach + 1
            if first < min(end, len(alike)):
                start += first + int(alike[first:end].argmax()) - reach
        out[i * hop:i * hop + size] += x[start:start + size] * window
        last = start
    return out[hop:]


def _bursts(x: Any) -> Any:
    """The samples where a consonant bursts out: much louder all at once than anything just before."""
    block, before = 128, 7
    count = len(x) // block
    level = 10.0 * np.log10((dsp.low_cut(x, 1200.0)[:count * block].reshape(count, block) ** 2).mean(axis=1) + 1e-10)
    past = np.max(np.lib.stride_tricks.sliding_window_view(np.pad(level, (before, 0), constant_values=-100.0), before)[:count], axis=1)
    rise = np.where(level > np.percentile(level, 98) - 30.0, level - past, 0.0)
    near = np.max(np.lib.stride_tricks.sliding_window_view(np.pad(rise, 6), 13), axis=1)
    return np.flatnonzero((rise > 10.0) & (rise >= near)) * block


def _around_bursts(starts: Any, bursts: Any) -> tuple[Any, Any, Any]:
    """Which pieces must stand exactly where a burst is (-1: free), and the first and last start the others may take."""
    hop = _WINDOW // 2
    fixed, early, late = np.full(len(starts), -1), np.zeros(len(starts), dtype=int), np.full(len(starts), 1 << 40)
    for burst in bursts:
        # In pieces, where the burst is heard: between the middles of two of them.
        place = float(np.interp(burst, starts + hop, np.arange(len(starts))))
        first = int(place)
        if place <= 0.0 or first + 1 >= len(starts):
            continue
        for i in (first, first + 1):
            fixed[i] = burst - hop + round((i - place) * hop)
        late[:first] = np.minimum(late[:first], burst - _WINDOW)
        early[first + 2:] = np.maximum(early[first + 2:], burst)
    return fixed, early, late


def _same_mouth(x: Any, ratio: Any) -> Any:
    """Shift the spectral envelope down by `ratio`, so that reading `x` that much faster puts it back."""
    size, hop = _FRAME, _FRAME // 4
    window = np.hanning(size + 1)[:-1, None]
    room = np.pad(x, ((size, 2 * size), (0, 0)))
    starts = np.arange(0, len(x) + size, hop)
    ratios = np.interp(starts + size // 2 - size, np.arange(len(x)), ratio)
    keep = np.zeros(size)
    keep[:_LIFTER] = 0.5 + 0.5 * np.cos(np.pi * np.arange(_LIFTER) / _LIFTER)
    keep[-_LIFTER + 1:] = keep[1:_LIFTER][::-1]
    bins = np.arange(size // 2 + 1)
    out = np.zeros_like(room)
    for first in range(0, len(starts), 512):
        some = starts[first:first + 512]
        spectra = fft.rfft(room[some[:, None] + np.arange(size)] * window, axis=1)
        mouth = fft.rfft(fft.irfft(np.log(np.abs(spectra.sum(axis=2)) + 1e-7), axis=1) * keep, axis=1).real
        wanted = np.stack([np.interp(bins * by, bins, row) for by, row in zip(ratios[first:first + 512], mouth, strict=True)])
        spectra *= np.exp(np.clip(wanted - mouth, -4.0, 4.0))[:, :, None]
        for start, frame in zip(some, fft.irfft(spectra, axis=1) * window, strict=True):
            out[start:start + size] += frame
    return out[size:size + len(x)] / 1.5


def _read(x: Any, at: Any) -> Any:
    """`x` at fractional positions: twice the samples, then a cubic through the four around."""
    x = np.pad(signal.resample_poly(x, 2, 1, axis=0), ((2, 4), (0, 0)))
    place = np.clip(at * 2.0, 0.0, len(x) - 7.0)
    first = place.astype(int)
    part = (place - first)[:, None]
    a, b, c, d = (x[first + k] for k in (1, 2, 3, 4))
    return b + 0.5 * part * (c - a + part * (2.0 * a - 5.0 * b + 4.0 * c - d + part * (3.0 * (b - c) + d - a)))


# --- level --------------------------------------------------------------------------------------


def evened(x: Any, amount: float) -> Any:
    """Ride the fader word by word, then hold the peaks of the syllables down."""
    x = np.asarray(x)
    if not len(x):
        return x
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains non-finite samples")
    hop, size = SR // 100, SR // 20
    heard = dsp.low_cut(x, 150.0).mean(axis=1)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(heard, (size // 2, size)), size)[::hop][:1 + len(x) // hop]
    level = 10.0 * np.log10((frames ** 2).mean(axis=1) + 1e-10)
    loud = float(np.percentile(level, 95))
    said = np.flatnonzero(level > loud - 26.0)
    if not len(said):
        return x
    target = float(np.median(level[said])) + 3.0
    slow = np.convolve(np.pad(level[said], 20, mode="edge"), np.hanning(43)[1:-1] / np.hanning(43).sum(), "valid")
    ride = np.interp(np.arange(len(level)), said, np.clip(target - slow, -10.0, 10.0))
    over = np.maximum(level + ride - target - 1.0, 0.0) * 0.6
    gain = np.interp(np.arange(len(x)), np.arange(len(level)) * hop, amount * (ride - over))
    return x * (10.0 ** (gain / 20.0))[:, None]
