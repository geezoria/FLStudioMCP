"""Read a finished song as a lead sheet: beats, bars, chords, key and the tune, bar by bar.

`hear` listens once, and `written` makes plain data of it, again and again when somebody corrects how
the song is counted. `part` cuts some bars out as a take, in 16ths of a track at 174, so another part
of the song costs nothing. A bar of the song always takes whole bars of the track, whatever it has in
it. Everything is numpy: beats and chords by small networks (`beats`, `chords`) and the best path through
what they say, the tune by the strongest stack of overtones. Without the networks, which are downloaded
once, onsets and pitch classes have to do. A separated song makes the tune much more certain.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import beats, chords, fit, listen
from .dsp import fft, np, signal
from .listen import FRAME_S, HOP, RATE
from .spec import STEPS
from .theme import SIZES, Line, Note, in_lead, key_name

try:
    from scipy import ndimage
except ImportError as exc:  # pragma: no cover - depends on the install
    raise RuntimeError(
        'The drum & bass engine needs numpy and scipy. Install with: pip install "flmcp-studio[audio]"'
    ) from exc

LONGEST_S = 600.0
_TRIADS = [(root, minor) for root in range(12) for minor in (False, True)]


# --- beats and bars without the network ----------------------------------------------------------

# Which reading of a song is right: how much its onsets, its kick range and its harmony stand out on
# the 1, the 3, the 2 and 4, and the off-beats of a bar; how far its tempo is from 110; how well the
# beat repeats. Fitted to 32 takes with known bars, each with and without drums.
_PLACES = (0,), (8,), (4, 12), (2, 6, 10, 14)
_METER = {"onsets": (-0.92, 0.35, 1.91, 1.14), "kick": (1.8, 1.28, 0.63, 0.82), "news": (0.81, -4.72, -1.42, -0.61)}
_FAR_TEMPO, _REPEATS = -0.37, 3.01
_READINGS = 6


def _spectra(x: Any, size: int, hop: int, *, transform: Callable[[Any], Any] | None = None) -> Any:
    """Magnitudes, a few thousand frames at a time to keep memory small."""
    frames, window = listen._frames(x, size, hop), np.hanning(size)
    parts = []
    for i in range(0, len(frames), 2048):
        chunk = np.abs(fft.rfft(frames[i:i + 2048] * window, axis=1)).astype(np.float32)
        parts.append(transform(chunk) if transform is not None else chunk)
    return np.concatenate(parts)


def _onsets(x: Any) -> tuple[Any, Any]:
    """How much starts in every frame: over the whole spectrum, and in the kick's range."""
    weights = listen._weights(40, 30.0, 9000.0)
    bands = _spectra(x, 1024, HOP, transform=lambda chunk: chunk @ weights)
    level = np.log10(bands / max(1e-9, float(np.percentile(bands, 98))) + 0.003)
    rise = np.maximum(np.diff(level, axis=0, prepend=level[:1]), 0.0)

    def even(v: Any) -> Any:
        smooth = np.convolve(v, np.hanning(7) / np.hanning(7).sum(), "same")
        flat = smooth - np.convolve(np.pad(smooth, 86, mode="edge"), np.ones(173) / 173.0, "same")[86:-86]
        return flat / max(1e-9, float(flat.std()))

    return even(rise.mean(axis=1)), even(rise[:, :3].mean(axis=1))


def _periods(onsets: Any) -> list[tuple[float, float]]:
    """Possible lengths of a beat in frames, and how well the onsets repeat after 1, 2, 4 and 8 of them."""
    size = fft.next_fast_len(2 * len(onsets))
    repeat = fft.irfft(np.abs(fft.rfft(onsets, size)) ** 2, size)[:len(onsets)]
    repeat = repeat / max(1e-9, float(repeat[0]))
    lags = np.arange(60.0 / 210.0, 60.0 / 55.0, 0.0005) / FRAME_S
    score = sum(share * np.interp(lags * beats, np.arange(len(repeat)), repeat) for beats, share in ((1, 1.0), (2, 0.8), (4, 0.8), (8, 0.6)))
    peaks = np.flatnonzero((score[1:-1] >= score[:-2]) & (score[1:-1] >= score[2:])) + 1
    out: list[tuple[float, float]] = []
    for at in sorted(peaks.tolist(), key=lambda i: -score[i]):
        if all(abs(math.log2(lags[at] / other)) > 0.04 for other, _ in out):
            out.append((float(lags[at]), float(score[at])))
    return out[:_READINGS]


def _beats(onsets: Any, period: float) -> Any:
    """Beats in frames, `period` apart: the path over the most onsets that follows a player's drift but no jumps."""
    back = np.arange(math.floor(0.8 * period), math.ceil(1.25 * period) + 1)
    fee = -600.0 * np.log(back / period) ** 2
    local = np.convolve(onsets, np.exp(-0.5 * (np.arange(-3, 4) / 1.2) ** 2), "same")
    if len(local) <= int(back[-1]):
        return np.array([], dtype=float)
    total, came = local.copy(), np.full(len(local), -1)
    for t in range(int(back[-1]), len(local)):
        score = total[t - back] + fee
        best = int(score.argmax())
        total[t] += score[best]
        came[t] = t - back[best]
    t = len(local) - round(period) + int(total[-round(period):].argmax())
    path = []
    while t >= 0:
        path.append(t)
        t = int(came[t])
    out = np.array(path[::-1], dtype=float)
    if len(out) > 4:
        out = beats.smoothed(out, 6)
    while out[0] > period / 2:
        out = np.concatenate([[out[0] - period], out])
    return out


def _news(spectra: Any, midi: Any, times: Any, beat_s: float, hop_s: float) -> Any:
    """How different the notes of the next two beats are from those of the last two, chords and bass."""
    level = np.log1p(spectra / max(1e-9, float(np.percentile(spectra, 99))) * 20.0)
    pitch = np.round(midi).astype(int) % 12
    out = 0.0
    for mine in (np.ones(len(midi), dtype=bool), midi < _SPLIT):
        chroma = np.stack([level[:, mine & (pitch == p)].sum(axis=1) for p in range(12)], axis=1)
        total = np.concatenate([np.zeros((1, 12)), np.cumsum(chroma, axis=0)])

        def mean(a: Any, b: Any, total: Any = total) -> Any:
            low = np.clip(np.round(a / hop_s).astype(int), 0, len(total) - 2)
            high = np.clip(np.round(b / hop_s).astype(int), low + 1, len(total) - 1)
            return _even((total[high] - total[low]) / (high - low)[:, None])

        out = out + 1.0 - (mean(times - 2 * beat_s, times - 0.02) * mean(times + 0.05, times + 2 * beat_s + 0.05)).sum(axis=1)
    return out


def _bars(onsets: Any, kick: Any, spectra: Any, midi: Any, hop_s: float) -> tuple[Any, int]:
    """Beat times in seconds and which one starts the first whole bar in 4/4, from the most musical reading of the onsets."""
    best: tuple[float, Any, int] = (-math.inf, None, 0)
    for period, repeats in _periods(onsets):
        found = _beats(onsets, period)
        if len(found) < 8:
            continue
        steps = np.interp(np.arange(4 * (len(found) - 1) + 1) / 4.0, np.arange(len(found)), found)
        at = np.clip(np.round(steps).astype(int), 1, len(onsets) - 2)
        heard = {"onsets": np.max([onsets[at + d] for d in (-1, 0, 1)], axis=0), "kick": np.max([kick[at + d] for d in (-1, 0, 1)], axis=0),
                 "news": _news(spectra, midi, steps * FRAME_S, period * FRAME_S, hop_s)}
        bpm = 60.0 / (float(np.median(np.diff(found))) * FRAME_S)
        base = _FAR_TEMPO * math.log2(bpm / 110.0) ** 2 + _REPEATS * repeats
        for first in range(STEPS):
            place = (np.arange(len(steps)) - first) % STEPS
            score = base
            for name, weights in _METER.items():
                values = (heard[name] - heard[name].mean()) / max(1e-9, float(heard[name].std()))
                score += sum(w * float(values[np.isin(place, on)].mean()) for w, on in zip(weights, _PLACES, strict=True))
            if score > best[0]:
                best = (score, np.interp(np.arange(first % 4 / 4.0, len(found) - 1 + 1e-9), np.arange(len(found)), found), first // 4)
    if best[1] is None:
        raise ValueError("no steady beat was found in the song")
    return best[1] * FRAME_S, best[2]


def _by_onsets(x: Any, spectra: Any, midi: Any) -> Any:
    """What `_bars` finds, written down the way `beats.hear` writes."""
    times, first = _bars(*_onsets(x), spectra, midi, _STRIDE / RATE)
    out = np.full((math.ceil(len(x) / RATE * beats.FPS) + 1, 2), -20.0, dtype=np.float32)
    for i, at in enumerate(times * beats.FPS):
        near = np.arange(max(0, math.ceil(at - 1.5)), min(len(out), math.floor(at + 1.5) + 1))
        out[near, 0] = 4.0 - 8.0 * (near - at) ** 2  # A parabola with its top between the frames.
        out[near, 1] = -4.0 if (i - first) % 4 else 4.0
    return out


# --- chords -------------------------------------------------------------------------------------

_LOW, _SPLIT, _HIGH = 28, 52, 80  # E1, E3, G#5
_SIZE, _STRIDE = 8192, 512


def _held(x: Any) -> tuple[Any, Any]:
    """The spectrum of what is held, E1 to G#5, every 23 ms, and the MIDI note of each of its bins."""
    midi = 69.0 + 12.0 * np.log2(np.arange(1, _SIZE // 2 + 1) * RATE / _SIZE / 440.0)
    keep = (midi > _LOW - 0.5) & (midi < _HIGH + 0.5)
    return _spectra(x, _SIZE, _STRIDE, transform=lambda chunk: chunk[:, 1:][:, keep]), midi[keep]


def _chroma(spectra: Any, midi: Any, edges_s: Any) -> tuple[Any, Any, float]:
    """Pitch classes of the chords and of the bass between `edges_s`, and how sharp the song is tuned, in semitones."""
    cut = np.clip(np.round(np.asarray(edges_s) * RATE / _STRIDE).astype(int), 0, len(spectra) - 1)
    # The median over a beat hears what is held and forgets the drums.
    held = np.stack([np.median(spectra[a:max(b, a + 1)], axis=0) for a, b in zip(cut[:-1], cut[1:], strict=True)])
    peak = np.zeros_like(held, dtype=bool)
    peak[:, 1:-1] = (held[:, 1:-1] >= held[:, :-2]) & (held[:, 1:-1] >= held[:, 2:])
    upper = midi > 60.0  # low bins are wider than a semitone
    loud = np.where(peak, held, 0.0)[:, upper] ** 0.5
    turn = float(np.angle((loud.sum(axis=0) * np.exp(2j * np.pi * midi[upper])).sum()) / (2.0 * np.pi))
    note = midi - turn
    near = np.round(note).astype(int)
    level = np.where(peak, np.log1p(3.0 * held / max(1e-9, float(np.percentile(held, 99)))), 0.0)
    level = level * np.exp(-0.5 * ((note - near) / 0.22) ** 2)
    both = [np.stack([level[:, (near % 12 == pitch) & mine].sum(axis=1) for pitch in range(12)], axis=1) for mine in (near >= _LOW, near < _SPLIT)]
    return both[0], both[1], turn


def _even(v: Any) -> Any:
    v = v - v.mean(axis=1, keepdims=True)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def _shapes() -> Any:
    """What each triad looks like among the pitch classes, with a little of its notes' overtones."""
    out = np.zeros((len(_TRIADS), 12))
    for row, (root, minor) in zip(out, _TRIADS, strict=True):
        for step, share in ((0, 1.0), (3 if minor else 4, 0.7), (7, 0.9)):
            for overtone, part in ((0, 1.0), (7, 0.1), (4, 0.05)):
                row[(root + step + overtone) % 12] += share * part
    return _even(out)


# How much every pitch class, from the tonic up, speaks for a major and for a minor key: among the
# notes, in the bass, and as the root of major and of minor triads. A logistic regression on 859 pieces
# (GTZAN and GuitarSet); on pieces it wasn't made from it finds seven scales of ten, and its
# probabilities are honest.
_KEY = np.array([
    [[2.8, -1.3, 0.5, -0.8, 1.4, -0.7, -1.3, 2.4, -0.4, -0.3, -2.7, 0.4], [0.7, -0.1, 0.4, 0.0, -0.1, 0.4, -0.7, 0.1, -0.4, 0.2, -0.2, -0.5],
     [5.6, -1.3, -5.4, -2.6, -2.0, 2.7, -0.5, 2.4, -0.9, -0.8, -3.4, -1.9], [-2.0, -0.1, 2.9, -0.1, 0.0, 0.4, -0.8, -2.7, -0.6, 2.3, -1.3, -1.9]],
    [[2.6, -1.2, 0.1, 2.0, -1.4, -0.7, -0.9, 2.0, -1.0, -1.2, -0.2, -0.1], [0.3, -0.3, 0.6, 0.3, -0.1, -0.1, -0.3, -0.6, 0.3, 0.5, 0.1, -0.7],
     [6.5, 0.6, -1.8, -0.7, -0.3, 1.1, 1.8, 0.7, 2.2, -1.2, -0.2, -0.8], [8.2, 2.4, -2.2, -0.9, -1.5, 1.8, 0.1, 0.1, -1.8, -1.1, -2.4, 1.2]],
])
_KEYS = [f"{fit.LETTERS[tonic]} {mode}" for tonic in range(12) for mode in ("major", "minor")]
_OWN, _CHANGE = 2.0, 4.8  # what our own fit counts against the network's word, and what a change of chord costs then
_FOREIGN = 0.12


def _harmony(chroma: Any, bass: Any, change: Any, said: Any = None, key: str | None = None) -> tuple[list[int], str, float]:
    """The triad under every beat, the key, and how likely its scale is the right one.

    `change` is what a new chord costs at every beat, `said` the logarithm of how likely `chords.hear`
    finds each triad there. With a `key` that somebody knows only the chords are looked for.
    """
    fits = _even(chroma) @ _shapes().T + 0.35 * _even(bass)[:, [root for root, _ in _TRIADS]]
    if said is None:
        share = np.bincount(_chord_path(fits, change), minlength=len(_TRIADS)) / len(fits)
    else:
        sure = np.exp(said)
        share = (sure / sure.sum(axis=1, keepdims=True)).mean(axis=0)[:len(_TRIADS)]
    heard = np.stack([_even(chroma).mean(axis=0), _even(bass).mean(axis=0), share[::2], share[1::2]])
    score = np.array([[float((np.roll(heard, -tonic, axis=1) * mode).sum()) for mode in _KEY] for tonic in range(12)]).reshape(-1)
    likely = np.exp(score - score.max())
    likely = likely / likely.sum() if key is None else np.eye(len(_KEYS))[_place(key)]
    scales = [fit.scale_of(name) for name in _KEYS]
    foreign = np.array([[len({root, (root + (3 if minor else 4)) % 12, (root + 7) % 12} - scale) for root, minor in _TRIADS] for scale in scales])
    fits = fits - _FOREIGN * (likely @ foreign)
    path = _chord_path(fits, change) if said is None else _chord_path(said[:, :len(_TRIADS)] + _OWN * fits, _CHANGE * change)
    # A scale is home to a major and a minor key. It comes first, as the track's notes hang on it.
    right = np.array([[mine == other for other in scales] for mine in scales]) @ likely
    best = int(np.argmax(right + 1e-3 * likely))
    return path, _KEYS[best], round(float(right[best]), 2)


def _place(key: str) -> int:
    """Where a key is among `_KEYS`, however it is spelled."""
    return 2 * (fit.midi_of(key.split()[0] + "4", "key") % 12) + ("maj" not in key.lower())


def _over(said: Any, edges_s: Any) -> Any:
    """What `chords.hear` says, as a mean between `edges_s`."""
    total = np.concatenate([np.zeros((1, said.shape[1])), np.cumsum(said, axis=0)])
    at = np.stack([np.interp(edges_s, np.arange(len(total)) * chords.FRAME_S, column) for column in total.T], axis=1)
    return np.diff(at, axis=0) * chords.FRAME_S / np.maximum(np.diff(edges_s), 1e-3)[:, None]


def _chord_path(fits: Any, change: Any) -> list[int]:
    """The best run of chords when a change at beat `i` costs `change[i]`."""
    total, came = fits[0].copy(), []
    for t in range(1, len(fits)):
        best = int(total.argmax())
        moved = total[best] - change[t] > total
        came.append(np.where(moved, best, np.arange(len(total))))
        total = np.where(moved, total[best] - change[t], total) + fits[t]
    out = [int(total.argmax())]
    for origin in reversed(came):
        out.append(int(origin[out[-1]]))
    return out[::-1]


def chord_name(triad: int) -> str:
    root, minor = _TRIADS[triad]
    return fit.LETTERS[root] + "m" * minor


# --- the tune -----------------------------------------------------------------------------------

_TUNE_LOW, _TUNE_HIGH = 45.0, 84.0  # A2..C6
_OVERTONES, _DECAY = 10, 0.84


def _at_once(*jobs: Callable[[], Any]) -> list[Any]:
    """What each job returns. numpy and scipy let go of the interpreter while they calculate."""
    with ThreadPoolExecutor(len(jobs)) as pool:
        return list(pool.map(lambda job: job(), jobs))


def _part(x: Any, size: int, moving: bool) -> Any:
    """Only what moves in windows of `size`, or only what is held."""
    _, _, spectra = signal.stft(np.asarray(x, np.float32), RATE, "hann", size, size * 3 // 4)
    loud = np.abs(spectra)
    held, struck = _at_once(lambda: ndimage.median_filter(loud, (1, 17)) ** 2, lambda: ndimage.median_filter(loud, (31, 1)) ** 2)
    share = (struck if moving else held) / (held + struck + np.float32(1e-12))
    out = signal.istft(spectra * share, RATE, "hann", size, size * 3 // 4)[1][:len(x)]
    return np.pad(out, (0, len(x) - len(out)))


def _voice(x: Any) -> Any:
    """The mix with the voice brought forward.

    In a long window a voice glides and trembles while chords and basses stand still; in a short one
    it is held while drums are not. What passes both is mostly voice (Tachibana et al., 2010).
    """
    return _part(_part(x, 8192, moving=True), 1024, moving=False) + 0.1 * x


def _tune(x: Any, taste: listen.Taste) -> list[listen.Sung]:
    """The leading voice of a mix: the strongest stack of overtones that moves like one."""
    x = _voice(x)
    size = 2048
    spectra = _spectra(x, size, HOP)
    spectra /= np.maximum(np.convolve(spectra.mean(axis=1), np.ones(87) / 87.0, "same")[:, None], 1e-6)
    around = np.sqrt(np.maximum(ndimage.uniform_filter1d(spectra ** 2, 25, axis=1), 0.0))
    clear = np.sqrt(np.maximum(spectra - 0.8 * around, 0.0))
    grid = np.arange(_TUNE_LOW, _TUNE_HIGH, 1.0 / listen._STEPS)
    strength = np.zeros((len(spectra), len(grid)), dtype=np.float32)
    for overtone in range(1, _OVERTONES + 1):
        at = 440.0 * 2.0 ** ((grid - 69.0) / 12.0) * overtone * size / RATE
        low = at.astype(int)
        part = (at - low).astype(np.float32)
        strength += _DECAY ** (overtone - 1) * (clear[:, low] * (1.0 - part) + clear[:, low + 1] * part)
    strength /= max(1e-9, float(np.percentile(strength.max(axis=1), 90)))
    path = listen._path(1.0 - np.minimum(strength, 1.0) + 0.02 * np.abs(grid - 64.0) / 12.0)
    at = np.arange(len(path))
    before, found, after = (strength[at, np.clip(path + shift, 0, len(grid) - 1)] for shift in (-1, 0, 1))
    bend = np.minimum(before - 2.0 * found + after, -1e-9)
    pitch = grid[path] + np.clip(0.5 * (before - after) / bend, -0.5, 0.5) / listen._STEPS
    voiced = np.clip((found - 0.35) / 0.35, 0.0, 1.0)
    return listen.notes_of(listen.Track(pitch, voiced, 20.0 * np.log10(np.maximum(found, 1e-3)), listen._attacks(x)), taste)


# --- the whole song -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Heard:
    """What listening to a song leaves: all that `written` needs, however the beats are counted."""

    length_s: float
    power: Any  # of everything up to each frame of `HOP` samples
    beats: Any  # as `beats.hear` gives them
    held: tuple[Any, Any]
    chords: Any  # as `chords.hear` gives them, or None
    sung: Sequence[listen.Sung]


def ready(say: Callable[[str], None]) -> None:
    """Get what the first song needs, and tell about it."""
    for model in (beats.MODEL, chords.MODEL):
        model.net(say)


def read(path: str | Path, parts: Mapping[str, str | Path] | None = None, right: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The lead sheet of a song. `parts` are what `unmix` took out of it: "vocals", if it has any, "bass" and "music"."""
    return written(hear(path, parts), right)


def hear(path: str | Path, parts: Mapping[str, str | Path] | None = None) -> Heard:
    """Listen to a song. The last two are remembered, so correcting one doesn't take long."""
    files = {"": path, **(parts or {})}
    key = []
    for name, file in sorted(files.items()):
        resolved = Path(file).resolve()
        stat = resolved.stat()
        key.append((name, str(resolved), stat.st_mtime_ns, stat.st_size))
    return _hear(tuple(key))


@lru_cache(2)
def _hear(files: tuple[tuple[str, str, int, int], ...]) -> Heard:
    sounds = {name: listen.mono(file, 0.0, LONGEST_S) for name, file, _, _ in files}
    x = sounds.pop("")
    if len(x) < 4 * RATE or not np.all(np.isfinite(x)) or float(np.abs(x).max()) < 1e-3:
        raise ValueError("the song is silent or shorter than 4 seconds")
    return listened(x, sounds)


def listened(x: Any, parts: Mapping[str, Any] | None = None) -> Heard:
    """`hear` for signals at `RATE`."""
    x = np.asarray(x)
    if not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("the song contains non-finite or empty audio")
    if len(x) < 4 * RATE or float(np.abs(x).max()) < 1e-3:
        raise ValueError("the song is silent or shorter than 4 seconds")
    parts = parts or {}
    taste = listen.Taste()

    def count_and_chords() -> tuple[Any, Any, Any]:
        held, heard = _held(x), beats.hear(x)
        if heard is None:
            heard = _by_onsets(x, *held)
        if "bass" in parts and "music" in parts:
            # Neither drums nor singers play the chords.
            bass, music = np.asarray(parts["bass"]), np.asarray(parts["music"])
            n = min(len(bass), len(music))
            if n >= RATE and np.all(np.isfinite(bass[:n])) and np.all(np.isfinite(music[:n])):
                held = _held(bass[:n] + music[:n])
        return heard, held, chords.hear(x)

    def tune() -> list[listen.Sung]:
        return listen.sung_notes(parts["vocals"], taste) if "vocals" in parts else _tune(x, taste)

    (heard, held, said), sung = _at_once(count_and_chords, tune)
    power = np.concatenate([[0.0], np.cumsum((np.pad(x, (0, -len(x) % HOP)) ** 2).reshape(-1, HOP).sum(axis=1, dtype=float))])
    return Heard(len(x) / RATE, power, heard, held, said, sung)


def written(heard: Heard, right: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The lead sheet of what was heard. `right` corrects it: `key`, and `beats`, `tempo` and `shift` as `beats.Count` has them.

    Chords come one a beat, notes in 16ths of a bar, and all bars are equally long there. The song may
    cut one short; then the rest of it is empty, and `short` has it as `[bar, beats played]`.
    """
    right = dict(right or {})
    known = right.pop("key", None)
    counted = beats.count(heard.beats, beats.Count(**right))
    per, at = counted.beats, counted.seconds
    pace = float(np.median(np.diff(at)))
    # Where no beat is heard at either end the song goes on at its pace, in whole bars.
    before, after = int(counted.places[0]), per - 1 - int(counted.places[-1])
    before += per * max(0, math.ceil((round(at[0] / pace) - before) / per))
    after += per * max(0, math.ceil((round((heard.length_s - at[-1]) / pace) - 1 - after) / per))
    starts = np.concatenate([at[0] - pace * np.arange(before, 0, -1), at, at[-1] + pace * np.arange(1, after + 2)])
    place = np.concatenate([np.arange(before) % per, counted.places, (counted.places[-1] + 1 + np.arange(after)) % per])
    bar = np.cumsum(place == 0) - 1
    bars, slot = int(bar[-1]) + 1, bar * per + place

    spans = np.clip(starts, 0.0, heard.length_s)
    chroma, bass, turn = _chroma(*heard.held, spans)
    change = np.select([place == 0, (place == 2) & (per == 4)], [0.36, 0.48], 0.84)
    path, key, sure = _harmony(chroma, bass, change, None if heard.chords is None else _over(heard.chords, spans), key_name(known) if known else None)
    names = [chord_name(path[beat]) for beat in np.searchsorted(slot, np.arange(bars * per), "right") - 1]

    edges = np.append(starts[:-1][place == 0], starts[-1])
    frames = np.clip(np.round(edges * RATE / HOP).astype(int), 0, len(heard.power) - 1)
    level = np.where(np.diff(frames) > 0, 10.0 * np.log10(np.diff(heard.power[frames]) / np.maximum(1, np.diff(frames)) / HOP + 1e-9), -90.0)
    played = np.bincount(bar)
    return {
        "bpm": round(60.0 / pace, 2), "beats": per, "key": key, "key_sure": sure, "cents_off": round(100 * turn), "bars": bars,
        "bar_s": np.round(edges[:-1], 3).tolist(), "short": [[int(i), int(played[i])] for i in np.flatnonzero(played < per)],
        "level_db": np.round(level, 1).tolist(), "chords": names, "notes": _on_grid(heard.sung, starts, slot, STEPS / per, turn),
    }


def _on_grid(sung: Sequence[listen.Sung], starts: Any, slot: Any, steps: float, turn: float) -> list[dict[str, Any]]:
    """Notes in 16ths of the song's bars, one at a time. A beat has `steps` of them."""
    out: list[dict[str, Any]] = []
    for note in sung:
        if not starts[0] <= note.start < starts[-1]:
            continue
        first, last = (float(np.interp(at, starts, np.arange(len(starts)))) for at in (note.start, note.end))
        idx = min(int(first), len(slot) - 1)
        at = (int(slot[idx]) + (first - idx)) * steps
        step = round(at)
        if out and step <= out[-1]["step"]:
            continue
        if out:
            out[-1]["length"] = min(out[-1]["length"], step - out[-1]["step"])
        midi = max(0, min(127, round(note.midi - turn)))
        out.append({"step": step, "length": max(1, round(at + (last - first) * steps) - step), "midi": midi, "sure": round(note.sure, 2)})
    return out


# --- some bars of it ----------------------------------------------------------------------------


def _wide(sheet: Mapping[str, Any], bpm: float) -> int:
    """How many bars of the track one bar of the song becomes: whichever changes its tempo less."""
    song_bpm = float(sheet["bpm"])
    if isinstance(bpm, bool) or not math.isfinite(bpm) or bpm <= 0 or not math.isfinite(song_bpm) or song_bpm <= 0:
        raise ValueError(f"bpm must be a positive number, got {bpm!r}")
    return min((1, 2), key=lambda times: abs(math.log2(bpm / times / (song_bpm * 4 / _per(sheet)))))


def _per(sheet: Mapping[str, Any]) -> int:
    """Beats in a bar. Songs that were read before there was a choice have four."""
    return sheet.get("beats", 4)


def sizes(sheet: Mapping[str, Any], bpm: float = 174.0) -> list[int]:
    """How many bars of the song a track at `bpm` has room for in one piece."""
    return [size for size in SIZES if size * _wide(sheet, bpm) <= SIZES[-1]]


def part(sheet: Mapping[str, Any], first: int, bars: int = 8, *, bpm: float = 174.0) -> dict[str, Any]:
    """`bars` bars from bar `first` (0-based) as a take for a track at `bpm`: its tune and chords in 16ths."""
    wide = _wide(sheet, bpm)
    if not 0 <= first < sheet["bars"]:
        raise ValueError(f"the song has bars 1 to {sheet['bars']}, got {first + 1}")
    if bars not in (fits := sizes(sheet, bpm)):
        raise ValueError(f"take {', '.join(map(str, fits))} bars of a song at {sheet['bpm']:g} BPM, got {bars}")
    size = bars * STEPS
    line = []
    for note in sheet["notes"]:
        step = note["step"] - first * STEPS
        if 0 <= step < size:
            line.append(Note(step * wide, min(note["length"], size - step) * wide, note["midi"]))
    heard = [note["sure"] for note in sheet["notes"] if 0 <= note["step"] - first * STEPS < size]
    notes = [{"step": n.step, "length": n.length, "midi": n.midi, "sure": sure}
             for n, sure in zip(in_lead(Line(bars * wide, tuple(line))).notes, heard, strict=True)] if line else []
    return {
        "kind": "song", "bars": bars * wide, "key": fit.relative(sheet["key"]), "notes": notes, "chords": _shared(sheet, first, bars),
        "heard": {"heard_bpm": sheet["bpm"], "key": sheet["key"], "key_sure": sheet["key_sure"], "cents_off": sheet["cents_off"],
                  "from_bar": first + 1, "song_bars": bars, "start_s": sheet["bar_s"][first]},
    }


def _shared(sheet: Mapping[str, Any], first: int, bars: int) -> list[str]:
    """The chords of some bars as few names of equal length, two a bar at most."""
    chords, per = sheet["chords"], _per(sheet)
    # The first beat of a half decides when both are different: the other one is a passing chord.
    out = [chords[min(bar * per + beat, len(chords) - 1)] for bar in range(first, first + bars) for beat in (0, 2)]
    while len(out) > 1 and all(out[i] == out[i + 1] for i in range(0, len(out), 2)):
        out = out[::2]
    while len(out) > 4 and out[:len(out) // 2] == out[len(out) // 2:]:
        out = out[:len(out) // 2]
    return out


def highlights(sheet: Mapping[str, Any], bars: int = 8, count: int = 3) -> list[dict[str, Any]]:
    """The parts most worth taking: what comes back, is loud and has a tune. `[{"bar", "bars", "times"}]`, the best first."""
    total, per = sheet["bars"], _per(sheet)
    if total <= bars:
        return [{"bar": 0, "bars": bars, "times": 1}]
    tune = np.zeros((total * STEPS, 12))
    for note in sheet["notes"]:
        tune[max(0, note["step"]):note["step"] + note["length"], note["midi"] % 12] = note["sure"]
    chords = np.array([hash(name) for name in sheet["chords"]])
    loud = np.array(sheet["level_db"])
    said = tune.sum(axis=1).reshape(total, STEPS).mean(axis=1)
    short = {bar for bar, _ in sheet.get("short", ())}
    rows = []
    for first in range(total - bars + 1):
        mine, bass = tune[first * STEPS:(first + bars) * STEPS], chords[first * per:(first + bars) * per]
        alike: dict[int, float] = {}
        for other in range(total - bars + 1):
            if abs(other - first) < bars:
                continue
            theirs = tune[other * STEPS:(other + bars) * STEPS]
            both = float((mine * theirs).sum()) / max(1e-9, math.sqrt(float((mine ** 2).sum()) * float((theirs ** 2).sum())))
            alike[other] = 0.5 * both + 0.5 * float((bass == chords[other * per:(other + bars) * per]).mean())
        # A part starts with its first note or just before it, not in the middle of a phrase.
        rest = float(said[first - 1] < 0.5 * said[first:first + bars].mean()) if first else 1.0
        score = max(alike.values(), default=0.0) + 0.04 * float(loud[first:first + bars].mean() - loud.max()) \
            + 0.6 * float(said[first:first + bars].mean()) + 0.1 * rest + 0.05 * (first % 4 == 0) \
            - 0.5 * any(bar in short for bar in range(first, first + bars))
        rows.append((score, first, alike))
    out: list[dict[str, Any]] = []
    for _, first, alike in sorted(rows, reverse=True):
        if len(out) < count and all(abs(first - other["bar"]) >= bars for other in out):
            out.append({"bar": first, "bars": bars, "times": 1 + _returns(alike, bars)})
    return out


def _returns(alike: Mapping[int, float], bars: int) -> int:
    """How often a part comes back: the bars most like it, not counting the same place twice."""
    best = max(alike.values(), default=0.0)
    places: list[int] = []
    for other, value in sorted(alike.items(), key=lambda item: -item[1]):
        if value > max(0.5, 0.85 * best) and all(abs(other - place) >= bars for place in places):
            places.append(other)
    return len(places)
