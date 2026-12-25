"""The beats of a song and which of them are the ones, from a small network that has heard thousands of songs.

The network is the smallest "Beat This!" (Foscarin, Schlüter and Widmer, ISMIR 2024). `Net` runs it
in numpy, so nobody needs torch for it. Its weights (8 MB) come from the authors the first time a
song is read (`models`). Without them `hear` returns None and `song` counts by the onsets.

https://github.com/CPJKU/beat_this, code and weights under the MIT licence,
Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .dsp import fft, np
from .listen import RATE
from .models import Model

try:
    from scipy.special import expit, ndtr
except ImportError as exc:  # pragma: no cover - depends on the install
    raise RuntimeError(
        'The drum & bass engine needs numpy and scipy. Install with: pip install "flmcp-studio[audio]"'
    ) from exc

FPS = 50


# --- the network --------------------------------------------------------------------------------

_SIZE, _HOP, _BANDS = 1024, RATE // FPS, 128
_CHUNK, _BORDER = 1500, 6  # frames it hears at once, and those at both ends that aren't used
_HEAD = 32
_FINE = 2048  # steps of the table per 1.0


def _mel_bank() -> Any:
    """Slaney's mel bands, 30 Hz to 11 kHz, as weights of the bins."""
    step, knee, log_step = 200.0 / 3.0, 1000.0, math.log(6.4) / 27.0

    def mel(hz: float) -> float:
        return hz / step if hz < knee else knee / step + math.log(hz / knee) / log_step

    at = np.linspace(mel(30.0), mel(11000.0), _BANDS + 2)
    edges = np.where(at < knee / step, at * step, knee * np.exp(log_step * (at - knee / step)))
    bins = np.linspace(0.0, RATE / 2, _SIZE // 2 + 1)[:, None]
    up, down = (bins - edges[:-2]) / np.diff(edges)[:-1], (edges[2:] - bins) / np.diff(edges)[1:]
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


def _picture(x: Any) -> Any:
    """What the network looks at: 50 frames a second of 128 bands."""
    x = np.asarray(x, np.float32)
    if not len(x):
        return np.empty((0, _BANDS), np.float32)
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains non-finite samples")
    x = np.pad(x, _SIZE // 2, mode="reflect")
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(_SIZE) / _SIZE)).astype(np.float32) / math.sqrt(_SIZE)
    frames, bank = np.lib.stride_tricks.sliding_window_view(x, _SIZE)[::_HOP], _mel_bank()
    return np.log1p(1000.0 * np.concatenate([np.abs(fft.rfft(frames[i:i + 512] * window, axis=1)) @ bank for i in range(0, len(frames), 512)]))


class Net:
    """The small "Beat This!": a convolution over the bands, attention over bands and time in turns, then time alone."""

    def __init__(self, saved: Mapping[str, Any]) -> None:
        self._w = {name.removeprefix("model."): value for name, value in saved["state_dict"].items()}
        self._phi = ndtr(np.arange(-8 * _FINE, 8 * _FINE + 1) / _FINE).astype(np.float32)
        self._freqs = self._w["transformer_blocks.layers.0.0.rotary_embed.freqs"]

    def __call__(self, picture: Any) -> Any:
        """How sure it is of a beat and of a one in every frame, as log odds `(frames, 2)`."""
        x = self._batch_norm(picture, "frontend.stem.bn1d").T[..., None]
        x = self._gelu(self._batch_norm(self._conv(x, "frontend.stem.conv2d", 4), "frontend.stem.bn2d"))
        for i in range(3):  # x is (bands, frames, channels)
            block = f"frontend.blocks.{i}."
            x = self._layer(x.swapaxes(0, 1), block + "partial.attnF", block + "partial.ffF").swapaxes(0, 1)
            x = self._layer(x, block + "partial.attnT", block + "partial.ffT")
            x = self._gelu(self._batch_norm(self._conv(x, block + "conv2d", 2), block + "norm"))
        x = self._linear(x.transpose(1, 2, 0).reshape(1, len(picture), -1), "frontend.linear")
        for i in range(6):
            x = self._layer(x, f"transformer_blocks.layers.{i}.0", f"transformer_blocks.layers.{i}.1")
        out = self._linear(self._rms_norm(x[0], "transformer_blocks.norm"), "task_heads.beat_downbeat_lin")
        out[:, 0] += out[:, 1]  # a one is a beat too
        return out

    def _layer(self, x: Any, attention: str, feed: str) -> Any:
        x = x + self._attend(x, attention)
        inner = self._gelu(self._linear(self._rms_norm(x, feed + ".net.0"), feed + ".net.1"))
        return x + self._linear(inner, feed + ".net.4")

    def _linear(self, x: Any, name: str) -> Any:
        out = x @ self._w[name + ".weight"].T
        return out + self._w[name + ".bias"] if name + ".bias" in self._w else out

    def _batch_norm(self, x: Any, name: str) -> Any:
        w = self._w
        gain = w[name + ".weight"] / np.sqrt(w[name + ".running_var"] + 1e-5)
        return x * gain + (w[name + ".bias"] - w[name + ".running_mean"] * gain)

    def _rms_norm(self, x: Any, name: str) -> Any:
        size = np.sqrt(np.einsum("...i,...i->...", x, x))[..., None]
        return x * (self._w[name + ".gamma"] * np.float32(math.sqrt(x.shape[-1])) / np.maximum(size, 1e-12))

    def _gelu(self, x: Any) -> Any:
        """x times the normal distribution up to x, from a table and in pieces that fit the cache."""
        out = np.empty_like(x := np.ascontiguousarray(x))
        given, taken = x.reshape(-1), out.reshape(-1)
        for i in range(0, len(given), 1 << 15):
            part = given[i:i + (1 << 15)]
            at = (part * np.float32(_FINE) + np.float32(8 * _FINE + 0.5)).astype(np.int32)
            taken[i:i + (1 << 15)] = part * self._phi.take(at, mode="clip")
        return out

    def _conv(self, x: Any, name: str, tall: int) -> Any:
        """`tall` bands and three frames into one, every `tall` bands."""
        bands, frames, channels = x.shape
        x = np.pad(x, ((0, 0), (1, 1), (0, 0)))
        seen = np.stack([x[:, i:i + frames] for i in range(3)], axis=2).reshape(bands // tall, tall, frames, 3, channels)
        kernel = self._w[name + ".weight"]
        return seen.transpose(0, 2, 4, 1, 3).reshape(bands // tall, frames, -1) @ kernel.reshape(len(kernel), -1).T

    def _attend(self, x: Any, name: str) -> Any:
        rows, count, width = x.shape
        x = self._rms_norm(x, name + ".norm")
        heads = width // _HEAD
        query, key, value = self._linear(x, name + ".to_qkv").reshape(rows, count, 3, heads, _HEAD).transpose(2, 0, 3, 1, 4)
        turn = np.arange(count, dtype=np.float32)[:, None] * self._freqs
        query, key = (_turned(v, np.cos(turn), np.sin(turn)) for v in (query, key))
        query *= np.float32(_HEAD ** -0.5)
        if count <= _BANDS:
            out = _mixed(query, key, value)
        else:  # A picture of every frame against every other is large, so one at a time.
            out = np.empty_like(value)
            for row in np.ndindex(rows, heads):
                out[row] = _mixed(query[row], key[row], value[row])
        gates = expit(self._linear(x, name + ".to_gates"))
        return self._linear((out.transpose(0, 2, 1, 3) * gates[..., None]).reshape(rows, count, width), name + ".to_out.0")


def _turned(x: Any, cos: Any, sin: Any) -> Any:
    """Rotary position: pairs of numbers turned by an angle that grows with the place."""
    a, b = x[..., ::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., ::2], out[..., 1::2] = a * cos - b * sin, a * sin + b * cos
    return out


def _mixed(query: Any, key: Any, value: Any) -> Any:
    match = query @ key.swapaxes(-1, -2)
    match -= match.max(axis=-1, keepdims=True)
    np.exp(match, out=match)
    match /= match.sum(axis=-1, keepdims=True)
    return match @ value


MODEL = Model("the beat model, 8 MB", "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/small0.ckpt",
              "6074be2c4d490c5f6101fcc374a1ec72ae93456e23bb6019783b849f5dc7d47b", "beat-this-small0.ckpt", Net)


def hear(x: Any, say: Callable[[str], None] = lambda text: None) -> Any | None:
    """How sure the network is of a beat and of a one, 50 times a second, in a mono signal at `listen.RATE`."""
    if (net := MODEL.net(say)) is None:
        return None
    picture = _picture(x)
    total, new = len(picture), _CHUNK - 2 * _BORDER
    if not total:
        return np.empty((0, 2), np.float32)
    starts = list(range(-_BORDER, total - _BORDER, new))
    if total > new:
        starts[-1] = total - _CHUNK + _BORDER  # The last one hears a full piece as well.

    def piece(start: int) -> Any:
        part = picture[max(start, 0):start + _CHUNK]
        part = np.pad(part, ((max(0, -start), max(0, min(_BORDER, start + _CHUNK - total))), (0, 0)))
        return net(part)[_BORDER:-_BORDER]

    out = np.empty((total, 2), np.float32)
    # numpy lets go of the interpreter while it calculates, and half of the cores is what a busy computer can spare.
    with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
        for start, found in reversed(list(zip(starts, pool.map(piece, starts), strict=True))):
            out[start + _BORDER:start + _BORDER + len(found)] = found[:total - start - _BORDER]
    return out


# --- counting -----------------------------------------------------------------------------------

_FAINT, _CLEAR = -3.0, 4.0  # log odds below which nothing is a beat, and above which they say no more
_MISSED = 3.0  # what a beat nobody plays costs
_SWAY = 30.0  # what a change of tempo costs, times the octaves it changes by, squared
_ODD = 9.0  # what a bar that is cut short costs
_BEAT_S = (0.22, 1.35)
_SKIP = 3  # beats in a row that may be silent, and one


@dataclass(frozen=True)
class Count:
    """How to count a song when what was heard is wrong; the default leaves everything to the ear."""

    beats: int | None = None  # in a bar, 3 or 4
    tempo: int = 0  # octaves: 1 counts twice as fast, -1 half as fast
    shift: int = 0  # beats that the one comes later

    def __post_init__(self) -> None:
        if isinstance(self.beats, bool) or self.beats not in (None, 3, 4):
            raise ValueError(f"a bar has 3 or 4 beats, got {self.beats}")
        if isinstance(self.tempo, bool) or self.tempo not in (-1, 0, 1):
            raise ValueError(f"tempo is -1 (half), 0 or 1 (double), got {self.tempo}")
        if isinstance(self.shift, bool) or not isinstance(self.shift, int):
            raise ValueError(f"shift is a number of beats, got {self.shift}")


@dataclass(frozen=True)
class Beats:
    """A counted song: when each beat comes, which beat of its bar it is (0 is the one) and how many a bar has."""

    seconds: Any
    places: Any
    beats: int


def count(heard: Any, how: Count = Count()) -> Beats:
    """The most likely steady beat and bars through what `hear` returned."""
    if len(heard) < 4 or not np.all(np.isfinite(heard)):
        raise ValueError("no steady beat was found in the song")
    at = _one_pace(_steady(heard[:, 0]))
    if len(at) < 2:
        raise ValueError("no steady beat was found in the song")
    if how.tempo > 0:
        at = np.interp(np.arange(2 * len(at) - 1) / 2.0, np.arange(len(at)), at)
    ones = np.clip(_widened(heard[:, 1])[np.clip(np.rint(at).astype(int), 0, len(heard) - 1)], -_CLEAR, _CLEAR)
    if how.tempo < 0:
        # Every other beat, those that the ones fall on.
        keep = max((0, 1), key=lambda i: float(ones[i::2].mean()))
        at, ones = at[keep::2], ones[keep::2]
    if len(at) < 4:
        raise ValueError("no steady beat was found in the song")
    ways = [_barred(ones, beats) for beats in ((how.beats,) if how.beats else (4, 3))]
    _, places, beats = max(ways, key=lambda way: way[0])
    if how.shift % beats:
        # The nearest way to move: three beats later is one earlier. A bar cut short stays cut short.
        ones_at = np.flatnonzero(places == 0) + beats // 2 - (beats // 2 - how.shift) % beats
        now = np.arange(len(at))
        places = (now - ones_at[np.maximum(np.searchsorted(ones_at, now, "right") - 1, 0)]) % beats
    return Beats(smoothed(at, 2) / FPS, places, beats)


def smoothed(at: Any, reach: int) -> Any:
    """Every beat from the line through its neighbours, as frames are coarse against a beat."""
    reach = min(reach, (len(at) - 1) // 2)
    out = np.empty(len(at))
    for i in range(len(at)):
        a, b = max(0, i - reach), min(len(at), i + reach + 1)
        out[i] = np.polyval(np.polyfit(np.arange(a, b) - i, at[a:b], 1), 0.0)
    return out


def _widened(v: Any) -> Any:
    """The largest of five neighbours: a one is where its beat is, give or take 40 ms."""
    return np.lib.stride_tricks.sliding_window_view(np.pad(v, 2, mode="edge"), 5).max(axis=1)


def _steady(sure: Any) -> Any:
    """Beats in frames: the path over the surest peaks whose tempo changes least, with silent beats filled in."""
    edged = np.pad(sure, 1, mode="reflect")  # So that a song may start on its first beat.
    peaks = np.flatnonzero((sure >= edged[:-2]) & (sure > edged[2:]) & (sure > _FAINT))
    before, top, after = edged[peaks], edged[peaks + 1], edged[peaks + 2]
    at = (peaks + np.clip(0.5 * (before - after) / np.minimum(before - 2.0 * top + after, -1e-6), -0.5, 0.5)).tolist()
    gain = np.minimum(top, _CLEAR).tolist()
    low, high = (second * FPS for second in _BEAT_S)
    # For every peak all ways to get there: what they score, how far apart its beats are, the peak
    # before with the way that led there, and how many beats lie between.
    scores: list[Any] = []
    paces: list[Any] = []
    came: list[list[tuple[int, int, int]]] = []
    best = (-math.inf, -1, 0)
    for i in range(len(at)):
        score, pace, origin = [gain[i]], [0.0], [(-1, 0, 1)]
        for j in range(i - 1, -1, -1):
            gap = at[i] - at[j]
            if gap > high * _SKIP:
                break
            for beats in range(max(1, math.ceil(gap / high)), min(_SKIP, int(gap / low)) + 1):
                now = gap / beats
                sway = np.where(paces[j] > 0, _SWAY * np.log2(now / np.where(paces[j] > 0, paces[j], now)) ** 2, 0.0)
                total = scores[j] - sway
                way = int(total.argmax())
                score.append(float(total[way]) + gain[i] - (beats - 1) * _MISSED)
                pace.append(now)
                origin.append((j, way, beats))
        scores.append(np.array(score))
        paces.append(np.array(pace))
        came.append(origin)
        way = int(scores[-1].argmax())
        best = max(best, (score[way], i, way))
    _, i, way = best
    out: list[float] = []
    while i >= 0:
        j, before_way, beats = came[i][way]
        out.append(at[i])
        if j >= 0:
            out.extend(at[i] + (at[j] - at[i]) * k / beats for k in range(1, beats))
        i, way = j, before_way
    return np.array(out[::-1])


def _one_pace(at: Any) -> Any:
    """The same beats, without stretches that count twice or half as fast as most of the song does."""
    gaps = np.diff(at)
    if not len(gaps):
        return at
    order = np.argsort(gaps)
    pace = float(gaps[order[min(len(order) - 1, int(np.searchsorted(np.cumsum(gaps[order]), gaps.sum() / 2)))]])  # half of the time is counted slower
    off = np.abs(np.log2(gaps / pace))
    start = int(off.argmin())

    def walk(at: Any) -> list[float]:
        out, i = [at[0]], 1
        while i < len(at):
            if i + 1 < len(at) and abs(math.log2((at[i + 1] - out[-1]) / pace)) < abs(math.log2((at[i] - out[-1]) / pace)):
                i += 1
            times = 2 if at[i] - out[-1] > 1.7 * pace else 1
            out += [out[-1] + (at[i] - out[-1]) * k / times for k in range(1, times + 1)]
            i += 1
        return out

    return np.array([-second for second in walk(-at[start::-1])][:0:-1] + walk(at[start:])) if off.max() > 0.5 else at


def _barred(ones: Any, beats: int) -> tuple[float, Any, int]:
    """Which beat of a bar each one is: bars of `beats` that start on the ones, now and then cut short."""
    score = np.zeros(beats)
    score[0] = ones[0]
    came = np.zeros((len(ones), beats), dtype=int)
    for i in range(1, len(ones)):
        came[i] = (np.arange(beats) - 1) % beats
        ahead, last = np.roll(score, 1), int(score.argmax())
        if score[last] - _ODD > ahead[0]:
            ahead[0], came[i, 0] = score[last] - _ODD, last
        ahead[0] += ones[i]
        score = ahead
    place = int(score.argmax())
    out = [place]
    for i in range(len(ones) - 1, 0, -1):
        place = int(came[i, place])
        out.append(place)
    return float(score.max()), np.array(out[::-1]), beats
