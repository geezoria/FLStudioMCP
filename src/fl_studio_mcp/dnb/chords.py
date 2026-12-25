"""The chords of a song by a small network that learned them from pop records.

The network is BTC, the "bi-directional transformer for musical chord recognition" (Park, Choi, Jeon,
Kim and Park, ISMIR 2019). `Net` runs it in numpy. Its weights (12 MB) come from the authors the first
time a song is read (`models`). Without them `hear` returns None and `song` goes by the notes alone.

https://github.com/jayg996/BTC-ISMIR19, code and weights under the MIT licence,
Copyright (c) 2019 Jonggwon Park
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from .dsp import np, signal
from .listen import RATE
from .models import Model

_HOP = 2048
FRAME_S = _HOP / RATE
_OCTAVES, _SEMI = 6, 24  # from C1 in quarter tones
_REACH = 1024  # samples a quarter tone of the highest octave is heard in, at most
_CHUNK = 108  # frames it hears at once, ten seconds
_HEADS = 4
_BATCH = 32  # chunks per forward pass, keeping peak memory bounded on long songs


def _picture(x: Any) -> Any:
    """How loud every quarter tone is, `(frames, 144)`: a constant-Q transform, the same for every octave of a signal halved again and again."""
    x = np.asarray(x)
    if not len(x):
        return np.empty((0, _OCTAVES * _SEMI), dtype=np.float32)
    if not np.all(np.isfinite(x)):
        raise ValueError("audio contains non-finite samples")
    ratio = 2.0 ** (2.0 / _SEMI)
    sharp = (ratio + 1.0) / (ratio - 1.0)
    turns = 440.0 * 2.0 ** (np.arange(_SEMI) / _SEMI + 15.0 / 12.0) / RATE  # C6 and up, in turns a sample
    size = sharp / turns
    at = np.arange(_REACH)[:, None] - _REACH // 2
    window = np.where(np.abs(at) < size / 2.0, 0.5 + 0.5 * np.cos(2.0 * np.pi * at / size), 0.0)
    waves = window / window.sum(axis=0) * np.exp(-2j * np.pi * at * turns)
    count, out = len(x) // _HOP + 1, []
    for octave in range(_OCTAVES):
        hop = _HOP >> octave
        frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (_REACH // 2, _REACH + hop)), _REACH)[::hop][:count]
        parts = (np.concatenate([frames[i:i + 512] @ side for i in range(0, count, 512)]) for side in (waves.real, waves.imag))
        out.append(np.hypot(*parts) * np.sqrt(size * 2.0 ** octave))
        x = signal.resample_poly(x, 1, 2)
    return np.log(np.concatenate(out[::-1], axis=1) + 1e-6)


class Net:
    """BTC: eight layers that look back and ahead side by side, then a choice of 24 triads or none."""

    def __init__(self, saved: Mapping[str, Any]) -> None:
        self._w = {name.replace("self_attn_layers.", ""): value for name, value in saved["model"].items()}
        self._mean, self._std = saved["mean"], saved["std"]
        turns = np.arange(_CHUNK)[:, None] * np.exp(-math.log(1e4) / 63.0 * np.arange(64))
        self._place = np.concatenate([np.sin(turns), np.cos(turns)], axis=1).astype(np.float32)
        ahead = np.triu(np.full((_CHUNK, _CHUNK), -np.inf, np.float32), 1)
        self._sides = (("attn_block.", ahead), ("backward_attn_block.", ahead.T))

    def __call__(self, pictures: Any) -> Any:
        """Log probabilities `(pieces, _CHUNK, 25)` of the triads C, Cm, C#, … and of no chord."""
        x = ((pictures - self._mean) / self._std).astype(np.float32) @ self._w["embedding_proj.weight"].T + self._place
        for i in range(8):
            both = [self._block(x, f"{i}.{side}", mask) for side, mask in self._sides]
            x = np.concatenate(both, axis=-1) @ self._w[f"{i}.linear.weight"].T + self._w[f"{i}.linear.bias"]
        x = self._norm(x, "layer_norm") @ self._w["output_layer.output_projection.weight"].T + self._w["output_layer.output_projection.bias"]
        return x - np.logaddexp.reduce(x, axis=-1, keepdims=True)

    def _block(self, x: Any, name: str, mask: Any) -> Any:
        given, heads = self._norm(x, name + "layer_norm_mha"), name + "multi_head_attention."
        query, key, value = ((given @ self._w[f"{heads}{which}_linear.weight"].T).reshape(*x.shape[:2], _HEADS, -1).swapaxes(1, 2)
                             for which in ("query", "key", "value"))
        match = query @ key.swapaxes(-1, -2) * np.float32(query.shape[-1] ** -0.5) + mask
        match = np.exp(match - match.max(axis=-1, keepdims=True))
        seen = match / match.sum(axis=-1, keepdims=True) @ value
        x = x + seen.swapaxes(1, 2).reshape(x.shape) @ self._w[heads + "output_linear.weight"].T
        inner = self._norm(x, name + "layer_norm_ffn")
        for i in range(2):
            kernel = self._w[f"{name}positionwise_convolution.layers.{i}.conv.weight"]
            near = np.pad(inner, ((0, 0), (1, 1), (0, 0)))
            inner = sum(near[:, k:k + _CHUNK] @ kernel[:, :, k].T for k in range(3))
            inner = np.maximum(inner + self._w[f"{name}positionwise_convolution.layers.{i}.conv.bias"], 0.0)
        return x + inner

    def _norm(self, x: Any, name: str) -> Any:
        even = x - x.mean(axis=-1, keepdims=True)
        return even * (self._w[name + ".gamma"] / (even.std(axis=-1, ddof=1, keepdims=True) + 1e-6)) + self._w[name + ".beta"]


MODEL = Model("the chord model, 12 MB", "https://raw.githubusercontent.com/jayg996/BTC-ISMIR19/2682317be668032e6e4b269ded36adaa2ad57df0/test/btc_model.pt",
              "71c2c5db17e8c43b8a9a9da5db36ef2d667158c07a214eba16344c154c00bf54", "btc-ismir19.pt", Net)


def hear(x: Any, say: Callable[[str], None] = lambda text: None) -> Any | None:
    """Log probabilities of 24 triads (C, Cm, C#, …) and of no chord, every `FRAME_S`, in a mono signal at `listen.RATE`."""
    if (net := MODEL.net(say)) is None:
        return None
    picture = _picture(x)
    # Pieces overlap by half and only their middles count, so no frame is heard at the edge of one.
    step, total = _CHUNK // 2, len(picture)
    if not total:
        return np.empty((0, 25), dtype=np.float32)
    starts = list(range(-step // 2, total, step))
    quiet = np.pad(picture, ((step, 2 * _CHUNK), (0, 0)), mode="edge")
    pieces = [net(np.stack([quiet[start + step:start + step + _CHUNK] for start in starts[i:i + _BATCH]])) for i in range(0, len(starts), _BATCH)]
    out = np.concatenate(pieces, axis=0)
    return out[:, step // 2:step // 2 + step].reshape(-1, 25)[:total]
