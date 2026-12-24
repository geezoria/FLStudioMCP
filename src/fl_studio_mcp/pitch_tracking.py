"""librosa's `pyin` with a faster search for the most likely pitch path.

pYIN ends with a Viterbi search over about a thousand states (every tenth of a semitone, voiced and
unvoiced). `librosa.sequence.viterbi` tries every pair of states in every frame, but pYIN only lets
the pitch move a few semitones per frame, so about nine out of ten pairs are impossible.
`viterbi_sparse` tries the possible ones only and returns the same path.

numpy and librosa come with the `audio` extra, so they are imported inside the functions.
"""

from __future__ import annotations

import types
from typing import Any


def viterbi_sparse(prob: Any, transition: Any, *, p_init: Any) -> Any:
    """The states `librosa.sequence.viterbi(prob, transition, p_init=p_init)` returns, found faster.

    `prob` has the shape (..., states, frames). librosa gives an impossible transition the tiny
    probability `eps`, the same one for all of them. The best impossible way into a state is therefore
    from the most likely previous state, and one comparison covers them all.
    """
    import numpy as np
    from librosa.util import tiny

    prob = np.asarray(prob)
    transition = np.asarray(transition)
    n_states, n_steps = prob.shape[-2:]

    # The same expressions as librosa, so that every sum rounds the same way.
    eps = tiny(prob)
    log_trans = np.log(transition + eps)
    log_prob = np.log(prob + eps)
    log_init = np.log(p_init + eps)
    log_impossible = np.log(np.zeros(1, dtype=transition.dtype) + eps)[0]

    # sources[j]: the states that can lead to j, in ascending order, padded to one length.
    possible = transition.T > 0
    counts = possible.sum(axis=1)
    width = max(1, int(counts.max()))
    filled = np.arange(width) < counts[:, None]
    sources = np.zeros((n_states, width), dtype=np.intp)
    sources[filled] = np.nonzero(possible)[1]
    weights = np.where(filled, log_trans[sources, np.arange(n_states)[:, None]], -np.inf)

    rows = np.arange(n_states)
    states = np.zeros((*prob.shape[:-2], n_steps), dtype=np.uint16)
    came_from = np.zeros((n_steps, n_states), dtype=np.uint16)
    scores = np.empty((n_states, width), dtype=np.float64)
    for channel in np.ndindex(prob.shape[:-2]):
        frames = log_prob[channel].T
        value = frames[0] + log_init
        for t in range(1, n_steps):
            np.take(value, sources, out=scores, mode="clip")
            scores += weights
            pick = scores.argmax(axis=1)
            best = scores[rows, pick]
            origin = sources[rows, pick]

            top = int(value.argmax())
            jump = value[top] + log_impossible
            jumps = (jump > best) | ((jump == best) & (top < origin))
            came_from[t] = np.where(jumps, top, origin)
            value = frames[t] + np.where(jumps, jump, best)

        path = states[channel]
        path[-1] = value.argmax()
        for t in range(n_steps - 2, -1, -1):
            path[t] = came_from[t + 1, path[t + 1]]
    return states


class _SequenceWithSparseViterbi:
    """`librosa.sequence` as `pyin` sees it, with `viterbi` replaced."""

    def __init__(self, sequence: Any) -> None:
        self._sequence = sequence

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sequence, name)

    def viterbi(self, prob: Any, transition: Any, **kwargs: Any) -> Any:
        if set(kwargs) != {"p_init"} or kwargs["p_init"] is None:
            return self._sequence.viterbi(prob, transition, **kwargs)
        return viterbi_sparse(prob, transition, p_init=kwargs["p_init"])


def pyin(y: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
    """`librosa.pyin(y, **kwargs)`: same arguments, same `(f0, voiced_flag, voiced_prob)`, less time.

    Runs the installed librosa's own code against a private copy of its globals, so librosa itself stays
    unpatched for other callers and threads. A librosa that is built differently is called as it is.
    """
    import librosa

    original = librosa.pyin
    code = getattr(original, "__code__", None)
    namespace = getattr(original, "__globals__", {})
    if code is None or original.__closure__ or "viterbi" not in code.co_names or "sequence" not in namespace:
        return original(y, **kwargs)
    fast = types.FunctionType(
        code,
        {**namespace, "sequence": _SequenceWithSparseViterbi(namespace["sequence"])},
        original.__name__,
        original.__defaults__,
    )
    fast.__kwdefaults__ = original.__kwdefaults__
    return fast(y, **kwargs)
