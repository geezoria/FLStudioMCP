"""`pitch_tracking` must give exactly what librosa gives, only sooner."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
librosa = pytest.importorskip("librosa")

from fl_studio_mcp import pitch_tracking  # noqa: E402

SR = 22050
PYIN_ARGS = {"fmin": 65.0, "fmax": 1200.0, "sr": SR, "frame_length": 2048, "hop_length": 256}


def _signal(kind: str) -> "np.ndarray":
    t = np.arange(SR) / SR
    rng = np.random.default_rng(7)
    if kind == "silence":
        return np.zeros(t.size, dtype=np.float32)
    if kind == "noise":
        return rng.normal(0, 0.2, t.size).astype(np.float32)
    if kind == "octave_jumps":  # further per frame than pYIN allows
        freq = np.where((t * 8).astype(int) % 2, 130.0, 900.0)
        gate = 1.0
    else:
        freq = 220.0 * 2 ** (np.floor(t * 5) % 7 / 12 + 0.03 * np.sin(2 * np.pi * 5.5 * t))
        gate = np.sin(np.pi * ((t * 5) % 1)) > 0.3
    tone = np.sin(2 * np.pi * np.cumsum(freq) / SR) + rng.normal(0, 0.02, t.size)
    return (0.5 * tone * gate).astype(np.float32)


@pytest.mark.parametrize("kind", ["sung", "octave_jumps", "noise", "silence"])
def test_pyin_is_identical_to_librosa(kind: str):
    y = _signal(kind)
    for ours, theirs in zip(pitch_tracking.pyin(y, **PYIN_ARGS), librosa.pyin(y, **PYIN_ARGS), strict=True):
        assert ours.dtype == theirs.dtype
        np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_viterbi_sparse_is_identical_to_librosa(dtype):
    rng = np.random.default_rng(3)
    for round_no in range(30):
        n = int(rng.integers(2, 24))
        # Rows with one to n possible targets, so that forced impossible jumps come up too.
        transition = rng.random((n, n)) * (rng.random((n, n)) < rng.uniform(0.05, 1.0))
        transition[np.arange(n), rng.integers(0, n, n)] += 0.5
        transition /= transition.sum(axis=1, keepdims=True)
        prob = rng.random((2, n, 40)).astype(dtype)
        prob[rng.random(prob.shape) < 0.6] = 0
        if round_no % 3 == 0:  # many equal scores
            prob, transition = np.round(prob), np.eye(n)
        p_init = np.full(n, 1 / n)
        np.testing.assert_array_equal(
            pitch_tracking.viterbi_sparse(prob, transition, p_init=p_init),
            librosa.sequence.viterbi(prob, transition, p_init=p_init),
        )


def test_pyin_leaves_librosa_unpatched(monkeypatch: pytest.MonkeyPatch):
    calls: list[int] = []
    real = pitch_tracking.viterbi_sparse
    monkeypatch.setattr(pitch_tracking, "viterbi_sparse", lambda *a, **k: calls.append(1) or real(*a, **k))
    viterbi = librosa.sequence.viterbi
    pitch_tracking.pyin(_signal("sung"), **PYIN_ARGS)
    assert calls == [1]
    assert librosa.sequence.viterbi is viterbi
    librosa.pyin(_signal("sung"), **PYIN_ARGS)
    assert calls == [1]


def test_pyin_calls_a_differently_built_librosa_as_it_is(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(librosa, "pyin", lambda y, **kwargs: ("theirs", y, kwargs))
    assert pitch_tracking.pyin("audio", fmin=65.0) == ("theirs", "audio", {"fmin": 65.0})
