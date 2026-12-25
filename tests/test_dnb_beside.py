"""A finished track next to ours (`dnb/beside.py`): which of its bars stand for which of ours, and the loop made of them."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")

from fl_studio_mcp.dnb import beside  # noqa: E402
from fl_studio_mcp.dnb.dsp import SR  # noqa: E402
from fl_studio_mcp.dnb.spec import load  # noqa: E402

OURS = load({
    "title": "Ours", "bpm": 174, "key": "F minor",
    "patterns": {"drums": {"a": {"kick": "x.........x.....", "snare": "....x.......x..."}}, "sub": {"a": "F1 F1 F#1 F1"}},
    "sections": [
        {"name": "Intro", "bars": 4}, {"name": "Build 1", "bars": 4}, {"name": "Drop 1A", "bars": 4, "drums": "a", "sub": "a"},
        {"name": "Drop 1B", "bars": 8, "drums": "a", "sub": "a"}, {"name": "Break 1", "bars": 4}, {"name": "Build 2", "bars": 2},
        {"name": "Drop 2A", "bars": 4, "drums": "a", "sub": "a"}, {"name": "Mine", "bars": 2, "drums": "a", "sub": "a"}, {"name": "Outro", "bars": 2}],
})


def track(*parts, bpm=174.0, start_s=0.0):
    """A finished track with these `(kind, bars)`."""
    found, at = [], 0
    for kind, bars in parts:
        found.append({"name": kind, "kind": kind, "start": at, "bars": bars})
        at += bars
    return {"bpm": bpm, "start_s": start_s, "bars": at, "lufs": -5.0, "parts": found}


THEIRS = track(("intro", 16), ("build", 8), ("drop", 8), ("drop", 8), ("breakdown", 8), ("build", 8), ("drop", 16), ("outro", 4))


@pytest.mark.parametrize(("names", "bars"), [
    (["Intro"], range(0, 4)),
    (["Build 1"], range(20, 24)),  # ends in the drop, as theirs does
    (["Drop 1A"], range(24, 28)), (["Drop 1B"], range(28, 36)),
    (["Break 1"], range(40, 44)), (["Build 2"], range(54, 56)),
    (["Drop 2A"], range(56, 60)), (["Mine"], range(60, 62)),  # by what plays in it, it goes on with the drop
    (["Drop 1B", "Break 1"], [*range(28, 36), *range(40, 44)]),
])
def test_every_section_has_its_counterpart(names, bars):
    assert beside.bars_for(OURS, names, THEIRS) == list(bars)


def test_the_whole_track_has_as_many_bars_as_ours():
    bars = beside.bars_for(OURS, None, THEIRS)
    assert len(bars) == OURS.bars and max(bars) < THEIRS["bars"]
    assert beside.stretches(bars)[0] == {"first": 0, "bars": 4}


def test_a_track_of_another_form_still_has_something_to_hear():
    short = track(("intro", 2), ("drop", 6), ("outro", 2))
    assert beside.bars_for(OURS, ["Drop 1B"], short) == [6, 7, 2, 3, 4, 5, 6, 7]  # goes round in the drop
    assert beside.bars_for(OURS, ["Drop 2A"], short) == [2, 3, 4, 5]  # its only drop
    assert beside.bars_for(OURS, ["Break 1"], short) == [0, 1, 0, 1]  # no breakdown: what is calm
    calm = track(("breakdown", 32))
    found = beside.bars_for(OURS, ["Drop 2A"], calm)
    assert len(found) == 4 and found[0] % 4 == 0 and max(found) < 32  # no drop: about as far into the track


def test_from_a_bar_on_it_stays_inside_the_track():
    assert beside.bars_for(OURS, ["Drop 1A"], THEIRS, 30) == [30, 31, 32, 33]
    assert beside.bars_for(OURS, ["Drop 1A"], THEIRS, 999) == [72, 73, 74, 75]
    assert beside.bars_for(OURS, ["Drop 1A"], THEIRS, -5) == [0, 1, 2, 3]


def tones(path, facts, seconds=None):
    """A track in which every bar is a tone of its own: bar n is at 300 + 100 n Hz."""
    bar_s = 240.0 / facts["bpm"]
    t = np.arange(round((seconds or facts["start_s"] + facts["bars"] * bar_s) * SR)) / SR
    bar = np.floor((t - facts["start_s"]) / bar_s)
    turned = np.cumsum(np.where(bar >= 0, 300 + 100 * bar, 0.0)) / SR  # The tone changes without a jump of its own.
    x = 0.3 * np.sin(2 * np.pi * turned)
    sf.write(path, np.stack([x, x], axis=1), SR, subtype="FLOAT")
    return path


def heard(audio, bars):
    """The bar each of the `bars` equal pieces comes from, by its tone; None where it is silent."""
    out = []
    for piece in np.array_split(audio[:, 0], bars):
        middle = piece[len(piece) // 4: len(piece) * 3 // 4]
        size = np.abs(np.fft.rfft(middle * np.hanning(len(middle))))
        hz = np.argmax(size) * SR / len(middle)
        out.append(round((hz - 300) / 100) if np.abs(middle).max() > 0.01 else None)
    return out


def test_the_loop_has_exactly_our_length_and_plays_the_bars_in_order(tmp_path):
    facts = track(("drop", 12), start_s=0.37)
    audio, length_s = beside.loop(tones(tmp_path / "x.wav", facts), facts, [4, 5, 9, 2], 174.0)
    assert length_s == pytest.approx(4 * 240 / 174) and len(audio) == round(length_s * SR)
    assert heard(audio, 4) == [4, 5, 9, 2]


def test_pieces_meet_and_the_loop_closes_without_a_click(tmp_path):
    facts = track(("drop", 12), start_s=0.37)
    audio, _ = beside.loop(tones(tmp_path / "x.wav", facts), facts, [4, 9], 174.0)
    twice = np.concatenate([audio, audio])[:, 0]
    # Nothing jumps further than the highest of the tones does by itself.
    assert np.abs(np.diff(twice)).max() < 0.3 * 2 * np.pi * 1200 / SR * 1.5
    # No hole or bump where they meet: 2 ms on either side are about as loud as the rest.
    for at in (0, len(audio) // 2):
        around = np.roll(audio[:, 0], len(audio) // 4 - at)[len(audio) // 4 - 441: len(audio) // 4 + 441]
        assert 0.1 < np.abs(around).max() < 0.45


@pytest.mark.parametrize(("bpm", "ours"), [(172.0, True), (176.0, True), (140.0, False)])
def test_it_runs_at_our_tempo_when_that_is_near(tmp_path, bpm, ours):
    facts = track(("drop", 6), bpm=bpm)
    audio, length_s = beside.loop(tones(tmp_path / "x.wav", facts), facts, [1, 2], 174.0)
    assert length_s == pytest.approx(2 * 240 / (174.0 if ours else bpm)) and len(audio) == pytest.approx(length_s * SR, abs=1)
    assert np.abs(audio).max() == pytest.approx(0.3, abs=0.02)


def test_a_file_that_ends_early_is_silent_after_that(tmp_path):
    facts = track(("drop", 6), start_s=-0.01)  # its first beat is cut off, too
    path = tones(tmp_path / "x.wav", facts, seconds=2.5 * 240 / 174)
    audio, _ = beside.loop(path, facts, [0, 1, 4], 174.0)
    assert heard(audio, 3) == [0, 1, None]
