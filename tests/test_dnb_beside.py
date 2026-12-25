"""A finished track next to ours (`dnb/beside.py`): which of its bars stand for which of ours, and the loop made of them."""

from __future__ import annotations

import os

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")

from fl_studio_mcp.dnb import analysis, beside, compare, reference  # noqa: E402
from fl_studio_mcp.dnb.dsp import SR  # noqa: E402
from fl_studio_mcp.dnb.spec import load, merge  # noqa: E402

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


def test_single_contiguous_stretch_loop_closes_without_a_click(tmp_path):
    facts = track(("drop", 12), start_s=0.37)
    audio, _ = beside.loop(tones(tmp_path / "x.wav", facts), facts, [4, 5], 174.0)
    twice = np.concatenate([audio, audio])[:, 0]
    # Single-stretch wrap-around must crossfade both ends instead of dropping to zero before sample 0.
    assert np.abs(np.diff(twice)).max() < 0.3 * 2 * np.pi * 800 / SR * 1.5
    around = np.roll(audio[:, 0], len(audio) // 4)[len(audio) // 4 - 441: len(audio) // 4 + 441]
    assert 0.1 < np.abs(around).max() < 0.45


def test_beside_rejects_missing_file_and_invalid_inputs(tmp_path):
    facts = track(("drop", 4))
    with pytest.raises(ValueError, match="cannot read audio"):
        beside.loop(tmp_path / "missing.wav", facts, [0, 1], 174.0)
    with pytest.raises(ValueError, match="at least 1 bar"):
        beside.bars_for(OURS, ["Drop 1A"], {"bpm": 174.0, "start_s": 0.0, "bars": 0, "parts": []})
    with pytest.raises(ValueError, match="positive"):
        beside.loop(tmp_path / "missing.wav", {**facts, "bpm": 0.0}, [0], 174.0)
    empty, length_s = beside.loop(tmp_path / "missing.wav", facts, [], 174.0)
    assert empty.shape == (0, 2) and length_s == 0.0


def test_analysis_handles_mono_nan_zero_flux_and_section_beat_gaps():
    mono = 0.3 * np.sin(2 * np.pi * 100 * np.arange(5 * SR) / SR)
    r = analysis.read(mono)
    assert r.grid.bars >= 1 and np.isfinite(r.grid.confidence)
    r2d = analysis.read(mono[:, None])
    assert r2d.grid.bars == r.grid.bars
    assert analysis.balance(mono, 0.0, 1.0)[1] > -30.0
    assert analysis._tempo(np.zeros(2048), 155.0, 185.0)[1] == 0.0
    bad = np.stack([mono, mono], axis=1)
    bad[500, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        analysis.read(bad)
    with pytest.raises(ValueError, match="bpm"):
        analysis.read(mono, bpm=0.0)
    with pytest.raises(ValueError, match="first_bar_s"):
        analysis.read(mono, first_bar_s=999.0)
    # Sliced beat_gaps on a later stretch agrees with full-track beat_gaps.
    rng = np.random.default_rng(7)
    t = np.arange(round(0.35 * SR)) / SR
    hit = rng.standard_normal(len(t)) * np.exp(-t * 25)
    sig = np.stack([np.tile(hit, 16)] * 2, axis=1)
    full = analysis.beat_gaps(sig, np.arange(16) * 0.35, 0.35)
    sub = analysis.beat_gaps(sig, np.arange(8, 12) * 0.35, 0.35)
    assert np.allclose(sub, full[8:12], atol=0.1)
    assert len(analysis.beat_gaps(sig, [], 0.35)) == 0


def test_reference_handles_long_sections_eof_growls_and_pure_side_stems(tmp_path):
    bars = 432
    r_long = analysis.Reading(
        analysis.Grid(174.0, 0.0, bars, 10.0),
        np.tile([0.0] + [-np.inf] * 9 + [0.0] + [-np.inf] * 5, bars),
        np.tile([-np.inf] * 4 + [0.0] + [-np.inf] * 7 + [0.0] + [-np.inf] * 3, bars),
        np.full(bars * 16, -np.inf),
        np.full(bars * 16, 29, int), np.zeros(bars * 16, bool), 0.0, np.full(bars * 16, -np.inf),
        np.full((bars, 7), -15.0), np.full(bars, -10.0), np.full(bars, -15.0), np.full(bars, 20.0), np.full((bars, 2), np.nan),
    )
    spans = reference.sections_of(r_long)
    assert any(s.name.endswith("AA") for s in spans)
    # EOF growl slice shorter than 25 ms must not crash _words().
    r_eof = analysis.Reading(
        analysis.Grid(174.0, 0.0, 2, 10.0),
        np.full(32, -np.inf), np.full(32, -np.inf), np.full(32, -np.inf),
        np.zeros(32, int), np.zeros(32, bool), 0.0,
        np.array([-np.inf] * 30 + [-5.0, -np.inf]),
        np.full((2, 7), -30.0), np.full(2, -30.0), np.full(2, -20.0), np.full(2, 20.0), np.full((2, 2), np.nan),
    )
    _, sounds = reference._words(np.zeros((round(30.2 * r_eof.grid.step_s * SR), 2)), r_eof)
    assert "growl_a" in sounds
    # Uniform 15-way vote split (1/15 < 0.08) must still define growl_a instead of returning empty sounds.
    step_s = 15.0 / 174.0
    r_split = analysis.Reading(
        analysis.Grid(174.0, 0.0, 2, 10.0),
        np.full(32, -np.inf), np.full(32, -np.inf), np.full(32, -np.inf),
        np.zeros(32, int), np.zeros(32, bool), 0.0,
        np.array([-5.0 if i < 30 and i % 2 == 0 else -np.inf for i in range(32)]),
        np.full((2, 7), -30.0), np.full(2, -30.0), np.full(2, -20.0), np.full(2, 20.0), np.full((2, 2), np.nan),
    )
    x_split = np.zeros((round(2 * 16 * step_s * SR), 2))
    from fl_studio_mcp.dnb import voices as dnb_voices

    for idx, word in enumerate(reference._WORDS):
        seg = dnb_voices.render("growl", say=word, length_s=2 * step_s, say_s=2 * step_s, ring=0.0)
        at = round(idx * 2 * step_s * SR)
        n = min(len(seg), len(x_split) - at)
        x_split[at:at + n] = seg[:n]
    words_out, split_sounds = reference._words(x_split, r_split)
    assert "growl_a" in split_sounds and int(words_out.max()) <= len(split_sounds)
    # Pure-side (L = -R) float WAV stem cancels in mono inside listen(); _copies must return empty instead of crashing.
    n_samp = round(2 * r_eof.grid.bar_s * SR)
    tone = 0.4 * np.sin(2 * np.pi * 600.0 * np.arange(n_samp) / SR)
    side_wav = tmp_path / "side.wav"
    sf.write(side_wav, np.stack([tone, -tone], axis=1), SR, subtype="FLOAT")
    phrases, copied = reference._copies(side_wav, "growl", r_eof, [0, 1], 29, -5.0)
    assert phrases.patterns == {} and copied == {}
    assert reference.levels(r_eof, [])["rms_db"] == -90.0


def test_compare_clamps_changes_and_invalidates_cache_on_same_mtime_size_change(tmp_path):
    spec = {
        "title": "Clamp", "bpm": 174, "key": "F minor", "mix": {"sub": 11.0}, "master": {"drive_db": 23.0},
        "patterns": {"drums": {"a": {"kick": "x..............."}}, "music": {"a": "pad - - -"}},
        "sections": [{"name": "Intro", "bars": 8, "music": "a", "level": {"music": -59.0}}, {"name": "Drop", "bars": 8, "drums": "a"}],
    }
    song = load(spec)
    ch = compare.changes_of(song, [
        {"mix": {"sub": 3.0}, "drive_db": 3.0, "music": {"Intro": -3.0}},
        {"mix": {"sub": 2.0}},
    ])
    assert ch["mix"]["sub"] == 12.0 and ch["master"]["drive_db"] == 24.0 and ch["sections"]["Intro"]["level"]["music"] == -60.0
    load(merge(spec, ch))
    # Same-mtime overwrite with a different file size must not return stale cached Reading.
    wav = tmp_path / "track.wav"
    t1 = np.arange(5 * SR) / SR
    sf.write(wav, np.stack([0.3 * np.sin(2 * np.pi * 100 * t1)] * 2, axis=1), SR)
    st1 = wav.stat()
    r1, _ = compare.heard(wav, bpm=174.0, first_bar_s=0.0)
    t2 = np.arange(7 * SR) / SR
    sf.write(wav, np.stack([0.3 * np.sin(2 * np.pi * 100 * t2)] * 2, axis=1), SR)
    os.utime(wav, ns=(st1.st_atime_ns, st1.st_mtime_ns))
    r2, _ = compare.heard(wav, bpm=174.0, first_bar_s=0.0)
    assert r2.grid.bars > r1.grid.bars
    with pytest.raises(ValueError, match="cannot read audio"):
        compare.heard(tmp_path / "nope.wav")
