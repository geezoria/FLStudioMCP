"""What `dnb/take.py` hears, checked with humming and mouth beats made of known notes."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
signal = pytest.importorskip("scipy.signal")
sf = pytest.importorskip("soundfile")

from fl_studio_mcp.dnb import fit, listen, take, theme  # noqa: E402

RATE = 44100
# Two bars at 87 BPM in E minor: (16th, length, note).
TUNE = [(0, 4, 64), (4, 2, 67), (6, 2, 69), (8, 6, 71), (16, 4, 69), (20, 2, 67), (22, 2, 66), (24, 6, 64)]
BEAT = [(0, "kick"), (2, "hat"), (4, "snare"), (6, "hat"), (10, "kick"), (12, "snare"), (14, "hat")]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pitch_blocks_keep_every_lag_at_boundaries(dtype):
    x = np.random.default_rng(42).standard_normal(270 * listen.HOP).astype(dtype)
    actual = listen._yin(x)
    lags = actual.shape[1]
    frames = listen._frames(x, listen._WINDOW + lags)
    size = listen.fft.next_fast_len(listen._WINDOW + 2 * lags)
    expected = listen._yin_frames(frames, size, lags)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pitch_path_glide_tie_uses_first_predecessor(dtype):
    cost = np.array([[0, .04], [.08, 0]], dtype=dtype)
    assert listen._path(cost).tolist() == [0, 1]


def test_pitch_path_matches_exhaustive_search():
    """Compare with all possible predecessors, including boundary bins and ties."""
    rng = np.random.default_rng(38)
    for count, bins in ((1, 1), (12, 3), (40, 35)):
        for cost in (rng.random((count, bins)), rng.integers(0, 5, (count, bins)) * 0.01,
                     np.zeros((count, bins))):
            total = cost[0]
            paths = [[i] for i in range(bins)]
            for row in cost[1:]:
                # Jump first, then predecessors from left to right.
                best = int(total.argmin())
                next_paths, next_total = [], []
                for i, value in enumerate(row):
                    options = [(total[best] + listen._JUMP, best)]
                    options.extend((v + abs(i - j) * listen._GLIDE, j) for j, v in enumerate(total))
                    fee, source = min(options, key=lambda x: x[0])
                    next_paths.append(paths[source] + [i])
                    next_total.append(fee + value)
                total, paths = np.array(next_total), next_paths
            assert listen._path(cost).tolist() == paths[total.argmin()]


def hum(notes, step_s, *, before_s=0.3, late_s=(), cents=0.0, after_s=0.4):
    """A voice on 'du': overtones, a little vibrato, a scoop into every note, breath."""
    noise = np.random.default_rng(1)
    end = max(step + length for step, length, _ in notes) * step_s
    x = 0.002 * noise.standard_normal(round((before_s + end + after_s) * RATE))
    for i, (step, length, midi) in enumerate(notes):
        late = late_s[i % len(late_s)] if len(late_s) else 0.0
        t = np.arange(round((length * step_s - 0.05) * RATE)) / RATE
        bend = cents / 100 - 0.6 * np.exp(-t / 0.02) + 0.15 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1, t / 0.3)
        phase = 2 * np.pi * np.cumsum(440 * 2 ** ((midi + bend - 69) / 12)) / RATE
        voice = sum(0.5 ** k * np.sin((k + 1) * phase) for k in range(6))
        at = round((before_s + step * step_s + late) * RATE)
        x[at:at + len(t)] += 0.2 * voice * np.minimum(1, t / 0.015) * np.minimum(1, (t[-1] - t) / 0.03)
    return x


def mouth(hits, step_s, *, before_s=0.2):
    noise = np.random.default_rng(2)
    x = 0.0005 * noise.standard_normal(round((before_s + (hits[-1][0] + 4) * step_s) * RATE))
    t = np.arange(round(0.16 * RATE)) / RATE
    hiss = noise.standard_normal(len(t))
    sounds = {
        "kick": np.sin(2 * np.pi * np.cumsum(60 + 120 * np.exp(-t / 0.02)) / RATE) * np.exp(-t / 0.05),
        "snare": 0.6 * signal.sosfilt(signal.butter(2, (700, 5000), "bandpass", fs=RATE, output="sos"), hiss) * np.exp(-t / 0.045),
        # 'ts': a hiss from 4 kHz on that lasts a moment.
        "hat": 0.35 * signal.sosfilt(signal.butter(2, 4500, "highpass", fs=RATE, output="sos"), hiss) * np.exp(-t / 0.04),
    }
    for step, drum in hits:
        at = round((before_s + step * step_s) * RATE)
        x[at:at + len(t)] += 0.5 * sounds[drum]
    return x


@pytest.fixture
def hear(tmp_path):
    def run(x, kind, **options):
        sf.write(tmp_path / "take.wav", x, RATE)
        return take.hear(tmp_path / "take.wav", kind, **options)

    return run


def tune_of(heard):
    return [(n["step"], n["midi"]) for n in heard["notes"]]


# --- humming ------------------------------------------------------------------------------------


@pytest.mark.parametrize("bpm", (84, 96))
def test_a_tune_hummed_without_a_metronome_lands_on_the_grid(hear, bpm):
    # A beat of the hum is two beats of a track at 174; the hands of a person are a bit off.
    heard = hear(hum(TUNE, 15 / bpm, late_s=(0.012, -0.01, 0.0, 0.015)), "melody")
    assert tune_of(heard) == [(2 * step, midi) for step, _, midi in TUNE]
    assert heard["bars"] == 4 and heard["key"] == "E minor"
    assert heard["heard"]["heard_bpm"] == pytest.approx(bpm, rel=0.03)
    assert theme.read(theme.of_take(heard)).melody.bars == 4


def test_a_tune_moves_into_the_key_of_the_track(hear):
    x = hum(TUNE, 15 / 87)
    there = hear(x, "melody", key="A minor")
    assert there["key"] == "A minor" and there["heard"]["key"] == "E minor"
    assert {(b - a) % 12 for (_, a), (_, b) in zip(tune_of(hear(x, "melody")), tune_of(there), strict=True)} == {5}


def test_singing_over_the_track_keeps_its_key_whatever_the_voice_does(hear):
    # A third of a semitone flat, in the scale of A minor: with the track playing it stays A minor.
    heard = hear(hum(TUNE, 15 / 87, cents=-35), "melody", key="G major", over_track=True, click=take.Click(87, 0.3, 2))
    assert heard["key"] == "G major" and "moved" not in heard["heard"]
    assert [midi for _, midi in tune_of(heard)] == [midi for _, _, midi in TUNE]


def test_a_click_forgives_a_late_voice_and_a_pickup_opens_the_next_round(hear):
    pickup = [(0, 4, 64), (8, 4, 67), (16, 4, 69), (24, 4, 71), (30, 2, 62)]
    x = hum(pickup, 15 / 87, before_s=0.3 + 0.05)
    assert tune_of(hear(x, "melody", click=take.Click(87, 0.3, 2))) == [(step, midi) for step, _, midi in pickup]
    # The loop started two 16ths later: what came before the bar line leads into the next round.
    early = hear(hum([(0, 2, 62), (2, 4, 64), (10, 4, 67), (18, 4, 69), (26, 4, 71)], 15 / 87),
                 "melody", click=take.Click(87, 0.3 + 2 * 15 / 87, 2))
    assert tune_of(early) == [(step, midi) for step, _, midi in pickup]


def test_a_bass_line_goes_down_to_where_a_sub_plays(hear):
    heard = hear(hum(TUNE, 15 / 87), "bass")
    low = theme.read(theme.of_take(heard)).bass
    assert 26 <= min(n.midi for n in low.notes) < 38
    assert [n.midi % 12 for n in low.notes] == [midi % 12 for _, _, midi in TUNE]


@pytest.mark.parametrize(("steps", "bars", "want"), [
    ([0, 16, 40], None, (4, 0)),
    ([0, 16, 32], None, (2, 0)),        # a last note on the next bar line closes the tune
    ([0, 16, 38], None, (4, 0)),        # but not one that stands somewhere in the bar
    ([12, 16, 32, 40], None, (2, 16)),  # a pickup makes room for nobody
    ([0, 5], 3, (4, 0)),
])
def test_how_long_a_tune_is(steps, bars, want):
    assert take._round(steps, bars) == want


def test_a_waltz_is_stretched_to_four_beats():
    assert [take._straight(step, 3) for step in (0, 2, 4, 8, 12, 16)] == [0, 4, 8, 12, 16, 24]


# --- beats and noises ---------------------------------------------------------------------------


def test_a_mouth_beat_becomes_grids(hear):
    twice = BEAT + [(step + 16, drum) for step, drum in BEAT]
    for options in ({}, {"click": take.Click(174, 0.2, 2)}):
        heard = hear(mouth(twice, 15 / 174), "drums", **options)
        grids = theme.of_take(heard)["drums"]
        assert heard["bars"] == 2 and set(grids) == {"kick", "snare", "top"}
        assert grids["kick"] == "x.........x..... | x.........x....."
        assert grids["snare"] == "....x.......x... | ....x.......x..."
        assert grids["top"].replace("o", "x") == "..x...x.......x. | ..x...x.......x."


def test_growls_keep_their_place_and_their_piece_of_the_recording(hear, tmp_path):
    noise = np.random.default_rng(3).standard_normal(round(1.6 * RATE))
    x = np.zeros_like(noise)
    for a, b in ((0.2, 0.5), (0.8895, 1.2)):  # half a bar apart
        x[round(a * RATE):round(b * RATE)] = 0.2 * noise[round(a * RATE):round(b * RATE)]
    heard = hear(x, "growl", click=take.Click(174, 0.2, 1))
    assert [part["step"] for part in heard["parts"]] == [0, 8]
    assert [part["start_s"] for part in heard["parts"]] == pytest.approx([0.2, 0.89], abs=0.03)
    voice = theme.of_take(heard, tmp_path / "take.wav")["growl"]
    assert voice[1]["file"].endswith("take.wav") and voice[1]["step"] == 8
    with pytest.raises(ValueError, match="needs its recording"):
        theme.of_take(heard)


def test_what_cannot_be_heard_says_what_to_do(hear):
    with pytest.raises(ValueError, match="silent.*microphone"):
        hear(np.zeros(RATE), "melody")
    with pytest.raises(ValueError, match="hum on"):
        hear(0.1 * np.random.default_rng(4).standard_normal(RATE), "melody")
    with pytest.raises(ValueError, match="no beat heard"):
        hear(mouth([(0, "kick")], 15 / 174), "drums")
    with pytest.raises(ValueError, match="kind must be one of melody, bass, drums, growl"):
        hear(np.zeros(RATE), "song")


def test_the_scale_of_a_tune_and_its_relative():
    assert fit.relative("G major") == "E minor" and fit.relative("E minor") == "E minor"
    heard = fit.tuned([64.4, 67.38, 69.42, 71.4, 66.4], [1, 1, 1, 2, 0.5])
    assert heard.notes == (64, 67, 69, 71, 66) and heard.cents == pytest.approx(40, abs=4)


def test_drum_hits_handles_exact_hop_multiple_length():
    from fl_studio_mcp.dnb import listen

    x = np.zeros(128 * 100)
    x[-1] = 1.0
    assert isinstance(listen.drum_hits(x), list)


def test_listen_rejects_non_finite_audio():
    from fl_studio_mcp.dnb import listen

    for bad in (np.full(5000, np.nan), np.full(5000, np.inf)):
        for fn in (listen.follow, listen.sung_notes, listen.drum_hits):
            with pytest.raises(ValueError, match="non-finite"):
                fn(bad)


def test_take_major_flat_keys_and_param_validation(tmp_path):
    assert take._major("Bb minor") == "C# major"
    assert take._major("Eb minor") == "F# major"
    assert take._major("C major") == "C major"
    for bad_click in ({"bpm": 0}, {"bpm": float("nan")}, {"bpm": True}, {"bpm": 174, "bars": 0}, {"bpm": 174, "bars": True}):
        with pytest.raises(ValueError):
            take.Click(**bad_click)
    wav = tmp_path / "tone.wav"
    sf.write(wav, 0.3 * np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE), RATE)
    for opts in ({"bpm": 0}, {"bpm": -10}, {"start_s": -1}, {"length_s": 0.0}, {"length_s": -1.0}):
        with pytest.raises(ValueError):
            take.hear(wav, "melody", **opts)


@pytest.mark.parametrize("sr", (8000, 96000))
def test_take_hear_handles_extreme_sample_rates_and_clipped_audio(tmp_path, sr):
    t = np.arange(2 * sr) / sr
    fp = tmp_path / f"tone_{sr}.wav"
    sf.write(fp, np.stack([0.3 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1), sr)
    heard = take.hear(fp, "melody")
    assert heard["notes"] and heard["notes"][0]["midi"] % 12 == 9
    clipped = tmp_path / "clipped.wav"
    sf.write(clipped, np.sign(np.sin(2 * np.pi * 220 * np.arange(2 * RATE) / RATE)), RATE)
    heard_clip = take.hear(clipped, "melody")
    assert heard_clip["notes"] and heard_clip["notes"][0]["midi"] % 12 == 9
