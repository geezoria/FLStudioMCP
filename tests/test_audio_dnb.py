"""Tests for the Drum & Bass groove data + note expansion in tools/audio.py.

These are pure data / arithmetic checks — no audio deps required.
"""

from __future__ import annotations

import pytest

from fl_studio_mcp.tools.audio import DNB_STYLES, _dnb_drum_notes, _reese_bass


def test_dnb_grids_are_32_steps_of_bits():
    assert set(DNB_STYLES) == {"amen", "think", "modern", "halftime", "neuro", "liquid", "jump_up"}
    for style, grid in DNB_STYLES.items():
        for midi_num, hits in grid.items():
            assert len(hits) == 32, f"{style}/{midi_num} has {len(hits)} steps"
            assert all(0 <= h <= 3 for h in hits), f"{style}/{midi_num} has out-of-range velocity tier"


def test_dnb_drum_notes_repeats_scale_linearly():
    one = _dnb_drum_notes("amen", repeats=1)
    two = _dnb_drum_notes("amen", repeats=2)
    assert one, "expected some notes"
    assert len(two) == 2 * len(one)


def test_dnb_drum_notes_time_in_quarters():
    # One loop is 2 bars = 8 quarter-notes; all times must fall inside that.
    notes = _dnb_drum_notes("modern", repeats=1)
    assert max(n["time"] for n in notes) < 8.0
    # Two loops -> up to 16 quarters.
    notes2 = _dnb_drum_notes("modern", repeats=2)
    assert max(n["time"] for n in notes2) < 16.0


def test_dnb_unknown_style_raises():
    with pytest.raises(ValueError):
        _dnb_drum_notes("definitely-not-a-style", 1)


def test_reese_bass_on_root():
    notes = _reese_bass(24, length_bars=2.0, step_bars=0.25)
    assert notes
    assert all(n["midi"] == 24 for n in notes)
    # 2 bars / 0.25-bar steps = 8 notes.
    assert len(notes) == 8


@pytest.mark.parametrize("destinations,expected", [
    ({}, [None]), ({"channel": 4}, [4]), ({"channel": 4, "drum_channel": 0}, [0, 4]),
    ({"drum_channel": 0}, [0, 7]),
    ({"channel": 4, "drum_channel": 0, "bass_channel": 0, "melody_channel": 2}, [0, 2]),
])
def test_flip_groups_layers_and_clears_once_per_target(destinations, expected, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from fl_studio_mcp import bridge_client
    from fl_studio_mcp.tools import audio
    from test_fl_windows import Registrar
    path = tmp_path/"fake.flac"
    path.touch()
    monkeypatch.setattr(bridge_client, "get_client", lambda: SimpleNamespace(
        call=lambda action: {"selected_channel": 7}))
    monkeypatch.setattr(audio, "_check_audio_deps", lambda *_: None)
    monkeypatch.setattr(audio, "analyze_audio", lambda *a, **k: SimpleNamespace(
        key_root="C", key_scale="major", notes=[1], tempo_bpm=100))
    monkeypatch.setattr(audio, "drop_low_confidence", lambda notes, **k: notes)
    monkeypatch.setattr(audio, "snap_to_scale", lambda notes, **k: notes)
    monkeypatch.setattr(audio, "notes_as_piano_roll", lambda *a, **k: [
        {"midi": 64, "time_bars": 0, "duration_bars": .25, "velocity": .8}])
    calls = []
    def stage(actions, *, channel, pattern, wait_sec, require_target):
        assert require_target
        assert pattern == 3 and actions[0] == {"action": "clear"} and len(actions) == 2
        calls.append((channel, actions[1]["notes"]))
        return {"ok": True, "state": {"count": len(calls[-1][1])}}
    monkeypatch.setattr(audio, "stage_and_run", stage)
    r = Registrar()
    audio.register(r)
    result = r.tools["song_to_dnb_flip"](str(path), pattern=3, **destinations)
    assert result["ok"] and [c for c, _ in calls] == expected
    assert result["notes_written"] == sum(len(notes) for _, notes in calls)
    assert 64 in [n["midi"] for n in calls[-1][1]]
    r.tools["gen_emit_dnb_groove"](channel=0, pattern=3)
    assert calls[-1][0] == 0
    r.tools["audio_melody_to_piano_roll"](str(path), channel=4, pattern=3)
    assert calls[-1][0] == 4


def test_loudness_tools_report_missing_deps_and_missing_files(monkeypatch, tmp_path):
    from fl_studio_mcp.tools import audio
    from test_fl_windows import Registrar

    r = Registrar()
    audio.register(r)
    monkeypatch.setattr(audio, "_check_loudness_deps", lambda: 'install flmcp-studio[audio]')
    assert r.tools["audio_loudness_report"]("x.wav") == {"ok": False, "error": "install flmcp-studio[audio]"}
    assert r.tools["audio_compare_reference"]("a.wav", "b.wav") == {
        "ok": False, "error": "install flmcp-studio[audio]"}

    monkeypatch.setattr(audio, "_check_loudness_deps", lambda: None)
    missing = str(tmp_path / "missing.wav")
    existing = tmp_path / "exists.wav"
    existing.touch()
    assert r.tools["audio_loudness_report"](missing)["ok"] is False
    assert "mix_path" in r.tools["audio_compare_reference"](missing, str(existing))["error"]
    assert "reference_path" in r.tools["audio_compare_reference"](str(existing), missing)["error"]
