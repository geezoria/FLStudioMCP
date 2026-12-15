"""Tests for Reference Blueprint Song Arranger & Audio Structure Extractor (`song_arranger.py`)."""

from __future__ import annotations

import math
import subprocess
import sys
import textwrap
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from fl_studio_mcp import (
    audio_synth,
    flp_automation,
    flp_builder,
    flp_parser,
    session_console,
    song_arranger,
)
from fl_studio_mcp.tools.project import get_tx_manager


@pytest.fixture(autouse=True)
def _cleanup_pending_txs():
    """Ensure pending transactions from preview-only tests never accumulate across tests."""
    mgr = get_tx_manager()
    before = {t["tx_id"] for t in mgr.pending()}
    yield
    for t in mgr.pending():
        if t["tx_id"] not in before:
            try:
                mgr.abort(t["tx_id"])
            except ValueError:
                pass


def _make_sketch_flp(path: Path, *, tempo: float = 128.0, ppq: int = 96) -> Path:
    """Create a realistic 4-bar FLP sketch with drums, 808 bass, chords, and lead."""
    kick_notes = [
        {"channel": 0, "midi": 60, "start_bar": b + off, "length_bars": 0.125, "velocity": 0.92}
        for b in range(4) for off in (0.0, 0.25, 0.5, 0.75)
    ]
    snare_notes = [
        {"channel": 1, "midi": 60, "start_bar": b + off, "length_bars": 0.125, "velocity": 0.88}
        for b in range(4) for off in (0.25, 0.75)
    ]
    hat_notes = [
        {"channel": 2, "midi": 60, "start_bar": b + s * 0.0625, "length_bars": 0.0625, "velocity": 0.72}
        for b in range(4) for s in range(16)
    ]
    bass_notes = [
        {"channel": 3, "midi": pitch, "start_bar": float(b), "length_bars": 0.5, "velocity": 0.9}
        for b, pitch in enumerate((33, 29, 36, 31))
    ]
    chord_notes = []
    for b, triad in enumerate(((57, 60, 64), (53, 57, 60), (60, 64, 67), (55, 59, 62))):
        for midi in triad:
            chord_notes.append({"channel": 4, "midi": midi, "start_bar": float(b), "length_bars": 0.95, "velocity": 0.76})
    lead_notes = [
        {"channel": 5, "midi": pitch, "start_bar": b + off, "length_bars": 0.25, "velocity": 0.85}
        for b in range(4) for off, pitch in ((0.0, 69), (0.25, 72), (0.5, 76), (0.75, 74))
    ]

    flp_builder.build_flp(
        path,
        tempo=tempo,
        ppq=ppq,
        title="Sketch Loop",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1, "color": "orange"},
            {"name": "Snare", "kind": "sampler", "mixer_track": 2, "color": "yellow"},
            {"name": "HiHat", "kind": "sampler", "mixer_track": 3, "color": "teal"},
            {"name": "808 Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 4, "color": "purple"},
            {"name": "Piano Chords", "kind": "generator", "plugin": "FLEX", "mixer_track": 5, "color": "blue"},
            {"name": "Lead Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 6, "color": "red"},
        ],
        patterns=[
            {"index": 1, "name": "Drums Loop", "notes": kick_notes + snare_notes + hat_notes},
            {"index": 2, "name": "Music Loop", "notes": bass_notes + chord_notes + lead_notes},
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0},
            {"pattern": 2, "track": 2, "start_bar": 1.0, "length_bars": 4.0},
        ],
        dry_run=False,
    )
    return path


def _make_structured_reference_wav(path: Path, *, bpm: float = 120.0, sr: int = 22050) -> Path:
    """Synthesize a 20-bar reference WAV with distinct Intro (4) -> Build (4) -> Drop (8) -> Outro (4)."""
    import numpy as np

    sec_per_bar = 4.0 * 60.0 / bpm  # 2.0 s at 120 BPM
    total_bars = 20
    n_total = int(round(total_bars * sec_per_bar * sr))
    t = np.arange(n_total, dtype=np.float64) / sr
    y = np.zeros(n_total, dtype=np.float64)
    rng = np.random.default_rng(12345)

    def _slice(b0: int, b1: int) -> tuple[int, int]:
        return int(round(b0 * sec_per_bar * sr)), int(round(b1 * sec_per_bar * sr))

    # Bars 0..4 (Intro): soft low-frequency sine pad (220 Hz, amplitude 0.06, smooth)
    i0, i1 = _slice(0, 4)
    y[i0:i1] = 0.06 * np.sin(2.0 * math.pi * 220.0 * t[i0:i1])

    # Bars 4..8 (Verse / Build): medium pulsed chords + quarter-note transients + rising gain
    i0, i1 = _slice(4, 8)
    tl = t[i0:i1] - t[i0]
    ramp = np.linspace(0.18, 0.34, i1 - i0)
    pulse = 0.5 + 0.5 * np.maximum(0.0, np.sin(2.0 * math.pi * (bpm / 60.0) * tl))
    y[i0:i1] = ramp * pulse * (
        0.6 * np.sin(2.0 * math.pi * 440.0 * tl) + 0.4 * np.sin(2.0 * math.pi * 660.0 * tl)
    )

    # Bars 8..16 (Drop): loud broadband punchy kicks + sharp 8th/16th hats + bright harmonics
    i0, i1 = _slice(8, 16)
    tl = t[i0:i1] - t[i0]
    beat_sec = 60.0 / bpm
    sig = 0.35 * np.sin(2.0 * math.pi * 110.0 * tl) + 0.25 * np.sin(2.0 * math.pi * 1320.0 * tl)
    # Add sharp rhythmic transients every 8th note (8 onsets/bar!)
    step_sec = beat_sec / 2.0
    for step_idx in range(int((tl[-1] + 1e-6) / step_sec)):
        s_idx = int(round(step_idx * step_sec * sr))
        burst_len = min(int(0.04 * sr), len(sig) - s_idx)
        if burst_len > 8:
            env = np.exp(-np.arange(burst_len) / (0.008 * sr))
            sig[s_idx:s_idx + burst_len] += 0.55 * env * rng.standard_normal(burst_len)
    y[i0:i1] = np.clip(sig, -0.95, 0.95)

    # Bars 16..20 (Outro): quiet dark pad fading down
    i0, i1 = _slice(16, 20)
    fade = np.linspace(0.07, 0.02, i1 - i0)
    y[i0:i1] = fade * np.sin(2.0 * math.pi * 180.0 * t[i0:i1])

    pcm = np.round(np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_lazy_imports_of_new_modules():
    """Importing midi_io, midi_to_flp, and song_arranger must NOT pull in heavy audio libraries."""
    code = textwrap.dedent(
        """
        import sys
        import fl_studio_mcp.midi_io
        import fl_studio_mcp.midi_to_flp
        import fl_studio_mcp.song_arranger
        heavy = [
            m for m in (
                'numpy', 'scipy', 'soundfile', 'librosa', 'sounddevice',
                'torch', 'demucs', 'basic_pitch', 'mido', 'pretty_midi',
            )
            if m in sys.modules
        ]
        assert not heavy, f"heavy deps imported eagerly: {heavy!r}"
        print("OK")
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, f"stdout={r.stdout!r} stderr={r.stderr!r}"
    assert r.stdout.strip() == "OK"


def test_arrangement_templates_schema():
    expected = {"pop_standard", "trap_banger", "house_club", "dnb_roller", "edm_festival"}
    assert set(song_arranger.ARRANGEMENT_TEMPLATES) == expected
    for name, sections in song_arranger.ARRANGEMENT_TEMPLATES.items():
        assert len(sections) >= 6, name
        for sec in sections:
            assert isinstance(sec["name"], str) and sec["name"]
            assert isinstance(sec["bars"], int) and sec["bars"] >= 4
            assert 0.0 <= sec["density"] <= 1.0
            assert 0.0 <= sec["energy_target"] <= 1.0
            assert isinstance(sec["active_roles"], list) and sec["active_roles"]
            assert sec["transition_in"] in ("riser", "fill", "impact", None)
            assert isinstance(sec["filter_sweep"], bool)


def test_extract_audio_structure_segments_and_console_curve(tmp_path):
    wav_path = _make_structured_reference_wav(tmp_path / "reference_20bars.wav", bpm=120.0)
    bp = song_arranger.extract_audio_structure(wav_path, bpm=120.0, min_section_bars=4, max_sections=16)
    assert bp["ok"] is True
    assert bp["bpm"] == pytest.approx(120.0)
    assert bp["beats_per_bar"] == 4.0
    assert bp["total_bars"] == 20
    assert len(bp["sections"]) == 4

    # Verify exact 4-bar / 4-bar / 8-bar / 4-bar boundaries!
    assert [(s["start_bar"], s["end_bar"], s["bars"]) for s in bp["sections"]] == [
        (1, 5, 4), (5, 9, 4), (9, 17, 8), (17, 21, 4),
    ]
    names = [s["name"] for s in bp["sections"]]
    assert names[0] == "Intro"
    assert names[1] in ("Build", "Pre-Chorus", "Verse")
    assert names[2] in ("Drop", "Chorus")
    assert names[3] == "Outro"

    # Drop must have clearly higher energy, brightness, and density than Intro & Outro.
    intro, _mid, drop, outro = bp["sections"]
    assert drop["energy_lufs"] > intro["energy_lufs"] + 6.0
    assert drop["energy_lufs"] > outro["energy_lufs"] + 6.0
    assert drop["density"] > intro["density"]
    assert drop["brightness"] > intro["brightness"]
    assert isinstance(drop["active_roles_hint"], list) and drop["active_roles_hint"]

    # Session Console compatibility check!
    curve = bp["energy_curve"]
    assert curve["axis_unit"] == "bar"
    assert len(curve["sections"]) == 4
    assert len(curve["reference"]) == 21
    html = session_console.build_console_html({"energy": curve})
    assert "flmcp-initial-state" in html

    # Also test automatic BPM detection (bpm=None).
    bp_auto = song_arranger.extract_audio_structure(wav_path, bpm=None, min_section_bars=4)
    assert bp_auto["ok"] is True and bp_auto["bpm"] > 0 and bp_auto["sections"]

    # Validation errors
    with pytest.raises(FileNotFoundError):
        song_arranger.extract_audio_structure(tmp_path / "missing.wav")
    with pytest.raises(ValueError, match="min_section_bars"):
        song_arranger.extract_audio_structure(wav_path, min_section_bars=0)


def test_arrange_song_preview_default_leaves_file_untouched_and_tx_pending(tmp_path):
    proj = _make_sketch_flp(tmp_path / "pop_sketch.flp")
    orig_bytes = proj.read_bytes()
    assets = tmp_path / "assets"

    res = song_arranger.arrange_song_from_blueprint(
        proj,
        template="pop_standard",
        include_fills=True,
        include_transitions=True,
        include_automation=True,
        assets_dir=assets,
        commit=False,
    )
    assert res["ok"] is True
    assert res["committed"] is False
    assert res["commit"] is None
    assert proj.read_bytes() == orig_bytes  # default commit=False never modifies disk!

    # Transaction remains open & ready for user confirmation via project_tx_commit!
    pending_ids = [t["tx_id"] for t in get_tx_manager().pending()]
    assert res["tx_id"] in pending_ids

    assert res["preview"]["ok"] is True
    verified = res["preview"]["verified"]
    assert verified["pattern_count"] > 2
    assert verified["marker_count"] == len(song_arranger.ARRANGEMENT_TEMPLATES["pop_standard"])
    assert res["summary"]["fills_added"] >= 1
    assert res["summary"]["transitions_added"] >= 2
    assert res["summary"]["automation_clips_added"] >= 1
    assert (assets / "impact.wav").is_file()
    assert any(p.name.startswith("riser_") and p.suffix == ".wav" for p in assets.iterdir())

    # Because automation_target_supported() is False in this build, clean unlinked note is emitted.
    if not flp_builder.automation_target_supported():
        assert res["summary"]["automation_linked"] is False
        assert any("unlinked" in w.lower() for w in res["warnings"])

    # Session Console renders planned_energy_curve cleanly!
    html = session_console.build_console_html({"energy": res["planned_energy_curve"]})
    assert "flmcp-initial-state" in html


def test_arrange_song_commit_preserves_originals_thins_patterns_and_roundtrips(tmp_path):
    proj = _make_sketch_flp(tmp_path / "trap_sketch.flp", tempo=140.0)
    before = flp_parser.inspect_flp(proj)
    before_p1_notes = before["patterns"][0]["notes"]
    before_p2_notes = before["patterns"][1]["notes"]

    res = song_arranger.arrange_song_from_blueprint(
        proj,
        template="trap_banger",
        include_fills=True,
        include_transitions=True,
        include_automation=True,
        assets_dir=tmp_path / "trap_assets",
        commit=True,
        reopen=False,
    )
    assert res["ok"] is True
    assert res["committed"] is True
    assert res["commit"]["ok"] is True
    assert res["commit"]["version_id"] == "v0002"

    after = flp_parser.inspect_flp(proj)
    assert after["ok"] is True and not after["warnings"]

    # Original source patterns 1 & 2 MUST remain 100% preserved untouched!
    pats_by_idx = {p["index"]: p for p in after["patterns"]}
    assert pats_by_idx[1]["notes"] == before_p1_notes
    assert pats_by_idx[2]["notes"] == before_p2_notes

    # Verify cloned & thinned variations: Intro Lead should have fewer notes than Hook Lead!
    intro_lead = next(p for p in after["patterns"] if p["name"] == "Intro - Lead Synth")
    hook_lead = next(p for p in after["patterns"] if p["name"] == "Hook 1 - Lead Synth")
    assert intro_lead["note_count"] < hook_lead["note_count"]

    # Verify Drum Transition Fill pattern exists and has notes.
    fill_pat = next(p for p in after["patterns"] if p["name"] == "Drum Transition Fill")
    assert fill_pat["note_count"] > 0

    # Verify Riser & Impact Audio Clips + Automation Clips landed in the FLP binary!
    ch_names = [c["name"] for c in after["channels"]]
    assert any("FX Riser" in n for n in ch_names)
    assert "FX Impact" in ch_names
    envelopes = flp_automation.iter_automation_envelopes(proj.read_bytes())
    assert len(envelopes) >= 1

    # Verify section markers match template sections.
    arr0 = after["arrangements"][0]
    marker_names = [m["name"] for m in arr0["markers"]]
    assert marker_names == [s["name"] for s in song_arranger.ARRANGEMENT_TEMPLATES["trap_banger"]]


def test_arrange_song_from_reference_audio_end_to_end(tmp_path):
    proj = _make_sketch_flp(tmp_path / "ref_arranged.flp", tempo=120.0)
    ref_wav = _make_structured_reference_wav(tmp_path / "ref.wav", bpm=120.0)
    bp = song_arranger.extract_audio_structure(ref_wav, bpm=120.0, min_section_bars=4)

    res = song_arranger.arrange_song_from_blueprint(
        proj,
        blueprint=bp,
        include_fills=True,
        include_transitions=False,
        include_automation=True,
        commit=False,
    )
    assert res["ok"] is True
    assert res["summary"]["sections"] == 4
    assert res["summary"]["total_bars"] == 20
    assert len(res["planned_energy_curve"]["reference"]) == 21
    assert len(res["planned_energy_curve"]["current"]) == 8

    # Also test passing reference_path directly!
    res2 = song_arranger.arrange_song_from_blueprint(
        proj,
        reference_path=ref_wav,
        include_fills=False,
        include_transitions=False,
        include_automation=False,
        commit=False,
    )
    assert res2["ok"] is True
    assert res2["blueprint"]["source"] == "audio_reference"


def test_arrange_song_degrades_gracefully_when_audio_synth_unavailable(tmp_path, monkeypatch):
    proj = _make_sketch_flp(tmp_path / "no_audio.flp")
    monkeypatch.setattr(
        audio_synth,
        "synthesize_one_shot",
        Mock(side_effect=RuntimeError("One-shot synthesis needs numpy")),
    )
    res = song_arranger.arrange_song_from_blueprint(
        proj,
        template="edm_festival",
        include_fills=True,
        include_transitions=True,
        include_automation=True,
        assets_dir=tmp_path / "unused_assets",
        commit=False,
    )
    assert res["ok"] is True
    assert res["preview"]["ok"] is True
    assert res["summary"]["transitions_added"] == 0
    assert any("synthesis skipped" in w.lower() for w in res["warnings"])


def test_arrange_song_templates_custom_blueprint_and_linked_automation_branch(tmp_path, monkeypatch):
    proj = _make_sketch_flp(tmp_path / "multi_tpl.flp")
    for tpl in ("house_club", "dnb_roller", "edm_festival"):
        res = song_arranger.arrange_song_from_blueprint(
            proj,
            template=tpl,
            include_fills=True,
            include_transitions=False,
            include_automation=True,
            commit=False,
        )
        assert res["ok"] is True and res["preview"]["ok"] is True
        get_tx_manager().abort(res["tx_id"])

    # Custom blueprint without filter_sweep -> creates fallback "Arrangement Energy" automation clip.
    custom_bp = {
        "sections": [
            {"name": "Part A", "bars": 4, "density": 0.4, "energy_target": 0.4, "active_roles": ["chords"], "filter_sweep": False},
            {"name": "Part B", "bars": 4, "density": 1.0, "energy_target": 1.0, "active_roles": ["kick", "snare", "bass", "lead"], "filter_sweep": False},
        ]
    }
    res_custom = song_arranger.arrange_song_from_blueprint(
        proj,
        blueprint=custom_bp,
        include_fills=False,
        include_transitions=False,
        include_automation=True,
        commit=False,
    )
    assert res_custom["ok"] is True
    assert res_custom["summary"]["automation_clips_added"] == 1
    get_tx_manager().abort(res_custom["tx_id"])

    # Verify the `automation_target_supported() == True` branch attaches a typed target dict!
    captured_ops: list[tuple[str, dict]] = []
    real_queue = get_tx_manager().queue

    def spy_queue(tx_id, op, **payload):
        captured_ops.append((op, dict(payload)))
        if op == "add_automation_clip" and "target" in payload:
            # Strip target before real_queue so flp_builder doesn't reject while spying on the branch.
            payload = {k: v for k, v in payload.items() if k != "target"}
        return real_queue(tx_id, op, **payload)

    monkeypatch.setattr(flp_builder, "automation_target_supported", lambda: True)
    monkeypatch.setattr(get_tx_manager(), "queue", spy_queue)
    res_linked = song_arranger.arrange_song_from_blueprint(
        proj,
        blueprint=custom_bp,
        include_fills=False,
        include_transitions=False,
        include_automation=True,
        commit=False,
    )
    assert res_linked["summary"]["automation_linked"] is True
    auto_payloads = [p for op, p in captured_ops if op == "add_automation_clip"]
    assert len(auto_payloads) == 1
    assert auto_payloads[0]["target"]["kind"] == "channel_cutoff"
    assert isinstance(auto_payloads[0]["target"]["channel"], int)

    # Unknown template raises ValueError.
    with pytest.raises(ValueError, match="Unknown arrangement template"):
        song_arranger.arrange_song_from_blueprint(proj, template="polka_metal")


def test_extract_audio_structure_flat_signal_and_max_sections_cap(tmp_path):
    """Constant tone yields 1 section (no spurious cuts); max_sections caps boundary count."""
    import numpy as np

    sr = 22050
    bpm = 120.0
    n = int(round(16 * 2.0 * sr))  # 16 bars at 120 BPM
    t = np.arange(n, dtype=np.float64) / sr
    y = 0.25 * np.sin(2.0 * math.pi * 330.0 * t)
    flat_wav = tmp_path / "flat.wav"
    pcm = np.round(y * 32767.0).astype("<i2")
    with wave.open(str(flat_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    bp_flat = song_arranger.extract_audio_structure(flat_wav, bpm=bpm, min_section_bars=4)
    assert len(bp_flat["sections"]) == 1
    assert bp_flat["sections"][0]["bars"] == 16

    # Cap max_sections=2 on the 4-section structured reference WAV.
    ref_wav = _make_structured_reference_wav(tmp_path / "ref_cap.wav", bpm=120.0)
    bp_cap = song_arranger.extract_audio_structure(ref_wav, bpm=120.0, min_section_bars=4, max_sections=2)
    assert len(bp_cap["sections"]) == 2
    assert sum(s["bars"] for s in bp_cap["sections"]) == 20


def test_midi_to_flp_into_song_arranger_fpc_end_to_end_and_empty_project(tmp_path):
    """Full pipeline: multitrack MIDI -> compile_midi_to_flp -> arrange_song_from_blueprint."""
    import struct
    from fl_studio_mcp import midi_io, midi_to_flp

    eot = b"\x00\xff\x2f\x00"
    vlq = midi_io._vlq

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">4sI", tag, len(data)) + data

    def _note_pair(start_delta: int, ch: int, pitch: int, dur: int, vel: int = 110) -> bytes:
        return vlq(start_delta) + bytes((0x90 | ch, pitch, vel)) + vlq(dur) + bytes((0x80 | ch, pitch, 0))

    # Multi-pitch FPC drum track (kick 36, snare 38, hat 42) + bass + piano
    drum_trk = (
        b"\x00\xff\x03\x05Drums"
        + _note_pair(0, 9, 36, 120)
        + _note_pair(120, 9, 42, 60)
        + _note_pair(60, 9, 38, 120)
        + _note_pair(120, 9, 42, 60)
        + eot
    )
    bass_trk = b"\x00\xff\x03\x04Bass\x00\xc1\x21" + _note_pair(0, 1, 36, 480) + eot
    piano_trk = b"\x00\xff\x03\x05Piano\x00\xc2\x00" + _note_pair(0, 2, 60, 960) + eot
    smf = _chunk(b"MThd", struct.pack(">HHH", 1, 3, 480)) + b"".join(
        _chunk(b"MTrk", tr) for tr in (drum_trk, bass_trk, piano_trk)
    )
    mid = tmp_path / "sketch.mid"
    mid.write_bytes(smf)

    flp = tmp_path / "sketch.flp"
    comp = midi_to_flp.compile_midi_to_flp(mid, flp, dry_run=False)
    assert comp["ok"] is True

    arranged = song_arranger.arrange_song_from_blueprint(
        flp,
        template="pop_standard",
        include_fills=True,
        include_transitions=False,
        include_automation=True,
        commit=True,
    )
    assert arranged["ok"] is True and arranged["committed"] is True
    assert arranged["summary"]["fills_added"] >= 1
    inspected = flp_parser.inspect_flp(flp)
    assert inspected["ok"] is True and not inspected["warnings"]
    assert any(p["name"] == "Drum Transition Fill" for p in inspected["patterns"])

    # Empty project (0 notes) still arranges markers & automation cleanly with warning.
    empty_flp = tmp_path / "empty.flp"
    flp_builder.build_flp(empty_flp, tempo=128.0, dry_run=False)
    res_empty = song_arranger.arrange_song_from_blueprint(
        empty_flp,
        template="pop_standard",
        include_fills=True,
        include_transitions=False,
        include_automation=True,
        commit=False,
    )
    assert res_empty["ok"] is True and res_empty["preview"]["ok"] is True
    assert any("no source pattern notes" in w.lower() for w in res_empty["warnings"])

