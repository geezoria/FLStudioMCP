"""Wave MP6-3 verification tests:

1. Studio Beat Sketch 2.5 — 6 new modern genres (`amapiano`, `afrobeats`, `uk_garage`,
   `melodic_techno`, `rnb_neosoul`, `phonk`), aliases, gain-staging (`clipping=False`,
   `silent=False`, `true_peak_dbtp <= -1.0`), graceful synth fallback + post-merge
   auto-detection for `log_drum`/`shaker`/`cowbell`/`rimshot`, and instant `motif_notes` +
   `beats_per_bar` handoff into `compose_variations`.
2. `[R7-1 P2 #1]` `flp_preview.py` `ev 236` `0x08`-only mute bit fix (active FX-bypassed
   `flags=0x48` stays audible; real muted `flags=0x44` is silenced).
3. `[R7-5 P2 #1]` `file_bridge.py` malformed non-dict list self-healing (`[123]`, `[{}]`, etc.).
4. `[R7-5 P2 #2]` `bridge_client.py` `_pump_wakes()` MIDI hot-plug rediscovery.
5. `[R7-1 P2 #4]` Early read-only target refusal on `_add_automation_clip` before FLP compile.
6. `[R7-4 P2 #2]` Clear `# Claude Code (PowerShell)` Windows label in `cli.config_snippets()`.
7. `[R7-2 P2 #3]` `voice_to_midi.py` `±40c` vibrato protection under extreme `50% AM` tremolo
   while keeping 1.000 F1 on `-4.0..-6.0 dB` legato repeated notes & `-12..-18 dB` dynamic contrast.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import stat
import struct
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from fl_studio_mcp import (
    audio_synth,
    bridge_client,
    cli,
    file_bridge,
    flp_builder,
    flp_parser,
    flp_preview,
    flp_writer,
    kit_builder,
    loudness,
    variations,
    voice_to_midi as v2m,
)
from fl_studio_mcp.bridge_client import BridgeClient
from fl_studio_mcp.flp_writer import _diff as flp_diff
from fl_studio_mcp.tools import project as project_tools

HAS_DSP = all(importlib.util.find_spec(p) is not None for p in ("numpy", "scipy", "soundfile"))
HAS_AUDIO = all(importlib.util.find_spec(p) is not None for p in ("numpy", "scipy", "soundfile", "librosa"))
needs_dsp = pytest.mark.skipif(not HAS_DSP, reason="requires [audio] deps (numpy, scipy, soundfile)")
needs_audio = pytest.mark.skipif(not HAS_AUDIO, reason="requires [audio] deps (numpy, scipy, soundfile, librosa)")

NEW_GENRES: tuple[str, ...] = (
    "amapiano",
    "afrobeats",
    "uk_garage",
    "melodic_techno",
    "rnb_neosoul",
    "phonk",
)


@pytest.fixture(autouse=True)
def _no_state_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")


def _set_read_only(path: Path, readonly: bool) -> None:
    if sys.platform == "win32":
        import ctypes

        attrs = 0x1 if readonly else 0x80  # FILE_ATTRIBUTE_READONLY vs FILE_ATTRIBUTE_NORMAL
        ctypes.windll.kernel32.SetFileAttributesW(str(path), attrs)
    os.chmod(path, stat.S_IREAD if readonly else (stat.S_IREAD | stat.S_IWRITE))


def _pack_raw_flp(body: bytes, *, ch_count: int = 1, ppq: int = 96) -> bytes:
    return (
        b"FLhd"
        + struct.pack("<IHHH", 6, 0, ch_count, ppq)
        + b"FLdt"
        + struct.pack("<I", len(body))
        + body
    )


def _pack_ev224_note(*, tick: int, channel: int, length: int, midi: int, vel: int = 100) -> bytes:
    return struct.pack("<IHHIHHBBBBBBBB", tick, 0x4000, channel, length, midi, 0, 120, 0, 64, 0, 64, vel, 128, 128)


def _pack_ev233_clip(*, start: int, item: int, length: int, track: int, clip_flags: int = 0x0040) -> bytes:
    buf = bytearray(32)
    struct.pack_into("<I", buf, 0, start)
    struct.pack_into("<H", buf, 6, item)
    struct.pack_into("<I", buf, 8, length)
    struct.pack_into("<I", buf, 12, track)
    struct.pack_into("<H", buf, 18, clip_flags)
    return bytes(buf)


def _note_f1(pred: list[tuple[int, float]], gt: list[tuple[int, float]], onset_tol: float = 0.08) -> float:
    used: set[int] = set()
    tp = 0
    for pm, pt in pred:
        for gi, (gm, gt_t) in enumerate(gt):
            if gi not in used and pm == gm and abs(pt - gt_t) <= onset_tol:
                tp += 1
                used.add(gi)
                break
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gt) if gt else 0.0
    return (2.0 * p * r / (p + r)) if (p + r) else 0.0


# ===========================================================================
# 1. Studio Beat Sketch 2.5 — 6 New Modern Genres + Motif Handoff
# ===========================================================================


def test_beat_sketch_styles_catalog_aliases_and_default_bpms(tmp_path: Path) -> None:
    assert flp_builder.BEAT_SKETCH_STYLES == flp_builder.SKETCH_STYLES
    for genre in NEW_GENRES:
        assert genre in flp_builder.BEAT_SKETCH_STYLES

    expected_bpms = {
        "amapiano": 113.0,
        "afrobeats": 104.0,
        "uk_garage": 132.0,
        "melodic_techno": 126.0,
        "rnb_neosoul": 84.0,
        "phonk": 138.0,
    }
    alias_cases = [
        ("amapiano", "amapiano"),
        ("ama_piano", "amapiano"),
        ("afrobeats", "afrobeats"),
        ("afrobeat", "afrobeats"),
        ("afro", "afrobeats"),
        ("ukg", "uk_garage"),
        ("2step", "uk_garage"),
        ("2_step", "uk_garage"),
        ("two-step", "uk_garage"),
        ("afterlife", "melodic_techno"),
        ("acid_techno", "melodic_techno"),
        ("neosoul", "rnb_neosoul"),
        ("neo_soul", "rnb_neosoul"),
        ("rnb", "rnb_neosoul"),
        ("r&b", "rnb_neosoul"),
        ("drift_phonk", "phonk"),
        ("memphis", "phonk"),
    ]
    for raw_alias, canonical in alias_cases:
        assert flp_builder.resolve_sketch_style(raw_alias) == canonical
        res = flp_builder.sketch_beat_flp(
            tmp_path / f"{canonical}_{raw_alias.replace('&', 'n')}.flp",
            style=raw_alias,
            bars=4,
            dry_run=True,
        )
        assert res["ok"] is True
        assert res["style"] == canonical
        assert res["bpm"] == pytest.approx(expected_bpms[canonical])
        assert res["beats_per_bar"] == pytest.approx(4.0)
        assert isinstance(res["motif_notes"], list) and 1 <= len(res["motif_notes"]) <= 32
        for note in res["motif_notes"]:
            assert set(note.keys()) == {"midi", "time_bars", "length_bars", "velocity"}
            assert 0 <= note["midi"] <= 127
            assert 0.0 <= note["time_bars"] < 4.0
            assert note["length_bars"] > 0.0
            assert 0.0 < note["velocity"] <= 1.0


@needs_dsp
@pytest.mark.parametrize("style", NEW_GENRES)
@pytest.mark.parametrize("headless", [False, True])
def test_six_new_genres_render_clean_gain_staging_and_musical_separation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, style: str, headless: bool,
) -> None:
    if headless:
        monkeypatch.setattr(flp_builder, "_probe_factory_melodic_graft", lambda *a, **k: None)

    out_flp = tmp_path / f"{style}_{'hl' if headless else 'fl'}.flp"
    res = flp_builder.sketch_beat_flp(
        out_flp,
        style=style,
        key="F",
        scale="minor",
        bars=8,
        include_preview=True,
        preview_sample_rate=44100,
        overwrite=True,
        dry_run=False,
    )
    assert res["ok"] is True and out_flp.is_file()
    assert res["style"] == style
    assert res["beats_per_bar"] == pytest.approx(4.0)
    assert isinstance(res["motif_notes"], list) and 1 <= len(res["motif_notes"]) <= 32

    pv = res["preview"]
    assert pv is not None and pv["ok"] is True
    aud = pv["audit"]
    assert aud["silent"] is False
    assert aud["clipping"] is False
    assert aud["raw_peak_dbfs"] <= -1.0, f"{style}: raw_peak={aud['raw_peak_dbfs']}"
    assert aud["true_peak_dbtp"] is not None and aud["true_peak_dbtp"] <= -1.0, (
        f"{style}: tp={aud['true_peak_dbtp']}"
    )
    comp = loudness.delivery_compliance_check(pv["output_path"])
    for plat in ("spotify", "apple_music", "youtube", "tidal_amazon"):
        assert comp["platforms"][plat]["true_peak_ok"] is True

    # Every one of the 8 mixer tracks must contribute audible signal (clean musical separation).
    tr = aud["track_rms_dbfs"]
    for idx in ("1", "2", "3", "4", "5", "6", "7", "8"):
        assert tr[idx] > -60.0, f"{style} track {idx} unexpectedly silent: {tr}"

    # Verify in-scale motif notes in MIDI 60..84.
    info = flp_parser.inspect_flp(out_flp)
    pat_motif = next(p for p in info["patterns"] if p["index"] == 4)
    root_pc = kit_builder._SHARP_NAMES.index("F")
    f_minor_pcs = {(root_pc + s) % 12 for s in kit_builder.SCALES["minor"]}
    for n in pat_motif["notes"]:
        assert 60 <= n["midi"] <= 84
        assert (n["midi"] % 12) in f_minor_pcs


@needs_dsp
def test_six_new_genres_musical_dna_signatures(tmp_path: Path) -> None:
    # 1. Amapiano: Rimshot/Shaker/Log Drum names, 9th chords (4-note voicings), syncopated pitched log drum.
    ama_flp = tmp_path / "amapiano.flp"
    flp_builder.sketch_beat_flp(ama_flp, style="amapiano", key="F", scale="minor", bars=4, include_preview=False, dry_run=False)
    ama_info = flp_parser.inspect_flp(ama_flp)
    ch_names = [c["name"] for c in ama_info["channels"]]
    assert "Rimshot" in ch_names and "Shaker" in ch_names and "Log Drum" in ch_names
    ama_bass = next(p for p in ama_info["patterns"] if p["index"] == 2)["notes"]
    assert len({n["midi"] for n in ama_bass}) >= 3  # pitched log-drum movement
    ama_chords = next(p for p in ama_info["patterns"] if p["index"] == 3)["notes"]
    bar0_chords = [n for n in ama_chords if n["position_ticks"] == 0]
    assert len(bar0_chords) >= 4  # 9th chord voicing

    # 2. UK Garage: swung 2-step kicks (no straight beat-2/4 kick at 96 or 288 ticks) + swung offbeat hats.
    ukg_flp = tmp_path / "ukg.flp"
    flp_builder.sketch_beat_flp(ukg_flp, style="uk_garage", key="G", scale="minor", bars=4, include_preview=False, dry_run=False)
    ukg_info = flp_parser.inspect_flp(ukg_flp)
    tpb = ukg_info["ppq"] * 4
    ukg_drums = next(p for p in ukg_info["patterns"] if p["index"] == 1)["notes"]
    bar0_kicks = [n["position_ticks"] for n in ukg_drums if n["channel"] == 0 and n["position_ticks"] < tpb]
    assert 0 in bar0_kicks and 96 not in bar0_kicks and 288 not in bar0_kicks
    bar0_hats = [n["position_ticks"] for n in ukg_drums if n["channel"] == 3 and n["position_ticks"] < tpb]
    assert any(t % 24 != 0 for t in bar0_hats)  # genuine swing offset off rigid 16th grid

    # 3. Melodic Techno: 4/4 kick, rolling 16th bass leaving downbeats (0, 96, 192, 288) clear, sidechain automation.
    mt_flp = tmp_path / "mtechno.flp"
    flp_builder.sketch_beat_flp(mt_flp, style="melodic_techno", key="A", scale="minor", bars=4, include_preview=False, dry_run=False)
    mt_info = flp_parser.inspect_flp(mt_flp)
    mt_drums = next(p for p in mt_info["patterns"] if p["index"] == 1)["notes"]
    mt_kicks_b0 = [n["position_ticks"] for n in mt_drums if n["channel"] == 0 and n["position_ticks"] < tpb]
    assert mt_kicks_b0 == [0, 96, 192, 288]
    mt_bass_b0 = [n["position_ticks"] for n in next(p for p in mt_info["patterns"] if p["index"] == 2)["notes"] if n["position_ticks"] < tpb]
    assert len(mt_bass_b0) == 12 and not ({0, 96, 192, 288} & set(mt_bass_b0))
    assert any(c.get("kind") == "automation_clip" for c in mt_info["channels"])

    # 4. R&B / Neo-Soul: Dilla micro-swing snares (late past beat 2/4) & extended 9th/11th chords (>= 4-5 notes).
    rnb_flp = tmp_path / "rnb.flp"
    flp_builder.sketch_beat_flp(rnb_flp, style="rnb_neosoul", key="D", scale="minor", bars=4, include_preview=False, dry_run=False)
    rnb_info = flp_parser.inspect_flp(rnb_flp)
    rnb_drums = next(p for p in rnb_info["patterns"] if p["index"] == 1)["notes"]
    rnb_snares_b0 = [n["position_ticks"] for n in rnb_drums if n["channel"] == 1 and n["position_ticks"] < tpb]
    assert any(t > 96 and t < 120 for t in rnb_snares_b0)  # laid-back late beat-2 snare
    rnb_chords_b0 = [n for n in next(p for p in rnb_info["patterns"] if p["index"] == 3)["notes"] if n["position_ticks"] == 0]
    assert len(rnb_chords_b0) >= 5  # extended 11th chord voicing

    # 5. Phonk: Cowbell Hook lead sampler + Memphis 1/24 triplet hat rolls + sliding 808.
    phk_flp = tmp_path / "phonk.flp"
    phk_res = flp_builder.sketch_beat_flp(phk_flp, style="phonk", key="F#", scale="minor", bars=4, include_preview=False, dry_run=False)
    phk_info = flp_parser.inspect_flp(phk_flp)
    assert phk_info["channels"][7]["name"] == "Cowbell Hook"
    assert Path(phk_res["kit_files"]["lead"]).is_file()
    phk_hats = [n for n in next(p for p in phk_info["patterns"] if p["index"] == 1)["notes"] if n["channel"] == 3]
    hat_deltas = {b["position_ticks"] - a["position_ticks"] for a, b in zip(phk_hats, phk_hats[1:])}
    assert 16 in hat_deltas  # 1/24 triplet hat rolls
    assert {60, 59, 58, 55}.issubset({n["midi"] for n in phk_hats})
    phk_bass = next(p for p in phk_info["patterns"] if p["index"] == 2)["notes"]
    assert any(n.get("slide") for n in phk_bass)


@needs_dsp
def test_sketch_synth_slot_auto_picks_up_dedicated_log_drum_shaker_cowbell_when_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When MP6-2 adds log_drum/shaker/cowbell/rimshot to audio_synth, sketch_beat_flp uses them automatically."""
    called_kinds: list[tuple[str, dict[str, Any]]] = []
    real_synth_one_shot = audio_synth.synthesize_one_shot

    def fake_log_drum(output_path: Any, *, root_note: str = "F1", duration_sec: float = 0.55, punch: float = 0.85, overwrite: bool = False):
        called_kinds.append(("log_drum", {"root_note": root_note, "duration_sec": duration_sec, "punch": punch}))
        return real_synth_one_shot("808", output_path, root_note=root_note, duration_sec=duration_sec, punch=punch, overwrite=overwrite)

    def fake_shaker(output_path: Any, *, duration_sec: float = 0.08, brightness: float = 0.62, overwrite: bool = False):
        called_kinds.append(("shaker", {"duration_sec": duration_sec, "brightness": brightness}))
        return real_synth_one_shot("hihat", output_path, duration_sec=duration_sec, brightness=brightness, overwrite=overwrite)

    def fake_cowbell(output_path: Any, *, root_note: str = "F5", duration_sec: float = 0.26, brightness: float = 0.85, overwrite: bool = False):
        called_kinds.append(("cowbell", {"root_note": root_note, "duration_sec": duration_sec, "brightness": brightness}))
        return audio_synth.synthesize_bell_oneshot(output_path, root_note=root_note, duration_sec=duration_sec, brightness=brightness, overwrite=overwrite)

    monkeypatch.setattr(audio_synth, "KINDS", (*audio_synth.KINDS, "log_drum", "shaker", "cowbell"))
    monkeypatch.setitem(audio_synth._GENERATORS, "log_drum", fake_log_drum)
    monkeypatch.setitem(audio_synth._GENERATORS, "shaker", fake_shaker)
    monkeypatch.setitem(audio_synth._GENERATORS, "cowbell", fake_cowbell)

    flp_builder.sketch_beat_flp(tmp_path / "ama.flp", style="amapiano", bars=4, include_preview=False, dry_run=False)
    flp_builder.sketch_beat_flp(tmp_path / "phk.flp", style="phonk", bars=4, include_preview=False, dry_run=False)

    used_names = [k for k, _ in called_kinds]
    assert "log_drum" in used_names
    assert "shaker" in used_names
    assert "cowbell" in used_names


def test_sketch_motif_notes_handoff_directly_into_compose_variations(tmp_path: Path) -> None:
    """R7-3A/3B P1: `res['motif_notes']` feeds straight into `compose_variations` with 0 extra calls."""
    for dry in (True, False):
        res = flp_builder.sketch_beat_flp(
            tmp_path / f"handoff_{dry}.flp",
            style="uk_garage",
            key="G",
            scale="minor",
            bars=8,
            include_preview=False,
            dry_run=dry,
        )
        assert res["ok"] is True
        assert res["beats_per_bar"] == 4.0
        assert 1 <= len(res["motif_notes"]) <= 32

        var_res = variations.generate_compose_variations(
            role="countermelody",
            count=3,
            source_notes=res["motif_notes"],
            bars=4,
            dry_run=True,
        )
        assert var_res["ok"] is True
        assert len(var_res["takes"]) == 3
        for take in var_res["takes"]:
            assert take["note_count"] > 0


# ===========================================================================
# 2. [R7-1 P2 #1] flp_preview ev 236 0x08-Only Mute Fix
# ===========================================================================


@needs_dsp
def test_r7_1_p2_ev236_0x08_only_mute_preserves_fx_bypassed_tracks(tmp_path: Path) -> None:
    enc = flp_writer._encode_event
    s_enc = flp_writer._encode_string
    base_header = b"".join([
        enc(156, 120000),
        enc(64, 0),
        enc(21, 2),
        enc(203, s_enc("Lead", True)),
        enc(104, 1),
        enc(65, 1),
        enc(224, _pack_ev224_note(tick=0, channel=0, length=192, midi=60, vel=110)),
        enc(99, 0),
        enc(233, _pack_ev233_clip(start=0, item=20481, length=384, track=1, clip_flags=0x0040)),
        enc(236, struct.pack("<III", 0, 0x0C, 0)),  # Master enabled
    ])

    for flags, expect_muted in (
        (0x4C, False),  # 0x08 set, 0x04 set -> active with FX enabled
        (0x48, False),  # 0x08 set, 0x04 cleared -> active with FX bypassed (MUST stay audible!)
        (0x44, True),   # 0x08 cleared, 0x04 set -> genuinely muted
        (0x40, True),   # 0x08 cleared, 0x04 cleared -> genuinely muted
    ):
        flp = tmp_path / f"flags_{flags:02x}.flp"
        raw = _pack_raw_flp(base_header + enc(236, struct.pack("<III", 0, flags, 0)) + enc(235, b"\x01"))
        flp.write_bytes(raw)

        # Parity with flp_writer._diff AND flp_preview graph & audio render!
        diff_snap = flp_diff._scan_project(raw)
        assert diff_snap["mixer_muted"][1] is expect_muted

        graph = flp_preview.inspect_flp_render_graph(flp)
        assert graph["mixer_tracks"][1]["muted"] is expect_muted

        rendered = flp_preview.render_flp_preview(flp, output_path=tmp_path / f"flags_{flags:02x}.wav", max_seconds=2.0)
        assert rendered["audit"]["silent"] is expect_muted
        if expect_muted:
            assert rendered["audit"]["track_rms_dbfs"]["1"] <= -85.0
        else:
            assert rendered["audit"]["track_rms_dbfs"]["1"] > -50.0


# ===========================================================================
# 3. [R7-5 P2 #1] file_bridge Malformed Non-Dict List Self-Healing
# ===========================================================================


@pytest.mark.parametrize(
    "corrupt_payload",
    [
        [123],
        [{}],
        [{"action": ""}],
        [{"action": "   "}],
        [{"action": 42}],
        [None],
        ["clear"],
        [{"action": "clear"}, 123],
        [{"action": "clear"}, {}],
        {"request_id": "r1", "actions": [123]},
        {"actions": [{}]},
    ],
)
def test_r7_5_p2_file_bridge_heals_corrupt_non_dict_lists_and_unblocks_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, corrupt_payload: Any,
) -> None:
    req = tmp_path / "fLMCP_request.json"
    req.write_text(json.dumps(corrupt_payload), encoding="utf-8")
    monkeypatch.setitem(file_bridge.__dict__, "PR_DIR", tmp_path)
    monkeypatch.setitem(file_bridge.__dict__, "REQUEST_FILE", req)

    with caplog.at_level("WARNING", logger="fl_studio_mcp.file_bridge"):
        assert file_bridge._has_pending_request(req) is False
    assert json.loads(req.read_text(encoding="utf-8")) == []
    assert caplog.records

    # Rewrite corrupt payload and confirm guard_piano_roll_actions never wedges.
    req.write_text(json.dumps(corrupt_payload), encoding="utf-8")
    entered = False
    with file_bridge.guard_piano_roll_actions((("patterns.select", {"index": 2}),)):
        entered = True
    assert entered is True
    assert json.loads(req.read_text(encoding="utf-8")) == []


# ===========================================================================
# 4. [R7-5 P2 #2] bridge_client _pump_wakes() MIDI Hot-Plug Rediscovery
# ===========================================================================


def test_r7_5_p2_bridge_client_pump_wakes_rediscovers_midi_port_mid_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = BridgeClient(timeout=2.0, bridge_dir=tmp_path)

    old_calls = [0]
    new_calls = [0]

    def old_sender() -> bool:
        old_calls[0] += 1
        # Succeeds on tick 1, then fails as loopMIDI/CoreMIDI restarts on tick 2.
        return old_calls[0] == 1

    def new_sender() -> bool:
        new_calls[0] += 1
        return True

    # Rediscovery returns None transiently on tick 2, then new_sender on tick 3.
    discover = Mock(side_effect=[None, new_sender])
    monkeypatch.setattr(bridge_client, "find_wake_sender", discover)

    clock = [100.0]

    def fake_monotonic() -> float:
        return clock[0]

    def fake_sleep(dt: float) -> None:
        clock[0] += 0.025

    monkeypatch.setattr(bridge_client.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(bridge_client.time, "sleep", fake_sleep)

    # Seed client cache with old_sender (not overridden, as in real runtime).
    client._wake_sender_cache = old_sender
    client._wake_sender_overridden = False
    client._pumping = True
    client._pump_until = 100.11  # 5 ticks at 0.025s step: 100.0, 100.025, 100.050, 100.075, 100.100
    client._pump_limit = 100.11

    client._pump_wakes(old_sender, idle_calls=0)

    assert old_calls[0] == 2, f"Expected old_sender tried twice (ok then fail), got {old_calls[0]}"
    assert discover.call_count == 2, f"Expected rediscovery on fail + transient None, got {discover.call_count}"
    assert new_calls[0] == 3, f"Expected new_sender reused for remaining 3 ticks, got {new_calls[0]}"
    assert client._wake_sender is new_sender
    assert client._pumping is False


# ===========================================================================
# 5. [R7-1 P2 #4] Early Read-Only Refusal on flp_add_automation
# ===========================================================================


def test_r7_1_p2_add_automation_clip_refuses_read_only_target_before_compile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = tmp_path / "src.flp"
    flp_builder.build_flp(
        src,
        tempo=128.0,
        channels=[{"name": "Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 1}],
        auto_graft_factory=False,
        overwrite=True,
        dry_run=False,
    )
    dst = tmp_path / "readonly_dst.flp"
    dst.write_bytes(b"FLhd" + b"\x00" * 32)
    _set_read_only(dst, True)

    inspect_calls = [0]
    real_inspect = flp_parser._inspect

    def spy_inspect(data: bytes):
        inspect_calls[0] += 1
        return real_inspect(data)

    monkeypatch.setattr(flp_parser, "_inspect", spy_inspect)

    try:
        # overwrite=True, dry_run=False MUST fail early with PermissionError + attrib -R / chmod u+w hint
        # BEFORE ever parsing/compiling the FLP!
        expected_hint = "attrib -R" if sys.platform == "win32" else "chmod u+w"
        with pytest.raises(PermissionError, match=re.escape(expected_hint)):
            project_tools._add_automation_clip(
                str(src),
                str(dst),
                name="Filter Sweep",
                curve_preset="buildup_sweep",
                bars=4.0,
                start_bar=1.0,
                track=1,
                beats_per_bar=4.0,
                overwrite=True,
                dry_run=False,
            )
        assert inspect_calls[0] == 0, "FLP was parsed/compiled before refusing read-only destination!"

        # dry_run=True still works without raising PermissionError.
        preview = project_tools._add_automation_clip(
            str(src),
            str(dst),
            name="Filter Sweep",
            curve_preset="buildup_sweep",
            bars=4.0,
            start_bar=1.0,
            track=1,
            beats_per_bar=4.0,
            overwrite=True,
            dry_run=True,
        )
        assert preview["ok"] is True and preview["dry_run"] is True
        assert inspect_calls[0] > 0
    finally:
        _set_read_only(dst, False)


# ===========================================================================
# 6. [R7-4 P2 #2] Clear Windows PowerShell Label in cli.config_snippets()
# ===========================================================================


def test_r7_4_p2_cli_config_snippets_labels_powershell_on_windows_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli.sys, "platform", "win32")
    win_text = cli.config_snippets("uvx", ["flmcp-studio"])
    assert "\n# Claude Code (PowerShell)\nclaude mcp add --scope user flmcp -- uvx flmcp-studio\n" in win_text
    # Existing split("# Claude Code") compatibility stays intact.
    json_block = win_text.split("# Claude Desktop / Cursor / Windsurf / most clients\n", 1)[1].split("\n\n# Claude Code")[0]
    assert json.loads(json_block)["mcpServers"]["flmcp"] == {"command": "uvx", "args": ["flmcp-studio"]}

    for posix_plat in ("darwin", "linux"):
        monkeypatch.setattr(cli.sys, "platform", posix_plat)
        posix_text = cli.config_snippets("uvx", ["flmcp-studio"])
        assert "\n# Claude Code\nclaude mcp add --scope user flmcp -- uvx flmcp-studio\n" in posix_text
        assert "PowerShell" not in posix_text


# ===========================================================================
# 7. [R7-2 P2 #3] ±40c Vibrato Under Extreme 50% AM Tremolo Protection
# ===========================================================================


@needs_audio
def test_r7_2_p2_voice_to_midi_protects_40c_vibrato_under_50pct_am_and_keeps_legato_f1(
    tmp_path: Path,
) -> None:
    import numpy as np
    import soundfile as sf

    sr = 22050

    def _synth(
        events: list[tuple[float, float, float, float]],
        *,
        vib_cents: float = 0.0,
        vib_hz: float = 5.5,
        am_depth: float = 0.0,
    ) -> Any:
        dur = max(t + d for _, t, d, _ in events) + 0.2
        y = np.zeros(int(sr * dur), dtype=np.float32)
        for midi, t0, d, amp in events:
            i0, i1 = int(t0 * sr), int((t0 + d) * sr)
            tt = np.arange(i1 - i0) / sr
            m_curve = midi + (vib_cents / 100.0) * np.sin(2.0 * math.pi * vib_hz * tt)
            freq = 440.0 * (2.0 ** ((m_curve - 69.0) / 12.0))
            ph = 2.0 * math.pi * np.cumsum(freq) / sr
            env = np.minimum(1.0, tt / 0.015) * np.minimum(1.0, (d - tt) / 0.025)
            if am_depth > 0.0:
                env = env * (1.0 - am_depth * 0.5 * (1.0 - np.cos(2.0 * math.pi * vib_hz * tt)))
            sig = (0.65 * np.sin(ph) + 0.25 * np.sin(2.0 * ph) + 0.10 * np.sin(3.0 * ph)) * env * amp
            y[i0:i1] += sig.astype(np.float32)
        return y

    # 1. ±40c vibrato across 4.0..8.0 Hz under extreme 50% AM (-6 dB) -> 1 single note, 0 false splits!
    for vib_hz in (4.0, 4.5, 5.5, 6.5, 7.5, 8.0):
        wav = tmp_path / f"vib40_am50_{vib_hz}.wav"
        sf.write(str(wav), _synth([(69, 0.0, 1.6, 1.0)], vib_cents=40.0, vib_hz=vib_hz, am_depth=0.50), sr)
        notes = v2m.transcribe_monophonic(wav)
        assert len(notes) == 1 and notes[0].midi == 69, (
            f"±40c vibrato ({vib_hz} Hz, 50% AM) falsely split into {notes}"
        )

    # 2. Real -4.0..-6.0 dB legato repeated notes stay at 1.000 F1!
    gt_hook = [(m, idx * 0.45) for idx, m in enumerate([69, 69, 69, 69, 72, 72])]
    for dip_db in (4.0, 4.5, 5.0, 5.7, 6.0):
        depth = 1.0 - 10.0 ** (-dip_db / 20.0)
        t_c = np.arange(int((6 * 0.45 + 0.2) * sr)) / sr
        env_c = np.ones_like(t_c)
        midi_c = np.full_like(t_c, 69.0)
        for idx, m in enumerate([69, 69, 69, 69, 72, 72]):
            t0, t1 = idx * 0.45, (idx + 1) * 0.45
            midi_c[(t_c >= t0) & (t_c < t1)] = m
            if idx > 0:
                env_c *= 1.0 - depth * np.exp(-0.5 * ((t_c - t0) / 0.020) ** 2)
        env_c *= (t_c < 6 * 0.45).astype(float)
        ph_c = 2.0 * math.pi * np.cumsum(440.0 * (2.0 ** ((midi_c - 69.0) / 12.0))) / sr
        y_dip = ((0.65 * np.sin(ph_c) + 0.25 * np.sin(2.0 * ph_c)) * env_c).astype(np.float32)
        dip_wav = tmp_path / f"legato_{dip_db}.wav"
        sf.write(str(dip_wav), y_dip, sr)
        dip_notes = v2m.transcribe_monophonic(dip_wav)
        f1 = _note_f1([(n.midi, n.start_sec) for n in dip_notes], gt_hook)
        assert f1 == 1.0, f"-{dip_db} dB legato expected F1 == 1.0, got {f1:.3f}: {dip_notes}"

    # 3. Dynamic-contrast passages (-12 dB and -18 dB) stay at 1.000 F1!
    for soft_db in (12.0, 18.0):
        soft_amp = 10.0 ** (-soft_db / 20.0)
        ev = [
            (69, 0.00, 0.45, 1.00),
            (72, 0.45, 0.45, soft_amp),
            (71, 0.90, 0.45, soft_amp),
            (69, 1.35, 0.45, 1.00),
            (67, 1.80, 0.45, soft_amp),
            (69, 2.25, 0.45, 1.00),
        ]
        dc_wav = tmp_path / f"dc_{soft_db}.wav"
        sf.write(str(dc_wav), _synth(ev), sr)
        dc_notes = v2m.transcribe_monophonic(dc_wav)
        f1 = _note_f1([(n.midi, n.start_sec) for n in dc_notes], [(int(m), t) for m, t, _, _ in ev])
        assert f1 == 1.0, f"-{soft_db} dB dynamic contrast expected F1 == 1.0, got {f1:.3f}: {dc_notes}"

    # 4. Deep breath dip (-16 dB) between two repeated vibrato notes STILL splits cleanly!
    breath_wav = tmp_path / "vib_deep_breath.wav"
    t_b = np.arange(int(1.6 * sr)) / sr
    m_b = 69.0 + 0.40 * np.sin(2.0 * math.pi * 5.5 * t_b)
    ph_b = 2.0 * math.pi * np.cumsum(440.0 * (2.0 ** ((m_b - 69.0) / 12.0))) / sr
    env_b = (1.0 - 0.88 * np.exp(-0.5 * ((t_b - 0.70) / 0.022) ** 2)) * (t_b < 1.4).astype(float)
    y_breath = ((0.65 * np.sin(ph_b) + 0.25 * np.sin(2.0 * ph_b)) * env_b).astype(np.float32)
    sf.write(str(breath_wav), y_breath, sr)
    breath_notes = v2m.transcribe_monophonic(breath_wav)
    assert len(breath_notes) == 2 and all(n.midi == 69 for n in breath_notes), breath_notes
