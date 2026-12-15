"""Unit tests for auto-populated project memory, Global Producer Profile and Style DNA mining."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from fl_studio_mcp import project_memory as pm


# ---------------------------------------------------------------------------
# Synthetic binary FLP builder for offline Style DNA tests (matches flp_parser)
# ---------------------------------------------------------------------------

def _ev(key: int, value: int | bytes) -> bytes:
    if key < 192:
        assert isinstance(value, int)
        return bytes([key]) + value.to_bytes(1 << (key // 64), "little")
    assert isinstance(value, (bytes, bytearray))
    n = len(value)
    prefix = bytearray([key])
    while n >= 128:
        prefix.append((n & 127) | 128)
        n >>= 7
    return bytes(prefix) + bytes([n]) + bytes(value)


def _utf16(text: str) -> bytes:
    return (text + "\0").encode("utf-16le")


def _wrapper_path(vst_path: str) -> bytes:
    raw = vst_path.encode("utf-8") + b"\0"
    return struct.pack("<IIQ", 10, 55, len(raw)) + raw


def _build_flp(
    path: Path,
    *,
    tempo: float = 140.0,
    genre: str = "",
    time_sig: tuple[int, int] | None = None,
    channels: list[dict] | None = None,
    patterns: int = 2,
    mixer_tracks: list[dict] | None = None,
) -> Path:
    events: list[bytes] = [
        _ev(199, b"26.1.7.5654\0"),
        _ev(156, int(round(tempo * 1000))),
    ]
    if genre:
        events.append(_ev(206, _utf16(genre)))
    channels = channels or []
    for ch in channels:
        events.append(_ev(64, ch["index"]))
        if ch.get("name"):
            events.append(_ev(203, _utf16(ch["name"])))
        if ch.get("plugin"):
            events.append(_ev(201, _utf16(ch["plugin"])))
        if ch.get("plugin_path"):
            events.append(_ev(213, _wrapper_path(ch["plugin_path"])))
        if ch.get("mixer_track") is not None:
            events.append(_ev(104, int(ch["mixer_track"])))
    for p_idx in range(1, patterns + 1):
        events.append(_ev(65, p_idx))
        events.append(_ev(193, _utf16(f"Pattern {p_idx}")))
    events.append(_ev(99, 0))
    events.append(_ev(241, _utf16("Arrangement")))
    if time_sig is not None:
        num, den = time_sig
        events.extend([
            _ev(148, 0x08000000),
            _ev(33, num),
            _ev(34, den),
            _ev(205, _utf16(f"{num}/{den}")),
        ])
    for tr in mixer_tracks or [{"name": "Master", "slots": []}]:
        if tr.get("name"):
            events.append(_ev(204, _utf16(tr["name"])))
        events.append(_ev(236, bytes(12)))
        for slot_idx, fx_name in enumerate(tr.get("slots") or []):
            events.append(_ev(201, _utf16(fx_name)))
            events.append(_ev(98, slot_idx))
    body = b"".join(events)
    data = b"FLhd" + struct.pack("<IHHH", 6, 0, len(channels), 96) + b"FLdt" + struct.pack("<I", len(body)) + body
    path.write_bytes(data)
    return path


# ---------------------------------------------------------------------------
# Auto-populated Project Memory
# ---------------------------------------------------------------------------

def test_auto_populate_memory_fills_empty_fields_without_overwriting_user_entries():
    mem = pm.default_memory("Night Beat")
    snapshot = {
        "metadata": {"tempo": 142.5, "ppq": 96, "ppb": 384},
        "transport": {"bpm": 142.5, "numerator": 4, "denominator": 4},
        "channels": [
            {"index": 0, "name": "Punchy Kick", "fx_track": 1},
            {"index": 1, "name": "SpinZ 808", "fx_track": 2},
            {"index": 2, "name": "Lead Vox", "fx_track": 3},
            {"index": 3, "name": "Ambient Pad", "fx_track": 4},
        ],
        "mixer_tracks": [
            {"index": 0, "name": "Master", "slots": []},
            {"index": 1, "name": "Insert 1", "slots": []},        # unnamed -> inferred from routed Kick
            {"index": 2, "name": "808 Bus", "slots": []},         # named -> inferred from track name
            {"index": 3, "name": "Vocal Chain", "slots": []},     # named -> vocal
            {"index": 4, "name": "Insert 4", "slots": []},        # unnamed -> inferred from routed Pad
            {"index": 5, "name": "Insert 5", "slots": []},        # unused generic -> skipped
        ],
    }

    out, changed = pm.auto_populate_memory(mem, snapshot=snapshot)
    assert out is mem
    assert changed is True
    assert mem["musical_context"]["bpm"] == 142.5
    assert mem["musical_context"]["time_signature"] == "4/4"
    assert mem["channel_roles"]["0"]["role"] == "kick"
    assert mem["channel_roles"]["0"]["mixer_track"] == 1
    assert mem["channel_roles"]["0"]["locked"] is False
    assert mem["channel_roles"]["1"]["role"] == "808"
    assert mem["channel_roles"]["2"]["role"] == "vocal"
    assert mem["channel_roles"]["3"]["role"] == "pad"

    assert "0" not in mem["mixer_roles"]   # Master is never assigned a channel instrument role
    assert "5" not in mem["mixer_roles"]   # Unused generic Insert 5 is skipped
    assert mem["mixer_roles"]["1"]["role"] == "kick"
    assert mem["mixer_roles"]["2"]["role"] == "808"
    assert mem["mixer_roles"]["3"]["role"] == "vocal"
    assert mem["mixer_roles"]["4"]["role"] == "pad"

    # Idempotent: calling again with the same snapshot makes no changes
    _, changed_again = pm.auto_populate_memory(mem, snapshot=snapshot)
    assert changed_again is False


def test_auto_populate_memory_preserves_user_saved_entries():
    mem = pm.default_memory("Locked Beat")
    pm.update_roles(mem, {0: {"role": "bass", "mixer_track": 1, "notes": "user custom bass"}})
    pm.update_roles(mem, {3: {"role": "lead", "notes": "user synth bus"}}, kind="mixer")
    pm.set_musical_context(mem, bpm=128.0)

    snapshot = {
        "metadata": {"tempo": 150.0},
        "channels": [
            {"index": 0, "name": "Kick Drum", "fx_track": 1},  # conflicts with user's 'bass'
            {"index": 1, "name": "Hi-Hat", "fx_track": 2},     # new -> should be populated
        ],
        "mixer_tracks": [
            {"index": 2, "name": "Insert 2"},
            {"index": 3, "name": "Vocal Bus"},  # conflicts with user's 'lead'
        ],
    }

    _, changed = pm.auto_populate_memory(mem, snapshot=snapshot)
    assert changed is True
    assert mem["channel_roles"]["0"]["role"] == "bass"
    assert mem["channel_roles"]["0"]["locked"] is True
    assert mem["channel_roles"]["1"]["role"] == "hats"
    assert mem["mixer_roles"]["3"]["role"] == "lead"
    assert mem["mixer_roles"]["2"]["role"] == "hats"
    assert mem["musical_context"]["bpm"] == 128.0

    # None snapshot is a safe no-op
    _, changed_none = pm.auto_populate_memory(mem, snapshot=None)
    assert changed_none is False


# ---------------------------------------------------------------------------
# Global Producer Profile (`~/.flmcp/profile.json`)
# ---------------------------------------------------------------------------

def test_default_profile_path_and_env_override(tmp_path, monkeypatch):
    monkeypatch.delenv(pm.PROFILE_PATH_ENV, raising=False)
    default_p = pm.default_profile_path()
    assert default_p.name == "profile.json"
    assert default_p.parent.name == ".flmcp"

    custom = tmp_path / "custom_profile.json"
    monkeypatch.setenv(pm.PROFILE_PATH_ENV, str(custom))
    assert pm.default_profile_path() == custom


def test_producer_profile_load_update_roundtrip_and_corruption_handling(tmp_path):
    profile_file = tmp_path / "profile.json"
    fresh = pm.load_producer_profile(profile_file)
    assert fresh["schema_version"] == pm.PROFILE_SCHEMA_VERSION
    assert fresh["defaults"]["target_lufs"] is None

    updated = pm.update_producer_profile(
        {
            "target_lufs": -9.5,
            "ceiling_dbtp": -1.0,
            "genre": "modern_trap",
            "time_signature": "4/4",
            "preferred_plugins": {
                "generators": ["Serum", "serum", "FLEX"],
                "effects": ["Fruity Parametric EQ 2", "Fruity Limiter"],
                "by_role": {"vocal": ["Pitcher", "Fruity Limiter"]},
            },
            "preferred_fx_chains": ["vocal_clean", "master_club"],
        },
        path=profile_file,
    )
    assert profile_file.is_file()
    assert not list(tmp_path.glob("*.tmp"))
    assert updated["updated_at"] is not None
    assert updated["defaults"]["target_lufs"] == -9.5
    assert updated["preferred_plugins"]["generators"] == ["Serum", "FLEX"]

    reloaded = pm.load_producer_profile(profile_file)
    assert reloaded["defaults"]["genre"] == "modern_trap"
    assert reloaded["preferred_fx_chains"] == ["vocal_clean", "master_club"]
    assert reloaded["preferred_plugins"]["by_role"]["vocal"] == ["Pitcher", "Fruity Limiter"]

    with pytest.raises(ValueError, match="target_lufs"):
        pm.update_producer_profile({"target_lufs": 2.0}, path=profile_file)

    # Corrupt file is quarantined cleanly without crashing
    profile_file.write_text("{corrupt", encoding="utf-8")
    recovered = pm.load_producer_profile(profile_file)
    assert recovered["defaults"]["genre"] is None
    assert list(tmp_path.glob("profile.json.corrupt-*"))


def test_learn_from_journal_compares_kept_vs_rolled_back(tmp_path):
    profile_file = tmp_path / "profile.json"
    entries = [
        # Kept chains & intents
        {"tool": "mixer_apply_chain", "args": {"chain": "vocal_clean"}, "ok": True, "rolled_back": False},
        {"tool": "mixer_apply_chain", "args": {"chain": "vocal_clean"}, "ok": True, "rolled_back": False},
        {"tool": "mixer_apply_chain", "args": {"chain": "master_club"}, "ok": True, "rolled_back": True},
        {"tool": "mixer_apply_chain", "args": {"chain": "master_club"}, "ok": True, "rolled_back": True},
        {"tool": "mixer_apply_intent", "args": {"intent": "high_pass"}, "ok": True, "rolled_back": False},
        {"tool": "mixer_apply_intent", "args": {"intent": "de_ess"}, "ok": True, "rolled_back": False},
        {"tool": "mixer_apply_intent", "args": {"intent": "saturate_warm"}, "ok": True, "rolled_back": True},
        {"tool": "mixer_load_effect", "args": {"plugin": "Fruity Parametric EQ 2"}, "ok": True, "rolled_back": False},
        # Kept loudness targets (-9.0, -9.5) vs rolled-back (-6.0, -6.0)
        {"tool": "mixer_converge", "args": {"target_lufs": -9.0, "ceiling_dbtp": -1.0}, "ok": True, "rolled_back": False},
        {"tool": "mixer_converge", "args": {"target_lufs": -9.5, "ceiling_dbtp": -1.0}, "ok": True, "rolled_back": False},
        {"tool": "mixer_converge", "args": {"target_lufs": -6.0}, "ok": True, "rolled_back": True},
        {"tool": "mixer_converge", "args": {"target_lufs": -6.0}, "ok": True, "rolled_back": True},
        # Failed call must be ignored
        {"tool": "mixer_apply_intent", "args": {"intent": "broken_intent"}, "ok": False, "rolled_back": False},
    ]

    result = pm.learn_from_journal(entries, path=profile_file)
    assert result["preferred_fx_chains"] == ["vocal_clean"]
    assert result["avoided_fx_chains"] == ["master_club"]
    assert set(result["preferred_intents"]) == {"high_pass", "de_ess"}
    assert result["avoided_intents"] == ["saturate_warm"]
    assert "broken_intent" not in result["preferred_intents"]
    assert result["defaults"]["target_lufs"] == -9.25
    assert result["defaults"]["ceiling_dbtp"] == -1.0
    assert "Fruity Parametric EQ 2" in result["preferred_plugins"]["effects"]
    assert result["journal_stats"]["kept_count"] == 7
    assert result["journal_stats"]["rolled_back_count"] == 5
    assert result["learned"]["target_lufs"] == -9.25

    # Persisted on disk atomically
    reloaded = pm.load_producer_profile(profile_file)
    assert reloaded["preferred_fx_chains"] == ["vocal_clean"]
    assert reloaded["defaults"]["target_lufs"] == -9.25


# ---------------------------------------------------------------------------
# Offline Style DNA Mining
# ---------------------------------------------------------------------------

def test_mine_style_dna_summarizes_flp_corpus_and_respects_max_files(tmp_path):
    p1 = _build_flp(
        tmp_path / "trap_one.flp",
        tempo=140.0,
        genre="Trap",
        time_sig=(4, 4),
        patterns=4,
        channels=[
            {"index": 0, "name": "Kick", "plugin": "Sampler", "mixer_track": 1},
            {"index": 1, "name": "Lead Synth", "plugin": "Fruity Wrapper", "plugin_path": r"C:\VST\Serum.vst3", "mixer_track": 2},
            {"index": 2, "name": "Lead Vox", "plugin": "Audio Clip", "mixer_track": 3},
        ],
        mixer_tracks=[
            {"name": "Master", "slots": ["Fruity Limiter", "Fruity Parametric EQ 2"]},
            {"name": "Insert 1", "slots": ["Fruity Soft Clipper"]},
            {"name": "Lead Bus", "slots": ["Fruity Parametric EQ 2", "Fruity Reeverb 2"]},
            {"name": "Vocal Chain", "slots": ["Pitcher", "Fruity Parametric EQ 2", "Fruity Limiter"]},
        ],
    )
    p2 = _build_flp(
        tmp_path / "trap_two.flp",
        tempo=142.0,
        genre="Trap",
        time_sig=(4, 4),
        patterns=6,
        channels=[
            {"index": 0, "name": "808 Sub", "plugin": "3x Osc", "mixer_track": 1},
            {"index": 1, "name": "Pluck Lead", "plugin": "Fruity Wrapper", "plugin_path": "/Library/Audio/Plug-Ins/Serum.vst3", "mixer_track": 2},
        ],
        mixer_tracks=[
            {"name": "Master", "slots": ["Fruity Limiter"]},
            {"name": "808 Track", "slots": ["Fruity Parametric EQ 2"]},
            {"name": "Insert 2", "slots": ["Fruity Delay 3"]},
        ],
    )
    p3 = _build_flp(
        tmp_path / "waltz_ballad.flp",
        tempo=92.0,
        genre="R&B",
        time_sig=(3, 4),
        patterns=2,
        channels=[
            {"index": 0, "name": "Piano Chords", "plugin": "FLEX", "mixer_track": 1},
        ],
        mixer_tracks=[
            {"name": "Master", "slots": ["Fruity Limiter"]},
            {"name": "Piano", "slots": ["Fruity Reeverb 2"]},
        ],
    )
    bad = tmp_path / "corrupt.flp"
    bad.write_bytes(b"not an flp file")

    dna = pm.mine_style_dna(flp_paths=[p1, p2, p3, bad])
    assert dna["ok"] is True
    assert dna["files_scanned"] == 4
    assert dna["files_parsed"] == 3
    assert dna["files_failed"] == 1

    # BPM distribution & top cluster
    assert dna["bpm"]["count"] == 3
    assert dna["bpm"]["min"] == 92.0
    assert dna["bpm"]["median"] == 140.0
    assert dna["bpm"]["max"] == 142.0
    assert dna["bpm"]["top_clusters"][0]["count"] == 2
    assert 140.0 <= dna["bpm"]["top_clusters"][0]["center_bpm"] <= 142.0

    # Time signatures
    assert dna["dominant_time_signature"] == "4/4"
    ts_map = {item["time_signature"]: item["count"] for item in dna["time_signatures"]}
    assert ts_map == {"4/4": 2, "3/4": 1}

    # Generators (Fruity Wrapper resolved to 'Serum' via plugin_path)
    gen_names = [g["plugin"] for g in dna["generators"]]
    assert gen_names[0] == "Serum"
    assert dna["generators_by_role"]["lead"][0]["plugin"] == "Serum"

    # FX grouped by inferred track role (Master, vocal, kick via routed channel)
    assert dna["fx_by_role"]["master"][0]["plugin"] == "Fruity Limiter"
    assert dna["fx_by_role"]["master"][0]["projects"] == 3
    assert any(fx["plugin"] == "Pitcher" for fx in dna["fx_by_role"]["vocal"])
    assert any(fx["plugin"] == "Fruity Soft Clipper" for fx in dna["fx_by_role"]["kick"])

    # Averages
    assert dna["averages"]["channels"] == 2.0
    assert dna["averages"]["patterns"] == 4.0

    # Recommended profile feeds straight into update_producer_profile
    profile_path = tmp_path / "mined_profile.json"
    saved = pm.update_producer_profile(dna["recommended_profile"], path=profile_path)
    assert saved["defaults"]["genre"] == "Trap"
    assert saved["defaults"]["time_signature"] == "4/4"
    assert "Serum" in saved["preferred_plugins"]["generators"]
    assert "Fruity Limiter" in saved["preferred_plugins"]["effects"]

    # Directory discovery via `roots` + `max_files` cap
    capped = pm.mine_style_dna(roots=[tmp_path], max_files=2)
    assert capped["files_scanned"] == 2
    with pytest.raises(ValueError, match="max_files"):
        pm.mine_style_dna(roots=[tmp_path], max_files=0)
