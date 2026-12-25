"""Tests for the One-Click Kit Builder (`kit_builder`)."""

from __future__ import annotations

import importlib.util
import json
import math
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import flp_builder, flp_parser, flp_transaction, fx_chains, kit_builder, project_memory

HAS_SYNTH = all(importlib.util.find_spec(m) is not None for m in ("numpy", "soundfile"))
needs_synth = pytest.mark.skipif(not HAS_SYNTH, reason="needs the [audio] extra (numpy, soundfile)")


def _write_wav(path: Path, *, freq: float = 110.0, sec: float = 0.25, rate: int = 44100, width: int = 2,
               channels: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(sec * rate)
    peak = (1 << (8 * width - 1)) - 1
    data = bytearray()
    for i in range(frames):
        v = int(0.5 * peak * math.sin(2 * math.pi * freq * i / rate) * (1 - i / frames))
        for _ in range(channels):
            data += v.to_bytes(width, "little", signed=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(width)
        wf.setframerate(rate)
        wf.writeframes(bytes(data))
    return path


def _scratch_project(path: Path, *, tempo: float = 120.0) -> Path:
    flp_builder.build_flp(
        path, tempo=tempo, title="Base",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Drums",
                   "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        dry_run=False,
    )
    return path


class FakeTx:
    """Records what build_kit stages without compiling an FLP."""

    def __init__(self) -> None:
        self.ops: list[tuple[str, dict[str, Any]]] = []
        self.committed = False
        self.aborted = False

    def begin(self, path: Any, *, label: str = "") -> dict[str, Any]:
        self.label = label
        return {"ok": True, "tx_id": "tx1"}

    def queue(self, tx_id: str, op: str, **payload: Any) -> dict[str, Any]:
        self.ops.append((op, payload))
        return {"ok": True}

    def preview(self, tx_id: str) -> dict[str, Any]:
        return {"ok": True, "verified": {"ok": True}, "bytes": 1, "ops": [o for o, _ in self.ops], "diff": {}}

    def commit(self, tx_id: str, **kwargs: Any) -> dict[str, Any]:
        self.committed = True
        self.commit_kwargs = kwargs
        return {"ok": True}

    def abort(self, tx_id: str) -> dict[str, Any]:
        self.aborted = True
        return {"ok": True}


# ---------------------------------------------------------------------------
# Blueprints and helpers
# ---------------------------------------------------------------------------


def test_every_style_has_a_complete_blueprint():
    expected = {
        "trap", "dark_trap", "uk_drill", "house", "dnb", "boom_bap", "lofi", "rnb", "pop", "techno",
        "amapiano", "afrobeats", "uk_garage", "melodic_techno", "rnb_neosoul", "phonk",
    }
    assert set(kit_builder.KIT_STYLES) == expected
    for name, bp in kit_builder.KIT_STYLES.items():
        for key in ("label", "bpm", "default_key", "scale", "insert_offset", "color", "characters", "synth",
                    "fx_chains", "pattern"):
            assert key in bp, (name, key)
        assert bp["insert_offset"] >= 1
        assert bp["scale"] in kit_builder.SCALES
        for slot in kit_builder.SLOT_ORDER:
            assert slot in bp["characters"], (name, slot)
            assert slot in bp["synth"], (name, slot)
        for chain in list(bp["fx_chains"].values()) + [bp.get("bus_chain")]:
            assert chain in fx_chains.CHAINS, (name, chain)
        for slot, hits in bp["pattern"].items():
            assert slot in kit_builder.SLOT_INFO
            for hit in hits:
                assert 0 <= hit[0] < 16
        assert kit_builder.parse_key(bp["default_key"])[0] is not None


@needs_synth
def test_style_synth_params_are_accepted_by_audio_synth(tmp_path):
    from fl_studio_mcp import audio_synth

    bp = kit_builder.KIT_STYLES["dark_trap"]
    for slot in kit_builder.SLOT_ORDER:
        params = kit_builder._synth_params(slot, bp, root="C#", bpm=145.0)
        res = audio_synth.synthesize_one_shot(kit_builder.SLOT_INFO[slot]["synth_kind"], tmp_path / f"{slot}.wav",
                                              **params)
        assert Path(res["path"]).is_file()


@pytest.mark.parametrize("text,expected", [
    ("F#", ("F#", "minor")), ("F#m", ("F#", "minor")), ("Gb minor", ("F#", "minor")),
    ("A major", ("A", "major")), ("c", ("C", "minor")), ("Bb maj", ("A#", "major")),
    ("E dorian", ("E", "dorian")), (None, (None, "minor")),
])
def test_parse_key(text, expected):
    assert kit_builder.parse_key(text, "minor") == expected


def test_parse_key_rejects_garbage():
    with pytest.raises(ValueError):
        kit_builder.parse_key("H#")
    with pytest.raises(ValueError):
        kit_builder.parse_key("C wobbly")


def test_808_root_lands_in_the_sub_range():
    for name in kit_builder._SHARP_NAMES:
        note = kit_builder.root_note_for_808(name)
        octave = int(note[-1])
        midi = (octave + 1) * 12 + kit_builder._SHARP_NAMES.index(name)
        hz = 440.0 * 2 ** ((midi - 69) / 12)
        assert 40.0 <= hz < 80.0, (note, hz)


def test_resolve_style_aliases_and_errors():
    assert kit_builder.resolve_style("Dark Trap") == "dark_trap"
    assert kit_builder.resolve_style("drum-and-bass") == "dnb"
    assert kit_builder.resolve_style("R&B") == "rnb"
    with pytest.raises(ValueError, match="Unknown kit style"):
        kit_builder.resolve_style("polka")


def test_importing_the_modules_stays_light():
    code = (
        "import sys; import fl_studio_mcp.kit_builder, fl_studio_mcp.variations; "
        "heavy = [m for m in ('numpy', 'scipy', 'soundfile', 'librosa', 'mcp') if m in sys.modules]; "
        "print(','.join(heavy))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


# ---------------------------------------------------------------------------
# Slot filling
# ---------------------------------------------------------------------------


def test_missing_sample_db_and_no_synthesis_degrades_cleanly(tmp_path):
    res = kit_builder.build_kit(style="house", key="Am", db_path=tmp_path / "missing.db",
                                patch_db_path=tmp_path / "missing_patches.db", synthesize_missing=False,
                                output_dir=tmp_path / "kit")
    assert res["ok"] is True
    assert res["filled"] == 0
    assert set(res["missing"]) == set(kit_builder.CORE_SLOTS)
    assert any("index" in w.lower() for w in res["warnings"])
    assert "_media" not in res
    assert res["live_fx_plan"] == []
    assert res["key"] == "A" and res["scale"] == "minor"


def test_library_samples_fill_slots_with_key_and_hat_filters(tmp_path, monkeypatch):
    from fl_studio_mcp import sample_library

    lib = tmp_path / "lib"
    files = {
        "kick": _write_wav(lib / "trap_kick.wav", freq=60),
        "snare": _write_wav(lib / "snare.wav", freq=200),
        "clap": _write_wav(lib / "clap.wav", freq=900),
        "hat_open": _write_wav(lib / "open_hat.wav", freq=6000),
        "hat_closed": _write_wav(lib / "closed_hat.wav", freq=7000, sec=0.05),
        "perc": _write_wav(lib / "rim.wav", freq=800),
        "808_wrong": _write_wav(lib / "808_C.wav", freq=65.4, sec=0.6),
        "808_key": _write_wav(lib / "808_Fs.wav", freq=46.2, sec=0.6, width=3),
    }
    calls: list[dict[str, Any]] = []

    def fake_search(**kw):
        calls.append(kw)
        cat = kw["category"]
        rows = {
            "kick": [files["kick"]], "snare": [files["snare"]], "clap": [files["clap"]],
            "hat": [files["hat_open"], files["hat_closed"]], "perc": [files["perc"]],
        }.get(cat, [])
        out = [{"path": str(p), "filename": p.name, "folder": p.parent.name, "category": cat} for p in rows]
        if cat == "808":
            if kw.get("key") == "F#":
                out = [{"path": str(files["808_key"]), "filename": "808_Fs.wav", "folder": "", "category": "808",
                        "root_note": "F#"}]
            elif kw.get("key") is None:
                out = [{"path": str(files["808_wrong"]), "filename": "808_C.wav", "folder": "", "category": "808",
                        "root_note": "C"}]
        return {"ok": True, "results": out}

    monkeypatch.setattr(sample_library, "search_samples", fake_search)
    res = kit_builder.build_kit(style="trap", key="F#m", bpm=140, use_patch_mine=False, synthesize_missing=False,
                                output_dir=tmp_path / "kit")
    by_slot = {s["slot"]: s for s in res["slots"]}
    assert all(s["source"] == "library" for s in res["slots"])
    assert by_slot["hihat_open"]["path"] == str(files["hat_open"])
    assert by_slot["hihat_closed"]["path"] == str(files["hat_closed"])
    assert by_slot["808"]["path"] == str(files["808_key"])
    assert by_slot["808"]["root_note"] == "F#1"
    assert any(c["category"] == "808" and c.get("key") == "F#" for c in calls)
    assert any(c.get("query") == "trap" for c in calls)
    # Sequential planned inserts and role colors without a project.
    assert [s["mixer_track"] for s in res["slots"]] == list(range(1, 8))
    assert by_slot["kick"]["color"] == kit_builder.SLOT_INFO["kick"]["color"]
    # Preview mixed from stdlib-readable WAVs (16- and 24-bit) and attached as media.
    prev = Path(res["preview"]["path"])
    with wave.open(str(prev), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 44100 and wf.getsampwidth() == 2
        assert wf.getnframes() > 44100
    assert res["_media"][0]["kind"] == "audio"
    plan = {p["slot"]: p for p in res["live_fx_plan"]}
    assert plan["kick"]["args"] == {"track": 1, "chain": "kick_punch", "dry_run": False}
    assert plan["808"]["args"]["chain"] == "sub_mono_tight"
    assert all(p["tool"] == "mixer_apply_chain" for p in res["live_fx_plan"])


def test_off_key_808_is_used_with_retune_hint_when_synthesis_is_off(tmp_path, monkeypatch):
    from fl_studio_mcp import sample_library

    wav = _write_wav(tmp_path / "808_D.wav", freq=73.4, sec=0.5)

    def fake_search(**kw):
        if kw["category"] == "808" and kw.get("key") is None:
            return {"ok": True, "results": [{"path": str(wav), "filename": wav.name, "folder": "",
                                             "root_note": "D"}]}
        return {"ok": True, "results": []}

    monkeypatch.setattr(sample_library, "search_samples", fake_search)
    res = kit_builder.build_kit(style="trap", key="F", synthesize_missing=False, use_patch_mine=False,
                                preview_wav=False, output_dir=tmp_path / "kit")
    s808 = next(s for s in res["slots"] if s["slot"] == "808")
    assert s808["source"] == "library"
    assert s808["retune_semitones"] == 3


def test_patch_mine_candidate_is_attached_and_grafted_on_request(tmp_path, monkeypatch):
    from fl_studio_mcp import patch_mine

    seen: list[dict[str, Any]] = []

    fst_path = tmp_path / "Big 808.fst"
    fst_path.write_bytes(b"FLhd")

    def fake_patches(query="", **kw):
        seen.append({"query": query, **kw})
        return {"ok": True, "results": [{"id": 7, "name": "Big 808", "plugin": "FLEX", "origin": "user",
                                         "source_kind": "fst", "source_path": str(fst_path),
                                         "role_tags": ["808", "bass"]}]}

    monkeypatch.setattr(patch_mine, "search_patches", fake_patches)
    project = _scratch_project(tmp_path / "song.flp")
    tx = FakeTx()
    res = kit_builder.build_kit(style="trap", key="G", project_path=project, db_path=tmp_path / "none.db",
                                synthesize_missing=False, preview_wav=False, graft_808_patch=True,
                                tx_manager=tx, output_dir=tmp_path / "kit")
    s808 = next(s for s in res["slots"] if s["slot"] == "808")
    assert s808["patch_candidate"]["name"] == "Big 808"
    assert s808["source"] == "patch_mine"
    assert seen[0]["kind"] == "generator" and seen[0]["role"] == "bass"
    assert tx.label == "kit:trap"
    graft = [p for op, p in tx.ops if op == "graft_channel"]
    assert graft and graft[0]["patch_path"].endswith("Big 808.fst")
    assert graft[0]["mixer_track"] == 2  # insert 1 is used by the project's Kick
    assert res["transaction"]["committed"] is False and tx.committed is False


# ---------------------------------------------------------------------------
# Synthesis, preview and project staging
# ---------------------------------------------------------------------------


@needs_synth
def test_synthesized_kit_is_key_tuned_and_previewed(tmp_path):
    res = kit_builder.build_kit(style="trap", key="F#m", bpm=140, db_path=tmp_path / "none.db",
                                patch_db_path=tmp_path / "none2.db", output_dir=tmp_path / "kit",
                                include_fx_slots=True)
    assert res["ok"] and res["missing"] == []
    by_slot = {s["slot"]: s for s in res["slots"]}
    assert set(by_slot) == set(kit_builder.SLOT_ORDER)
    s808 = by_slot["808"]
    assert s808["source"] == "synth" and s808["synth"]["params"]["root_note"] == "F#1"
    assert abs(s808["synth"]["fundamental_hz"] - 46.25) < 1.5
    assert s808["synth"]["subtype"] == "PCM_24"
    for s in res["slots"]:
        assert Path(s["path"]).is_file()
    assert set(res["preview"]["slots"]) == set(kit_builder.CORE_SLOTS)
    assert Path(res["preview"]["path"]).is_file()
    assert res["_media"]


@needs_synth
def test_project_kit_inherits_memory_and_commits(tmp_path):
    project = _scratch_project(tmp_path / "beat.flp", tempo=128.0)
    mem = project_memory.load_memory(flp_path=project)
    mem["musical_context"].update({"key": "D", "scale": "minor", "bpm": 150.0})
    project_memory.save_memory(mem, flp_path=project)

    mgr = flp_transaction.FlpTransactionManager()
    res = kit_builder.build_kit(style="dark_trap", project_path=project, db_path=tmp_path / "none.db",
                                patch_db_path=tmp_path / "none2.db", tx_manager=mgr, preview_wav=False)
    assert res["key"] == "D" and res["bpm"] == 150.0
    assert res["inherited"]["key"] == "D" and res["inherited"]["bpm"] == 150.0
    assert Path(res["output_dir"]).parent.name == "fLMCP Kits"
    tx = res["transaction"]
    assert tx["ok"] and tx["committed"] is False
    assert tx["preview"]["verified"]
    assert [p["tx_id"] for p in mgr.pending()] == [tx["tx_id"]]
    mgr.abort(tx["tx_id"])

    res2 = kit_builder.build_kit(style="dark_trap", project_path=project, db_path=tmp_path / "none.db",
                                 patch_db_path=tmp_path / "none2.db", tx_manager=mgr, preview_wav=False,
                                 commit=True, check_changed_fn=lambda: False, output_dir=tmp_path / "kit2")
    assert res2["transaction"]["committed"] is True, res2["transaction"]
    info = flp_parser.inspect_flp(project)
    names = [c["name"] for c in info["channels"]]
    assert names[0] == "Kick" and "Dark Trap 808" in names and len(names) == 8
    routed = [c["mixer_track"] for c in info["channels"][1:]]
    assert routed == list(range(2, 9))
    pats = {p["index"]: p for p in info["patterns"]}
    assert pats[2]["name"] == "Dark Trap Kit Check" and pats[2]["note_count"] > 10
    assert res2["live_fx_plan"][0]["args"]["track"] == 2


def test_project_path_must_be_a_saved_flp(tmp_path):
    with pytest.raises(ValueError, match=".flp"):
        kit_builder.build_kit(project_path=tmp_path / "x.wav")
    with pytest.raises(ValueError, match="not found"):
        kit_builder.build_kit(project_path=tmp_path / "missing.flp")


def test_bad_arguments_raise(tmp_path):
    with pytest.raises(ValueError):
        kit_builder.build_kit(style="trap", bpm=5, db_path=tmp_path / "x.db", synthesize_missing=False)
    with pytest.raises(ValueError):
        kit_builder.build_kit(style="trap", commit="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="insert_offset"):
        kit_builder.build_kit(style="trap", insert_offset=0, db_path=tmp_path / "x.db", synthesize_missing=False)


def test_render_kit_preview_handles_formats_and_skips_bad_files(tmp_path):
    kick = _write_wav(tmp_path / "k.wav", freq=55, rate=48000, width=2, channels=2)
    bass = _write_wav(tmp_path / "b.wav", freq=49, sec=0.8, width=3)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF\x00\x00\x00\x00WAVEjunk")
    # 32-bit float WAV, written by hand.
    flt = tmp_path / "f.wav"
    samples = struct.pack("<" + "f" * 2205, *[0.3 * math.sin(i / 3) for i in range(2205)])
    fmt = struct.pack("<HHIIHH", 3, 1, 44100, 44100 * 4, 4, 32)
    flt.write_bytes(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(samples)) + b"WAVE"
                    + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(samples))
                    + samples)
    pattern = kit_builder.KIT_STYLES["trap"]["pattern"]
    res = kit_builder.render_kit_preview({"kick": kick, "808": bass, "snare": bad, "hihat_closed": flt},
                                         pattern=pattern, bpm=140, output_path=tmp_path / "out" / "p.wav")
    assert set(res["slots"]) == {"kick", "808", "hihat_closed"}
    assert "snare" in res["skipped"]
    with wave.open(res["path"], "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    peak = max(abs(v) for v in struct.unpack("<" + "h" * (len(frames) // 2), frames))
    assert 0.85 * 32767 < peak <= 32767
    with pytest.raises(ValueError):
        kit_builder.render_kit_preview({"snare": bad}, pattern=pattern, bpm=140, output_path=tmp_path / "x.wav")


def test_kit_check_pattern_notes_use_global_channels_and_scale():
    notes = kit_builder._pattern_notes("808", 9, kit_builder.KIT_STYLES["trap"]["pattern"], "minor")
    assert {n["channel"] for n in notes} == {9}
    # Degree -3 counts three scale steps down from the root: the fifth below, 60 - 12 + 7 = 55.
    assert sorted({n["midi"] for n in notes}) == [55, 60]
    assert all(0 <= n["start_bar"] < 1 and n["length_bars"] > 0 for n in notes)


def test_list_styles_is_json_serialisable():
    assert json.loads(json.dumps(kit_builder.list_styles()))[0]["style"] == "trap"
