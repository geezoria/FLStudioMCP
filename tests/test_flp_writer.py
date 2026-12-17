"""Tests for offline copy-on-write `.flp` arrangement patching, auditing, and diffing."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from fl_studio_mcp import flp_parser, flp_writer, paths


def _event(key: int, value: bytes | int) -> bytes:
    if key < 192:
        return bytes([key]) + int(value).to_bytes(1 << (key // 64), "little")
    raw = bytes(value)
    n = len(raw)
    prefix = bytearray([key])
    while n >= 128:
        prefix.append((n & 127) | 128)
        n >>= 7
    return bytes(prefix) + bytes([n]) + raw


def _u16(text: str) -> bytes:
    return (text + "\0").encode("utf-16le")


def _build_flp(body: bytes, channels: int = 1, ppq: int = 96) -> bytes:
    return b"FLhd" + struct.pack("<IHHH", 6, 0, channels, ppq) + b"FLdt" + struct.pack("<I", len(body)) + body


def _sample_project(tmp_path: Path, stride: int = 88) -> tuple[Path, bytes]:
    unknown_ext = bytes([172, 9, 2, 0, 192, 4]) + b"KEEP"
    clip_row = bytearray(stride)
    struct.pack_into("<IHHIH", clip_row, 0, 0, 20480, 20481, 384, 500 - 1)
    clip_row[16:32] = bytes.fromhex("7800400040648080ffffffffffffffff")
    if stride >= 72:
        struct.pack_into("<d", clip_row, 64, 1.0)
    sample = tmp_path / "kick.wav"
    sample.write_bytes(b"RIFF")
    body = b"".join([
        _event(199, b"26.2.0.5858\0"),
        _event(156, 140000),
        _event(194, _u16("Test Song")),
        unknown_ext,
        _event(64, 0),
        _event(203, _u16("Kick")),
        _event(196, _u16(str(sample))),
        _event(104, 1),
        _event(64, 1),
        _event(203, _u16("Missing Vox")),
        _event(196, _u16("C:/nonexistent/missing_vox_12345.wav")),
        _event(104, 0),
        _event(65, 1),
        _event(193, _u16("Drums")),
        _event(65, 2),
        _event(193, _u16("Unused Lead")),
        _event(99, 0),
        _event(241, _u16("Main")),
        _event(233, bytes(clip_row)),
        _event(238, struct.pack("<I", 1)),
        _event(239, _u16("Track 1")),
        _event(238, struct.pack("<I", 2)),
        _event(236, bytes(12)),
    ])
    src = tmp_path / "source.flp"
    raw = _build_flp(body, channels=2, ppq=96)
    src.write_bytes(raw)
    return src, unknown_ext


def test_arrange_flp_copy_on_write_preserves_unknown_events(tmp_path):
    src, unknown_ext = _sample_project(tmp_path, stride=88)
    original = src.read_bytes()
    out = tmp_path / "arranged.flp"

    # Never overwrite source in place.
    with pytest.raises(ValueError, match="must differ"):
        flp_writer.arrange_flp(src, src, placements=[{"pattern": 1, "track": 1, "start_bar": 2, "length_bars": 1}], dry_run=False)

    preview = flp_writer.arrange_flp(
        src, out,
        placements=[{"pattern": 2, "track": 2, "start_bar": 5, "length_bars": 2, "repeat": 3}],
        markers=[{"name": "Drop", "bar": 5}, {"name": "Break", "bar": 11, "numerator": 3, "denominator": 4}],
        track_names={"1": "Drums Lane", "2": "Lead Lane"},
        dry_run=True,
    )
    assert preview["ok"] and preview["dry_run"] and not out.exists()
    assert preview["clips_before"] == 1 and preview["clips_added"] == 3 and preview["clips_after"] == 4
    assert preview["cloned_existing_clip_template"] is True and preview["clip_stride_bytes"] == 88

    written = flp_writer.arrange_flp(
        src, out,
        placements=[{"pattern": 2, "track": 2, "start_bar": 5, "length_bars": 2, "repeat": 3}],
        markers=[{"name": "Drop", "bar": 5}, {"name": "Break", "bar": 11, "numerator": 3, "denominator": 4}],
        track_names={"1": "Drums Lane", "2": "Lead Lane"},
        dry_run=False,
    )
    assert written["ok"] and out.is_file()
    assert src.read_bytes() == original
    assert unknown_ext in out.read_bytes()

    parsed = flp_parser.inspect_flp(out)
    assert parsed["ok"] and not parsed["warnings"]
    arr = parsed["arrangements"][0]
    assert len(arr["clips"]) == 4
    assert arr["clips"][1] == {"track": 2, "position_ticks": 4 * 384, "length_ticks": 2 * 384, "kind": "pattern", "pattern": 2}
    assert arr["markers"] == [
        {"position_ticks": 4 * 384, "name": "Drop"},
        {"position_ticks": 10 * 384, "name": "Break", "numerator": 3, "denominator": 4},
    ]
    assert arr["tracks"] == [{"index": 1, "name": "Drums Lane"}, {"index": 2, "name": "Lead Lane"}]

    # Refuse overwriting an existing output file without overwrite=True.
    with pytest.raises(FileExistsError):
        flp_writer.arrange_flp(src, out, placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1}], dry_run=False)


def test_arrange_flp_replace_clips(tmp_path):
    src, _ = _sample_project(tmp_path, stride=80)
    out = tmp_path / "replaced.flp"
    res = flp_writer.arrange_flp(
        src, out,
        placements=[{"pattern": 2, "track": 1, "start_bar": 1, "length_bars": 4}],
        replace_clips=True,
        dry_run=False,
    )
    assert res["ok"] and res["clips_before"] == 1 and res["clips_after"] == 1
    assert flp_parser.inspect_flp(out)["arrangements"][0]["clips"][0]["pattern"] == 2


def test_audit_and_diff_flp(tmp_path):
    src, _ = _sample_project(tmp_path, stride=88)
    aud = flp_writer.audit_flp(src)
    assert aud["ok"]
    assert aud["counts"]["found_samples"] == 1
    assert aud["counts"]["missing_samples"] == 1
    assert aud["counts"]["unrouted_channels"] == 1
    assert aud["unused_patterns"] == [{"index": 2, "name": "Unused Lead"}]

    out = tmp_path / "v2.flp"
    flp_writer.arrange_flp(src, out, placements=[{"pattern": 2, "track": 2, "start_bar": 2, "length_bars": 2}], dry_run=False)
    diff = flp_writer.diff_flp(src, out)
    assert diff["ok"] and diff["identical"] is False
    assert diff["arrangements"][0]["clips_added_count"] == 1
    assert flp_writer.diff_flp(src, src)["identical"] is True


def test_roundtrip_real_bundled_fl_project_when_installed(tmp_path):
    install = paths.fl_install_dir()
    demo = install / "Data" / "Demo projects" / "NewStuff.flp" if install else None
    if not demo or not demo.is_file():
        pytest.skip("Bundled FL Studio NewStuff.flp is unavailable")
    out = tmp_path / "newstuff_copy.flp"
    res = flp_writer.arrange_flp(
        demo, out,
        placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 4}],
        markers=[{"name": "Cue", "bar": 1}],
        dry_run=False,
    )
    assert res["ok"] and not res["warnings"] and res["clips_after"] == res["clips_before"] + 1
    aud = flp_writer.audit_flp(demo)
    assert aud["ok"] and aud["counts"]["found_samples"] > 0


def test_arrange_second_arrangement_and_legacy_marker_and_duplicate_diff(tmp_path, monkeypatch):
    # Two arrangements: patching index 1 leaves index 0 unchanged.
    body = b"".join([
        _event(199, b"26.2.0.5858\0"),
        _event(64, 0),
        _event(196, _u16("%FLStudioData%\\Patches\\test.wav")),
        _event(99, 0), _event(241, _u16("Main")), _event(233, b""),
        _event(99, 1), _event(241, _u16("Alt")), _event(233, b""),
    ])
    src = tmp_path / "multi.flp"
    src.write_bytes(_build_flp(body, channels=1, ppq=96))
    fake_install = tmp_path / "fl"
    (fake_install / "Data" / "Patches" / "Packs" / "Drums").mkdir(parents=True)
    (fake_install / "Data" / "Patches" / "test.wav").write_bytes(b"RIFF")
    (fake_install / "Data" / "Patches" / "Packs" / "Drums" / "nested_kick.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(paths, "fl_install_dir", lambda: fake_install)
    nested = flp_writer._resolve_asset_path(
        r"%FLStudioFactoryData%\Data\Patches\Packs\Drums\nested_kick.wav",
        tmp_path,
        [],
    )
    assert nested == (fake_install / "Data" / "Patches" / "Packs" / "Drums" / "nested_kick.wav").resolve()
    monkeypatch.setattr(paths, "fl_install_dir", lambda: fake_install)
    assert flp_writer.audit_flp(src)["counts"]["found_samples"] == 1

    out = tmp_path / "multi_alt.flp"
    dup_clip = {"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 2}
    res = flp_writer.arrange_flp(src, out, placements=[dup_clip, dup_clip], arrangement_index=1, dry_run=False)
    assert res["ok"] and res["clips_after"] == 2
    parsed = flp_parser.inspect_flp(out)
    assert len(parsed["arrangements"][0]["clips"]) == 0
    assert len(parsed["arrangements"][1]["clips"]) == 2
    diff = flp_writer.diff_flp(src, out)
    assert diff["arrangements"][0]["index"] == 1 and diff["arrangements"][0]["clips_added_count"] == 2

    # Legacy file without event 99 or event 233 after a pattern event 65: marker lands on arrangement, not pattern.
    legacy = tmp_path / "legacy.flp"
    legacy.write_bytes(_build_flp(_event(199, b"12.0.0\0") + _event(65, 1) + _event(193, _u16("Pat 1")), channels=0, ppq=96))
    legacy_out = tmp_path / "legacy_m.flp"
    r_leg = flp_writer.arrange_flp(legacy, legacy_out, markers=[{"name": "Hook", "bar": 2}], dry_run=False)
    assert r_leg["ok"] and r_leg["markers_after"] == 1
    p_leg = flp_parser.inspect_flp(legacy_out)
    assert "markers" not in p_leg["patterns"][0]
    assert p_leg["arrangements"][0]["markers"] == [{"position_ticks": 384, "name": "Hook"}]


# ---------------------------------------------------------------------------
# Surgical edits and the musical diff
# ---------------------------------------------------------------------------


def _song(tmp_path: Path) -> Path:
    from fl_studio_mcp import flp_builder

    src = tmp_path / "song.flp"
    flp_builder.build_flp(
        src,
        channels=[{"name": "Kick", "kind": "sampler"}, {"name": "Bass", "kind": "sampler"},
                  {"kind": "automation_clip", "name": "Cutoff",
                   "points": [{"position_beats": 0, "value": 0.0}, {"position_beats": 4, "value": 1.0}]}],
        patterns=[
            {"index": 1, "name": "Drums", "notes": [
                {"channel": 0, "midi": 36, "start_bar": 0, "length_bars": 0.25},
                {"channel": 0, "midi": 38, "start_bar": 0.5, "length_bars": 0.25}]},
            {"index": 2, "name": "Bass", "notes": [
                {"channel": 1, "midi": 40, "start_bar": 0, "length_bars": 0.5, "fine_pitch": 130, "mod_x": 9,
                 "release": 33, "group": 2},
                {"channel": 0, "midi": 126, "start_bar": 0.5, "length_bars": 0.5}]},
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1},
            {"pattern": 2, "track": 2, "start_bar": 1, "length_bars": 1},
            {"pattern": 1, "track": 1, "start_bar": 2, "length_bars": 1},
            {"channel": 2, "track": 3, "start_bar": 1, "length_bars": 1},
        ],
        markers=[{"name": "Intro", "bar": 1}, {"name": "Drop", "bar": 5}],
        dry_run=False,
    )
    return src


def _clips(path: Path) -> list[dict]:
    return flp_parser.inspect_flp(path)["arrangements"][0]["clips"]


def _notes(path: Path, pattern: int) -> list[dict]:
    body = path.read_bytes()
    return flp_writer.decode_full_notes(flp_writer._scan_project(body)["patterns"].get(pattern, b""))


def test_diff_flp_reports_byte_and_musical_identity(tmp_path):
    src = _song(tmp_path)
    same = flp_writer.diff_flp(src, src)
    assert same["identical"] is True and same["byte_identical"] and same["musically_identical"]
    assert same["unclassified_binary_changes"] is False and same["changed_event_ids"] == []
    # Append an event no structured field covers: never claim identical.
    data = src.read_bytes()
    body = data[22:] + _event(30, 7)
    other = tmp_path / "other.flp"
    other.write_bytes(data[:18] + struct.pack("<I", len(body)) + body)
    d = flp_writer.diff_flp(src, other)
    assert d["identical"] is False and d["byte_identical"] is False
    assert d["musically_identical"] is True and d["unclassified_binary_changes"] is True
    assert d["changed_event_ids"] == [30]


def test_diff_flp_note_fields_time_signature_and_automation(tmp_path):
    from fl_studio_mcp import flp_builder

    src = _song(tmp_path)
    out = tmp_path / "v2.flp"
    flp_builder.build_flp(out, source_path=src, beats_per_bar=None, time_sig_num=7, time_sig_den=8,
                          replace_patterns=[{"index": 2, "notes": [
                              {"channel": 1, "midi": 40, "start_bar": 0, "length_bars": 0.5, "fine_pitch": 140,
                               "mod_x": 9, "release": 33, "group": 2, "pan": 0.5}]}],
                          channels=[{"kind": "automation_clip", "name": "Res",
                                     "points": [{"position_beats": 0, "value": 0.2}]}],
                          dry_run=False)
    d = flp_writer.diff_flp(src, out)
    assert d["identical"] is False and d["unclassified_binary_changes"] is False
    assert d["time_signature"]["changed"] is True
    assert d["time_signature"]["after"] == {"numerator": 7, "denominator": 8}
    (pat,) = d["pattern_notes"]
    assert pat["index"] == 2 and pat["changed_count"] == 1 and pat["removed_count"] == 1
    changes = pat["changed"][0]["changes"]
    assert changes["fine_pitch"] == {"before": 130, "after": 140} and "pan" in changes
    assert [a["name"] for a in d["automation_envelopes"]["added"]] == ["Res"]
    assert d["mixer_fx_slots"] == []


def test_diff_flp_mixer_fx_slots():
    a = [[{"slot": 0, "plugin": "Fruity Limiter", "state_sha256": "aa", "header_sha256": "h"}]]
    b = [[{"slot": 0, "plugin": "Fruity Limiter", "state_sha256": "bb", "header_sha256": "h"},
          {"slot": 1, "plugin": "Fruity Delay 3", "state_sha256": "cc", "header_sha256": "h"}]]
    (track,) = flp_writer._diff_mixer_slots(a, b, {0: "Master"})
    assert track["name"] == "Master" and track["slots_added"] == [1] and track["states_changed"] == [0]
    assert flp_writer._diff_mixer_slots(a, a, {}) == []


def test_transpose_pattern_preserves_every_other_field(tmp_path):
    src = _song(tmp_path)
    before = _notes(src, 2)
    out = tmp_path / "t.flp"
    res = flp_writer.transpose_pattern(src, out, pattern=2, semitones=3, dry_run=False)
    assert res["ok"] and res["notes_transposed"] == 2 and res["notes_clamped"] == 1
    after = _notes(out, 2)
    assert [n["midi"] for n in after] == [43, 127]
    for b, a in zip(before, after):
        assert {k: v for k, v in a.items() if k != "midi"} == {k: v for k, v in b.items() if k != "midi"}
    assert _notes(out, 1) == _notes(src, 1)
    only = flp_writer.transpose_pattern(src, tmp_path / "c.flp", pattern=2, semitones=-12, channel=1,
                                        dry_run=False)
    assert [n["midi"] for n in _notes(tmp_path / "c.flp", 2)] == [28, 126] and only["notes_transposed"] == 1
    with pytest.raises(ValueError):
        flp_writer.transpose_pattern(src, tmp_path / "x.flp", pattern=9, semitones=1, dry_run=False)


def test_replace_pattern_notes_round_trips_and_defaults_to_dry_run(tmp_path):
    src = _song(tmp_path)
    original = src.read_bytes()
    notes = [{"channel": 1, "midi": 50, "start_bar": 0.25, "length_bars": 0.25, "mod_y": 3, "release": 100}]
    dry = flp_writer.replace_pattern_notes(src, pattern=2, notes=notes, name="Bass B")
    assert dry["ok"] and dry["dry_run"] is True and not (tmp_path / "song_edited.flp").exists()
    res = flp_writer.replace_pattern_notes(src, pattern=2, notes=notes, name="Bass B", dry_run=False)
    out = Path(res["output_path"])
    assert out.name == "song_edited.flp" and src.read_bytes() == original
    (note,) = _notes(out, 2)
    assert note["midi"] == 50 and note["mod_y"] == 3 and note["release"] == 100
    pats = {p["index"]: p for p in flp_parser.inspect_flp(out)["patterns"]}
    assert pats[2]["name"] == "Bass B" and pats[1]["name"] == "Drums"
    with pytest.raises(FileExistsError):
        flp_writer.replace_pattern_notes(src, out, pattern=2, notes=notes, dry_run=False)
    with pytest.raises(ValueError):
        flp_writer.replace_pattern_notes(src, src, pattern=2, notes=notes, overwrite=True, dry_run=False)


def test_move_and_delete_clips_touch_only_the_selected_clips(tmp_path):
    src = _song(tmp_path)
    before = _clips(src)
    out = tmp_path / "moved.flp"
    res = flp_writer.move_clips(src, out, pattern=1, delta_bars=2, target_track=4, dry_run=False)
    assert res["clips_moved"] == 2
    after = _clips(out)
    moved = [c for c in after if c.get("pattern") == 1]
    assert sorted(c["position_ticks"] for c in moved) == sorted(c["position_ticks"] + 2 * 384
                                                               for c in before if c.get("pattern") == 1)
    assert all(c["track"] == 4 for c in moved)
    assert [c for c in after if c.get("pattern") != 1] == [c for c in before if c.get("pattern") != 1]
    assert flp_writer.diff_flp(src, out)["pattern_notes"] == []

    gone = tmp_path / "deleted.flp"
    res = flp_writer.delete_clips(src, gone, start_bar_min=2, dry_run=False)
    assert res["clips_deleted"] == 1 and len(_clips(gone)) == len(before) - 1
    with pytest.raises(ValueError, match="filter"):
        flp_writer.delete_clips(src, gone, overwrite=True, dry_run=False)
    with pytest.raises(ValueError):
        flp_writer.move_clips(src, tmp_path / "x.flp", pattern=1, delta_bars=-5, dry_run=False)


def test_duplicate_section_keeps_clip_kinds_and_markers(tmp_path):
    src = _song(tmp_path)
    before = _clips(src)
    out = tmp_path / "dup.flp"
    res = flp_writer.duplicate_section(src, out, start_bar=1, end_bar=3, dest_bar=9, repeats=2, dry_run=False)
    assert res["clips_copied"] == 2 * len(before) and res["markers_copied"] == 2
    after = _clips(out)
    assert len(after) == 3 * len(before)
    copies = [c for c in after if c["position_ticks"] >= 8 * 384]
    kinds = sorted((("pattern", c["pattern"]) if c.get("pattern") is not None else ("channel", c["channel"]))
                   for c in copies)
    orig = sorted((("pattern", c["pattern"]) if c.get("pattern") is not None else ("channel", c["channel"]))
                  for c in before)
    assert kinds == sorted(orig * 2)
    markers = flp_parser.inspect_flp(out)["arrangements"][0]["markers"]
    assert [m["name"] for m in markers].count("Intro") == 3
    with pytest.raises(ValueError, match="overlaps"):
        flp_writer.duplicate_section(src, out, start_bar=1, end_bar=3, dest_bar=2, overwrite=True, dry_run=False)


def test_apply_edit_validates_parameters():
    with pytest.raises(ValueError, match="unexpected"):
        flp_writer.validate_edit_params("move_clips", {"pattern": 1, "delta_bars": 1, "bogus": 2})
    with pytest.raises(ValueError, match="Unknown surgical edit"):
        flp_writer.edit_param_names("explode")
    assert flp_writer.validate_edit_params("transpose_pattern", {"pattern": 1, "semitones": 2, "channel": 3}) == {
        "pattern": 1, "semitones": 2, "channel": [3]}


def test_flp_writer_package_structure_loc_and_exports():
    import importlib

    assert hasattr(flp_writer, "__path__"), "fl_studio_mcp.flp_writer must be a package"
    pkg_dir = Path(flp_writer.__file__).parent
    assert Path(flp_writer.__file__).name == "__init__.py"
    for sub in ("_events", "_clips", "_notes", "_diff"):
        mod = importlib.import_module(f"fl_studio_mcp.flp_writer.{sub}")
        assert getattr(flp_writer, sub) is mod
        assert (pkg_dir / f"{sub}.py").is_file()
    for py_file in sorted(pkg_dir.glob("*.py")):
        loc = len(py_file.read_text(encoding="utf-8").splitlines())
        assert loc < 650, f"{py_file.name} has {loc} LOC (must be < 650)"
    for name in (
        "SURGICAL_OPS", "arrange_flp", "move_clips", "delete_clips", "duplicate_section",
        "replace_pattern_notes", "transpose_pattern", "audit_flp", "diff_flp", "decode_full_notes",
        "apply_edit", "validate_edit_params", "edit_param_names",
        "_encode_event", "_encode_string", "_atomic_write", "_build_pattern_clip", "_build_channel_clip",
        "_expand_placements", "_expand_markers", "_build_marker_events", "_replace_pattern_body",
        "_pattern_note_payloads", "_resolve_asset_path", "_scan_project", "_diff_mixer_slots",
    ):
        assert hasattr(flp_writer, name), f"Missing flp_writer export: {name}"


def test_wr2_m1_flp_writer_facade_monkeypatch_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Monkeypatching `flp_writer.{apply_edit,flp_parser,_verify,_edit_arrangement}` takes effect."""
    src = _song(tmp_path)

    # 1. Patching flp_writer.apply_edit intercepts all 5 file-level surgical edit wrappers.
    seen_ops: list[str] = []
    real_apply = flp_writer.apply_edit

    def _spy_apply(data: bytes, op: str, params: dict, *, beats_per_bar: float = 4.0):
        seen_ops.append(op)
        return real_apply(data, op, params, beats_per_bar=beats_per_bar)

    with monkeypatch.context() as mp:
        mp.setattr(flp_writer, "apply_edit", _spy_apply)
        flp_writer.move_clips(src, tmp_path / "m.flp", pattern=1, delta_bars=1, dry_run=True)
        flp_writer.delete_clips(src, tmp_path / "d.flp", pattern=1, dry_run=True)
        flp_writer.duplicate_section(src, tmp_path / "dup.flp", start_bar=1, end_bar=2, dest_bar=5, dry_run=True)
        flp_writer.replace_pattern_notes(src, tmp_path / "r.flp", pattern=2, name="Bass 2", dry_run=True)
        flp_writer.transpose_pattern(src, tmp_path / "t.flp", pattern=2, semitones=2, dry_run=True)
    assert seen_ops == [
        "move_clips", "delete_clips", "duplicate_section", "replace_pattern_notes", "transpose_pattern",
    ]

    # 2. Patching flp_writer._edit_arrangement takes effect in clip edit transforms.
    arr_calls: list[int] = []
    real_edit_arr = flp_writer._edit_arrangement

    def _spy_edit_arr(data: bytes, *, arrangement_index: int, clip_fn, marker_fn=None):
        arr_calls.append(arrangement_index)
        return real_edit_arr(data, arrangement_index=arrangement_index, clip_fn=clip_fn, marker_fn=marker_fn)

    with monkeypatch.context() as mp:
        mp.setattr(flp_writer, "_edit_arrangement", _spy_edit_arr)
        flp_writer.move_clips(src, tmp_path / "m2.flp", pattern=1, delta_bars=1, dry_run=True)
        flp_writer.delete_clips(src, tmp_path / "d2.flp", pattern=1, dry_run=True)
        flp_writer.duplicate_section(src, tmp_path / "dup2.flp", start_bar=1, end_bar=2, dest_bar=5, dry_run=True)
    assert arr_calls == [0, 0, 0]

    # 3. Patching flp_writer._verify takes effect in arrange_flp, replace_pattern_notes, and transpose_pattern.
    verify_calls = 0
    real_verify = flp_writer._verify

    def _spy_verify(rebuilt: bytes):
        nonlocal verify_calls
        verify_calls += 1
        return real_verify(rebuilt)

    with monkeypatch.context() as mp:
        mp.setattr(flp_writer, "_verify", _spy_verify)
        flp_writer.arrange_flp(src, tmp_path / "a.flp", markers=[{"name": "Hook", "bar": 3}], dry_run=True)
        flp_writer.replace_pattern_notes(src, tmp_path / "r2.flp", pattern=2, name="Bass 2", dry_run=True)
        flp_writer.transpose_pattern(src, tmp_path / "t2.flp", pattern=2, semitones=2, dry_run=True)
    assert verify_calls == 3

    # 4. Patching flp_writer.flp_parser takes effect in diff_flp, arrange_flp, and transpose_pattern.
    inspect_calls: list[str] = []

    class _ProxyParser:
        def __getattr__(self, name: str):
            return getattr(flp_parser, name)

        def inspect_flp(self, p):
            inspect_calls.append("inspect_flp")
            return flp_parser.inspect_flp(p)

        def _inspect(self, raw):
            inspect_calls.append("_inspect")
            return flp_parser._inspect(raw)

    with monkeypatch.context() as mp:
        mp.setattr(flp_writer, "flp_parser", _ProxyParser())
        flp_writer.diff_flp(src, src)
        flp_writer.arrange_flp(src, tmp_path / "a2.flp", markers=[{"name": "Hook", "bar": 3}], dry_run=True)
        flp_writer.transpose_pattern(src, tmp_path / "t3.flp", pattern=2, semitones=2, dry_run=True)
    assert inspect_calls.count("inspect_flp") >= 2
    assert inspect_calls.count("_inspect") >= 4
