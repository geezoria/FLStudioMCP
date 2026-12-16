"""Tests for process-isolated WASAPI loopback structures and batched FLP transactions."""

from __future__ import annotations

import ctypes
import json
import os
import struct
import sys
import time
from pathlib import Path

import pytest

from fl_studio_mcp import flp_builder, flp_parser, flp_transaction, win_process_loopback
from fl_studio_mcp.flp_transaction import FlpTransactionManager

PTR = struct.calcsize("P")


# ---------------------------------------------------------------------------
# win_process_loopback: structure layout
# ---------------------------------------------------------------------------


def test_activation_params_layout():
    wpl = win_process_loopback
    assert ctypes.sizeof(wpl.AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS) == 8
    assert ctypes.sizeof(wpl.AUDIOCLIENT_ACTIVATION_PARAMS) == 12
    assert wpl.AUDIOCLIENT_ACTIVATION_PARAMS.ProcessLoopbackParams.offset == 4
    assert wpl.AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK == 1
    assert wpl.PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE == 0
    assert wpl.VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK == "VAD\\Process_Loopback"


def test_propvariant_blob_packing_matches_sdk():
    wpl = win_process_loopback
    # 64-bit: 8 header bytes + ULONG + 4 padding + pointer = 24; 32-bit: 8 + 4 + 4 = 16.
    assert ctypes.sizeof(wpl.PROPVARIANT) == (24 if PTR == 8 else 16)
    assert ctypes.sizeof(wpl.BLOB) == (16 if PTR == 8 else 8)
    assert wpl.PROPVARIANT.vt.offset == 0
    assert wpl.PROPVARIANT.blob.offset == 8
    assert wpl.BLOB.cbSize.offset == 0
    assert wpl.BLOB.pBlobData.offset == (8 if PTR == 8 else 4)

    pv, params = wpl.make_activation_params(4321)
    assert pv.vt == wpl.VT_BLOB == 0x41
    assert pv.blob.cbSize == 12
    assert pv.blob.pBlobData == ctypes.addressof(params)
    blob = ctypes.string_at(pv.blob.pBlobData, pv.blob.cbSize)
    assert struct.unpack("<III", blob) == (1, 4321, 0)
    raw = bytes(pv)
    assert struct.unpack_from("<HHHH", raw, 0) == (0x41, 0, 0, 0)
    assert struct.unpack_from("<I", raw, 8)[0] == 12
    ptr_fmt = "<Q" if PTR == 8 else "<I"
    ptr_offset = 16 if PTR == 8 else 12
    assert struct.unpack_from(ptr_fmt, raw, ptr_offset)[0] == ctypes.addressof(params)


@pytest.mark.parametrize("bad", [0, -1, True, "123", 2**32])
def test_activation_params_reject_bad_pids(bad):
    with pytest.raises(ValueError):
        win_process_loopback.make_activation_params(bad)


def test_float_waveformat_is_explicit_float32_stereo():
    wpl = win_process_loopback
    assert ctypes.sizeof(wpl.WAVEFORMATEX) == 18
    fmt = wpl.make_float_waveformat(48000)
    assert struct.unpack("<HHIIHHH", bytes(fmt)) == (3, 2, 48000, 384000, 8, 32, 0)
    assert wpl.PROCESS_LOOPBACK_STREAM_FLAGS == 0x88020000


def test_pick_fl_pid_never_guesses():
    pick = win_process_loopback._pick_fl_pid
    assert pick([(4, 0, "System"), (100, 1, "explorer.exe")]) is None
    assert pick([(100, 1, "explorer.exe"), (200, 100, "FL64.exe")]) == 200
    assert pick([(300, 1, "FL64 (scaled).exe")]) == 300
    # A launcher whose child is also FL is one project: pick the root.
    assert pick([(10, 1, "FL64 (scaled).exe"), (11, 10, "FL64.exe")]) == 10
    # Two unrelated FL instances are ambiguous.
    assert pick([(10, 1, "FL64.exe"), (20, 1, "FL64.exe")]) is None


def test_inert_off_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    wpl = win_process_loopback
    assert wpl.windows_build_number() == 0
    assert wpl.process_loopback_available() is False
    assert wpl.find_fl_pid_windows() is None
    with pytest.raises(RuntimeError, match="only available on Windows"):
        wpl.capture_windows_process_loopback(1.0, tmp_path / "x.wav")
    assert not (tmp_path / "x.wav").exists()


def test_capture_rejects_bad_arguments(tmp_path):
    wpl = win_process_loopback
    with pytest.raises(ValueError):
        wpl.capture_windows_process_loopback(float("nan"), tmp_path / "x.wav")
    with pytest.raises(ValueError):
        wpl.capture_windows_process_loopback(1.0, tmp_path / "x.mp3")
    with pytest.raises(ValueError):
        wpl.capture_windows_process_loopback(1.0, tmp_path / "x.wav", sample_rate=100)


class _FakeCom:
    def __init__(self, monkeypatch, *, fail_pump: bool = False, fail_first_rate: bool = False):
        self.released: list[int | None] = []
        self.stopped = 0
        self.initialized: list[int] = []
        self.activations = 0
        wpl = win_process_loopback
        monkeypatch.setattr(wpl, "process_loopback_available", lambda: True)
        monkeypatch.setattr(wpl, "find_fl_pid_windows", lambda: 777)
        monkeypatch.setattr(wpl, "_com_init", lambda: False)

        def activate(pid, timeout_ms=0):
            assert pid == 777
            self.activations += 1
            return 1000 + self.activations

        def initialize(client, rate):
            self.initialized.append(rate)
            if fail_first_rate and rate == 48000:
                raise OSError("unsupported format")

        def pump(cap, seconds, rate):
            if fail_pump:
                raise KeyboardInterrupt
            frames = int(round(seconds * rate))
            raw = struct.pack("<ff", 0.25, -0.25) * frames
            return raw, frames, 3

        monkeypatch.setattr(wpl, "_activate_process_loopback_client", activate)
        monkeypatch.setattr(wpl, "_initialize_client", initialize)
        monkeypatch.setattr(wpl, "_get_capture_client", lambda client: 2000)
        monkeypatch.setattr(wpl, "_start_client", lambda client: None)
        monkeypatch.setattr(wpl, "_stop_client", lambda client: setattr(self, "stopped", self.stopped + 1))
        monkeypatch.setattr(wpl, "_pump_capture", pump)
        monkeypatch.setattr(wpl, "_release", lambda ptr: self.released.append(ptr))


def test_mocked_capture_writes_float_wav_and_releases(monkeypatch, tmp_path):
    fake = _FakeCom(monkeypatch)
    out = tmp_path / "fl_only.wav"
    res = win_process_loopback.capture_windows_process_loopback(0.5, out)
    assert res["ok"] and res["backend"] == "wasapi_process_loopback"
    assert res["isolated_pid"] == 777
    assert res["sample_rate"] == 48000 and res["channels"] == 2
    assert res["captured_frames"] == 24000 and res["seconds"] == 0.5
    assert res["silent_capture"] is False
    assert res["path"] == str(out.resolve())
    with out.open("rb") as fh:
        header = fh.read(36)
    assert header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    assert struct.unpack_from("<HHI", header, 20) == (3, 2, 48000)
    assert set(fake.released) == {1001, 2000}
    assert list(tmp_path.iterdir()) == [out]  # no staged leftovers


def test_mocked_capture_falls_back_to_44k(monkeypatch, tmp_path):
    fake = _FakeCom(monkeypatch, fail_first_rate=True)
    res = win_process_loopback.capture_windows_process_loopback(0.2, tmp_path / "a.wav", pid=777)
    assert fake.initialized == [48000, 44100]
    assert res["sample_rate"] == 44100
    assert 1001 in fake.released  # the failed client was released
    header = (tmp_path / "a.wav").read_bytes()[:36]
    assert struct.unpack_from("<HHI", header, 20) == (3, 2, 44100)


def test_mocked_capture_cleans_up_on_base_exception(monkeypatch, tmp_path):
    fake = _FakeCom(monkeypatch, fail_pump=True)
    out = tmp_path / "x.wav"
    with pytest.raises(KeyboardInterrupt):
        win_process_loopback.capture_windows_process_loopback(0.2, out)
    assert fake.stopped == 1
    assert set(fake.released) == {1001, 2000}
    assert list(tmp_path.iterdir()) == []


def test_capture_refuses_when_fl_pid_is_unknown(monkeypatch, tmp_path):
    fake = _FakeCom(monkeypatch)
    monkeypatch.setattr(win_process_loopback, "find_fl_pid_windows", lambda: None)
    with pytest.raises(RuntimeError, match="FL Studio"):
        win_process_loopback.capture_windows_process_loopback(0.2, tmp_path / "x.wav")
    assert fake.activations == 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows COM callback object")
def test_completion_handler_query_interface_and_signal():
    import uuid

    h = win_process_loopback._CompletionHandler()
    try:
        ppv = ctypes.c_void_p()
        for iid, expected in (
            (win_process_loopback.IID_IUNKNOWN, 0),
            (win_process_loopback.IID_IAGILEOBJECT, 0),
            (win_process_loopback.IID_IACTIVATE_AUDIO_INTERFACE_COMPLETION_HANDLER, 0),
            ("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}", win_process_loopback.E_NOINTERFACE),
        ):
            guid = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(iid).bytes_le)
            hr = h._vtbl.QueryInterface(h.pointer, ctypes.addressof(guid), ctypes.byref(ppv))
            assert hr == expected
            assert (ppv.value == h.pointer) if expected == 0 else not ppv.value
        assert not h.wait(0)
        assert h._vtbl.ActivateCompleted(h.pointer, None) == 0
        assert h.wait(0) and h.completed
    finally:
        h.close()


# ---------------------------------------------------------------------------
# flp_transaction: live project path resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("MyBeat.flp - FL Studio 2026", "MyBeat.flp"),
        ("FL Studio 2026 - MyBeat.flp", "MyBeat.flp"),
        ("MyBeat.flp* - FL Studio 2026", "MyBeat.flp"),
        ("Dark - Trap.flp - FL Studio 2026", "Dark - Trap.flp"),
        ("Untitled - FL Studio 2026", None),
        ("Untitled.flp - FL Studio 2026", None),
        ("FL Studio 2026", None),
        ("", None),
        ("MyBeat - FL Studio 2026", None),
        # Only FL's own "FL Studio [version]" segment is dropped, never a project name.
        ("FL Studio Remix.flp - FL Studio 2026", "FL Studio Remix.flp"),
        ("FL Studio 21.2.3 - X.flp", "X.flp"),
        ("FL Studio Remix.flp* - FL Studio 2024", "FL Studio Remix.flp"),
        ("My FL Studio.flp - FL Studio", "My FL Studio.flp"),
    ],
)
def test_parse_fl_window_title(title, expected):
    assert flp_transaction.parse_fl_window_title(title) == expected


def test_resolve_skips_mru_entries_with_unusable_paths(tmp_path):
    proj = _make_project(tmp_path / "Beat.flp")
    bad = Path(str(tmp_path / "a\x00b" / "Beat.flp"))
    # A NUL byte makes Path.resolve()/stat() raise ValueError, not OSError.
    res = flp_transaction.resolve_live_project_path(
        window_title="Beat.flp - FL Studio 2026", recent_paths=[proj, bad])
    assert res["ok"] is True and Path(res["path"]) == proj.resolve()
    # As the newest entry it counts as missing (a structured refusal), never a crash.
    res = flp_transaction.resolve_live_project_path(
        window_title="Beat.flp - FL Studio 2026", recent_paths=[bad, proj])
    assert res["ok"] is False and res["reason"] == "recent_project_missing_on_disk"


def _make_project(path: Path, *, tempo: float = 120.0) -> Path:
    flp_builder.build_flp(
        path,
        tempo=tempo,
        title="Base",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        patterns=[{"index": 1, "name": "Drums",
                   "notes": [{"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25}]}],
        dry_run=False,
    )
    return path


def test_resolve_refuses_untitled(tmp_path):
    res = flp_transaction.resolve_live_project_path(window_title="Untitled - FL Studio 2026", recent_paths=[])
    assert res["ok"] is False and res["error"] == "unsaved_project"
    assert "Ctrl+S" in res["hint"]


def test_resolve_refuses_mru_mismatch(tmp_path):
    other = _make_project(tmp_path / "Other.flp")
    res = flp_transaction.resolve_live_project_path(
        window_title="MyBeat.flp - FL Studio 2026", recent_paths=[other]
    )
    assert res == {**res, "ok": False, "error": "unsaved_project", "reason": "not_in_recent_projects"}


def test_resolve_refuses_missing_file(tmp_path):
    res = flp_transaction.resolve_live_project_path(
        window_title="MyBeat.flp - FL Studio 2026", recent_paths=[tmp_path / "MyBeat.flp"]
    )
    assert res["error"] == "unsaved_project" and res["reason"] == "recent_project_missing_on_disk"


def test_resolve_refuses_mtime_skew(tmp_path):
    proj = _make_project(tmp_path / "MyBeat.flp")
    old = time.time() - 3600
    os.utime(proj, (old, old))
    res = flp_transaction.resolve_live_project_path(
        window_title="MyBeat.flp - FL Studio 2026", recent_paths=[proj], expected_save_ts=time.time()
    )
    assert res["error"] == "unsaved_project" and res["reason"] == "mtime_skew"


def test_resolve_clean_match_uses_newest_mru_entry(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    newest = _make_project(tmp_path / "a" / "MyBeat.flp")
    older = _make_project(tmp_path / "b" / "MyBeat.flp")
    hour_ago = time.time() - 3600
    os.utime(older, (hour_ago, hour_ago))
    title = ("mybeat.flp" if sys.platform in ("win32", "darwin") else "MyBeat.flp") + " - FL Studio 2026"
    res = flp_transaction.resolve_live_project_path(
        window_title=title, recent_paths=[newest, older], expected_save_ts=newest.stat().st_mtime + 2
    )
    assert res["ok"] is True
    assert Path(res["path"]) == newest.resolve()
    assert res["mru_rank"] == 0


def _same_named_projects(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    return _make_project(tmp_path / "a" / "MyBeat.flp"), _make_project(tmp_path / "b" / "MyBeat.flp")


def test_resolve_reports_ambiguous_same_named_projects(tmp_path):
    first, second = _same_named_projects(tmp_path)
    title = "MyBeat.flp - FL Studio 2026"
    res = flp_transaction.resolve_live_project_path(window_title=title, recent_paths=[first, second])
    assert res["ok"] is False and res["error"] == "ambiguous_project"
    assert res["candidates"] == [str(first.resolve()), str(second.resolve())]
    assert res["hint"] == "Multiple recent .flp files share this filename; pass project_path explicitly."
    assert res["project_name"] == "MyBeat.flp" and "path" not in res

    # Both files were saved around the expected time: the timestamp can't pick one either.
    now = time.time()
    os.utime(first, (now, now))
    os.utime(second, (now - 3, now - 3))
    res = flp_transaction.resolve_live_project_path(
        window_title=title, recent_paths=[first, second], expected_save_ts=now
    )
    assert res["error"] == "ambiguous_project" and len(res["candidates"]) == 2


def test_resolve_expected_save_ts_picks_one_of_several(tmp_path):
    first, second = _same_named_projects(tmp_path)
    now = time.time()
    os.utime(first, (now - 3600, now - 3600))
    os.utime(second, (now, now))
    res = flp_transaction.resolve_live_project_path(
        window_title="MyBeat.flp - FL Studio 2026", recent_paths=[first, second], expected_save_ts=now + 1
    )
    assert res["ok"] is True and Path(res["path"]) == second.resolve() and res["mru_rank"] == 1
    # No file near the timestamp: that is a skew, not an ambiguity.
    res = flp_transaction.resolve_live_project_path(
        window_title="MyBeat.flp - FL Studio 2026", recent_paths=[first, second], expected_save_ts=now - 1800
    )
    assert res["error"] == "unsaved_project" and res["reason"] == "mtime_skew"


def test_resolve_counts_one_file_listed_twice_once(tmp_path):
    proj = _make_project(tmp_path / "MyBeat.flp")
    listed = [proj, tmp_path / "." / "MyBeat.flp"]
    if sys.platform in ("win32", "darwin"):
        listed.append(tmp_path / "MYBEAT.FLP")
    res = flp_transaction.resolve_live_project_path(window_title="MyBeat.flp - FL Studio 2026", recent_paths=listed)
    assert res["ok"] is True and Path(res["path"]) == proj.resolve() and res["mru_rank"] == 0


def test_resolve_prefers_the_fl_version_named_in_the_title(tmp_path, monkeypatch):
    fl25, fl26 = _same_named_projects(tmp_path)
    entries = [(fl25, frozenset({2025})), (fl26, frozenset({2026}))]
    monkeypatch.setattr(flp_transaction, "_recent_mru_entries", lambda **kw: entries)

    res = flp_transaction.resolve_live_project_path(window_title="MyBeat.flp - FL Studio 2026")
    assert res["ok"] is True and Path(res["path"]) == fl26.resolve() and res["mru_rank"] == 1
    res = flp_transaction.resolve_live_project_path(window_title="FL Studio 25 - MyBeat.flp")
    assert res["ok"] is True and Path(res["path"]) == fl25.resolve() and res["mru_rank"] == 0
    # No list of that version names the project: every list counts again.
    res = flp_transaction.resolve_live_project_path(window_title="MyBeat.flp - FL Studio 2024")
    assert res["error"] == "ambiguous_project" and len(res["candidates"]) == 2
    # Two files in the title's own version stay ambiguous.
    entries[0] = (fl25, frozenset({2025, 2026}))
    res = flp_transaction.resolve_live_project_path(window_title="MyBeat.flp - FL Studio 2026")
    assert res["error"] == "ambiguous_project"
    assert res["candidates"] == [str(fl25.resolve()), str(fl26.resolve())]


def test_resolve_does_not_fall_back_to_an_older_file_when_the_newest_is_gone(tmp_path):
    (tmp_path / "b").mkdir()
    gone = tmp_path / "a" / "MyBeat.flp"
    older = _make_project(tmp_path / "b" / "MyBeat.flp")
    title = "MyBeat.flp - FL Studio 2026"
    res = flp_transaction.resolve_live_project_path(window_title=title, recent_paths=[gone, older])
    assert res["error"] == "unsaved_project" and res["reason"] == "recent_project_missing_on_disk"
    # A matching save time is the proof the older entry needs.
    res = flp_transaction.resolve_live_project_path(
        window_title=title, recent_paths=[gone, older], expected_save_ts=older.stat().st_mtime
    )
    assert res["ok"] is True and Path(res["path"]) == older.resolve() and res["mru_rank"] == 1
    with pytest.raises(ValueError, match="max_mtime_skew_sec"):
        flp_transaction.resolve_live_project_path(
            window_title=title, recent_paths=[older], expected_save_ts=1.0, max_mtime_skew_sec=-1
        )


def test_recent_mru_entries_keep_the_fl_versions_that_list_a_path(tmp_path):
    reg = tmp_path / "reg.xml"
    reg.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<XMLReg><Key Name="Key1"><Key Name="HKEY_CURRENT_USER"><Key Name="Software"><Key Name="Image-Line">
  <Key Name="FL Studio 25"><Key Name="MRU">
    <Value Name="0" Type="2">/Users/me/Old.flp</Value>
    <Value Name="1" Type="2">/Users/me/Beat.flp</Value>
  </Key></Key>
  <Key Name="FL Studio 26"><Key Name="MRU">
    <Value Name="0" Type="2">/Users/me/Beat.flp</Value>
  </Key></Key>
</Key></Key></Key></Key></XMLReg>
""",
        encoding="utf-8",
    )
    got = {p.as_posix(): sorted(ranks) for p, ranks in flp_transaction._recent_mru_entries(reg_xml=reg)}
    assert got == {"/Users/me/Beat.flp": [2025, 2026], "/Users/me/Old.flp": [2025]}
    assert flp_transaction._title_fl_rank("Beat.flp* - FL Studio 2026") == 2026
    assert flp_transaction._title_fl_rank("FL Studio 26 - Beat.flp") == 2026
    assert flp_transaction._title_fl_rank("Beat.flp") is None


def test_recent_flp_paths_reads_mac_reg_xml(tmp_path):
    reg = tmp_path / "reg.xml"
    reg.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<XMLReg><Key Name="Key1"><Key Name="HKEY_CURRENT_USER"><Key Name="Software"><Key Name="Image-Line">
  <Key Name="FL Studio 25"><Key Name="MRU">
    <Value Name="0" Type="2">/Users/me/Old.flp</Value>
    <Value Name="1" Type="2">/Users/me/Beat.flp</Value>
  </Key></Key>
  <Key Name="FL Studio 26"><Key Name="MRU List">
    <Value Name="1" Type="2">/Users/me/Second.flp</Value>
    <Value Name="0" Type="2">/Users/me/Beat.flp</Value>
    <Value Name="2" Type="2">/Users/me/notes.txt</Value>
  </Key></Key>
</Key></Key></Key></Key></XMLReg>
""",
        encoding="utf-8",
    )
    got = [p.as_posix() for p in flp_transaction.recent_flp_paths(reg_xml=reg)]
    assert got == ["/Users/me/Beat.flp", "/Users/me/Second.flp", "/Users/me/Old.flp"]


# ---------------------------------------------------------------------------
# flp_transaction: transaction lifecycle and version store
# ---------------------------------------------------------------------------


def test_queue_validation(tmp_path):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    with pytest.raises(ValueError, match="Unknown op"):
        mgr.queue(tx, "delete_everything")
    with pytest.raises(ValueError, match="tempo"):
        mgr.queue(tx, "set_tempo", tempo=5000)
    with pytest.raises(ValueError, match="unexpected field"):
        mgr.queue(tx, "set_tempo", tempo=120, bpm=120)
    with pytest.raises(ValueError, match="non-empty list"):
        mgr.queue(tx, "add_channels", channels=[])
    with pytest.raises(ValueError, match="index"):
        mgr.queue(tx, "add_patterns", patterns=[{"name": "x"}])
    with pytest.raises(ValueError, match="Nothing queued"):
        mgr.preview(tx)
    with pytest.raises(ValueError, match="Unknown or finished"):
        mgr.queue("nope", "set_tempo", tempo=120)
    with pytest.raises(ValueError, match="not found"):
        mgr.begin(tmp_path / "Missing.flp")


def test_full_lifecycle_preview_commit_diff_rollback(tmp_path):
    proj = _make_project(tmp_path / "Song.flp")
    original = proj.read_bytes()
    mgr = FlpTransactionManager()

    began = mgr.begin(proj, label="Arrange the intro")
    tx = began["tx_id"]
    assert began["base_sha256"] and began["base_mtime_ns"] > 0
    mgr.queue(tx, "set_tempo", tempo=140)
    mgr.queue(tx, "set_metadata", title="Night Drive", genre="Synthwave")
    mgr.queue(tx, "add_channels", channels=[{"name": "Bass", "kind": "sampler", "mixer_track": 2}])
    mgr.queue(tx, "add_patterns", patterns=[{"index": 2, "name": "Bassline", "notes": [
        {"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 0.5}]}])
    mgr.queue(tx, "add_placements", placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1}])
    mgr.queue(tx, "add_markers", markers=[{"name": "Intro", "bar": 1}])
    mgr.queue(tx, "set_track_names", track_names={1: "Drums"})
    assert not (tmp_path / ".flmcp").exists()  # queueing is disk-free

    pv = mgr.preview(tx)
    assert pv["ok"] and pv["base_changed_on_disk"] is False
    assert proj.read_bytes() == original  # preview never mutates the project
    assert not (tmp_path / ".flmcp").exists()
    assert pv["diff"]["metadata"]["tempo"]["after"] == 140.0
    assert pv["diff"]["metadata"]["title"]["after"] == "Night Drive"
    assert len(pv["diff"]["channels"]["added"]) == 1
    assert len(pv["diff"]["patterns"]["added"]) == 1
    assert pv["verified"]["clip_count"] == 1 and pv["verified"]["marker_count"] == 1

    reopened: list[str] = []
    res = mgr.commit(tx, check_changed_fn=lambda: False, reopen_fn=lambda p: reopened.append(p) or True)
    assert res["ok"], res
    assert res["version_id"] == "v0002" and res["parent_version_id"] == "v0001"
    # Requested, but nothing confirmed FL loaded it: never claim reloaded=True.
    assert res["reloaded"] is None and res["reload_requested"] is True
    assert "not confirmed" in res["reload_note"] and reopened == [str(proj.resolve())]
    assert "warnings" not in res and "recovered_pending" not in res
    assert Path(res["path"]) == proj.resolve()
    parsed = flp_parser.inspect_flp(proj)
    assert parsed["tempo"] == 140.0 and parsed["title"] == "Night Drive"
    assert len(parsed["channels"]) == 2
    assert Path(res["archive_path"]).read_bytes() == proj.read_bytes()
    assert res["diff"]["metadata"]["tempo"] == {"before": 120.0, "after": 140.0}
    with pytest.raises(ValueError, match="Unknown or finished"):
        mgr.commit(tx)

    store = flp_transaction.store_dir(proj)
    assert store.parent == tmp_path / ".flmcp" / "versions"
    assert store.name.startswith("Song_") and len(store.name) == len("Song_") + 12
    # Distinct filenames with identical sanitized stems must never share a version store.
    assert flp_transaction.store_dir(tmp_path / "My Beat.flp") != flp_transaction.store_dir(tmp_path / "My_Beat.flp")
    assert flp_transaction.store_dir(tmp_path / "東京.flp") != flp_transaction.store_dir(tmp_path / "大阪.flp")
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["head"] == "v0002"
    assert [v["kind"] for v in manifest["versions"]] == ["base", "commit"]
    assert (store / manifest["versions"][0]["file"]).read_bytes() == original

    listed = mgr.list_versions(proj)
    assert [v["id"] for v in listed["versions"]] == ["v0001", "v0002"]
    assert listed["head"] == "v0002" and listed["current_version_id"] == "v0002"
    assert listed["versions"][1]["ops"][0] == "set_tempo"

    d = mgr.diff_versions(proj, "v0001", 2)
    assert d["ok"] and d["version_a"] == "v0001" and d["version_b"] == "v0002"
    assert d["metadata"]["tempo"]["after"] == 140.0
    assert mgr.diff_versions(proj, "head", "current")["identical"] is True

    rb = mgr.rollback(proj, "v0001")
    assert rb["ok"] and rb["version_id"] == "v0001" and rb["previous_version_id"] == "v0002"
    assert rb["archived_current_as"] is None
    assert rb["reloaded"] is False and rb["reload_requested"] is False and "Reopen" in rb["reload_note"]
    assert proj.read_bytes() == original
    # Rolling back is itself reversible.
    rb2 = mgr.rollback(proj, rb["previous_version_id"])
    assert rb2["ok"] and flp_parser.inspect_flp(proj)["tempo"] == 140.0
    events = mgr.list_versions(proj)["events"]
    assert [e["type"] for e in events] == ["commit", "rollback", "rollback"]


def test_concurrent_disk_edit_aborts_commit_without_overwriting(tmp_path):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    # The user saves a different version from FL while the transaction is pending.
    _make_project(tmp_path / "user.flp", tempo=99)
    os.replace(tmp_path / "user.flp", proj)
    user_bytes = proj.read_bytes()

    res = mgr.commit(tx)
    assert res["ok"] is False and res["error"] == "concurrent_edit"
    assert res["reason"] == "project_changed_on_disk"
    assert proj.read_bytes() == user_bytes  # user work untouched
    assert not (tmp_path / ".flmcp").exists()
    with pytest.raises(ValueError, match="Unknown or finished"):
        mgr.preview(tx)


@pytest.mark.parametrize(
    "check",
    [lambda: True, lambda: {"ok": True, "changed": 1}, lambda: {"ok": False, "error": "bridge down"},
     lambda: (_ for _ in ()).throw(RuntimeError("timeout"))],
)
def test_fl_unsaved_changes_abort_commit(tmp_path, check):
    proj = _make_project(tmp_path / "Song.flp")
    original = proj.read_bytes()
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    res = mgr.commit(tx, check_changed_fn=check)
    assert res["ok"] is False and res["error"] == "concurrent_edit"
    assert proj.read_bytes() == original


def test_commit_without_inplace_update_writes_sibling(tmp_path):
    proj = _make_project(tmp_path / "Song.flp")
    original = proj.read_bytes()
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=101)
    res = mgr.commit(tx, allow_inplace_update=False, reopen_fn=lambda p: (_ for _ in ()).throw(OSError("nope")))
    assert res["ok"] and res["inplace"] is False
    out = Path(res["path"])
    assert out != proj and out.parent == proj.parent and out.name.startswith("Song (fLMCP v0002)")
    assert proj.read_bytes() == original
    assert flp_parser.inspect_flp(out)["tempo"] == 101.0
    assert res["reloaded"] is False and res["reload_requested"] is False and "nope" in res["reload_note"]
    assert mgr.list_versions(proj)["head"] == "v0001"
    manifest = json.loads((flp_transaction.store_dir(proj) / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["versions"][1]
    assert entry["output_path"] == str(out) and "pending" not in entry and "pending_output" not in entry


def test_external_save_is_archived_before_next_commit_and_rollback(tmp_path):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=130)
    assert mgr.commit(tx)["version_id"] == "v0002"

    # The user saves their own edit in FL; rolling back must not lose it.
    _make_project(tmp_path / "user.flp", tempo=111)
    os.replace(tmp_path / "user.flp", proj)
    user_bytes = proj.read_bytes()
    rb = mgr.rollback(proj, "v0001", check_changed_fn=lambda: False)
    assert rb["ok"] and rb["archived_current_as"] == "v0003"
    archived = flp_transaction.store_dir(proj) / mgr.list_versions(proj)["versions"][2]["file"]
    assert archived.read_bytes() == user_bytes
    assert mgr.rollback(proj, "v0003")["ok"]
    assert proj.read_bytes() == user_bytes


def test_rollback_refuses_unsaved_fl_changes_and_corrupt_archives(tmp_path):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=130)
    mgr.commit(tx)
    current = proj.read_bytes()
    res = mgr.rollback(proj, "v0001", check_changed_fn=lambda: True)
    assert res["error"] == "concurrent_edit" and proj.read_bytes() == current

    store = flp_transaction.store_dir(proj)
    v1 = store / mgr.list_versions(proj)["versions"][0]["file"]
    v1.write_bytes(v1.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="SHA-256"):
        mgr.rollback(proj, "v0001")
    assert proj.read_bytes() == current
    with pytest.raises(ValueError, match="Unknown version"):
        mgr.rollback(proj, "v0042")


def test_existing_pattern_index_is_rejected_not_dropped(tmp_path):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "add_patterns", patterns=[{"index": 1, "name": "Clash", "notes": []}])
    with pytest.raises(ValueError, match="already exists"):
        mgr.preview(tx)
    assert mgr.abort(tx)["discarded_ops"] == 1


# ---------------------------------------------------------------------------
# flp_transaction: archive self-healing and store hardening
# ---------------------------------------------------------------------------


def _committed_project(tmp_path: Path) -> tuple[Path, FlpTransactionManager, Path, dict]:
    """A project at v0002 (v0001 = base); returns it with the store and v0002's manifest entry."""
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=130)
    assert mgr.commit(tx)["version_id"] == "v0002"
    store = flp_transaction.store_dir(proj)
    return proj, mgr, store, mgr.list_versions(proj)["versions"][1]


@pytest.mark.parametrize("damage", ["delete", "corrupt"])
def test_commit_restores_a_lost_archive_of_the_pre_commit_state(tmp_path, damage, caplog):
    proj, mgr, store, head = _committed_project(tmp_path)
    pre_commit = proj.read_bytes()
    archived = store / head["file"]
    if damage == "delete":
        archived.unlink()
    else:
        archived.write_bytes(b"truncated")

    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    with caplog.at_level("WARNING", logger="fl_studio_mcp.flp_transaction"):
        res = mgr.commit(tx)
    assert res["ok"], res
    assert res["version_id"] == "v0003" and res["parent_version_id"] == "v0002"
    assert archived.read_bytes() == pre_commit  # the manifest entry is backed by its file again
    assert "missing or corrupt" in caplog.text
    assert res["diff"]["metadata"]["tempo"] == {"before": 130.0, "after": 150.0}
    assert [v["id"] for v in mgr.list_versions(proj)["versions"]] == ["v0001", "v0002", "v0003"]
    assert not list(store.glob("*.flmcp-tmp"))
    # The pre-commit state is restorable.
    assert mgr.rollback(proj, "v0002")["ok"] and proj.read_bytes() == pre_commit


@pytest.mark.parametrize("damage", ["delete", "corrupt"])
def test_rollback_restores_a_lost_archive_of_the_current_state(tmp_path, damage):
    proj, mgr, store, head = _committed_project(tmp_path)
    current = proj.read_bytes()
    archived = store / head["file"]
    if damage == "delete":
        archived.unlink()
    else:
        archived.write_bytes(current[:-1])

    rb = mgr.rollback(proj, "v0001")
    assert rb["ok"] and rb["previous_version_id"] == "v0002" and rb["archived_current_as"] is None
    assert archived.read_bytes() == current
    assert mgr.rollback(proj, "v0002")["ok"] and proj.read_bytes() == current


def test_unusable_archive_name_is_archived_again_inside_the_store(tmp_path):
    proj, mgr, store, _head = _committed_project(tmp_path)
    current = proj.read_bytes()
    mpath = store / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["versions"][1]["file"] = "../escaped.flp"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    res = mgr.commit(tx)
    assert res["ok"] and res["version_id"] == "v0004" and res["parent_version_id"] == "v0003"
    # The tampered entry stays refused by every reader; the state it named was archived again.
    with pytest.raises(ValueError, match="Invalid archived version filename"):
        mgr.list_versions(proj)
    versions = json.loads(mpath.read_text(encoding="utf-8"))["versions"]
    assert [v["id"] for v in versions] == ["v0001", "v0002", "v0003", "v0004"]
    assert (store / versions[2]["file"]).read_bytes() == current
    assert not (store.parent / "escaped.flp").exists()


_UNCONFIRMED = ("Asked FL Studio to reopen Song.flp, but FL has not confirmed the load yet. Check that FL "
                "shows this project before editing or saving in FL; otherwise reopen it via File > Recent files.")


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"ok": False, "error": "fl_already_running_windows", "hint": "Close FL Studio, then reopen."},
         (False, "Close FL Studio, then reopen.", False)),
        ({"ok": False, "error": "fl_already_running_windows", "note": "FL is busy"}, (False, "FL is busy", False)),
        ({"ok": False, "error": "fl_already_running_windows"}, (False, "fl_already_running_windows", False)),
        ({"ok": True, "note": "Sent.", "hint": "ignored"}, (None, f"Sent. {_UNCONFIRMED}", True)),
        ({"ok": True}, (None, _UNCONFIRMED, True)),
        ({"ok": True, "load_confirmed": None}, (None, _UNCONFIRMED, True)),
        ({"ok": True, "load_confirmed": True},
         (True, "Reloaded in FL Studio (confirmed by FL's OnProjectLoad).", True)),
        ({"ok": True, "load_confirmed": True, "note": "Loaded."}, (True, "Loaded.", True)),
        ({"ok": True, "load_confirmed": False, "hint": "FL failed to load it."},
         (False, "FL failed to load it.", True)),
        (True, (None, _UNCONFIRMED, True)),
        (None, (None, _UNCONFIRMED, True)),
    ],
)
def test_run_reopen_prefers_the_hint_of_a_failed_reload(tmp_path, result, expected):
    assert FlpTransactionManager._run_reopen(lambda p: result, tmp_path / "Song.flp") == expected


def test_run_reopen_without_a_helper_or_when_declined(tmp_path):
    reloaded, note, requested = FlpTransactionManager._run_reopen(None, tmp_path / "Song.flp")
    assert reloaded is False and requested is False and "File > Recent files" in note
    reloaded, note, requested = FlpTransactionManager._run_reopen(lambda p: False, tmp_path / "Song.flp")
    assert reloaded is False and requested is False and "declined" in note


def test_confirmed_reload_reaches_the_commit_result(tmp_path):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=101)
    res = mgr.commit(tx, check_changed_fn=lambda: False,
                     reopen_fn=lambda p: {"ok": True, "reload_requested": True, "load_confirmed": True})
    assert res["ok"] and res["reloaded"] is True and res["reload_requested"] is True


def test_failed_reload_hint_reaches_the_commit_result(tmp_path):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=101)
    res = mgr.commit(tx, check_changed_fn=lambda: False, reopen_fn=lambda p: {
        "ok": False, "error": "fl_already_running_windows", "hint": "Use File > Recent files in FL Studio."})
    assert res["ok"] and res["reloaded"] is False and res["reload_requested"] is False
    assert res["reload_note"] == "Use File > Recent files in FL Studio."


# ---------------------------------------------------------------------------
# flp_transaction: archive names, crash safety, post-commit diff
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [".lock", "manifest.json", "NUL", "CON.flp", "v0001.flp", "v0001_ABCDEF0123.flp", "v01_0123456789.flp",
     "v0001_0123456789.flp.flmcp-tmp", "v0001_0123456789a.flp", "sub/v0001_0123456789.flp", "", None, 5],
)
def test_safe_archived_path_accepts_only_version_archive_names(tmp_path, name):
    with pytest.raises(ValueError, match="Invalid archived version filename"):
        FlpTransactionManager._safe_archived_path(tmp_path, name)


def test_safe_archived_path_accepts_real_archive_names(tmp_path):
    for name in ("v0001_0123456789.flp", "v123456_abcdef0123.flp"):
        assert FlpTransactionManager._safe_archived_path(tmp_path, name) == (tmp_path / name).resolve()


@pytest.mark.parametrize("name", [".lock", "manifest.json", "CON.flp"])
def test_manifest_naming_store_files_is_refused(tmp_path, name):
    proj, mgr, store, _head = _committed_project(tmp_path)
    mpath = store / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["versions"][0]["file"] = name
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    current = proj.read_bytes()
    with pytest.raises(ValueError, match="Invalid archived version filename"):
        mgr.rollback(proj, "v0001")
    assert proj.read_bytes() == current and mpath.is_file()


def _crash_on_project_write(monkeypatch, proj: Path, *, after_write: bool) -> None:
    """Simulate the process dying while (or right after) the commit writes the project."""
    real_write = flp_transaction._atomic_write_bytes
    real_save = FlpTransactionManager._save_manifest

    def write(path, data):
        if Path(path) == proj.resolve() and not after_write:
            raise KeyboardInterrupt("killed mid-write")
        real_write(path, data)

    saves = []

    def save(root, manifest):
        saves.append(json.loads(json.dumps(manifest)))
        if after_write and len(saves) == 2:  # the finalizing save, after the project write
            raise KeyboardInterrupt("killed before finalize")
        real_save(root, manifest)

    monkeypatch.setattr(flp_transaction, "_atomic_write_bytes", write)
    monkeypatch.setattr(FlpTransactionManager, "_save_manifest", staticmethod(save))


def test_crash_before_the_project_write_leaves_a_settleable_pending_commit(tmp_path, monkeypatch):
    proj = _make_project(tmp_path / "Song.flp")
    original = proj.read_bytes()
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    with monkeypatch.context() as m:
        _crash_on_project_write(m, proj, after_write=False)
        with pytest.raises(KeyboardInterrupt):
            mgr.commit(tx, check_changed_fn=lambda: False)
    assert proj.read_bytes() == original

    store = flp_transaction.store_dir(proj)
    manifest = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["head"] == "v0001"   # the base is recorded and still the head
    assert (store / manifest["versions"][0]["file"]).read_bytes() == original
    assert manifest["versions"][1]["pending"] is True and (store / manifest["versions"][1]["file"]).is_file()

    fresh = FlpTransactionManager()   # a new server process
    listed = fresh.list_versions(proj)
    assert listed["head"] == "v0001" and listed["current_version_id"] == "v0001"
    assert [e["type"] for e in listed["recovered_pending"]] == ["commit_interrupted"]
    entry = listed["versions"][1]
    assert entry["applied"] is False and "pending" not in entry
    saved = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert not any(v.get("pending") for v in saved["versions"])
    assert "recovered_pending" not in fresh.list_versions(proj)   # settled once
    # The interrupted version is still archived and can be applied by rolling forward.
    assert fresh.rollback(proj, "v0002")["ok"] and flp_parser.inspect_flp(proj)["tempo"] == 150.0


def test_crash_after_the_project_write_is_finalized_on_recovery(tmp_path, monkeypatch):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    with monkeypatch.context() as m:
        _crash_on_project_write(m, proj, after_write=True)
        with pytest.raises(KeyboardInterrupt):
            mgr.commit(tx, check_changed_fn=lambda: False)
    assert flp_parser.inspect_flp(proj)["tempo"] == 150.0
    store = flp_transaction.store_dir(proj)
    stale = json.loads((store / "manifest.json").read_text(encoding="utf-8"))
    assert stale["head"] == "v0001" and stale["versions"][1]["pending"] is True

    fresh = FlpTransactionManager()
    rb = fresh.rollback(proj, "v0001", check_changed_fn=lambda: False)
    assert rb["ok"] and rb["previous_version_id"] == "v0002"
    assert [e["type"] for e in rb["recovered_pending"]] == ["commit_recovered"]
    assert rb["archived_current_as"] is None   # v0002 was recognized, not archived again
    listed = fresh.list_versions(proj)
    assert [v["id"] for v in listed["versions"]] == ["v0001", "v0002"]
    assert listed["versions"][1]["applied"] is True
    assert [e["type"] for e in listed["events"]] == ["commit_recovered", "rollback"]


def test_next_commit_settles_a_pending_entry_first(tmp_path, monkeypatch):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    with monkeypatch.context() as m:
        _crash_on_project_write(m, proj, after_write=False)
        with pytest.raises(KeyboardInterrupt):
            mgr.commit(tx, check_changed_fn=lambda: False)
    fresh = FlpTransactionManager()
    tx2 = fresh.begin(proj)["tx_id"]
    fresh.queue(tx2, "set_tempo", tempo=90)
    res = fresh.commit(tx2, check_changed_fn=lambda: False)
    assert res["ok"] and res["version_id"] == "v0003" and res["parent_version_id"] == "v0001"
    assert [e["type"] for e in res["recovered_pending"]] == ["commit_interrupted"]


def test_failed_project_write_marks_the_version_unapplied(tmp_path, monkeypatch):
    proj = _make_project(tmp_path / "Song.flp")
    original = proj.read_bytes()
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    real_write = flp_transaction._atomic_write_bytes

    def write(path, data):
        if Path(path) == proj.resolve():
            raise PermissionError("locked by another program")
        real_write(path, data)

    monkeypatch.setattr(flp_transaction, "_atomic_write_bytes", write)
    res = mgr.commit(tx, check_changed_fn=lambda: False)
    assert res["ok"] is False and res["error"] == "target_write_failed" and res["version_id"] == "v0002"
    assert proj.read_bytes() == original
    monkeypatch.undo()
    listed = mgr.list_versions(proj)
    assert listed["head"] == "v0001" and "recovered_pending" not in listed
    assert listed["versions"][1]["applied"] is False and "pending" not in listed["versions"][1]
    with pytest.raises(ValueError, match="Unknown or finished"):
        mgr.preview(tx)


def test_post_commit_diff_failure_does_not_fail_the_commit(tmp_path, monkeypatch):
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    def diff(a, b):
        raise RuntimeError("parser exploded")

    monkeypatch.setattr(flp_transaction.flp_writer, "diff_flp", diff)
    res = mgr.commit(tx, check_changed_fn=lambda: False)
    assert res["ok"] is True and res["version_id"] == "v0002"
    assert res["diff"]["ok"] is False and "parser exploded" in res["diff"]["error"]
    assert res["warnings"] == ["diff_failed: RuntimeError: parser exploded"]
    assert flp_parser.inspect_flp(proj)["tempo"] == 150.0
    with pytest.raises(ValueError, match="Unknown or finished"):   # the transaction is closed
        mgr.commit(tx)
    assert mgr.list_versions(proj)["head"] == "v0002"


# ---------------------------------------------------------------------------
# tools/project.py: FL's changed flag, memory read errors, annotations
# ---------------------------------------------------------------------------


class _StaleHeartbeatClient:
    """FL 2026 with no tick: the heartbeat is stale (is_connected False) but FL is open."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def is_connected(self) -> bool:
        return False

    def call(self, action, **params):
        self.calls.append(action)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def _patch_fl(monkeypatch, client, fl_running: int):
    from fl_studio_mcp import fl_render
    from fl_studio_mcp.tools import project as project_tools

    monkeypatch.setattr(project_tools, "get_client", lambda: client)
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: fl_running)
    return project_tools


def test_changed_flag_is_asked_even_when_the_heartbeat_is_stale(tmp_path, monkeypatch):
    client = _StaleHeartbeatClient({"ok": True, "changed": True})
    project_tools = _patch_fl(monkeypatch, client, fl_running=1)
    proj = _make_project(tmp_path / "Song.flp")
    original = proj.read_bytes()
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    res = mgr.commit(tx, check_changed_fn=project_tools._changed_flag_check())
    assert client.calls == ["project.changedFlag"]
    assert res["ok"] is False and res["error"] == "concurrent_edit" and res["reason"] == "fl_has_unsaved_changes"
    assert proj.read_bytes() == original


def test_unreachable_bridge_while_fl_runs_aborts_the_commit(tmp_path, monkeypatch):
    from fl_studio_mcp.bridge_client import UNAVAILABLE
    from fl_studio_mcp.protocol import RPCError

    client = _StaleHeartbeatClient(RPCError("project.changedFlag", UNAVAILABLE))
    project_tools = _patch_fl(monkeypatch, client, fl_running=1)
    with pytest.raises(RPCError):
        project_tools._changed_flag_check()()
    proj = _make_project(tmp_path / "Song.flp")
    original = proj.read_bytes()
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    res = mgr.commit(tx, check_changed_fn=project_tools._changed_flag_check())
    assert res["ok"] is False and res["error"] == "concurrent_edit"
    assert res["reason"].startswith("changed_flag_check_failed")
    assert proj.read_bytes() == original


def test_unreachable_bridge_while_fl_runs_aborts_a_rollback(tmp_path, monkeypatch):
    from fl_studio_mcp.bridge_client import UNAVAILABLE
    from fl_studio_mcp.protocol import RPCError

    proj, mgr, _store, _head = _committed_project(tmp_path)
    current = proj.read_bytes()
    client = _StaleHeartbeatClient(RPCError("project.changedFlag", UNAVAILABLE))
    project_tools = _patch_fl(monkeypatch, client, fl_running=1)
    rb = mgr.rollback(proj, "v0001", check_changed_fn=project_tools._changed_flag_check())
    assert rb["ok"] is False and rb["error"] == "concurrent_edit" and proj.read_bytes() == current


def test_unreachable_bridge_with_fl_closed_is_safe(tmp_path, monkeypatch):
    from fl_studio_mcp.bridge_client import UNAVAILABLE
    from fl_studio_mcp.protocol import RPCError

    client = _StaleHeartbeatClient(RPCError("project.changedFlag", UNAVAILABLE))
    project_tools = _patch_fl(monkeypatch, client, fl_running=0)
    assert project_tools._changed_flag_check()() is False
    proj = _make_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=150)
    assert mgr.commit(tx, check_changed_fn=project_tools._changed_flag_check())["ok"] is True


def test_changed_flag_check_other_failures(monkeypatch):
    from fl_studio_mcp.protocol import RPCError

    # A mid-call failure is not "unavailable": FL may be busy, so never assume it's safe.
    client = _StaleHeartbeatClient(RPCError("project.changedFlag", "timeout; execution status unknown"))
    project_tools = _patch_fl(monkeypatch, client, fl_running=0)
    with pytest.raises(RPCError):
        project_tools._changed_flag_check()()

    # A broken bridge folder only matters while FL runs.
    monkeypatch.setattr(project_tools, "get_client", lambda: (_ for _ in ()).throw(OSError("no folder")))
    assert project_tools._changed_flag_check()() is False
    _patch_fl(monkeypatch, client, fl_running=1)
    monkeypatch.setattr(project_tools, "get_client", lambda: (_ for _ in ()).throw(OSError("no folder")))
    with pytest.raises(RuntimeError, match="bridge can't be used"):
        project_tools._changed_flag_check()()

    # Older bridges without project.changedFlag fall back to project.metadata.
    class OldBridge(_StaleHeartbeatClient):
        def call(self, action, **params):
            self.calls.append(action)
            if action == "project.changedFlag":
                raise RPCError(action, "Unknown action: project.changedFlag")
            return {"ok": True, "has_unsaved_changes": True}

    old = OldBridge(None)
    _patch_fl(monkeypatch, old, fl_running=1)
    assert project_tools._changed_flag_check()() == {"changed": True}
    assert old.calls == ["project.changedFlag", "project.metadata"]


def _call_project_tool(monkeypatch, name, args):
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp.server import build_app

    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def go():
        async with Client(build_app()) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            return tools, (await client.call_tool(name, args)) if args is not None else None

    return run(go)


def test_memory_update_refuses_to_overwrite_an_unreadable_memory(tmp_path, monkeypatch):
    from fl_studio_mcp import project_memory

    proj = _make_project(tmp_path / "Song.flp")
    saved = []
    monkeypatch.setattr(project_memory, "load_memory",
                        lambda flp_path=None, project_name=None: {"_read_error": "PermissionError: locked"})
    monkeypatch.setattr(project_memory, "save_memory", lambda *a, **kw: saved.append((a, kw)))
    _tools, res = _call_project_tool(monkeypatch, "project_memory_update",
                                     {"flp_path": str(proj), "preferences": {"genre": "House"}})
    out = res.structured_content
    assert out["ok"] is False and out["error"] == "memory_read_failed"
    assert out["detail"] == "PermissionError: locked" and out["path"] and "Retry" in out["hint"]
    assert saved == []


def test_flp_automation_tool_is_annotated_destructive(monkeypatch):
    tools, _ = _call_project_tool(monkeypatch, "project_flp_add_automation", None)
    ann = tools["project_flp_add_automation"].annotations
    assert ann.destructive_hint is True and ann.read_only_hint is False
    assert tools["project_flp_add_automation"].title == "Add FLP Automation Clip"


def _flaky_lock_open(monkeypatch, failures: int) -> list[str]:
    """Make the next `failures` creations of a `.lock` file answer "access denied"."""
    real_open = os.open
    denied: list[str] = []

    def fake_open(path, flags, *args, **kwargs):
        if str(path).endswith(".lock") and len(denied) < failures:
            denied.append(str(path))
            raise PermissionError(13, "Access is denied", str(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", fake_open)
    return denied


@pytest.mark.skipif(os.name != "nt", reason="delete-pending lock files are a Windows behaviour")
def test_store_lock_retries_while_the_lock_is_delete_pending(tmp_path, monkeypatch):
    mgr = FlpTransactionManager(lock_timeout_sec=5.0)
    root = tmp_path / "store"
    denied = _flaky_lock_open(monkeypatch, 3)
    with mgr._store_lock(root):
        assert (root / ".lock").is_file()
    assert len(denied) == 3 and not (root / ".lock").exists()

    # A lock that never frees still times out instead of spinning.
    _flaky_lock_open(monkeypatch, 10**9)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="locked by another process"):
        with FlpTransactionManager(lock_timeout_sec=0.2)._store_lock(root):
            pass
    assert time.monotonic() - started < 3.0


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission errors are real failures")
def test_store_lock_surfaces_posix_permission_errors(tmp_path, monkeypatch):
    denied = _flaky_lock_open(monkeypatch, 10**9)
    with pytest.raises(PermissionError):
        with FlpTransactionManager(lock_timeout_sec=5.0)._store_lock(tmp_path / "store"):
            pass
    assert len(denied) == 1  # no retry loop


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_atomic_write_keeps_the_mode_of_a_replaced_file(tmp_path):
    target = tmp_path / "Song.flp"
    target.write_bytes(b"old")
    os.chmod(target, 0o640)
    flp_transaction._atomic_write_bytes(target, b"new")
    assert target.read_bytes() == b"new" and (target.stat().st_mode & 0o777) == 0o640
    fresh = tmp_path / "Fresh.flp"
    flp_transaction._atomic_write_bytes(fresh, b"x")
    assert fresh.read_bytes() == b"x"


def test_atomic_write_replaces_and_leaves_no_temp_files(tmp_path):
    target = tmp_path / "Song.flp"
    target.write_bytes(b"old")
    flp_transaction._atomic_write_bytes(target, b"new")
    assert target.read_bytes() == b"new" and list(tmp_path.iterdir()) == [target]


# ---------------------------------------------------------------------------
# win_process_loopback: COM handler lifetime and activation timeouts
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "win32", reason="Windows COM callback object")
def test_handler_finalized_from_com_release_keeps_its_vtable(monkeypatch):
    wpl = win_process_loopback
    released: list[int | None] = []
    monkeypatch.setattr(wpl, "_release", released.append)
    h = wpl._CompletionHandler()
    payload = object()
    h.pin_for_com(payload)
    assert h._vtbl.AddRef(h.pointer) == 2  # COM takes its reference
    h.finish_python(defer_op_ptr=0x1234)   # Python is done first (activation timed out)
    assert h in wpl._ACTIVE_HANDLERS and h.event and h._pinned_payload is payload
    assert released == []

    vtbl, obj = h._vtbl, h._obj
    assert vtbl.Release(h.pointer) == 0    # COM's last Release finalizes from inside the thunk
    # The thunk that just ran must still exist: only the cyclic GC may free it, later.
    assert h._vtbl is vtbl and h._obj is obj
    assert h.event is None and h._pinned_payload is None and h._deferred_op_ptr == 0
    assert released == [0x1234]
    assert h not in wpl._ACTIVE_HANDLERS
    assert vtbl.AddRef(h.pointer) == 1     # and it is still callable
    h.finish_python()                      # idempotent


@pytest.mark.skipif(sys.platform != "win32", reason="Windows COM callback object")
def test_handler_finalized_from_python_drops_its_vtable():
    wpl = win_process_loopback
    h = wpl._CompletionHandler()
    h.pin_for_com(object())
    assert h._vtbl.AddRef(h.pointer) == 2
    assert h._vtbl.Release(h.pointer) == 1  # COM lets go first; Python still owns the handler
    assert h in wpl._ACTIVE_HANDLERS and h._vtbl is not None and h.event
    h.finish_python()                       # no thunk is running: the cycle is broken at once
    assert h._vtbl is None and h._obj is None
    assert h.event is None and h._pinned_payload is None
    assert h not in wpl._ACTIVE_HANDLERS


def _count_co_uninitialize(monkeypatch) -> list[int]:
    wpl = win_process_loopback
    calls: list[int] = []
    monkeypatch.setattr(wpl, "_com_init", lambda: True)
    monkeypatch.setattr(wpl, "_co_uninitialize", lambda: calls.append(1))
    monkeypatch.setattr(wpl, "_COM_TLS", wpl.threading.local())
    monkeypatch.setattr(wpl, "_ACTIVE_HANDLERS", set())
    return calls


def test_activation_timeout_defers_co_uninitialize(monkeypatch, tmp_path, caplog):
    wpl = win_process_loopback
    fake = _FakeCom(monkeypatch)
    uninit = _count_co_uninitialize(monkeypatch)
    real_activate = wpl._activate_process_loopback_client

    def timed_out(pid, timeout_ms=0):
        wpl._ACTIVE_HANDLERS.add("in-flight handler")  # COM still holds the completion handler
        raise wpl._ActivationTimeout("Process loopback activation did not complete within 5000 ms")

    monkeypatch.setattr(wpl, "_activate_process_loopback_client", timed_out)
    with caplog.at_level("WARNING", logger="fl_studio_mcp.win_process_loopback"):
        with pytest.raises(TimeoutError, match="did not complete"):
            wpl.capture_windows_process_loopback(0.2, tmp_path / "x.wav")
    assert uninit == []  # the apartment outlives the in-flight activation
    assert wpl._COM_TLS.owed_uninit == 1 and "keeping COM initialized" in caplog.text
    assert list(tmp_path.iterdir()) == []

    # While COM holds the handler, a later capture only balances its own CoInitializeEx.
    monkeypatch.setattr(wpl, "_activate_process_loopback_client", real_activate)
    assert wpl.capture_windows_process_loopback(0.2, tmp_path / "a.wav")["ok"]
    assert len(uninit) == 1 and wpl._COM_TLS.owed_uninit == 1

    # Once COM released the handler, the next capture pays the debt too.
    wpl._ACTIVE_HANDLERS.clear()
    assert wpl.capture_windows_process_loopback(0.2, tmp_path / "b.wav")["ok"]
    assert len(uninit) == 3 and wpl._COM_TLS.owed_uninit == 0
    assert wpl._settle_deferred_uninit() == 0
    assert fake.activations == 2


def test_other_capture_failures_uninitialize_com_at_once(monkeypatch, tmp_path):
    wpl = win_process_loopback
    _FakeCom(monkeypatch)
    uninit = _count_co_uninitialize(monkeypatch)

    def failed(pid, timeout_ms=0):
        raise OSError("activation failed")

    monkeypatch.setattr(wpl, "_activate_process_loopback_client", failed)
    with pytest.raises(OSError, match="activation failed"):
        wpl.capture_windows_process_loopback(0.2, tmp_path / "x.wav")
    assert len(uninit) == 1 and getattr(wpl._COM_TLS, "owed_uninit", 0) == 0


def test_activation_timeout_is_a_timeout_error():
    assert issubclass(win_process_loopback._ActivationTimeout, TimeoutError)
    assert issubclass(win_process_loopback._ActivationTimeout, OSError)  # `auto` falls back on it


# ---------------------------------------------------------------------------
# flp_transaction: surgical edits, automation targets and routing
# ---------------------------------------------------------------------------


def _arranged_project(path: Path) -> Path:
    flp_builder.build_flp(
        path,
        channels=[{"name": "Kick", "kind": "sampler"}, {"name": "Bass", "kind": "sampler"}],
        patterns=[
            {"index": 1, "name": "Drums", "notes": [{"channel": 0, "midi": 36, "start_bar": 0, "length_bars": 0.25}]},
            {"index": 2, "name": "Bass", "notes": [
                {"channel": 1, "midi": 40, "start_bar": 0, "length_bars": 0.5, "fine_pitch": 130}]},
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1},
                    {"pattern": 2, "track": 2, "start_bar": 1, "length_bars": 1},
                    {"pattern": 1, "track": 1, "start_bar": 2, "length_bars": 1}],
        markers=[{"name": "Intro", "bar": 1}],
        dry_run=False,
    )
    return path


def test_surgical_ops_are_supported():
    for op in ("move_clips", "delete_clips", "duplicate_section", "replace_pattern_notes", "transpose_pattern"):
        assert op in flp_transaction.SUPPORTED_OPS
    assert "target" in flp_transaction.SUPPORTED_OPS["add_automation_clip"]
    assert "set_mixer_routing" in flp_transaction.SUPPORTED_OPS


def test_all_surgical_ops_preview_and_commit(tmp_path):
    proj = _arranged_project(tmp_path / "Song.flp")
    original = proj.read_bytes()
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=128)
    mgr.queue(tx, "transpose_pattern", pattern=2, semitones=12)
    mgr.queue(tx, "replace_pattern_notes", pattern=1, name="Drums B",
              notes=[{"channel": 0, "midi": 38, "start_bar": 0, "length_bars": 0.5, "release": 90}])
    mgr.queue(tx, "move_clips", pattern=2, delta_bars=1)
    mgr.queue(tx, "duplicate_section", start_bar=1, end_bar=3, dest_bar=5, repeats=2)
    mgr.queue(tx, "delete_clips", clip_indices=[0])

    pv = mgr.preview(tx)
    assert proj.read_bytes() == original
    assert [e["op"] for e in pv["edits"]] == ["transpose_pattern", "replace_pattern_notes", "move_clips",
                                              "duplicate_section", "delete_clips"]
    assert pv["verified"]["tempo"] == 128.0 and pv["verified"]["clip_count"] == 8
    assert pv["verified"]["marker_count"] == 3
    diff = pv["diff"]
    assert diff["identical"] is False and diff["unclassified_binary_changes"] is False
    assert {p["index"] for p in diff["pattern_notes"]} == {1, 2}

    res = mgr.commit(tx, check_changed_fn=lambda: False)
    assert res["ok"] and res["verified"]["clip_count"] == 8
    pats = {p["index"]: p for p in flp_parser.inspect_flp(proj)["patterns"]}
    assert pats[1]["name"] == "Drums B" and [n["midi"] for n in pats[1]["notes"]] == [38]
    assert [n["midi"] for n in pats[2]["notes"]] == [52]
    assert mgr.diff_versions(proj, "head", "current")["identical"] is True


def test_surgical_only_transaction_skips_the_builder(tmp_path, monkeypatch):
    proj = _arranged_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    mgr.queue(tx, "transpose_pattern", pattern=1, semitones=-1)

    def boom(*_a, **_k):
        raise AssertionError("build_flp must not run for surgical-only transactions")

    monkeypatch.setattr(flp_transaction.flp_builder, "build_flp", boom)
    pv = mgr.preview(tx)
    assert pv["bytes"] == len(proj.read_bytes())
    (pat,) = pv["diff"]["pattern_notes"]
    assert pat["changed"][0]["changes"]["midi"] == {"before": 36, "after": 35}
    assert mgr.commit(tx, check_changed_fn=lambda: False)["ok"]


def test_surgical_op_failures_are_reported_per_op(tmp_path):
    proj = _arranged_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    with pytest.raises(ValueError, match="non-zero"):
        mgr.queue(tx, "transpose_pattern", pattern=1, semitones=0)
    with pytest.raises(ValueError, match="filter"):
        mgr.queue(tx, "move_clips", delta_bars=1)
    with pytest.raises(ValueError, match="unexpected"):
        mgr.queue(tx, "delete_clips", pattern=1, bogus=True)
    mgr.queue(tx, "transpose_pattern", pattern=9, semitones=1)
    with pytest.raises(ValueError, match=r"op #1 \(transpose_pattern\)"):
        mgr.preview(tx)


def test_automation_target_and_routing_need_their_backends(tmp_path, monkeypatch):
    proj = _arranged_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj)["tx_id"]
    points = [{"position_beats": 0, "value": 0.5}]
    with pytest.raises(ValueError, match="'target' must be"):
        mgr.queue(tx, "add_automation_clip", points=points, target="cutoff")
    monkeypatch.setattr(flp_builder, "automation_target_supported", lambda: False)
    with pytest.raises(ValueError, match="not available"):
        mgr.queue(tx, "add_automation_clip", points=points, target={"channel": 0, "param": 1})
    mgr.queue(tx, "add_automation_clip", points=points)  # still works without a target

    with pytest.raises(ValueError, match="itself"):
        mgr.queue(tx, "set_mixer_routing", mixer_track=1, routes=[{"to": 1}])
    with pytest.raises(ValueError, match="level"):
        mgr.queue(tx, "set_mixer_routing", mixer_track=1, routes=[{"to": 0, "level": 2}])
    monkeypatch.setattr(flp_transaction, "_routing_backend", lambda: None)
    with pytest.raises(ValueError, match="not available"):
        mgr.queue(tx, "set_mixer_routing", mixer_track=1, routes=[{"to": 0}])

    calls = []

    def fake_routing(data, *, mixer_track, routes, replace):
        calls.append((mixer_track, routes, replace))
        return data, {"op": "set_mixer_routing"}

    monkeypatch.setattr(flp_transaction, "_routing_backend", lambda: fake_routing)
    mgr.queue(tx, "set_mixer_routing", mixer_track=1, routes=[{"to": 0, "level": 0.5}], replace=True)
    pv = mgr.preview(tx)
    assert calls == [(1, [{"to": 0, "level": 0.5}], True)]
    assert pv["edits"][-1]["op"] == "set_mixer_routing"


# ---------------------------------------------------------------------------
# R1-H5, R1-H7, R1-M9, R1-M11: binary persistence, path_guard, deferral, warnings
# ---------------------------------------------------------------------------


def test_binary_patch_graft_ops_persist_and_roundtrip_without_breaking_transactions_json(tmp_path):
    from fl_studio_mcp import patch_mine

    state_root = tmp_path / "state"
    proj_a = _make_project(tmp_path / "A.flp", tempo=120.0)
    proj_b = _make_project(tmp_path / "B.flp", tempo=125.0)
    ev212 = bytes(range(52))
    ev213 = b"\xDE\xAD\xBE\xEF" * 16
    slot_ev213 = b"\x01\x02\x03\x04" * 12
    ev225 = struct.pack("<III", 0, ((0x7000 + (0 << 6) + 0) << 16) | 3, 777)

    mgr1 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    tx_a = mgr1.begin(proj_a, label="Binary grafts")["tx_id"]
    tx_b = mgr1.begin(proj_b, label="Sibling tx")["tx_id"]

    # Queue raw-bytes patch_graft across graft_channel, graft_mixer_chain, and add_channels!
    mgr1.queue(tx_a, "graft_channel", name="BinLead", mixer_track=2, patch_graft={
        "ok": True, "plugin": "Sytrus", "ev212": ev212, "ev213": ev213,
    })
    mgr1.queue(tx_a, "graft_mixer_chain", mixer_track=2, patch_graft={
        "ok": True,
        "slots": [{"slot": 0, "plugin": "Fruity Parametric EQ 2", "ev212": ev212, "ev213": slot_ev213}],
        "ev225_raw": ev225,
    })
    mgr1.queue(tx_b, "set_tempo", tempo=138.0)

    # transactions.json must contain BOTH transactions (no silent TypeError freeze!).
    tx_json = state_root / "transactions.json"
    assert tx_json.is_file()
    doc = json.loads(tx_json.read_text(encoding="utf-8"))
    assert {r["tx_id"] for r in doc["data"]["transactions"]} == {tx_a, tx_b}

    # Reload into fresh manager: exact bytes are restored, preview and commit both succeed!
    mgr2 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert {t["tx_id"] for t in mgr2.pending()} == {tx_a, tx_b}
    rehydrated_ops = mgr2._txs[tx_a].ops
    assert rehydrated_ops[0]["payload"]["patch_graft"]["ev212"] == ev212
    assert rehydrated_ops[0]["payload"]["patch_graft"]["ev213"] == ev213
    assert rehydrated_ops[1]["payload"]["patch_graft"]["ev225_raw"] == ev225
    assert rehydrated_ops[1]["payload"]["patch_graft"]["slots"][0]["ev213"] == slot_ev213

    pv = mgr2.preview(tx_a)
    assert pv["ok"] is True
    committed = mgr2.commit(tx_a, check_changed_fn=lambda: False)
    assert committed["ok"] is True
    assert patch_mine.extract_channel_graft(proj_a, channel_index=1)["ev213"] == ev213
    assert mgr2.commit(tx_b, check_changed_fn=lambda: False)["ok"] is True


def test_rehydration_enforces_path_guard_defers_blocked_rows_and_rejects_bad_macros(tmp_path, monkeypatch):
    from fl_studio_mcp import path_guard

    state_root = tmp_path / "state"
    dir_a = tmp_path / "studio_a"
    dir_b = tmp_path / "studio_b"
    dir_a.mkdir()
    dir_b.mkdir()
    proj_a = _make_project(dir_a / "A.flp", tempo=120.0)
    proj_b = _make_project(dir_b / "B.flp", tempo=120.0)
    proj_macro_ok = _make_project(dir_a / "MacroOk.flp", tempo=120.0)
    proj_macro_bad = _make_project(dir_a / "MacroBad.flp", tempo=120.0)
    proj_op_blocked = _make_project(dir_a / "OpBlocked.flp", tempo=120.0)

    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    mgr1 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    tx_a = mgr1.begin(proj_a, label="In A")["tx_id"]
    mgr1.queue(tx_a, "set_tempo", tempo=130.0)
    tx_b = mgr1.begin(proj_b, label="In B")["tx_id"]
    mgr1.queue(tx_b, "set_tempo", tempo=132.0)
    tx_macro_ok = mgr1.begin(proj_macro_ok, label="Valid macro")["tx_id"]
    mgr1.queue(tx_macro_ok, "add_channels", channels=[
        {"name": "FactoryKick", "kind": "sampler", "sample_path": r"%FLStudioFactoryData%\Patches\Packs\Kick.wav"},
    ])
    tx_macro_bad = mgr1.begin(proj_macro_bad, label="Bad macro")["tx_id"]
    mgr1.queue(tx_macro_bad, "add_channels", channels=[
        {"name": "EscapeKick", "kind": "sampler", "sample_path": r"%FLStudioFactoryData%\..\..\secret.wav"},
    ])
    tx_op_blocked = mgr1.begin(proj_op_blocked, label="Op path in B")["tx_id"]
    mgr1.queue(tx_op_blocked, "add_channels", channels=[
        {"name": "SampleInB", "kind": "sampler", "sample_path": str(dir_b / "kick.wav")},
    ])

    # Narrow FLMCP_ALLOWED_DIRS to dir_a only!
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(dir_a))
    mgr2 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    active_ids = {t["tx_id"] for t in mgr2.pending()}
    assert active_ids == {tx_a, tx_macro_ok}
    # Blocked tx_b and tx_op_blocked are NOT loaded, while bad macro was permanently dropped.
    assert tx_b not in active_ids and tx_op_blocked not in active_ids and tx_macro_bad not in active_ids

    # Mutating active tx_a must preserve deferred rows (tx_b, tx_op_blocked) in transactions.json!
    mgr2.queue(tx_a, "set_metadata", title="Still preserves deferred")
    persisted_ids = {
        r["tx_id"]
        for r in json.loads((state_root / "transactions.json").read_text(encoding="utf-8"))["data"]["transactions"]
    }
    assert {tx_a, tx_macro_ok, tx_b, tx_op_blocked} == persisted_ids
    assert tx_macro_bad not in persisted_ids

    # Widen FLMCP_ALLOWED_DIRS back to tmp_path -> deferred tx_b & tx_op_blocked restore cleanly!
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(tmp_path))
    mgr3 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert {t["tx_id"] for t in mgr3.pending()} == {tx_a, tx_macro_ok, tx_b, tx_op_blocked}
    assert mgr3.commit(tx_b, check_changed_fn=lambda: False)["ok"] is True


@pytest.mark.parametrize(
    "bad_macro",
    [
        r"%FLStudioFactoryData%\..\..\etc\passwd",
        r"%Data%\foo:stream",
        r"%Data%\\server\share\x.wav",
        "%FLStudioUserData%\x00evil.wav",
        "%Data%\nevil.wav",
        r"%FLStudioEvil\..\bad.wav",
    ],
)
def test_rehydration_rejects_malformed_fl_macros(tmp_path, bad_macro):
    state_root = tmp_path / "state"
    proj = _make_project(tmp_path / "Song.flp", tempo=120.0)
    mgr1 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    tx = mgr1.begin(proj)["tx_id"]
    mgr1.queue(tx, "add_channels", channels=[{"name": "S", "kind": "sampler", "sample_path": bad_macro}])

    mgr2 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert mgr2.pending() == []
    persisted = json.loads((state_root / "transactions.json").read_text(encoding="utf-8"))["data"]["transactions"]
    assert persisted == []


def test_transient_flp_read_oserror_defers_pending_tx_while_permanent_failures_drop(tmp_path, monkeypatch):
    state_root = tmp_path / "state"
    proj_locked = _make_project(tmp_path / "Locked.flp", tempo=120.0)
    proj_deleted = _make_project(tmp_path / "Deleted.flp", tempo=120.0)
    proj_stale = _make_project(tmp_path / "Stale.flp", tempo=120.0)
    proj_ok = _make_project(tmp_path / "Ok.flp", tempo=120.0)

    mgr1 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    tx_locked = mgr1.begin(proj_locked, label="Locked by FL")["tx_id"]
    mgr1.queue(tx_locked, "set_tempo", tempo=144.0)
    tx_deleted = mgr1.begin(proj_deleted, label="Deleted")["tx_id"]
    tx_stale = mgr1.begin(proj_stale, label="Stale")["tx_id"]
    tx_ok = mgr1.begin(proj_ok, label="Healthy")["tx_id"]

    # Delete proj_deleted and mutate proj_stale.
    proj_deleted.unlink()
    _make_project(tmp_path / "tmp_stale.flp", tempo=95.0)
    os.replace(tmp_path / "tmp_stale.flp", proj_stale)

    # Simulate FL holding an exclusive lock on proj_locked.
    locked = {"on": True}
    real_read_bytes = Path.read_bytes

    def flaky_read(self: Path) -> bytes:
        if self.resolve() == proj_locked.resolve() and locked["on"]:
            raise PermissionError("Locked by FL Studio")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", flaky_read)
    mgr2 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert [t["tx_id"] for t in mgr2.pending()] == [tx_ok]

    # Even after mutating tx_ok (which rewrites transactions.json), tx_locked MUST remain preserved!
    mgr2.queue(tx_ok, "set_tempo", tempo=128.0)
    persisted_ids = {
        r["tx_id"]
        for r in json.loads((state_root / "transactions.json").read_text(encoding="utf-8"))["data"]["transactions"]
    }
    assert persisted_ids == {tx_ok, tx_locked}
    assert tx_deleted not in persisted_ids and tx_stale not in persisted_ids

    # Once the lock clears, the next manager restores tx_locked cleanly!
    locked["on"] = False
    mgr3 = FlpTransactionManager(state_dir=state_root, persist_pending=True)
    assert {t["tx_id"] for t in mgr3.pending()} == {tx_ok, tx_locked}
    res = mgr3.commit(tx_locked, check_changed_fn=lambda: False)
    assert res["ok"] is True and flp_parser.inspect_flp(proj_locked)["tempo"] == 144.0


def test_transaction_preview_and_commit_surface_bare_generator_and_graft_warnings(tmp_path, monkeypatch):
    from fl_studio_mcp import factory_patches

    monkeypatch.setenv("FLMCP_FL_PRESET_DIR", "")
    factory_patches.clear_cache()

    proj = _arranged_project(tmp_path / "Song.flp")
    mgr = FlpTransactionManager()
    tx = mgr.begin(proj, label="Warn check")["tx_id"]

    # Interleave two additive runs with a surgical op to test cross-run accumulation & deduplication.
    mgr.queue(tx, "add_channels", channels=[{"name": "SilentLead", "kind": "generator", "plugin": "Serum"}])
    mgr.queue(tx, "transpose_pattern", pattern=1, semitones=2)
    mgr.queue(tx, "graft_channel", name="WarnGraft", patch_graft={
        "ok": True,
        "plugin": "Sytrus",
        "ev212": bytes(52),
        "ev213": b"\xAB" * 32,
        "warnings": ["Sample not found: missing.wav"],
    })
    mgr.queue(tx, "add_channels", channels=[{"name": "SilentLead", "kind": "generator", "plugin": "Serum"}])

    pv = mgr.preview(tx)
    assert pv["ok"] is True
    assert any("SilentLead" in w and "ev 213" in w for w in pv["warnings"])
    assert "Sample not found: missing.wav" in pv["warnings"]
    # Duplicate warning from identical second SilentLead should be deduplicated.
    assert len(pv["warnings"]) == len(set(pv["warnings"]))

    res = mgr.commit(tx, check_changed_fn=lambda: False)
    assert res["ok"] is True
    assert res["warnings"] == pv["warnings"]
