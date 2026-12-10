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
    ],
)
def test_parse_fl_window_title(title, expected):
    assert flp_transaction.parse_fl_window_title(title) == expected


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
    title = ("mybeat.flp" if sys.platform in ("win32", "darwin") else "MyBeat.flp") + " - FL Studio 2026"
    res = flp_transaction.resolve_live_project_path(
        window_title=title, recent_paths=[newest, older], expected_save_ts=newest.stat().st_mtime + 2
    )
    assert res["ok"] is True
    assert Path(res["path"]) == newest.resolve()
    assert res["mru_rank"] == 0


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
    assert res["reloaded"] is True and reopened == [str(proj.resolve())]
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
    assert rb["reloaded"] is False and "Reopen" in rb["reload_note"]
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
    assert res["reloaded"] is False and "nope" in res["reload_note"]
    assert mgr.list_versions(proj)["head"] == "v0001"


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
