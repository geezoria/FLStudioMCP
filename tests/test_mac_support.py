"""Unit tests for native macOS capabilities: CoreAudio Process Tap, reg.xml, AU/factory plugin DB, and CLI parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fl_studio_mcp import cli, fl_handoff, fl_render, fl_windows, live_audio, mac_audio_tap, mac_reg, plugin_database
from fl_studio_mcp import win_process_loopback as wpl

REAL_MAC_REG_XML = """<?xml version="1.0" encoding="UTF-8"?>
<XMLReg>
  <Key Name="Key1">
    <Key Name="HKEY_CURRENT_USER">
      <Key Name="Software">
        <Key Name="Image-Line">
          <Key Name="Shared">
            <Key Name="Paths">
              <Value Name="Shared data" Type="2">/Users/tester/Documents/Image-Line/</Value>
            </Key>
          </Key>
          <Key Name="FL Studio 26">
            <Key Name="General">
              <Value Name="Run counter" Type="2">2</Value>
            </Key>
            <Key Name="Devices">
              <Key Name="Audio output">
                <Value Name="Device name" Type="2">4Default audio device</Value>
                <Value Name="Sample rate" Type="2">44100</Value>
              </Key>
            </Key>
          </Key>
        </Key>
      </Key>
    </Key>
  </Key>
</XMLReg>
"""


def test_mac_reg_assigns_controller_creates_backup_and_is_idempotent(tmp_path, monkeypatch):
    reg_file = tmp_path / "reg.xml"
    reg_file.write_text(REAL_MAC_REG_XML, encoding="utf-8")
    monkeypatch.setenv("FLMCP_MAC_REG_XML", str(reg_file))

    assert mac_reg.fl_midi_inputs_mac() == []

    changed = mac_reg.enable_fl_controller_mac(port="fLMCP")
    assert changed == ["FL Studio 26/Devices/MIDI input/fLMCP"]

    backup = tmp_path / "reg.xml.flmcp.bak"
    assert backup.is_file()
    assert backup.read_text(encoding="utf-8") == REAL_MAC_REG_XML

    rows = mac_reg.fl_midi_inputs_mac()
    assert rows == [{
        "fl": "FL Studio 26",
        "port": "fLMCP",
        "Type": "-3",
        "ScriptFolder": "fLMCP Bridge",
        "Enabled": "1",
    }]

    # Preserves unrelated FL keys & Shared data intact.
    updated_text = reg_file.read_text(encoding="utf-8")
    assert "/Users/tester/Documents/Image-Line/" in updated_text
    assert "4Default audio device" in updated_text
    assert 'Name="Enable MIDI input"' in updated_text

    # Second run updates in place without overwriting the original `.flmcp.bak`.
    changed_again = mac_reg.enable_fl_controller_mac(port="IAC Bus 1")
    assert changed_again == ["FL Studio 26/Devices/MIDI input/IAC Bus 1"]
    assert backup.read_text(encoding="utf-8") == REAL_MAC_REG_XML
    ports = {r["port"] for r in mac_reg.fl_midi_inputs_mac()}
    assert ports == {"fLMCP", "IAC Bus 1"}


def test_mac_reg_handles_missing_and_corrupt_files(tmp_path):
    missing = tmp_path / "nope.xml"
    assert mac_reg.fl_midi_inputs_mac(missing) == []
    assert mac_reg.enable_fl_controller_mac(reg_path=missing) == []

    broken = tmp_path / "broken.xml"
    broken.write_text("<XMLReg><unclosed", encoding="utf-8")
    assert mac_reg.fl_midi_inputs_mac(broken) == []
    assert mac_reg.enable_fl_controller_mac(reg_path=broken) == []


def test_cli_mac_install_assigns_reg_xml_when_fl_closed(tmp_path, monkeypatch, capsys):
    reg_file = tmp_path / "reg.xml"
    reg_file.write_text(REAL_MAC_REG_XML, encoding="utf-8")
    user_data = tmp_path / "Image-Line"
    (user_data / "FL Studio" / "Settings").mkdir(parents=True)

    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(user_data))
    monkeypatch.setenv("FLMCP_MAC_REG_XML", str(reg_file))
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli, "fl_is_running", lambda: False)
    monkeypatch.setattr(cli, "midi_output_names", lambda: [])

    rc = cli.main(["install", "--no-clients"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "assigned 'fLMCP Bridge' to MIDI input 'fLMCP' in macOS reg.xml" in out
    rows = mac_reg.fl_midi_inputs_mac(reg_file)
    assert len(rows) == 1 and rows[0]["port"] == "fLMCP" and rows[0]["Enabled"] == "1"


def test_coreaudio_tap_version_gate_and_cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(mac_audio_tap.sys, "platform", "win32")
    assert mac_audio_tap.coreaudio_tap_available() is False

    monkeypatch.setattr(mac_audio_tap.sys, "platform", "darwin")
    monkeypatch.setattr(mac_audio_tap, "_has_real_clang", lambda: True)
    monkeypatch.setattr(mac_audio_tap.platform, "mac_ver", lambda: ("14.1.2", ("", "", ""), "arm64"))
    assert mac_audio_tap.coreaudio_tap_available() is False

    monkeypatch.setattr(mac_audio_tap.platform, "mac_ver", lambda: ("14.2", ("", "", ""), "arm64"))
    assert mac_audio_tap.coreaudio_tap_available() is True

    monkeypatch.setattr(mac_audio_tap.platform, "mac_ver", lambda: ("27.2.1", ("", "", ""), "arm64"))
    assert mac_audio_tap.coreaudio_tap_available() is True

    monkeypatch.setattr(mac_audio_tap, "_has_real_clang", lambda: False)
    assert mac_audio_tap.coreaudio_tap_available() is False

    # Cache dir priority: FLMCP_CACHE_DIR -> T9_ROOT/caches/flmcp -> ~/Library/Caches/flmcp
    t9 = tmp_path / "T9"
    (t9 / "caches").mkdir(parents=True)
    monkeypatch.delenv("FLMCP_CACHE_DIR", raising=False)
    monkeypatch.setenv("T9_ROOT", str(t9))
    assert mac_audio_tap._tap_cache_dir() == t9 / "caches" / "flmcp"

    custom = tmp_path / "custom_cache"
    monkeypatch.setenv("FLMCP_CACHE_DIR", str(custom))
    assert mac_audio_tap._tap_cache_dir() == custom


def test_coreaudio_tap_capture_and_live_audio_auto_routing(tmp_path, monkeypatch):
    fake_bin = tmp_path / "flmcp_tap_bin"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setattr(mac_audio_tap.sys, "platform", "darwin")
    monkeypatch.setattr(mac_audio_tap, "coreaudio_tap_available", lambda: True)
    monkeypatch.setattr(mac_audio_tap, "_ensure_tap_binary", lambda: fake_bin)
    monkeypatch.setattr(mac_audio_tap, "_find_fl_macos_pid", lambda: 4242)

    def fake_run(cmd, **kwargs):
        out_wav = Path(cmd[2])
        out_wav.write_bytes(b"RIFF" + b"\x00" * 64)
        payload = {
            "ok": True,
            "sample_rate": 48000,
            "channels": 2,
            "captured_frames": 48000,
            "isolated_pid": int(cmd[3]),
            "silent_capture": False,
        }
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload) + "\n", "")

    monkeypatch.setattr(mac_audio_tap.subprocess, "run", fake_run)
    dest = tmp_path / "tap.wav"
    res = mac_audio_tap.capture_coreaudio_tap(1.0, dest)
    assert res["ok"] is True
    assert res["backend"] == "coreaudio_tap"
    assert res["isolated_pid"] == 4242
    assert "OsxFL pid 4242" in res["device"]
    assert res["sample_rate"] == 48000
    assert res["silent_capture"] is False

    # live_audio.capture_live(backend="auto") prefers coreaudio_tap on darwin when available.
    monkeypatch.setattr(live_audio.sys, "platform", "darwin")
    auto_out = tmp_path / "auto.wav"
    auto_res = live_audio.capture_live(1.0, output_path=auto_out, backend="auto")
    assert auto_res["backend"] == "coreaudio_tap"
    assert auto_res["temporary"] is False

    # When CoreAudio Tap fails and NO virtual loopback input exists, auto MUST NOT silently record built-in mic!
    monkeypatch.setattr(
        mac_audio_tap,
        "capture_coreaudio_tap",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("TCC denied")),
    )
    monkeypatch.setattr(
        live_audio,
        "list_input_loopback_devices",
        lambda: [{"index": 0, "name": "MacBook Pro Microphone", "looks_like_loopback": False}],
    )
    with pytest.raises(RuntimeError, match="TCC denied"):
        live_audio.capture_live(1.0, output_path=tmp_path / "no_mic.wav", backend="auto")

    # When a real loopback input (e.g. BlackHole) IS installed, auto falls back to it cleanly.
    monkeypatch.setattr(
        live_audio,
        "list_input_loopback_devices",
        lambda: [{"index": 1, "name": "BlackHole 2ch", "looks_like_loopback": True}],
    )
    monkeypatch.setattr(
        live_audio,
        "capture_input_device",
        lambda seconds, out, device=None: {
            "ok": True,
            "backend": "input",
            "device": str(device),
            "path": str(out),
            "sample_rate": 48000,
            "channels": 2,
            "seconds": seconds,
        },
    )
    fallback_res = live_audio.capture_live(1.0, output_path=tmp_path / "fb.wav", backend="auto")
    assert fallback_res["backend"] == "input"
    assert fallback_res["device"] == "BlackHole 2ch"

    # Explicit backend="coreaudio_tap" surfaces the error instead of swallowing it.
    with pytest.raises(RuntimeError, match="TCC denied"):
        live_audio.capture_live(1.0, output_path=tmp_path / "err.wav", backend="coreaudio_tap")


def test_plugin_database_merges_factory_bundle_and_au_entries(tmp_path, monkeypatch):
    user_db = tmp_path / "user_db"
    factory_db = tmp_path / "FL" / "Data" / "Patches" / "Plugin database"

    # User DB has custom AU effect + override for Fruity Delay 3.
    (user_db / "Installed" / "Effects" / "AU").mkdir(parents=True)
    (user_db / "Installed" / "Effects" / "AU" / "ValhallaSupermassive.fst").write_bytes(b"fst")
    (user_db / "Effects" / "Delay reverb").mkdir(parents=True)
    (user_db / "Effects" / "Delay reverb" / "Fruity Delay 3.fst").write_bytes(b"user-override")

    # Factory DB has stock effects + generators (including duplicate Fruity Delay 3).
    (factory_db / "Effects" / "Delay reverb").mkdir(parents=True)
    (factory_db / "Effects" / "Delay reverb" / "Fruity Delay 3.fst").write_bytes(b"factory")
    (factory_db / "Effects" / "Dynamics").mkdir(parents=True)
    (factory_db / "Effects" / "Dynamics" / "Fruity Limiter.fst").write_bytes(b"factory")
    (factory_db / "Generators" / "Synth classic").mkdir(parents=True)
    (factory_db / "Generators" / "Synth classic" / "3x Osc.fst").write_bytes(b"factory")

    monkeypatch.setattr(plugin_database.paths, "plugin_database_dir", lambda: user_db)
    monkeypatch.setattr(plugin_database.paths, "fl_install_dir", lambda: tmp_path / "FL")

    all_plugins = plugin_database.list_plugins()
    by_name = {p.name: p for p in all_plugins}
    assert "ValhallaSupermassive" in by_name
    assert by_name["ValhallaSupermassive"].kind == "effect"
    assert "Fruity Limiter" in by_name
    assert "3x Osc" in by_name
    assert by_name["3x Osc"].kind == "generator"
    # User override wins over factory duplicate.
    assert by_name["Fruity Delay 3"].path == user_db / "Effects" / "Delay reverb" / "Fruity Delay 3.fst"


def test_list_capture_devices_reports_coreaudio_tap_on_macos(monkeypatch):
    monkeypatch.setattr(live_audio.sys, "platform", "darwin")
    monkeypatch.setattr(mac_audio_tap, "coreaudio_tap_available", lambda: True)
    monkeypatch.setattr(live_audio, "list_input_loopback_devices", lambda: [])
    info = live_audio.list_capture_devices()
    assert info["coreaudio_tap_supported"] is True
    assert info["wasapi_loopback_supported"] is False
    assert info["wasapi_render_devices"] == []
    assert "CoreAudio Process Tap" in info["hint"]


def test_fl_version_sort_key_ranks_year_versions_above_fl21():
    from fl_studio_mcp.paths import fl_version_sort_key

    names = ["FL Studio 9.app", "FL Studio 21.app", "FL Studio 2024.app", "FL Studio 2026.app", "FL Studio 25"]
    ordered = sorted(names, key=fl_version_sort_key, reverse=True)
    assert ordered == ["FL Studio 2026.app", "FL Studio 25", "FL Studio 2024.app", "FL Studio 21.app", "FL Studio 9.app"]


def test_resolve_preset_mixer_kind_does_not_leak_plugin_preset_roots(tmp_path):
    from fl_studio_mcp import plugin_database

    plug_root = tmp_path / "plug_presets"
    mix_root = tmp_path / "mix_presets"
    plug_root.mkdir()
    mix_root.mkdir()
    (plug_root / "OnlyPlugin.fst").write_bytes(b"fst")
    (mix_root / "OnlyMixer.fst").write_bytes(b"fst")

    # Passing preset_roots with kind="mixer" and mixer_roots=[] must NOT resolve plugin presets.
    with pytest.raises(ValueError, match="preset not found"):
        plugin_database.resolve_preset(
            "OnlyPlugin.fst",
            kind="mixer",
            preset_roots=[("plugin", plug_root)],
            mixer_roots=[],
        )
    # Passing preset_roots=[] with kind="effect" must NOT fall back to host plugin dirs.
    with pytest.raises(ValueError, match="preset not found"):
        plugin_database.resolve_preset("OnlyPlugin.fst", kind="effect", preset_roots=[])
    found = plugin_database.resolve_preset("OnlyMixer.fst", kind="mixer", mixer_roots=[("mix", mix_root)])
    assert found.path == (mix_root / "OnlyMixer.fst").resolve()


# --- Windows process loopback routing (live_audio) -----------------------------


def _fake_process_capture(calls, exc=None):
    def capture(seconds, output_path, *, pid=None, sample_rate=48000):
        calls.append((seconds, Path(output_path), pid))
        if exc is not None:
            raise exc
        return {"ok": True, "backend": "wasapi_process_loopback", "path": str(output_path),
                "isolated_pid": pid, "sample_rate": 48000, "channels": 2, "silent_capture": False}
    return capture


def _fake_endpoint_capture(calls):
    def capture(seconds, output_path, device=None):
        calls.append((seconds, Path(output_path), device))
        return {"ok": True, "backend": "wasapi", "path": str(output_path), "silent_capture": False}
    return capture


def test_capture_live_explicit_wasapi_process_backend(tmp_path, monkeypatch):
    proc, endpoint = [], []
    monkeypatch.setattr(wpl, "capture_windows_process_loopback", _fake_process_capture(proc))
    monkeypatch.setattr(live_audio, "capture_wasapi_loopback", _fake_endpoint_capture(endpoint))
    out = live_audio.capture_live(1.0, output_path=tmp_path / "p.wav", backend="wasapi_process")
    assert out["backend"] == "wasapi_process_loopback" and out["temporary"] is False
    assert proc == [(1.0, (tmp_path / "p.wav").resolve(), None)] and endpoint == []
    live_audio.capture_live(1.0, output_path=tmp_path / "q.wav", backend="wasapi_process", device=777)
    assert proc[-1][2] == 777
    # Explicit backend surfaces failures instead of falling back.
    monkeypatch.setattr(wpl, "capture_windows_process_loopback", _fake_process_capture([], RuntimeError("no FL")))
    with pytest.raises(RuntimeError, match="no FL"):
        live_audio.capture_live(1.0, output_path=tmp_path / "r.wav", backend="wasapi_process")
    assert endpoint == []
    with pytest.raises(ValueError, match="wasapi_process"):
        live_audio.capture_live(1.0, output_path=tmp_path / "s.wav", backend="bogus")


def test_capture_live_auto_prefers_process_loopback_on_windows(tmp_path, monkeypatch):
    proc, endpoint = [], []
    monkeypatch.setattr(live_audio.sys, "platform", "win32")
    monkeypatch.setattr(wpl, "process_loopback_available", lambda: True)
    monkeypatch.setattr(wpl, "find_fl_pid_windows", lambda: 4321)
    monkeypatch.setattr(wpl, "capture_windows_process_loopback", _fake_process_capture(proc))
    monkeypatch.setattr(live_audio, "capture_wasapi_loopback", _fake_endpoint_capture(endpoint))
    out = live_audio.capture_live(1.0, output_path=tmp_path / "auto.wav", backend="auto")
    assert out["backend"] == "wasapi_process_loopback" and out["isolated_pid"] == 4321
    assert len(proc) == 1 and endpoint == []


def test_capture_live_auto_falls_back_to_endpoint_loopback(tmp_path, monkeypatch, caplog):
    proc, endpoint = [], []
    monkeypatch.setattr(live_audio.sys, "platform", "win32")
    monkeypatch.setattr(wpl, "process_loopback_available", lambda: True)
    monkeypatch.setattr(wpl, "find_fl_pid_windows", lambda: 4321)
    monkeypatch.setattr(wpl, "capture_windows_process_loopback", _fake_process_capture(proc, OSError("activation failed")))
    monkeypatch.setattr(live_audio, "capture_wasapi_loopback", _fake_endpoint_capture(endpoint))
    with caplog.at_level("WARNING", logger="fl_studio_mcp.live_audio"):
        out = live_audio.capture_live(1.0, output_path=tmp_path / "fb.wav", backend="auto")
    assert out["backend"] == "wasapi"
    assert out["process_loopback_error"] == "OSError: activation failed"
    assert len(proc) == 1 and len(endpoint) == 1
    assert "falling back to endpoint loopback" in caplog.text


@pytest.mark.parametrize("available,pid,device", [
    (True, None, None),          # FL not running (or ambiguous)
    (False, 4321, None),         # Windows older than 2004
    (True, 4321, "Speakers"),    # caller picked an endpoint
])
def test_capture_live_auto_skips_process_loopback(tmp_path, monkeypatch, available, pid, device):
    proc, endpoint = [], []
    monkeypatch.setattr(live_audio.sys, "platform", "win32")
    monkeypatch.setattr(wpl, "process_loopback_available", lambda: available)
    monkeypatch.setattr(wpl, "find_fl_pid_windows", lambda: pid)
    monkeypatch.setattr(wpl, "capture_windows_process_loopback", _fake_process_capture(proc))
    monkeypatch.setattr(live_audio, "capture_wasapi_loopback", _fake_endpoint_capture(endpoint))
    out = live_audio.capture_live(1.0, output_path=tmp_path / "e.wav", backend="auto", device=device)
    assert out["backend"] == "wasapi" and "process_loopback_error" not in out
    assert proc == [] and endpoint[0][2] == device


def test_capture_live_auto_survives_probe_errors(tmp_path, monkeypatch):
    endpoint = []
    monkeypatch.setattr(live_audio.sys, "platform", "win32")
    monkeypatch.setattr(wpl, "process_loopback_available", lambda: (_ for _ in ()).throw(OSError("probe")))
    monkeypatch.setattr(live_audio, "capture_wasapi_loopback", _fake_endpoint_capture(endpoint))
    assert live_audio.capture_live(1.0, output_path=tmp_path / "x.wav")["backend"] == "wasapi"


def test_list_capture_devices_reports_process_loopback_on_windows(monkeypatch):
    monkeypatch.setattr(live_audio.sys, "platform", "win32")
    monkeypatch.setattr(live_audio, "list_wasapi_render_devices", lambda: [])
    monkeypatch.setattr(live_audio, "list_input_loopback_devices", lambda: [])
    monkeypatch.setattr(wpl, "process_loopback_available", lambda: True)
    monkeypatch.setattr(wpl, "find_fl_pid_windows", lambda: 999)
    info = live_audio.list_capture_devices()
    assert info["wasapi_process_loopback_supported"] is True
    assert info["fl_pid"] == 999
    assert "wasapi_process" in info["hint"] and "999" in info["hint"]

    monkeypatch.setattr(wpl, "process_loopback_available", lambda: False)
    monkeypatch.setattr(wpl, "find_fl_pid_windows", lambda: (_ for _ in ()).throw(OSError("toolhelp")))
    info = live_audio.list_capture_devices()
    assert info["wasapi_process_loopback_supported"] is False
    assert info["fl_pid"] is None and "wasapi_process" not in info["hint"]


def test_list_capture_devices_has_no_fl_pid_off_windows(monkeypatch):
    monkeypatch.setattr(live_audio.sys, "platform", "darwin")
    monkeypatch.setattr(mac_audio_tap, "coreaudio_tap_available", lambda: False)
    monkeypatch.setattr(live_audio, "list_input_loopback_devices", lambda: [])
    info = live_audio.list_capture_devices()
    assert info["wasapi_process_loopback_supported"] is False
    assert "fl_pid" not in info


# --- FL main window title, Save-as dialog, reopening a project (fl_windows) -------


class _FakeUser32:
    def __init__(self):
        self.posted = []

    def PostMessageW(self, hwnd, msg, wparam, lparam):
        self.posted.append((hwnd, msg))
        return 1

    def IsWindowVisible(self, hwnd):
        return (hwnd, fl_windows.WM_CLOSE) not in self.posted


_FL_WINDOWS = [
    (1, fl_windows.MAIN_FORM_CLASS, "My Song.flp - FL Studio 2026", 10),
    (2, fl_windows.FILE_DIALOG_CLASS, "Save as", 10),
    (3, fl_windows.FILE_DIALOG_CLASS, "Save as", 55),   # another app's dialog
    (4, "TMsgForm", "Confirm", 10),
]


def test_fl_main_window_title_windows_and_other_platforms(monkeypatch):
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: _FakeUser32())
    monkeypatch.setattr(fl_windows, "_windows", lambda user32, parent=None: list(_FL_WINDOWS))
    assert fl_windows.fl_main_window_title() == "My Song.flp - FL Studio 2026"
    monkeypatch.setattr(fl_windows, "_windows", lambda user32, parent=None: _FL_WINDOWS[1:])
    assert fl_windows.fl_main_window_title() is None
    monkeypatch.setattr(fl_windows, "_user32", lambda: None)
    assert fl_windows.fl_main_window_title() is None


def test_fl_main_window_title_on_macos(monkeypatch):
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: True)
    runs = []

    def fake_run(cmd, **kw):
        runs.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "Beat.flp - FL Studio 2025\n", "")

    monkeypatch.setattr(fl_windows.subprocess, "run", fake_run)
    assert fl_windows.fl_main_window_title() == "Beat.flp - FL Studio 2025"
    assert runs[0][0] == "/usr/bin/osascript"
    monkeypatch.setattr(fl_windows.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "denied"))
    assert fl_windows.fl_main_window_title() is None
    monkeypatch.setattr(fl_windows, "macos_accessibility_trusted", lambda: False)
    assert fl_windows.fl_main_window_title() is None


@pytest.mark.parametrize("title", ["Save as", "SAVE PROJECT", "Export", "Save"])
def test_dismiss_save_as_dialog_closes_only_fl_file_dialogs(monkeypatch, title):
    user32 = _FakeUser32()
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: user32)
    windows = list(_FL_WINDOWS)
    windows[1] = (2, fl_windows.FILE_DIALOG_CLASS, title, 10)
    windows.extend((i, "#32770", caption, 10) for i, caption in enumerate(
        ["Save", "Recording", "Plugin error", "Save changes?", "Open", "Export failed", ""], 5))

    def enumerate_windows(u, parent=None):
        if parent is None:
            return windows
        # The second "Save" is a MessageBox. Even a real Open picker is off limits.
        return [(20, "Static" if parent == 5 else "DUIViewWndClassName", "", 10)]

    monkeypatch.setattr(fl_windows, "_windows", enumerate_windows)
    assert fl_windows.dismiss_save_as_dialog(wait=0) is True
    assert user32.posted == [(2, fl_windows.WM_CLOSE)]

    user32.posted.clear()
    windows.pop(1)
    assert fl_windows.dismiss_save_as_dialog(wait=0) is False
    assert user32.posted == []

    monkeypatch.setattr(fl_windows.sys, "platform", "linux")
    assert fl_windows.dismiss_save_as_dialog(wait=0) is False


@pytest.mark.parametrize("matches,posted", [([2], False), ([2], True), ([2, 3], True)])
def test_dismiss_save_as_requires_unambiguous_confirmed_close(monkeypatch, matches, posted):
    user32 = _FakeUser32()
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_windows, "_user32", lambda: user32)
    monkeypatch.setattr(fl_windows, "_fl_file_dialogs", lambda u: matches)
    if not posted:
        monkeypatch.setattr(user32, "PostMessageW", lambda *args: 0)
    else:
        monkeypatch.setattr(user32, "IsWindowVisible", lambda hwnd: True)
    assert fl_windows.dismiss_save_as_dialog(wait=0) is False
    assert user32.posted == ([(2, fl_windows.WM_CLOSE)] if posted and len(matches) == 1 else [])


def _popen_recorder(monkeypatch, exc=None):
    cmds = []

    def fake_popen(cmd, **kw):
        cmds.append(cmd)
        if exc is not None:
            raise exc
        return object()

    monkeypatch.setattr(fl_windows.subprocess, "Popen", fake_popen)
    return cmds


def test_reopen_project_validates_path(tmp_path):
    with pytest.raises(ValueError, match=".flp"):
        fl_windows.reopen_project_in_fl(tmp_path / "song.wav")
    with pytest.raises(ValueError, match="not found"):
        fl_windows.reopen_project_in_fl(tmp_path / "missing.flp")
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"FLhd")
    with pytest.raises(ValueError, match="wait_load_sec"):
        fl_windows.reopen_project_in_fl(flp, wait_load_sec="soon")
    with pytest.raises(ValueError, match="wait_load_sec"):
        fl_windows.reopen_project_in_fl(flp, wait_load_sec=float("inf"))


def test_reopen_project_on_macos_uses_open_document(tmp_path, monkeypatch):
    from types import SimpleNamespace

    flp = tmp_path / "Beat.flp"
    flp.write_bytes(b"FLhd")
    cmds = []
    monkeypatch.setattr(
        fl_windows.subprocess,
        "run",
        lambda cmd, **kw: cmds.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows, "_mac_running_fl_app", lambda: None)
    monkeypatch.setattr(fl_render, "executable",
                        lambda: Path("/Applications/FL Studio 2025.app/Contents/MacOS/OsxFL"))
    out = fl_windows.reopen_project_in_fl(flp)
    assert out["ok"] is True and out["triggered"] is True
    assert out["reload_requested"] is True and out["load_confirmed"] is None
    assert cmds == [["open", "-a", "FL Studio 2025", str(flp.resolve())]]
    assert "window_title" not in out

    monkeypatch.setattr(fl_render, "executable", lambda: None)
    fl_windows.reopen_project_in_fl(flp)
    assert cmds[-1][:3] == ["open", "-a", "FL Studio"]

    monkeypatch.setattr(
        fl_windows.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="Unable to find application"),
    )
    err = fl_windows.reopen_project_in_fl(flp)
    assert err["ok"] is False and err["triggered"] is False and "Unable to find" in err["error"]


def test_reopen_project_on_macos_targets_the_running_fl_app(tmp_path, monkeypatch):
    from types import SimpleNamespace

    flp = tmp_path / "Beat.flp"
    flp.write_bytes(b"FLhd")
    cmds = []
    ps_out = ("/usr/sbin/cfprefsd\n"
              "/Applications/Logic Pro.app/Contents/MacOS/Logic Pro X\n"
              "/Volumes/Apps/FL Studio 2024.app/Contents/MacOS/OsxFL\n")

    def run(cmd, **kw):
        cmds.append(cmd)
        return SimpleNamespace(returncode=0, stdout=ps_out if cmd[0] == "ps" else "", stderr="")

    monkeypatch.setattr(fl_windows.subprocess, "run", run)
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    # The newest *installed* FL is 2025, but the one running is 2024: target the running app.
    monkeypatch.setattr(fl_render, "executable",
                        lambda: Path("/Applications/FL Studio 2025.app/Contents/MacOS/OsxFL"))
    out = fl_windows.reopen_project_in_fl(flp)
    assert out["ok"] is True
    assert cmds[-1] == ["open", "-a", "/Volumes/Apps/FL Studio 2024.app", str(flp.resolve())]
    assert "FL Studio 2024" in out["note"]

    ps_out = "/Applications/Logic Pro.app/Contents/MacOS/Logic Pro X\n"
    assert fl_windows._mac_running_fl_app() is None
    monkeypatch.setattr(fl_windows.subprocess, "run",
                        lambda cmd, **kw: (_ for _ in ()).throw(OSError("no ps")))
    assert fl_windows._mac_running_fl_app() is None


def test_reopen_project_confirms_the_load_through_the_bridge(tmp_path, monkeypatch):
    from types import SimpleNamespace

    flp = tmp_path / "Beat.flp"
    flp.write_bytes(b"FLhd")
    monkeypatch.setattr(fl_windows.sys, "platform", "darwin")
    monkeypatch.setattr(fl_windows, "_mac_running_fl_app", lambda: "/Applications/FL Studio 2025.app")
    monkeypatch.setattr(fl_windows.subprocess, "run",
                        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""))
    seen = []
    monkeypatch.setattr(fl_windows, "_confirm_project_load",
                        lambda since, timeout: seen.append((since, timeout)) or True)
    assert fl_windows.reopen_project_in_fl(flp)["load_confirmed"] is None and not seen
    out = fl_windows.reopen_project_in_fl(flp, confirm_load_sec=500)
    assert out["load_confirmed"] is True and seen[-1][1] == 120.0
    for bad in ("soon", float("nan"), True):
        with pytest.raises(ValueError, match="confirm_load_sec"):
            fl_windows.reopen_project_in_fl(flp, confirm_load_sec=bad)


def test_confirm_project_load_waits_for_a_newer_on_project_load(monkeypatch):
    from fl_studio_mcp import bridge_client

    monkeypatch.setattr(fl_windows.time, "sleep", lambda s: None)
    answers = []

    class Client:
        def call(self, action, **params):
            assert action == "project.loadStatus"
            ans = answers.pop(0)
            if isinstance(ans, Exception):
                raise ans
            return ans

    monkeypatch.setattr(bridge_client, "get_client", lambda: Client())
    old = {"ok": True, "last_project_load": {"state": "loaded", "ok": True, "ts": 50.0}}
    new_ok = {"ok": True, "last_project_load": {"state": "loaded", "ok": True, "ts": 101.0}}
    new_err = {"ok": True, "last_project_load": {"state": "error", "ok": False, "ts": 101.0}}
    answers[:] = [RuntimeError("busy loading"), old, new_ok]
    assert fl_windows._confirm_project_load(100.0, 60) is True
    answers[:] = [old, new_err]
    assert fl_windows._confirm_project_load(100.0, 60) is False
    answers[:] = [old]
    assert fl_windows._confirm_project_load(100.0, 0) is None   # only a stale load: unconfirmed
    monkeypatch.setattr(bridge_client, "get_client",
                        lambda: (_ for _ in ()).throw(RuntimeError("no bridge")))
    assert fl_windows._confirm_project_load(100.0, 5) is None


def test_reopen_project_on_windows(tmp_path, monkeypatch):
    flp = tmp_path / "Beat.flp"
    flp.write_bytes(b"FLhd")
    exe = tmp_path / "FL64.exe"
    cmds = _popen_recorder(monkeypatch)
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_render, "executable", lambda: exe)
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    # A running FL takes the project through fl_handoff, never through a plain launch.
    handed = []

    def open_project(path, client, *, timeout):
        handed.append((path, timeout))
        return {"ok": True, "load_confirmed": True, "load_sec": 1.5}

    monkeypatch.setattr(fl_handoff, "open_project", open_project)
    running = fl_windows.reopen_project_in_fl(flp)
    assert running["ok"] is True and running["loaded"] is True and running["reload_requested"] is True
    assert handed == [(flp.resolve(), fl_handoff.LOAD_TIMEOUT_SEC)]
    fl_windows.reopen_project_in_fl(flp, confirm_load_sec=60)
    assert handed[-1][1] == 60

    def refuse(path, client, *, timeout):
        raise fl_handoff.HandoffError("unsaved_changes", "FL Studio has unsaved changes.")

    monkeypatch.setattr(fl_handoff, "open_project", refuse)
    refused = fl_windows.reopen_project_in_fl(flp)
    assert refused["ok"] is False and refused["triggered"] is False
    assert refused["error"] == "unsaved_changes" and refused["reload_guidance"]["filename"] == "Beat.flp"

    def no_answer(path, client, *, timeout):
        raise TimeoutError("no answer")

    monkeypatch.setattr(fl_handoff, "open_project", no_answer)
    offline = fl_windows.reopen_project_in_fl(flp)
    assert offline["ok"] is False and offline["triggered"] is False and "doctor" in offline["hint"]
    assert cmds == []

    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    titles = iter([None, "Untitled - FL Studio", "Beat.flp - FL Studio 2026"])
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: next(titles))
    monkeypatch.setattr(fl_windows.time, "sleep", lambda s: None)
    out = fl_windows.reopen_project_in_fl(flp, wait_load_sec=5)
    assert cmds == [[str(exe), str(flp.resolve())]]
    assert out["ok"] is True and out["loaded"] is True
    assert out["window_title"] == "Beat.flp - FL Studio 2026"

    monkeypatch.setattr(fl_render, "executable", lambda: None)
    missing = fl_windows.reopen_project_in_fl(flp)
    assert missing["ok"] is False and missing["triggered"] is False and "FLMCP_FL_BINARY" in missing["hint"]
    assert len(cmds) == 1

    monkeypatch.setattr(fl_render, "executable", lambda: exe)
    _popen_recorder(monkeypatch, OSError("access denied"))
    failed = fl_windows.reopen_project_in_fl(flp)
    assert failed["ok"] is False and "access denied" in failed["error"]


def test_reopen_project_reports_timeout_and_unsupported_platform(tmp_path, monkeypatch):
    flp = tmp_path / "Beat.flp"
    flp.write_bytes(b"FLhd")
    _popen_recorder(monkeypatch)
    monkeypatch.setattr(fl_windows.sys, "platform", "win32")
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(fl_render, "executable", lambda: tmp_path / "FL64.exe")
    monkeypatch.setattr(fl_windows, "fl_main_window_title", lambda: "Other.flp - FL Studio")
    monkeypatch.setattr(fl_windows.time, "sleep", lambda s: None)
    clock = iter(range(0, 1000))
    monkeypatch.setattr(fl_windows.time, "monotonic", lambda: next(clock))
    out = fl_windows.reopen_project_in_fl(flp, wait_load_sec=3)
    assert out["loaded"] is False and out["window_title"] == "Other.flp - FL Studio"

    monkeypatch.setattr(fl_windows.sys, "platform", "linux")
    linux = fl_windows.reopen_project_in_fl(flp)
    assert linux["ok"] is False and "linux" in linux["error"]
