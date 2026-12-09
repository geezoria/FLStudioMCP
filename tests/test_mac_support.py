"""Unit tests for native macOS capabilities: CoreAudio Process Tap, reg.xml, AU/factory plugin DB, and CLI parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fl_studio_mcp import cli, live_audio, mac_audio_tap, mac_reg, plugin_database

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
