"""Chat setup service: capability report, check, install, update and fix (offline, no FL)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from fl_studio_mcp import __version__, cli, paths, setup_service

ROOT = Path(__file__).resolve().parents[1]


class FakeFL:
    """Stands in for FL's process list, MIDI ports and controller settings."""

    def __init__(self):
        self.running = 0
        self.outputs = ["fLMCP"]
        self.rows: list[dict] = []
        self.enabled: list[str] = []
        self.loopmidi_calls: list[str] = []

    def enable(self, port="fLMCP", folder="fLMCP Bridge"):
        self.enabled.append(port)
        self.rows = [{"fl": "FL Studio 26", "port": port, "Type": "-3",
                      "ScriptFolder": folder, "Enabled": "1"}]
        return [rf"Software\Image-Line\FL Studio 26\Devices\MIDI input\{port}"]

    def ensure_port(self, port="fLMCP"):
        self.loopmidi_calls.append(port)
        return f"MIDI port '{port}' exists"


@pytest.fixture
def fl(tmp_path, monkeypatch):
    fake = FakeFL()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "Image-Line"))
    for var in ("FLMCP_BRIDGE_DIR", "FLMCP_MIDI_PORT"):
        monkeypatch.delenv(var, raising=False)
    paths.settings_dir().mkdir(parents=True)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: fake.running)
    monkeypatch.setattr(cli, "midi_output_names", lambda: list(fake.outputs))
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: list(fake.rows))
    monkeypatch.setattr(cli, "enable_fl_controller", fake.enable)
    monkeypatch.setattr(cli, "ensure_loopmidi_port", fake.ensure_port)
    monkeypatch.setattr(cli, "loopmidi_exe", lambda: None)
    monkeypatch.setattr(cli, "installed_fl_version", lambda: (26, 2, 0))
    monkeypatch.setattr(cli, "patch_mine_status",
                        lambda: {"path": "pm.sqlite3", "exists": True, "patches": 12})
    monkeypatch.setattr(cli, "audio_extra_status", lambda modules=None: {m: True for m in modules})
    monkeypatch.setattr(setup_service, "capture_backends", lambda: {"platform": "win32"})
    return fake


def _installed_bridge() -> Path:
    return paths.bridge_dir() / cli.BRIDGE_SCRIPT


def _ids(report) -> set[str]:
    return {i["id"] for i in report["issues"]}


def test_capability_report(fl, monkeypatch):
    report = setup_service.capability_report()
    json.dumps(report)  # plain JSON types only
    assert report["server_version"] == __version__
    assert report["bridge_version"] is None and not report["bridge_version_mismatch"]
    assert report["bundled_bridge_version"] == __version__
    assert report["audio_extra"]["installed"] and report["polyphonic_extra"]["installed"]
    assert report["fl_installed_version"] == "26.2.0" and "fl_security_notice" not in report
    assert report["fl_running_instances"] == 0 and report["patch_mine_indexed"]

    report = setup_service.capability_report(bridge_info={"bridge_version": "0.9.0"})
    assert report["bridge_version"] == "0.9.0" and report["bridge_version_source"] == "running"
    assert report["bridge_version_mismatch"] and "setup_update_bridge" in report["bridge_hint"]

    monkeypatch.setattr(cli, "installed_fl_version", lambda: (26, 1, 7))
    monkeypatch.setattr(cli, "audio_extra_status",
                        lambda modules=None: {m: m not in ("librosa", "basic_pitch") for m in modules})
    monkeypatch.setattr(cli, "patch_mine_status", lambda: {"path": "pm", "exists": False, "patches": None})
    report = setup_service.capability_report()
    assert "2026.2" in report["fl_security_notice"]
    assert report["audio_extra"]["missing"] == ["librosa"]
    assert report["audio_extra"]["install_command"] == cli.AUDIO_EXTRA_HINT
    assert "basic_pitch" in report["polyphonic_extra"]["missing"]
    assert not report["patch_mine_indexed"]


def test_capture_backends_shape():
    backends = setup_service.capture_backends()
    json.dumps(backends)
    if sys.platform == "win32":
        assert "wasapi_process" in backends and backends["wasapi_loopback"]["available"]
    elif sys.platform == "darwin":
        assert "coreaudio_tap" in backends


def test_check_reports_fresh_machine(fl):
    report = setup_service.setup_check()
    json.dumps(report)
    assert not report["ok"]
    ids = _ids(report)
    assert {"bridge_script_missing", "piano_roll_script_missing", "controller_not_assigned"} <= ids
    assert all(i["fixable"] for i in report["issues"] if i["id"] != "bridge_never_ran")
    assert report["checks"]["midi"]["wake_port"] == "fLMCP"
    assert any("setup_fix" in step for step in report["next_steps"])


def test_check_flags_missing_port_and_multiple_instances(fl):
    fl.outputs = []
    fl.running = 2
    report = setup_service.setup_check()
    issues = {i["id"]: i for i in report["issues"]}
    assert not issues["midi_wake_port_missing"]["fixable"]
    assert "loopMIDI" in issues["midi_wake_port_missing"]["fix"]
    assert not issues["fl_multiple_instances"]["fixable"]
    # FL running: the controller can't be written safely.
    assert not issues["controller_not_assigned"]["fixable"]


def test_fix_repairs_everything_it_can(fl):
    plan = setup_service.setup_fix(dry_run=True)
    assert plan["dry_run"] and not plan["ok"]
    assert {a["action"] for a in plan["actions"]} == {"copy_scripts", "assign_controller"}
    assert not _installed_bridge().exists() and fl.enabled == []

    result = setup_service.setup_fix()
    json.dumps(result)
    assert result["ok"], result["remaining_issues"]
    assert _installed_bridge().read_bytes() == (cli.bundled_bridge_dir() / cli.BRIDGE_SCRIPT).read_bytes()
    assert (paths.piano_roll_dir() / cli.PIANO_ROLL_SCRIPT).is_file()
    assert fl.enabled == ["fLMCP"]
    assert {"bridge_script_missing", "controller_not_assigned"} <= set(result["fixed"])
    assert not result["before"]["ok"] and result["after"]["ok"]


def test_fix_creates_loopmidi_port_when_installed(fl, monkeypatch):
    fl.outputs = []
    monkeypatch.setattr(cli, "loopmidi_exe", lambda: Path("loopMIDI.exe"))
    result = setup_service.setup_fix()
    assert fl.loopmidi_calls == ["fLMCP"]
    assert any(a["action"] == "create_loopmidi_port" for a in result["actions"])


def test_install_refuses_controller_while_fl_runs(fl):
    fl.running = 1
    result = setup_service.setup_install_bridge()
    assert result["ok"] and _installed_bridge().is_file()
    assert result["controller"]["skipped"] == "fl_running"
    assert "rewrites its MIDI settings" in result["controller"]["hint"]
    assert fl.enabled == [] and result["restart_required"]

    forced = setup_service.setup_install_bridge(force_while_running=True)
    assert forced["controller"]["assigned"] and "warning" in forced["controller"]
    assert fl.enabled == ["fLMCP"]
    assert not forced["restart_required"]  # scripts were already current


def test_install_dry_run_and_closed_fl(fl):
    plan = setup_service.setup_install_bridge(dry_run=True)
    assert plan["controller"]["would_assign"] and not _installed_bridge().exists()
    assert [f["action"] for f in plan["files"]] == ["create", "create"]
    assert fl.loopmidi_calls == []

    done = setup_service.setup_install_bridge()
    assert done["controller"]["assigned"] and all(f["done"] for f in done["files"])
    assert fl.loopmidi_calls == ["fLMCP"]


def test_install_without_fl_settings_folder(fl, tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "nowhere"))
    result = setup_service.setup_install_bridge()
    assert not result["ok"] and "Start FL Studio once" in result["hint"]
    assert "user_data_dir_missing" in _ids(setup_service.setup_check())


def test_update_bridge(fl):
    setup_service.setup_install_bridge()
    assert setup_service.setup_update_bridge()["up_to_date"]

    stale = _installed_bridge()
    stale.write_text('BRIDGE_VERSION = "0.1.0"\n', encoding="utf-8")
    check = setup_service.setup_check()
    assert "bridge_script_outdated" in _ids(check)
    assert check["checks"]["bridge_script"]["installed_version"] == "0.1.0"

    plan = setup_service.setup_update_bridge(dry_run=True)
    assert not plan["updated"] and plan["files"][0]["action"] == "update"
    assert stale.read_text(encoding="utf-8").startswith('BRIDGE_VERSION = "0.1.0"')

    fl.running = 1
    result = setup_service.setup_update_bridge()
    assert result["updated"] and result["before"]["installed_version"] == "0.1.0"
    assert result["after"]["installed_version"] == __version__ and result["restart_required"]
    assert len(fl.enabled) == 1  # never touches the controller


def test_check_sees_stale_running_bridge(fl):
    setup_service.setup_fix()
    hb = paths.bridge_dir() / "mcp_heartbeat.json"
    hb.write_text(json.dumps({"ts": 1.0, "bridge_version": "0.9.0"}), encoding="utf-8")
    report = setup_service.setup_check()
    assert "bridge_reload_needed" in _ids(report) and report["ok"]
    assert report["checks"]["heartbeat"]["bridge_version"] == "0.9.0"


def test_setup_service_imports_no_heavy_modules():
    code = textwrap.dedent(
        """
        import json, sys
        from fl_studio_mcp import setup_service
        json.dumps(setup_service.capability_report())
        json.dumps(setup_service.setup_check())
        heavy = [m for m in ('numpy', 'scipy', 'librosa', 'soundfile', 'sounddevice', 'onnxruntime',
                             'sklearn') if m in sys.modules]
        assert not heavy, heavy
        print('OK')
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stderr


def test_audio_bundle_matches_core_bundle():
    core = json.loads((ROOT / "mcpb" / "manifest.json").read_text(encoding="utf-8"))
    audio = json.loads((ROOT / "mcpb-audio" / "manifest.json").read_text(encoding="utf-8"))
    assert audio["name"] == "flmcp-audio" and audio["version"] == core["version"] == __version__
    assert "[audio]" in audio["long_description"]
    for key in ("manifest_version", "server", "user_config", "compatibility", "icon", "license"):
        assert audio[key] == core[key], key
    for rel in ("icon.png", "src/server.py"):
        assert (ROOT / "mcpb-audio" / rel).read_bytes() == (ROOT / "mcpb" / rel).read_bytes()
    pyproject = (ROOT / "mcpb-audio" / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'(?m)^version\s*=\s*"([^"]+)"', pyproject).group(1) == __version__
    assert f'"flmcp-studio[audio]=={__version__}"' in pyproject
