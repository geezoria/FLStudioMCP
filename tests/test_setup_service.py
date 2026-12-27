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
def assign_function():
    return cli.enable_fl_controller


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
    assert report["bridge_version_mismatch"] and "update_bridge" in report["bridge_hint"]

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
    assert any("fix" in step and "setup" in step for step in report["next_steps"])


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


@pytest.mark.parametrize("failure", ["missing", "pending", "controller", "empty", "mac", "both", "port_error"])
def test_install_reports_unfinished_midi_steps(fl, monkeypatch, failure):
    def denied(port):
        raise PermissionError("MIDI settings locked")

    if failure == "mac":
        monkeypatch.setattr(sys, "platform", "darwin")
    if failure == "port_error":
        monkeypatch.setattr(cli, "ensure_loopmidi_port", denied)
    if failure in ("missing", "pending", "both"):
        fl.outputs = []
        status = "registered port 'exists'. Restart loopMIDI." if failure == "pending" else "loopMIDI not installed"
        monkeypatch.setattr(cli, "ensure_loopmidi_port", lambda port: status)
    if failure in ("controller", "both", "mac"):
        monkeypatch.setattr(cli, "enable_fl_controller", denied)
    if failure == "empty":
        monkeypatch.setattr(cli, "enable_fl_controller", lambda port: [])
    result = setup_service.setup_install_bridge()
    assert not result["ok"] and result["error"] == "midi_setup_incomplete"
    assert _installed_bridge().is_file() and all(item["done"] for item in result["files"])
    if failure in ("missing", "pending", "both"):
        assert status in result["hint"]
    if failure in ("controller", "empty", "mac", "both"):
        assert result["controller"]["hint"] in result["hint"]
    if failure == "port_error":
        assert not fl.enabled and "MIDI settings locked" in result["hint"]
    assert not any("ask the assistant to ping" in line for line in result["next_steps"])


def test_install_reports_each_failed_version_and_keeps_successes(assign_function, fl, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    def open_key(hive, key):
        if "26" in key:
            raise PermissionError("locked")
        return nullcontext(key)

    registry = SimpleNamespace(CreateKey=open_key, HKEY_CURRENT_USER=1, REG_SZ=1, SetValueEx=lambda *args: None)
    monkeypatch.setitem(sys.modules, "winreg", registry)
    monkeypatch.setattr(cli, "_fl_registry_roots", lambda: ["FL Studio 26", "FL Studio 25"])
    monkeypatch.setattr(cli, "enable_fl_controller", assign_function)
    result = setup_service.setup_install_bridge()
    assert not result["ok"] and not result["controller"]["assigned"]
    assert result["controller"]["keys"] == [r"FL Studio 25\Devices\MIDI input\fLMCP"]
    assert result["controller"]["failed_keys"] == {r"FL Studio 26\Devices\MIDI input\fLMCP": "locked"}
    assert "FL Studio 26" in result["hint"]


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


def test_is_loopmidi_running_probes_and_fallbacks(monkeypatch):
    from fl_studio_mcp import win_process_loopback as wpl

    # Non-Windows returns None.
    monkeypatch.setattr(sys, "platform", "darwin")
    assert setup_service.is_loopmidi_running() is None
    monkeypatch.setattr(sys, "platform", "linux")
    assert setup_service.is_loopmidi_running() is None

    # Windows via Toolhelp.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(wpl, "_toolhelp_processes", lambda: [(100, 0, "FL64.exe"), (200, 0, "loopMIDI.exe")])
    assert setup_service.is_loopmidi_running() is True

    monkeypatch.setattr(wpl, "_toolhelp_processes", lambda: [(100, 0, "FL64.exe")])
    assert setup_service.is_loopmidi_running() is False

    # Fallback to tasklist when Toolhelp fails.
    monkeypatch.setattr(wpl, "_toolhelp_processes", lambda: (_ for _ in ()).throw(OSError("denied")))
    monkeypatch.setattr(wpl, "_tasklist_processes", lambda: [(50, 0, "LOOPMIDI.EXE")])
    assert setup_service.is_loopmidi_running() is True

    # Both probes failing returns None without crashing.
    monkeypatch.setattr(wpl, "_tasklist_processes", lambda: None)
    assert setup_service.is_loopmidi_running() is None


def test_setup_check_reports_loopmidi_running_and_warning(fl, monkeypatch):
    fl.outputs = []
    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: False)
    monkeypatch.setattr(cli, "loopmidi_exe", lambda: Path("loopMIDI.exe"))
    report = setup_service.setup_check()
    assert report["checks"]["midi"]["loopmidi_running"] is False
    issues = {i["id"]: i for i in report["issues"]}
    assert "loopmidi_not_running" in issues
    assert issues["loopmidi_not_running"]["severity"] == "warning"
    assert issues["loopmidi_not_running"]["fixable"] is True

    # Without loopMIDI installed, warning is not auto-fixable.
    monkeypatch.setattr(cli, "loopmidi_exe", lambda: None)
    report_uninstalled = setup_service.setup_check()
    issues2 = {i["id"]: i for i in report_uninstalled["issues"]}
    assert issues2["loopmidi_not_running"]["fixable"] is False

    # When loopMIDI IS running (just missing port), no loopmidi_not_running warning.
    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: True)
    report_running = setup_service.setup_check()
    assert report_running["checks"]["midi"]["loopmidi_running"] is True
    assert "loopmidi_not_running" not in {i["id"] for i in report_running["issues"]}


def test_setup_self_test_when_fl_closed_and_when_live(fl, monkeypatch):
    from fl_studio_mcp import bridge_client, file_bridge, fl_windows

    # Install scripts so bridge_files passes.
    cli.install_fl_files()
    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: True)
    monkeypatch.setattr(
        setup_service,
        "capture_backends",
        lambda: {"platform": "win32", "wasapi_process": {"available": True, "windows_build": 26100}},
    )
    monkeypatch.setattr(
        fl_windows,
        "piano_roll_trigger_diagnostics",
        lambda: {
            "platform": "win32",
            "fl_window_found": False,
            "piano_roll_visible": False,
            "caption_found": False,
            "caption_height": None,
            "dpi": None,
            "open_dialogs": [],
            "can_trigger": False,
        },
    )

    # 1) FL closed: never raises, structured statuses, bridge_ping fails, piano_roll skipped.
    fl.running = 0
    closed = setup_service.setup_self_test()
    json.dumps(closed)
    assert closed["ok"] is False
    names = [s["name"] for s in closed["steps"]]
    assert names == [
        "bridge_files",
        "midi_wake",
        "bridge_ping",
        "capture_backend",
        "patch_mine",
        "piano_roll_diagnostics",
        "audio_loopback",
    ]
    by_name = {s["name"]: s for s in closed["steps"]}
    assert by_name["bridge_files"]["status"] == "pass"
    assert by_name["midi_wake"]["status"] == "pass"
    assert by_name["bridge_ping"]["status"] == "fail"
    assert by_name["capture_backend"]["status"] == "pass"
    assert by_name["patch_mine"]["status"] == "pass"
    assert by_name["piano_roll_diagnostics"]["status"] == "skipped"
    assert by_name["audio_loopback"]["status"] == "skipped"
    assert by_name["audio_loopback"]["details"]["classification"] == "skipped"
    assert closed["next_steps"]

    # 2) FL running + live ping + Piano Roll visible -> all 6 steps pass.
    class FakeBridge:
        def __init__(self, result):
            self._result = result

        def ping(self):
            return dict(self._result)

        def close(self):
            pass

    fl.running = 1
    monkeypatch.setattr(
        bridge_client,
        "BridgeClient",
        lambda **kw: FakeBridge({"ok": True, "bridge_version": __version__, "fl_version": "26.2.0", "api_version": 45}),
    )
    monkeypatch.setattr(
        fl_windows,
        "piano_roll_trigger_diagnostics",
        lambda: {
            "platform": "win32",
            "fl_window_found": True,
            "piano_roll_visible": True,
            "caption_found": True,
            "caption_height": 23,
            "dpi": 96,
            "open_dialogs": [],
            "can_trigger": True,
        },
    )
    live = setup_service.setup_self_test()
    json.dumps(live)
    assert live["ok"] is True
    live_steps = {s["name"]: s for s in live["steps"]}
    assert all(s["status"] == "pass" for s in live["steps"] if s["name"] != "audio_loopback")
    assert live_steps["audio_loopback"]["status"] == "skipped"
    assert live_steps["bridge_ping"]["details"]["fl_version"] == "26.2.0"
    assert live_steps["bridge_ping"]["details"]["api_version"] == 45
    assert live_steps["bridge_ping"]["details"]["version_matches"] is True
    assert isinstance(live_steps["bridge_ping"]["details"]["latency_ms"], float)

    # 3) test_piano_roll=True runs read-only export_only without hotkey fallback and clears on failure.
    staged = []

    def fake_stage(actions, **kw):
        staged.append((actions, kw))
        return {"ok": True, "trigger": "tools_menu", "state": {"noteCount": 7}}

    monkeypatch.setattr(file_bridge, "stage_and_run", fake_stage)
    pr_live = setup_service.setup_self_test(test_piano_roll=True)
    assert pr_live["ok"] is True
    assert len(staged) == 1
    assert staged[0][0] == [{"action": "export_only"}]
    assert staged[0][1]["clear_on_trigger_failure"] is True
    assert staged[0][1]["allow_hotkey_fallback"] is False
    pr_step = next(s for s in pr_live["steps"] if s["name"] == "piano_roll_diagnostics")
    assert pr_step["status"] == "pass"
    assert pr_step["details"]["live_trigger_tested"] is True
    assert pr_step["details"]["live_trigger_result"]["note_count"] == 7

    # 4) Invalid timeout_sec raises ValueError.
    for bad in (0, -2, float("nan"), True):
        with pytest.raises(ValueError, match="timeout_sec"):
            setup_service.setup_self_test(timeout_sec=bad)

    # 5) macOS virtual CoreMIDI source verifies heartbeat without spawning a second BridgeClient.
    monkeypatch.setattr(sys, "platform", "darwin")
    fl.outputs = []
    fl.running = 1
    monkeypatch.setattr(cli, "virtual_wake_available", lambda: True)
    monkeypatch.setattr(cli, "virtual_wake_port_name", lambda: "fLMCP")
    monkeypatch.setattr(
        setup_service,
        "capture_backends",
        lambda: {"platform": "darwin", "coreaudio_tap": {"available": True}},
    )
    monkeypatch.setattr(
        fl_windows,
        "piano_roll_trigger_diagnostics",
        lambda: {
            "platform": "darwin",
            "fl_window_found": True,
            "piano_roll_visible": True,
            "accessibility_trusted": True,
            "fl_frontmost": True,
            "frontmost_app": "FL Studio",
            "open_dialogs": [],
            "can_trigger": True,
        },
    )
    monkeypatch.setattr(
        bridge_client,
        "BridgeClient",
        lambda **kw: (_ for _ in ()).throw(AssertionError("must not open second virtual source")),
    )
    import time as _time
    (paths.bridge_dir() / "mcp_heartbeat.json").write_text(
        json.dumps({
            "ts": _time.time(),
            "protocol": cli.PROTOCOL,
            "bridge_version": __version__,
            "fl_version": "26.2.0",
            "api_version": 45,
            "midi_wakes": 3,
        }),
        encoding="utf-8",
    )
    mac_res = setup_service.setup_self_test()
    assert mac_res["ok"] is True
    assert all(s["status"] == "pass" for s in mac_res["steps"] if s["name"] != "audio_loopback")
    assert next(s for s in mac_res["steps"] if s["name"] == "audio_loopback")["status"] == "skipped"


def test_setup_fix_index_factory_patches_opt_in_and_graceful_skip(fl, monkeypatch):
    import types
    import fl_studio_mcp

    # Default (index_factory_patches=False) never touches factory_patches.
    res_default = setup_service.setup_fix()
    assert not any(a["action"] == "index_factory_patches" for a in res_default["actions"])

    # When factory_patches module is absent -> gracefully skipped.
    monkeypatch.delattr(fl_studio_mcp, "factory_patches", raising=False)
    monkeypatch.setitem(sys.modules, "fl_studio_mcp.factory_patches", None)
    res_missing = setup_service.setup_fix(index_factory_patches=True)
    pm_act = next(a for a in res_missing["actions"] if a["action"] == "index_factory_patches")
    assert pm_act["done"] is False and pm_act["skipped"] == "module_unavailable"

    # When factory_patches module exists: dry_run plans without calling, real run calls bootstrap.
    calls = []
    fake_mod = types.ModuleType("fl_studio_mcp.factory_patches")
    fake_mod.bootstrap_factory_patch_mine = lambda: (calls.append(True) or {"ok": True, "patches": 88})
    monkeypatch.setattr(fl_studio_mcp, "factory_patches", fake_mod, raising=False)
    monkeypatch.setitem(sys.modules, "fl_studio_mcp.factory_patches", fake_mod)

    dry = setup_service.setup_fix(dry_run=True, index_factory_patches=True)
    dry_act = next(a for a in dry["actions"] if a["action"] == "index_factory_patches")
    assert dry_act["would_do"] is True and calls == []

    real = setup_service.setup_fix(index_factory_patches=True)
    real_act = next(a for a in real["actions"] if a["action"] == "index_factory_patches")
    assert real_act["done"] is True and real_act["patches"] == 88 and calls == [True]

    # When FL factory presets folder is absent (FileNotFoundError) -> gracefully skipped.
    fake_mod.bootstrap_factory_patch_mine = lambda: (_ for _ in ()).throw(FileNotFoundError("no presets"))
    no_presets = setup_service.setup_fix(index_factory_patches=True)
    np_act = next(a for a in no_presets["actions"] if a["action"] == "index_factory_patches")
    assert np_act["done"] is False and np_act["skipped"] == "presets_not_found"


def test_setup_service_respects_lazy_path_guard(fl, monkeypatch):
    import types
    import fl_studio_mcp

    seen = []

    def deny(action, target=None):
        seen.append((action, target))
        raise PermissionError(f"blocked: {action}")

    guard_mod = types.ModuleType("fl_studio_mcp.path_guard")
    guard_mod.require_setup_write_allowed = deny
    monkeypatch.setattr(fl_studio_mcp, "path_guard", guard_mod, raising=False)
    monkeypatch.setitem(sys.modules, "fl_studio_mcp.path_guard", guard_mod)

    # Dry runs must NOT be blocked by the write guard.
    assert setup_service.setup_install_bridge(dry_run=True)["ok"] is True
    assert setup_service.setup_fix(dry_run=True)["dry_run"] is True
    assert seen == []

    # Real writes respect path_guard before touching files.
    with pytest.raises(PermissionError, match="blocked: install_bridge"):
        setup_service.setup_install_bridge()
    assert not _installed_bridge().exists()

    with pytest.raises(PermissionError, match="blocked: update_bridge"):
        setup_service.setup_update_bridge()
    assert not _installed_bridge().exists()

    with pytest.raises(PermissionError, match="blocked: setup_fix"):
        setup_service.setup_fix()
    assert not _installed_bridge().exists()
    assert [op for op, _ in seen] == ["install_bridge", "update_bridge", "setup_fix"]


def test_setup_self_test_imports_no_heavy_modules():
    code = textwrap.dedent(
        """
        import json, sys
        from fl_studio_mcp import setup_service
        json.dumps(setup_service.setup_self_test())
        heavy = [m for m in ('numpy', 'scipy', 'librosa', 'soundfile', 'sounddevice', 'onnxruntime',
                             'sklearn') if m in sys.modules]
        assert not heavy, heavy
        print('OK')
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == "OK", r.stderr


def test_self_test_piano_roll_never_wedges_queue_or_fires_hotkey(fl, tmp_path, monkeypatch):
    """[R2-H6] stage_and_run(clear_on_trigger_failure=True, allow_hotkey_fallback=False) keeps queue clear."""
    from fl_studio_mcp import bridge_client, file_bridge, fl_windows, keystroke

    cli.install_fl_files()
    pr_dir = paths.piano_roll_dir()
    req_file = pr_dir / "fLMCP_request.json"
    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: True)
    monkeypatch.setattr(
        setup_service,
        "capture_backends",
        lambda: {"platform": "win32", "wasapi_process": {"available": True, "windows_build": 26100}},
    )
    fl.running = 1

    class FakeBridge:
        def ping(self):
            return {"ok": True, "bridge_version": __version__, "fl_version": "26.2.0", "api_version": 45}

        def close(self):
            pass

    monkeypatch.setattr(bridge_client, "BridgeClient", lambda **kw: FakeBridge())
    monkeypatch.setattr(
        fl_windows,
        "piano_roll_trigger_diagnostics",
        lambda: {
            "platform": "win32",
            "fl_window_found": True,
            "piano_roll_visible": True,
            "caption_found": True,
            "caption_width": 600,
            "caption_height": 23,
            "dpi": 96,
            "open_dialogs": [],
            "can_trigger": True,
        },
    )

    hotkeys = []
    monkeypatch.setattr(keystroke, "send_hotkey_windows", lambda: hotkeys.append(True) or True)
    monkeypatch.setattr(
        fl_windows,
        "run_piano_roll_script",
        lambda script, folder, **_kw: {"ok": False, "reason": "menu did not open"},
    )

    res = setup_service.setup_self_test(test_piano_roll=True, timeout_sec=0.3)
    assert res["ok"] is False
    assert hotkeys == []  # hotkey fallback NEVER fired
    assert json.loads(req_file.read_text(encoding="utf-8")) == []
    # guard_piano_roll_actions must NOT be wedged afterward!
    with file_bridge.guard_piano_roll_actions(("patterns.select",)):
        pass

    # Even if run_piano_roll_script raises an unexpected exception, queue is cleared defensively.
    monkeypatch.setattr(
        fl_windows,
        "run_piano_roll_script",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    res_err = setup_service.setup_self_test(test_piano_roll=True, timeout_sec=0.3)
    assert res_err["ok"] is False
    assert json.loads(req_file.read_text(encoding="utf-8")) == []
    with file_bridge.guard_piano_roll_actions(("patterns.select",)):
        pass


def test_bootstrap_factory_patches_numeric_skipped_and_setup_fix_error_propagation(fl, monkeypatch):
    """[R2-H4 / R2-L11] Numeric `skipped` file count is not action-skipped; failed actions fail setup_fix."""
    import types
    import fl_studio_mcp

    fake_mod = types.ModuleType("fl_studio_mcp.factory_patches")
    fake_mod.bootstrap_factory_patch_mine = lambda: {
        "ok": True,
        "scanned": 72,
        "indexed": 50,
        "unchanged": 10,
        "skipped": 12,
        "errors": 0,
        "patches": {"channel": 45, "mixer": 15},
    }
    monkeypatch.setattr(fl_studio_mcp, "factory_patches", fake_mod, raising=False)
    monkeypatch.setitem(sys.modules, "fl_studio_mcp.factory_patches", fake_mod)

    res = setup_service.setup_fix(index_factory_patches=True)
    assert res["ok"] is True
    pm_act = next(a for a in res["actions"] if a["action"] == "index_factory_patches")
    assert pm_act["done"] is True
    assert pm_act.get("skipped") is None
    assert pm_act["skipped_files"] == 12
    assert pm_act["patches"] == {"channel": 45, "mixer": 15}

    # Explicit string / bool skip markers are still treated as action-skipped (not a failure).
    fake_mod.bootstrap_factory_patch_mine = lambda: {"ok": True, "skipped": "no_factory_dir"}
    res_skip = setup_service.setup_fix(index_factory_patches=True)
    pm_skip = next(a for a in res_skip["actions"] if a["action"] == "index_factory_patches")
    assert pm_skip["done"] is False and pm_skip["skipped"] == "no_factory_dir"
    assert res_skip["ok"] is True

    # Failed bootstrap (`ok=False` / `error`) must propagate ok=False on setup_fix even when after["ok"] is True!
    fake_mod.bootstrap_factory_patch_mine = lambda: {
        "ok": False,
        "skipped": 0,
        "patches": {"channel": 0, "mixer": 0},
        "error": "No FL Studio factory preset directories found",
    }
    res_fail = setup_service.setup_fix(index_factory_patches=True)
    assert res_fail["after"]["ok"] is True
    assert res_fail["ok"] is False
    pm_fail = next(a for a in res_fail["actions"] if a["action"] == "index_factory_patches")
    assert pm_fail["done"] is False and pm_fail["skipped_files"] == 0 and pm_fail.get("skipped") is None


def test_self_test_caption_missing_warning_and_fs_probe_oserror(fl, monkeypatch):
    """[R2-L11] Missing TNewCaption reports specific warning; broken FS probes never raise."""
    from fl_studio_mcp import bridge_client, fl_windows

    cli.install_fl_files()
    fl.running = 1

    class FakeBridge:
        def ping(self):
            return {"ok": True, "bridge_version": __version__, "fl_version": "26.2.0", "api_version": 45}

        def close(self):
            pass

    monkeypatch.setattr(bridge_client, "BridgeClient", lambda **kw: FakeBridge())
    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: True)
    monkeypatch.setattr(
        setup_service,
        "capture_backends",
        lambda: {"platform": "win32", "wasapi_process": {"available": True, "windows_build": 26100}},
    )
    monkeypatch.setattr(
        fl_windows,
        "piano_roll_trigger_diagnostics",
        lambda: {
            "platform": "win32",
            "fl_window_found": True,
            "piano_roll_visible": True,
            "caption_found": False,
            "caption_width": None,
            "caption_height": None,
            "dpi": 96,
            "open_dialogs": [],
            "can_trigger": False,
        },
    )

    rep = setup_service.setup_self_test()
    pr_step = next(s for s in rep["steps"] if s["name"] == "piano_roll_diagnostics")
    assert pr_step["status"] == "warn"
    assert "caption" in pr_step["summary"].lower()
    assert "not currently open" not in pr_step["summary"].lower()

    # When fl_window_found is False while bridge is live, never falsely claim "FL Studio window found".
    monkeypatch.setattr(
        fl_windows,
        "piano_roll_trigger_diagnostics",
        lambda: {
            "platform": "darwin",
            "fl_window_found": False,
            "piano_roll_visible": False,
            "accessibility_trusted": True,
            "fl_frontmost": False,
            "screen_locked": False,
            "open_dialogs": [],
            "can_trigger": False,
        },
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    rep_no_win = setup_service.setup_self_test()
    pr_no_win = next(s for s in rep_no_win["steps"] if s["name"] == "piano_roll_diagnostics")
    assert pr_no_win["status"] == "warn"
    assert "FL Studio window found" not in pr_no_win["summary"]

    # Locked macOS display session reports an explicit screen-lock warning.
    monkeypatch.setattr(
        fl_windows,
        "piano_roll_trigger_diagnostics",
        lambda: {
            "platform": "darwin",
            "fl_window_found": True,
            "piano_roll_visible": False,
            "accessibility_trusted": True,
            "fl_frontmost": False,
            "screen_locked": True,
            "open_dialogs": [],
            "can_trigger": False,
        },
    )
    rep_locked = setup_service.setup_self_test()
    pr_locked = next(s for s in rep_locked["steps"] if s["name"] == "piano_roll_diagnostics")
    assert pr_locked["status"] == "warn"
    assert "locked" in pr_locked["summary"].lower()
    monkeypatch.setattr(sys, "platform", "win32")

    # Broken filesystem probe in step 1 must return fail step without raising.
    monkeypatch.setattr(setup_service, "_script_pairs", lambda: (_ for _ in ()).throw(PermissionError("denied")))
    rep_err = setup_service.setup_self_test()
    assert rep_err["ok"] is False
    bf_step = next(s for s in rep_err["steps"] if s["name"] == "bridge_files")
    assert bf_step["status"] == "fail" and "denied" in bf_step["summary"]


def _wire_live_self_test(fl, monkeypatch, *, platform: str = "win32", ping_error: Exception | None = None):
    """Prepare a live 6-step environment so Step 7 (`audio_loopback`) scenarios can be tested cleanly."""
    from fl_studio_mcp import bridge_client, fl_windows

    cli.install_fl_files()
    monkeypatch.setattr(sys, "platform", platform)
    fl.running = 1

    class FakeBridge:
        def ping(self):
            if ping_error is not None:
                raise ping_error
            return {"ok": True, "bridge_version": __version__, "fl_version": "26.2.0", "api_version": 45}

        def close(self):
            pass

    monkeypatch.setattr(bridge_client, "BridgeClient", lambda **kw: FakeBridge())
    if platform == "win32":
        fl.outputs = ["fLMCP"]
        monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: True)
        monkeypatch.setattr(
            setup_service,
            "capture_backends",
            lambda: {
                "platform": "win32",
                "wasapi_process": {"available": True, "windows_build": 26100, "min_build": 19041},
                "wasapi_loopback": {"available": True},
            },
        )
        monkeypatch.setattr(
            fl_windows,
            "piano_roll_trigger_diagnostics",
            lambda: {
                "platform": "win32",
                "fl_window_found": True,
                "piano_roll_visible": True,
                "caption_found": True,
                "caption_height": 23,
                "dpi": 96,
                "open_dialogs": [],
                "can_trigger": True,
            },
        )
    else:
        fl.outputs = ["IAC Bus 1"]
        monkeypatch.setattr(
            setup_service,
            "capture_backends",
            lambda: {
                "platform": "darwin",
                "coreaudio_tap": {"available": True},
                "input": {"available": True},
            },
        )
        monkeypatch.setattr(
            fl_windows,
            "piano_roll_trigger_diagnostics",
            lambda: {
                "platform": "darwin",
                "fl_window_found": True,
                "piano_roll_visible": True,
                "accessibility_trusted": True,
                "fl_frontmost": True,
                "frontmost_app": "FL Studio",
                "open_dialogs": [],
                "can_trigger": True,
            },
        )


def _step7(report: dict) -> dict:
    return next(s for s in report["steps"] if s["name"] == "audio_loopback")


def test_self_test_audio_loopback_prerequisites(fl, monkeypatch):
    """Step 7 covers skipped default, missing_audio_extra, fl_not_running, bridge_offline, and no_backend."""
    from fl_studio_mcp import live_audio

    _wire_live_self_test(fl, monkeypatch, platform="win32")
    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("capture_live must not be called")),
    )

    # 1) Default (test_audio_loopback=False): skipped, 6-step ok=True preserved.
    default_rep = setup_service.setup_self_test()
    json.dumps(default_rep)
    assert default_rep["ok"] is True
    s7 = _step7(default_rep)
    assert s7["status"] == "skipped"
    assert s7["details"]["classification"] == "skipped"
    assert "test_audio_loopback=True" in s7["summary"]
    assert "hint" not in s7

    # 2) Missing [audio] extra (numpy/soundfile).
    monkeypatch.setattr(cli, "audio_extra_status", lambda modules=None: {m: m != "soundfile" for m in modules})
    rep_missing = setup_service.setup_self_test(test_audio_loopback=True)
    json.dumps(rep_missing)
    assert rep_missing["ok"] is True
    s7 = _step7(rep_missing)
    assert s7["status"] == "warn"
    assert s7["details"]["classification"] == "missing_audio_extra"
    assert s7["details"]["missing"] == ["soundfile"]
    assert 'pip install "flmcp-studio[audio]"' in s7["hint"]
    assert "flmcp-audio.mcpb" in s7["hint"]

    # Restore audio extra for remaining prerequisite checks.
    monkeypatch.setattr(cli, "audio_extra_status", lambda modules=None: {m: True for m in modules})

    # 3a) FL Studio closed -> fl_not_running.
    fl.running = 0
    rep_closed = setup_service.setup_self_test(test_audio_loopback=True)
    s7 = _step7(rep_closed)
    assert s7["status"] == "warn"
    assert s7["details"]["classification"] == "fl_not_running"
    assert "Play" in s7["hint"]

    # 3b) FL Studio running on Windows but bridge ping failed -> bridge_offline (not fl_not_running).
    _wire_live_self_test(fl, monkeypatch, platform="win32", ping_error=RuntimeError("bridge unavailable"))
    rep_ping_fail = setup_service.setup_self_test(test_audio_loopback=True)
    s7 = _step7(rep_ping_fail)
    assert s7["status"] == "warn"
    assert s7["details"]["classification"] == "bridge_offline"
    assert s7["details"]["fl_running"] is True
    assert s7["details"]["bridge_live"] is False
    assert "fLMCP Bridge" in s7["hint"]

    # 4a) Windows without wasapi_process -> no_backend (even if endpoint wasapi_loopback exists).
    _wire_live_self_test(fl, monkeypatch, platform="win32")
    monkeypatch.setattr(
        setup_service,
        "capture_backends",
        lambda: {
            "platform": "win32",
            "wasapi_process": {"available": False, "windows_build": 18363, "min_build": 19041},
            "wasapi_loopback": {"available": True},
        },
    )
    rep_no_win = setup_service.setup_self_test(test_audio_loopback=True)
    s7 = _step7(rep_no_win)
    assert s7["status"] == "warn"
    assert s7["details"]["classification"] == "no_backend"
    assert "Windows 10 2004+" in s7["hint"] and "WASAPI process loopback" in s7["hint"]

    # 4b) macOS without coreaudio_tap -> no_backend (even if input fallback exists).
    _wire_live_self_test(fl, monkeypatch, platform="darwin")
    monkeypatch.setattr(
        setup_service,
        "capture_backends",
        lambda: {
            "platform": "darwin",
            "coreaudio_tap": {"available": False},
            "input": {"available": True},
        },
    )
    rep_no_mac = setup_service.setup_self_test(test_audio_loopback=True)
    s7 = _step7(rep_no_mac)
    assert s7["status"] == "warn"
    assert s7["details"]["classification"] == "no_backend"
    assert "macOS 14.2+" in s7["hint"] and "BlackHole" in s7["hint"]


def test_self_test_audio_loopback_audible_silence_and_errors(fl, tmp_path, monkeypatch):
    """Step 7 covers audible pass, silent_possible_asio (Win), silent_or_permission (macOS), and exceptions."""
    from fl_studio_mcp import live_audio

    _wire_live_self_test(fl, monkeypatch, platform="win32")

    # 1) Audible live capture -> pass, cleans up temporary WAV file.
    calls = []
    tmp_wav = tmp_path / "flmcp-live-test.wav"
    tmp_wav.write_bytes(b"RIFFtest")

    def fake_audible(seconds, **kw):
        calls.append((seconds, kw))
        return {
            "ok": True,
            "backend": "wasapi_process_loopback",
            "isolated": True,
            "path": str(tmp_wav),
            "temporary": True,
            "capture_provenance": {
                "backend": "wasapi_process_loopback",
                "isolated_to_fl": True,
                "signal_quality": {"rms_db": -16.2, "peak_db": -8.4, "silence_ratio": 0.0, "usable": True},
            },
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_audible)
    rep_ok = setup_service.setup_self_test(test_audio_loopback=True)
    json.dumps(rep_ok)
    assert rep_ok["ok"] is True
    assert calls == [(0.6, {"strict_fl_only": True})]
    assert not tmp_wav.exists()  # temporary WAV cleaned up
    s7 = _step7(rep_ok)
    assert s7["status"] == "pass"
    assert s7["details"]["classification"] == "audible"
    assert s7["details"]["backend"] == "wasapi_process_loopback"
    assert s7["details"]["peak_db"] == -8.4
    assert s7["details"]["source_isolated"] is True

    # 2) Windows silence (both peak_db=None and peak_db=-60.0 boundary) -> silent_possible_asio.
    for silent_peak in (None, -60.0):
        monkeypatch.setattr(
            live_audio,
            "capture_live",
            lambda _s, _p=silent_peak, **_kw: {
                "ok": True,
                "backend": "wasapi_process_loopback",
                "isolated": True,
                "silent_capture": True,
                "capture_provenance": {
                    "backend": "wasapi_process_loopback",
                    "isolated_to_fl": True,
                    "signal_quality": {"rms_db": None, "peak_db": _p, "silence_ratio": 1.0, "usable": False},
                },
            },
        )
        rep_win_silent = setup_service.setup_self_test(test_audio_loopback=True)
        assert rep_win_silent["ok"] is True
        s7 = _step7(rep_win_silent)
        assert s7["status"] == "warn"
        assert s7["details"]["classification"] == "silent_possible_asio"
        assert "FL Studio ASIO" in s7["hint"]
        assert "Options -> Audio Settings -> Device" in s7["hint"]
        assert "Focusrite" in s7["hint"]

    # 3) macOS silence -> silent_or_permission.
    _wire_live_self_test(fl, monkeypatch, platform="darwin")
    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda _s, **_kw: {
            "ok": True,
            "backend": "coreaudio_tap",
            "isolated_pid": 4242,
            "silent_capture": True,
            "capture_provenance": {
                "backend": "coreaudio_tap",
                "isolated_to_fl": True,
                "signal_quality": {"rms_db": None, "peak_db": -72.5, "silence_ratio": 1.0, "usable": False},
            },
        },
    )
    rep_mac_silent = setup_service.setup_self_test(test_audio_loopback=True)
    assert rep_mac_silent["ok"] is True
    s7 = _step7(rep_mac_silent)
    assert s7["status"] == "warn"
    assert s7["details"]["classification"] == "silent_or_permission"
    assert "Screen & System Audio Recording" in s7["hint"]
    assert "BlackHole" in s7["hint"]

    # 4) Permission exception on macOS -> permission_needed (never raises).
    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeError(
                "CoreAudio Process Tap timed out — approve the macOS 'System Audio Recording Only' permission"
            )
        ),
    )
    rep_perm = setup_service.setup_self_test(test_audio_loopback=True, timeout=2.0)
    assert rep_perm["ok"] is True
    s7 = _step7(rep_perm)
    assert s7["status"] == "warn"
    assert s7["details"]["classification"] == "permission_needed"
    assert "Screen & System Audio Recording" in s7["hint"]

    # Explicit PermissionError also classifies as permission_needed.
    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("Screen Recording denied")),
    )
    rep_perm2 = setup_service.setup_self_test(test_audio_loopback=True)
    assert _step7(rep_perm2)["details"]["classification"] == "permission_needed"

    # 5) WASAPI / ASIO exception on Windows -> capture_error with FL Studio ASIO remediation (never raises).
    _wire_live_self_test(fl, monkeypatch, platform="win32")
    monkeypatch.setattr(
        live_audio,
        "capture_live",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            RuntimeError("FL-only WASAPI process loopback failed: exclusive ASIO device")
        ),
    )
    rep_err = setup_service.setup_self_test(test_audio_loopback=True)
    assert rep_err["ok"] is True
    s7 = _step7(rep_err)
    assert s7["status"] == "warn"
    assert s7["details"]["classification"] == "capture_error"
    assert "FL Studio ASIO" in s7["hint"]


def test_doctor_self_test_audio_cli_wiring(monkeypatch, capsys):
    """`flmcp doctor --self-test --audio` and `flmcp doctor --audio` forward test_audio_loopback=True."""
    calls: list[dict] = []

    def fake_self_test(**kw):
        calls.append(dict(kw))
        audio_on = bool(kw.get("test_audio_loopback"))
        step7 = (
            {
                "name": "audio_loopback",
                "status": "warn",
                "summary": "Captured silence via wasapi_process_loopback — FL may be stopped or using exclusive ASIO",
                "details": {"classification": "silent_possible_asio"},
                "hint": "Switch FL's Options -> Audio Settings -> Device to 'FL Studio ASIO'.",
            }
            if audio_on
            else {
                "name": "audio_loopback",
                "status": "skipped",
                "summary": "Skipped (pass test_audio_loopback=True / --audio to verify live FL audio loopback)",
                "details": {"classification": "skipped"},
            }
        )
        return {
            "ok": True,
            "summary": "Self-test passed (6 pass, 1 warn, 0 skipped)" if audio_on else "Self-test passed (6 pass, 0 warn, 1 skipped)",
            "steps": [
                {"name": "bridge_files", "status": "pass", "summary": "scripts up to date"},
                step7,
            ],
            "next_steps": [step7["hint"]] if audio_on else ["All live checks passed."],
        }

    monkeypatch.setattr(setup_service, "setup_self_test", fake_self_test)

    # Without --audio: setup_self_test called with no args, Step 7 displayed as [skip].
    assert cli.main(["doctor", "--self-test"]) == 0
    out_default = capsys.readouterr().out
    assert calls[-1] == {}
    assert "[skip] audio_loopback:" in out_default

    # With --self-test --audio: forwards test_audio_loopback=True and displays Step 7 + hint.
    assert cli.main(["doctor", "--self-test", "--audio"]) == 0
    out_audio = capsys.readouterr().out
    assert calls[-1] == {"test_audio_loopback": True}
    assert "[warn] audio_loopback:" in out_audio
    assert "FL Studio ASIO" in out_audio

    # With --audio alone: also runs setup_self_test(test_audio_loopback=True) cleanly.
    assert cli.main(["doctor", "--audio"]) == 0
    out_standalone = capsys.readouterr().out
    assert calls[-1] == {"test_audio_loopback": True}
    assert "Live self-test" in out_standalone
    assert "[warn] audio_loopback:" in out_standalone


def test_self_test_audio_loopback_macos_virtual_coremidi_runs_when_fl_running(fl, tmp_path, monkeypatch):
    """[MR2-M6] On macOS, CoreAudio Process Tap isolates OsxFL directly without needing the MIDI bridge."""
    from fl_studio_mcp import bridge_client, live_audio

    _wire_live_self_test(fl, monkeypatch, platform="darwin")
    # Virtual CoreMIDI mode with NO heartbeat -> Step 3 bridge_ping warns (bridge_live=False).
    fl.outputs = []
    monkeypatch.setattr(cli, "virtual_wake_available", lambda: True)
    monkeypatch.setattr(cli, "virtual_wake_port_name", lambda: "fLMCP")
    monkeypatch.setattr(
        bridge_client,
        "BridgeClient",
        lambda **kw: (_ for _ in ()).throw(AssertionError("must not open second virtual source")),
    )
    hb_path = paths.bridge_dir() / "mcp_heartbeat.json"
    if hb_path.exists():
        hb_path.unlink()

    capture_calls: list[tuple[float, dict]] = []
    tmp_wav = tmp_path / "mac-tap.wav"
    tmp_wav.write_bytes(b"RIFFmac")

    def fake_mac_capture(seconds, **kw):
        capture_calls.append((seconds, kw))
        return {
            "ok": True,
            "backend": "coreaudio_tap",
            "isolated": True,
            "path": str(tmp_wav),
            "temporary": True,
            "capture_provenance": {
                "backend": "coreaudio_tap",
                "isolated_to_fl": True,
                "signal_quality": {"rms_db": -14.0, "peak_db": -6.5, "silence_ratio": 0.0, "usable": True},
            },
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_mac_capture)

    fl.running = 1
    rep = setup_service.setup_self_test(test_audio_loopback=True)
    json.dumps(rep)
    assert rep["ok"] is True
    by_name = {s["name"]: s for s in rep["steps"]}
    assert by_name["bridge_ping"]["status"] == "warn"
    assert by_name["audio_loopback"]["status"] == "pass"
    assert by_name["audio_loopback"]["details"]["classification"] == "audible"
    assert by_name["audio_loopback"]["details"]["backend"] == "coreaudio_tap"
    assert capture_calls == [(0.6, {"strict_fl_only": True})]
    assert not tmp_wav.exists()

    # When FL Studio is NOT running on macOS, Step 7 still skips with fl_not_running without capturing.
    capture_calls.clear()
    fl.running = 0
    rep_closed = setup_service.setup_self_test(test_audio_loopback=True)
    s7_closed = _step7(rep_closed)
    assert s7_closed["status"] == "warn"
    assert s7_closed["details"]["classification"] == "fl_not_running"
    assert capture_calls == []
