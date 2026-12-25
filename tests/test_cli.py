import json
import re
import sys
import time

import pytest

from fl_studio_mcp import cli


def test_bundled_bridge_scripts_found():
    d = cli.bundled_bridge_dir()
    assert (d / cli.BRIDGE_SCRIPT).is_file()
    assert (d / "piano_roll" / cli.PIANO_ROLL_SCRIPT).is_file()
    assert cli.script_version(d / cli.BRIDGE_SCRIPT) == cli.__version__


def test_server_command_modes():
    cmd, args = cli.server_command("python")
    assert args == ["-m", "fl_studio_mcp"]
    assert cli.server_command("uvx") == ("uvx", ["flmcp-studio"])


def test_write_client_config_merges_and_replaces_legacy(tmp_path):
    path = tmp_path / "claude_desktop_config.json"
    path.write_text(json.dumps({
        "theme": "dark",
        "mcpServers": {"other": {"command": "x"}, "fl-studio-mcp": {"command": "old"}},
    }))
    client = cli.Client("claude-desktop", "Claude Desktop", path, "mcpServers")
    cli.write_client_config(client, "py", ["-m", "fl_studio_mcp"])
    data = json.loads(path.read_text())
    assert data["theme"] == "dark"
    assert data["mcpServers"]["other"] == {"command": "x"}
    assert "fl-studio-mcp" not in data["mcpServers"]
    assert data["mcpServers"]["flmcp"] == {"command": "py", "args": ["-m", "fl_studio_mcp"]}
    assert (tmp_path / "claude_desktop_config.json.flmcp.bak").exists()

    assert "removed flmcp" in cli.remove_client_config(client)
    assert "flmcp" not in json.loads(path.read_text())["mcpServers"]


def test_vscode_entry_uses_servers_and_stdio(tmp_path):
    path = tmp_path / "mcp.json"
    client = cli.Client("vscode", "VS Code", path, "servers")
    cli.write_client_config(client, "uvx", ["flmcp"])
    assert json.loads(path.read_text())["servers"]["flmcp"]["type"] == "stdio"


def test_invalid_client_json_is_left_alone(tmp_path):
    path = tmp_path / "mcp.json"
    path.write_text("{not json")
    client = cli.Client("cursor", "Cursor", path, "mcpServers")
    assert "not valid JSON" in cli.write_client_config(client, "uvx", ["flmcp"])
    assert path.read_text() == "{not json"


def test_config_snippets_cover_clients():
    text = cli.config_snippets("uvx", ["flmcp-studio"])
    assert "claude mcp add --scope user flmcp -- uvx flmcp-studio" in text
    assert "[mcp_servers.flmcp]" in text


def test_doctor_reports_missing_and_stale(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "midi_output_names", lambda: [])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [])
    monkeypatch.setattr(cli, "fl_is_running", lambda: False)
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "bridge script missing" in out and "no heartbeat" in out

    (tmp_path / cli.BRIDGE_SCRIPT).write_bytes(
        (cli.bundled_bridge_dir() / cli.BRIDGE_SCRIPT).read_bytes())
    (tmp_path / "mcp_heartbeat.json").write_text(json.dumps({"ts": time.time() - 60}))
    from fl_studio_mcp import bridge_client
    monkeypatch.setattr(bridge_client, "BridgeClient",
                        lambda **kw: _FakeBridge(error=RuntimeError("bridge unavailable")))
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "[ok]   bridge script" in out and "old" in out


class _FakeBridge:
    def __init__(self, result=None, error=None, **_):
        self.result, self.error = result, error

    def ping(self):
        if self.error:
            raise self.error
        return self.result

    def close(self):
        pass


def test_doctor_accepts_wake_only_bridge_with_stale_heartbeat(tmp_path, monkeypatch, capsys):
    """FL 2026 never calls OnIdle, so the heartbeat ages between calls; ping decides."""
    from fl_studio_mcp import __version__, bridge_client

    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [
        {"fl": "FL Studio 26", "port": "fLMCP", "ScriptFolder": "fLMCP Bridge", "Enabled": "1"}])
    monkeypatch.setattr(cli, "fl_is_running", lambda: True)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 1)
    (tmp_path / cli.BRIDGE_SCRIPT).write_bytes(
        (cli.bundled_bridge_dir() / cli.BRIDGE_SCRIPT).read_bytes())
    (tmp_path / "mcp_heartbeat.json").write_text(json.dumps(
        {"ts": time.time() - 600, "idle_calls": 0, "fl_version": "26.1.7", "api_version": 45}))
    monkeypatch.setattr(bridge_client, "BridgeClient",
                        lambda **kw: _FakeBridge({"bridge_version": __version__}))
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "user"))
    cli.install_fl_files()
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "answered in" in out and "MIDI wakes only" in out and "All good." in out

    monkeypatch.setattr(bridge_client, "BridgeClient",
                        lambda **kw: _FakeBridge(error=RuntimeError("bridge unavailable")))
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "ping failed" in out and re.search(r"\b6\d\ds old", out)


@pytest.mark.parametrize(("instances", "age", "wakes", "expected"), [
    (0, 0, 1, 1), (1, 60, 1, 1), (1, 0, 0, 1), (1, 0, 1, 0),
])
def test_doctor_virtual_source_requires_running_fl_and_fresh_midi_wake(
        tmp_path, monkeypatch, capsys, instances, age, wakes, expected):
    from types import SimpleNamespace

    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path / "bridge"))
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("FLMCP_MAC_REG_XML", str(tmp_path / "reg.xml"))
    monkeypatch.setenv("FLMCP_MIDI_PORT", "virtual")
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform="darwin", version=sys.version))
    monkeypatch.setattr(cli, "midi_output_names", lambda: [])
    monkeypatch.setattr(cli, "virtual_wake_available", lambda: True)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: instances)
    cli.install_fl_files()
    (tmp_path / "bridge" / "mcp_heartbeat.json").write_text(json.dumps({
        "ts": time.time() - age, "protocol": cli.PROTOCOL, "bridge_version": cli.__version__, "midi_wakes": wakes,
    }))
    assert cli.cmd_doctor(SimpleNamespace(fix=False)) == expected
    output = capsys.readouterr().out
    assert ("All good." in output) is (expected == 0)
    assert ("Virtual CoreMIDI delivery is unverified" in output) is (expected != 0)


@pytest.mark.skipif(sys.platform != "win32", reason="doctor checks FL's MIDI settings only on Windows")
def test_doctor_flags_two_fl_instances(tmp_path, monkeypatch, capsys):
    """Two FL processes share the bridge folder and race for every command."""
    from fl_studio_mcp import __version__, bridge_client

    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [
        {"fl": "FL Studio 26", "port": "fLMCP", "ScriptFolder": "fLMCP Bridge", "Enabled": "1"}])
    monkeypatch.setattr(cli, "fl_is_running", lambda: True)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 2)
    (tmp_path / cli.BRIDGE_SCRIPT).write_bytes(
        (cli.bundled_bridge_dir() / cli.BRIDGE_SCRIPT).read_bytes())
    (tmp_path / "mcp_heartbeat.json").write_text(json.dumps(
        {"ts": time.time(), "idle_calls": 0, "fl_version": "26.1.7", "api_version": 45}))
    monkeypatch.setattr(bridge_client, "BridgeClient",
                        lambda **kw: _FakeBridge({"bridge_version": __version__}))
    assert cli.main(["doctor"]) == 1
    assert "2 FL Studio instances are running" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform != "win32", reason="FL registry settings are Windows-only")
def test_enable_fl_controller_sets_script_type(monkeypatch):
    """FL only loads ScriptFolder when Type marks the input as a script controller."""
    import contextlib
    import winreg

    written: dict[str, dict[str, str]] = {}

    @contextlib.contextmanager
    def create_key(_hive, path):
        yield written.setdefault(path, {})

    monkeypatch.setattr(cli, "_fl_registry_roots", lambda: [r"Software\Image-Line\FL Studio 26"])
    monkeypatch.setattr(winreg, "CreateKey", create_key)
    monkeypatch.setattr(winreg, "SetValueEx", lambda key, name, _r, _t, value: key.__setitem__(name, value))
    keys = cli.enable_fl_controller("fLMCP")
    assert keys == [r"Software\Image-Line\FL Studio 26\Devices\MIDI input\fLMCP"]
    assert written[keys[0]] == {"Type": "-3", "ScriptFolder": "fLMCP Bridge", "Enabled": "1"}


@pytest.mark.skipif(sys.platform != "win32", reason="doctor checks FL's MIDI settings only on Windows")
def test_doctor_flags_bridge_input_without_script_type(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [
        {"fl": "FL Studio 26", "port": "fLMCP", "Type": "0",
         "ScriptFolder": "fLMCP Bridge", "Enabled": "1"}])
    monkeypatch.setattr(cli, "fl_is_running", lambda: False)
    cli.main(["doctor"])
    out = capsys.readouterr().out
    assert "controller type is not a script (Type=0)" in out

def test_codex_install_remove_preserves_other_tables_and_first_backup(tmp_path, monkeypatch):
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "fl"))
    cli.paths.settings_dir().mkdir(parents=True)
    client = next(c for c in cli.known_clients() if c.key == "codex")
    client.path.parent.mkdir()
    other = b'# user config\r\nmodel = """abc\r\n[mcp_servers.flmcp]\r\n"""\r\n[features]\r\nfoo = true\r\n'
    client.path.write_bytes(other)
    assert cli.main(["install", "--no-midi", "--client", "codex", "--command", "python"]) == 0
    assert client.path.read_bytes().startswith(other)
    assert client.path.with_name("config.toml.flmcp.bak").read_bytes() == other
    cli.write_client_config(client, "uvx", ["flmcp-studio"])
    assert 'command = "uvx"' in client.path.read_text()
    cli.remove_client_config(client)
    assert client.path.read_bytes() == other
    client.path.write_bytes(b"[broken")
    assert "skipped" in cli.write_client_config(client, "uvx", [])
    assert client.path.read_bytes() == b"[broken"


def test_default_install_registers_existing_codex_home(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "fl"))
    cli.paths.settings_dir().mkdir(parents=True)
    (tmp_path / ".codex").mkdir()
    monkeypatch.setattr(cli, "known_clients", lambda: [cli.Client("codex", "Codex", tmp_path / ".codex/config.toml", "")])
    monkeypatch.setattr(cli, "register_claude_code", lambda *a: "skipped")
    cli.main(["install", "--no-midi"])
    assert "[mcp_servers.flmcp]" in (tmp_path / ".codex/config.toml").read_text()


def test_mac_doctor_and_script_repair(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FLMCP_MAC_REG_XML", str(tmp_path / "reg.xml"))
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["Keyboard"])
    monkeypatch.setattr(cli, "virtual_wake_available", lambda: True)
    monkeypatch.delenv("FLMCP_MIDI_PORT", raising=False)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 0)
    cli.main(["doctor", "--fix"])
    out = capsys.readouterr().out
    assert "zero-config virtual CoreMIDI source 'fLMCP' is available" in out
    assert "IAC Driver bus is optional" in out and "is not running" in out
    piano = cli.paths.piano_roll_dir() / cli.PIANO_ROLL_SCRIPT
    piano.write_text("old")
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["IAC Bus 1"])
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 2)
    cli.main(["doctor", "--fix"])
    out = capsys.readouterr().out
    assert "wake port available: IAC Bus 1" in out and "2 FL Studio instances" in out
    assert piano.read_bytes() == (cli.bundled_bridge_dir() / "piano_roll" / piano.name).read_bytes()


def test_mac_doctor_does_not_create_a_second_virtual_source(tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    from fl_studio_mcp import bridge_client

    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FLMCP_MAC_REG_XML", str(tmp_path / "reg.xml"))
    monkeypatch.setenv("FLMCP_MIDI_PORT", "virtual")
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["IAC Bus 1"])
    monkeypatch.setattr(cli, "virtual_wake_available", lambda: True)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 1)
    unexpected_client = Mock()
    monkeypatch.setattr(bridge_client, "BridgeClient", unexpected_client)
    cli.install_fl_files()
    (cli.paths.bridge_dir() / "mcp_heartbeat.json").write_text(json.dumps({"ts": time.time() - 60}))
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "virtual CoreMIDI source 'fLMCP'" in out and "Run fl_ping in your AI app" in out
    unexpected_client.assert_not_called()


def test_loopmidi_winget_opt_in_and_error_fallback(tmp_path, monkeypatch, capsys):
    from subprocess import CompletedProcess
    from fl_studio_mcp import setup_service

    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli, "loopmidi_exe", lambda: None)
    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: None)
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [])
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(cli, "midi_output_names", lambda: [])
    monkeypatch.setattr(cli, "ensure_loopmidi_port", lambda p: "checked")
    monkeypatch.setattr(cli, "enable_fl_controller", lambda p: pytest.fail("FL is open"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: "winget")
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        return CompletedProcess(cmd, 1)
    monkeypatch.setattr(cli.subprocess, "run", run)
    cli.main(["doctor", "--fix"])
    assert calls == []
    cli.main(["doctor", "--fix", "--install-loopmidi"])
    assert calls == [["winget", "install", "--id", "TobiasErichsen.loopMIDI", "--exact"]]
    assert cli.LOOPMIDI_URL in capsys.readouterr().out
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli.LOOPMIDI_URL in cli.install_loopmidi()


def test_pip_free_toml_reader_loads_vendored_package(tmp_path, monkeypatch):
    import sys
    import zipfile
    from fl_studio_mcp import codex_config

    wheel = tmp_path / "pip-test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("pip/_vendor/tomli/__init__.py", "from .decoder import loads")
        archive.writestr("pip/_vendor/tomli/decoder.py", "def loads(s): return {'example': s}")
    monkeypatch.delitem(sys.modules, "tomli", raising=False)
    before = list(sys.path)
    try:
        assert codex_config._wheel_reader(wheel)("config") == {"example": "config"}
        assert sys.path == before
    finally:
        sys.modules.pop("tomli", None)
        sys.modules.pop("tomli.decoder", None)


def test_loopmidi_repair_waits_for_exact_destination(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    writes, starts = [], []
    registry = SimpleNamespace(HKEY_CURRENT_USER=0, REG_DWORD=4, CreateKey=lambda *_: nullcontext(1),
                               SetValueEx=lambda *args: writes.append(args))
    monkeypatch.setitem(sys.modules, "winreg", registry)
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli, "loopmidi_exe", lambda: tmp_path / "loopMIDI.exe")
    outputs = iter([["fLMCP keyboard"], [], ["fLMCP"]])
    monkeypatch.setattr(cli, "midi_output_names", lambda: next(outputs))
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda cmd, **kw: starts.append(cmd))
    assert "is available" in cli.ensure_loopmidi_port()
    assert len(starts) == 1 and writes == [(1, "fLMCP", 0, 4, 1)]
    monkeypatch.setattr(cli, "midi_output_names", lambda: [])
    assert "Restart loopMIDI" in cli.ensure_loopmidi_port()


def test_audio_extra_status_locates_without_importing(monkeypatch):
    status = cli.audio_extra_status(("json", "flmcp_definitely_missing_module"))
    assert status == {"json": True, "flmcp_definitely_missing_module": False}
    assert "flmcp_definitely_missing_module" not in sys.modules

    names = ("numpy", "scipy", "soundfile", "sounddevice", "librosa")
    assert cli.AUDIO_EXTRA_MODULES == names
    for loaded in [m for m in sys.modules if m.split(".")[0] in names]:
        monkeypatch.delitem(sys.modules, loaded)
    assert set(cli.audio_extra_status()) == set(names)
    assert not [m for m in sys.modules if m.split(".")[0] in names]  # located, never imported


def test_patch_mine_status_reads_row_count_read_only(tmp_path, monkeypatch):
    import sqlite3

    db = tmp_path / "patch_mine.sqlite3"
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(db))
    assert cli.patch_mine_status() == {"path": str(db), "exists": False, "patches": None}
    assert not db.exists()  # Checking must not create the index.

    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE patches (id INTEGER PRIMARY KEY, name TEXT)")
    conn.executemany("INSERT INTO patches(name) VALUES (?)", [("Sub 808",), ("Pad",), ("Lead",)])
    conn.commit()
    conn.close()
    before = db.read_bytes()
    info = cli.patch_mine_status()
    assert info["exists"] and info["patches"] == 3 and "error" not in info
    assert db.read_bytes() == before

    db.write_bytes(b"not a database")
    broken = cli.patch_mine_status()
    assert broken["exists"] and broken["patches"] is None and broken["error"]


@pytest.mark.parametrize(("persist", "path", "expected"), [
    ("", "", (False, None)),
    ("0", "", (False, None)),
    ("1", "", (True, "default")),
    ("yes", "", (True, "default")),
    ("", "custom.json", (True, "custom")),
])
def test_journal_status_mirrors_server_env(tmp_path, monkeypatch, persist, path, expected):
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.delenv("FLMCP_STATE_DIR", raising=False)
    monkeypatch.setenv("FLMCP_JOURNAL_PERSIST", persist)
    monkeypatch.setenv("FLMCP_JOURNAL_PATH", str(tmp_path / path) if path else "")
    status = cli.journal_status()
    assert status["persistent"] is expected[0]
    if expected[1] == "default":
        assert status["path"] == str(tmp_path / "action_journal.json")
    elif expected[1] == "custom":
        assert status["path"] == str(tmp_path / "custom.json")
    else:
        assert status["path"] is None


@pytest.mark.parametrize(
    ("env", "expected_persist", "expected_kind"),
    [
        ({}, True, "home_state"),
        ({"FLMCP_PERSIST_STATE": "0"}, False, None),
        ({"FLMCP_STATE_DIR": "STATE"}, True, "state"),
        ({"FLMCP_PERSIST_STATE": "1"}, True, "home_state"),
        ({"FLMCP_STATE_DIR": "STATE", "FLMCP_JOURNAL_PERSIST": "0"}, False, None),
        ({"FLMCP_PERSIST_STATE": "1", "FLMCP_JOURNAL_PERSIST": "false"}, False, None),
        ({"FLMCP_STATE_DIR": "STATE", "FLMCP_PERSIST_STATE": "0"}, False, None),
        ({"FLMCP_STATE_DIR": "STATE", "FLMCP_PERSIST_STATE": "0", "FLMCP_JOURNAL_PERSIST": "1"}, True, "bridge"),
        ({"FLMCP_STATE_DIR": "STATE", "FLMCP_JOURNAL_PERSIST": "0", "FLMCP_JOURNAL_PATH": "CUSTOM"}, True, "custom"),
        ({"FLMCP_PERSIST_STATE": "1", "FLMCP_JOURNAL_PATH": "CUSTOM"}, True, "custom"),
    ],
)
def test_journal_status_matches_server_make_journal_precedence(tmp_path, monkeypatch, env, expected_persist, expected_kind):
    """[R2-L10] cli.journal_status() must mirror server.main() / _make_journal() env precedence."""
    from fl_studio_mcp import server as server_mod

    fake_home = tmp_path / "home"
    bridge_dir = tmp_path / "bridge"
    state_dir = tmp_path / "state_dir"
    custom_path = tmp_path / "custom_journal.json"
    fake_home.mkdir()
    bridge_dir.mkdir()

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(bridge_dir))
    for var in ("FLMCP_PERSIST_STATE", "FLMCP_STATE_DIR", "FLMCP_JOURNAL_PERSIST", "FLMCP_JOURNAL_PATH"):
        monkeypatch.delenv(var, raising=False)
    for k, v in env.items():
        if v == "STATE":
            monkeypatch.setenv(k, str(state_dir))
        elif v == "CUSTOM":
            monkeypatch.setenv(k, str(custom_path))
        else:
            monkeypatch.setenv(k, v)

    status = cli.journal_status()
    assert status["persistent"] is expected_persist

    # Simulate server.main() default (FLMCP_PERSIST_STATE=1 when unset) before _make_journal()
    if not env:
        monkeypatch.setenv("FLMCP_PERSIST_STATE", "1")
    journal = server_mod._make_journal()
    assert (journal.persist_path is not None) is expected_persist
    if expected_kind is None:
        assert status["path"] is None and journal.persist_path is None
    elif expected_kind == "state":
        want = str(state_dir / "action_journal.json")
        assert status["path"] == want and str(journal.persist_path) == want
    elif expected_kind == "home_state":
        want = str(fake_home / ".flmcp" / "state" / "action_journal.json")
        assert status["path"] == want and str(journal.persist_path) == want
    elif expected_kind == "bridge":
        want = str(bridge_dir / "action_journal.json")
        assert status["path"] == want and str(journal.persist_path) == want
    elif expected_kind == "custom":
        want = str(custom_path)
        assert status["path"] == want and str(journal.persist_path) == want


@pytest.mark.parametrize("version,expected", [
    ((26, 1, 9), "[..]   FL Studio 26.1.9 detected. Update to FL Studio 2026.2+"),
    ((26, 2, 0), "[ok]   FL Studio 26.2+ detected (26.2.0)"),
    ((27, 0, 0), "[ok]   FL Studio 26.2+ detected (27.0.0)"),
    ((0, 0, 0), None),
    (None, None),
])
def test_doctor_security_notice_is_informational(tmp_path, monkeypatch, capsys, version, expected):
    monkeypatch.setattr(cli, "installed_fl_version", lambda: version)
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(tmp_path / "missing.sqlite3"))
    assert cli._doctor_v1_features() is None
    out = capsys.readouterr().out
    assert "[!!]" not in out
    if expected:
        assert expected in out and "ans=1020" in out
        assert ("25 FX slots" in out) == (version >= (26, 2, 0))
    else:
        assert "ans=1020" not in out


@pytest.mark.parametrize("raw,expected", [
    ("26.1.7.1234", (26, 1, 7)), ("2026.2", (26, 2, 0)), ("unknown", None),
])
def test_installed_fl_version_from_bundle(tmp_path, monkeypatch, raw, expected):
    import plistlib

    exe = tmp_path / "FL Studio 2026.app" / "Contents" / "MacOS" / "OsxFL"
    exe.parent.mkdir(parents=True)
    exe.touch()
    monkeypatch.setenv("FLMCP_FL_BINARY", str(exe))
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    assert cli.installed_fl_version() is None
    plist = exe.parent.parent / "Info.plist"
    plist.write_bytes(plistlib.dumps({"CFBundleShortVersionString": raw}))
    assert cli.installed_fl_version() == expected


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows version resources")
def test_installed_fl_version_reads_windows_metadata(monkeypatch):
    # CPython encodes the release level in the third word of its file version.
    monkeypatch.setenv("FLMCP_FL_BINARY", sys._base_executable)
    version = cli.installed_fl_version()
    assert version is not None and version[:2] == sys.version_info[:2]


def test_doctor_reports_v1_features_without_counting_problems(tmp_path, monkeypatch, capsys):
    import sqlite3

    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(tmp_path / "missing.sqlite3"))
    monkeypatch.delenv("FLMCP_JOURNAL_PERSIST", raising=False)
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    monkeypatch.setattr(cli, "AUDIO_EXTRA_MODULES", ("json", "flmcp_definitely_missing_module"))
    cli._doctor_v1_features()
    out = capsys.readouterr().out
    assert "Features & optional extras" in out
    assert "[audio] extra missing: flmcp_definitely_missing_module" in out
    assert 'pip install "flmcp-studio[audio]"' in out
    assert "Patch Mine index not built yet" in out and "plugin_patch_mine_index" in out
    assert "Action Journal is in memory" in out and "FLMCP_JOURNAL_PERSIST" in out
    assert "[!!]" not in out

    db = tmp_path / "pm.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE patches (id INTEGER PRIMARY KEY)")
    conn.executemany("INSERT INTO patches DEFAULT VALUES", [()] * 2)
    conn.commit()
    conn.close()
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(db))
    monkeypatch.setenv("FLMCP_JOURNAL_PERSIST", "1")
    monkeypatch.setattr(cli, "AUDIO_EXTRA_MODULES", ("json",))
    cli._doctor_v1_features()
    out = capsys.readouterr().out
    assert "[ok]   [audio] extra installed (json)" in out
    assert f"[ok]   Patch Mine index: 2 patch(es) at {db}" in out
    assert f"Action Journal persists across restarts: {tmp_path / 'action_journal.json'}" in out


@pytest.mark.skipif(sys.platform != "win32", reason="process loopback exists only on Windows")
@pytest.mark.parametrize(("available", "build", "expected"), [
    (True, 26100, "[ok]   FL-only WASAPI process loopback available (Windows build 26100)"),
    (False, 18363, "falls back to endpoint loopback"),
])
def test_doctor_reports_windows_process_loopback(tmp_path, monkeypatch, capsys, available, build, expected):
    from fl_studio_mcp import win_process_loopback as wpl

    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(tmp_path / "missing.sqlite3"))
    monkeypatch.setattr(wpl, "process_loopback_available", lambda: available)
    monkeypatch.setattr(wpl, "windows_build_number", lambda: build)
    cli._doctor_v1_features()
    out = capsys.readouterr().out
    assert expected in out
    if not available:
        assert "build 18363" in out and "19041" in out


def test_patch_mine_status_treats_empty_or_tableless_db_as_not_built(tmp_path, monkeypatch):
    import sqlite3

    db = tmp_path / "patch_mine.sqlite3"
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(db))
    db.write_bytes(b"")
    assert cli.patch_mine_status() == {"path": str(db), "exists": False, "patches": None}

    db.unlink()
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.commit()
    conn.close()
    assert cli.patch_mine_status() == {"path": str(db), "exists": False, "patches": None}


def test_doctor_survives_a_cp1252_stdout(monkeypatch):
    import io
    from types import SimpleNamespace

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(cli, "__version__", "1.0 \u2713")
    monkeypatch.setattr(cli, "install_fl_files", stop)  # end the run right after the header
    with pytest.raises(Stop):
        cli.cmd_doctor(SimpleNamespace(fix=True, install_loopmidi=False))
    stream.flush()
    assert b"fLMCP 1.0 \\u2713 doctor" in raw.getvalue()


def test_doctor_self_test_flag_prints_checklist_and_exit_code(monkeypatch, capsys):
    from fl_studio_mcp import setup_service

    monkeypatch.setattr(
        setup_service,
        "setup_self_test",
        lambda: {
            "ok": True,
            "summary": "Self-test passed (6 pass, 0 warn, 0 skipped)",
            "steps": [
                {"name": "bridge_files", "status": "pass", "summary": "scripts up to date"},
                {"name": "bridge_ping", "status": "pass", "summary": "answered in 12.0 ms"},
            ],
            "next_steps": ["All live checks passed."],
        },
    )
    assert cli.main(["doctor", "--self-test"]) == 0
    out = capsys.readouterr().out
    assert "Live self-test" in out
    assert "[ok]   bridge_files: scripts up to date" in out
    assert "[ok]   bridge_ping: answered in 12.0 ms" in out
    assert "Self-test passed" in out

    monkeypatch.setattr(
        setup_service,
        "setup_self_test",
        lambda: {
            "ok": False,
            "summary": "Self-test failed (1 fail, 4 pass, 1 warn, 0 skipped)",
            "steps": [
                {"name": "bridge_files", "status": "pass", "summary": "scripts up to date"},
                {"name": "bridge_ping", "status": "fail", "summary": "FL Studio is not running",
                 "hint": "Start FL Studio and re-run."},
                {"name": "patch_mine", "status": "warn", "summary": "not built yet",
                 "hint": "Run flmcp install --index-patches"},
            ],
            "next_steps": ["Start FL Studio and re-run."],
        },
    )
    assert cli.main(["doctor", "--self-test"]) == 1
    out2 = capsys.readouterr().out
    assert "[FAIL] bridge_ping: FL Studio is not running" in out2
    assert "[warn] patch_mine: not built yet" in out2
    assert "Next steps" in out2 and "Start FL Studio and re-run." in out2


def test_doctor_windows_reports_loopmidi_process_when_port_missing(tmp_path, monkeypatch, capsys):
    from fl_studio_mcp import setup_service

    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli, "midi_output_names", lambda: [])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [])
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(cli, "loopmidi_exe", lambda: tmp_path / "loopMIDI.exe")
    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: False)

    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "loopMIDI.exe is not running" in out

    monkeypatch.setattr(setup_service, "is_loopmidi_running", lambda: True)
    assert cli.main(["doctor"]) == 1
    out2 = capsys.readouterr().out
    assert "loopMIDI.exe is running, but no 'fLMCP' port is configured" in out2


def test_install_index_patches_flag_bootstraps_factory_patch_mine(tmp_path, monkeypatch, capsys):
    from fl_studio_mcp import setup_service

    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "fl"))
    cli.paths.settings_dir().mkdir(parents=True)

    calls = []
    monkeypatch.setattr(
        setup_service,
        "_bootstrap_factory_patches",
        lambda: (calls.append(True) or {"action": "index_factory_patches", "done": True, "patches": 64}),
    )

    # Without --index-patches, bootstrap is not called.
    assert cli.main(["install", "--no-midi", "--no-clients"]) == 0
    assert calls == []
    capsys.readouterr()

    # With --index-patches, bootstrap runs and prints success count.
    assert cli.main(["install", "--no-midi", "--no-clients", "--index-patches"]) == 0
    assert calls == [True]
    out = capsys.readouterr().out
    assert "Patch Mine" in out and "64 preset(s)" in out

    # Graceful skip still exits 0.
    monkeypatch.setattr(
        setup_service,
        "_bootstrap_factory_patches",
        lambda: {"action": "index_factory_patches", "done": False, "skipped": "module_unavailable",
                 "hint": "Factory patch bootstrap module is not available."},
    )
    assert cli.main(["install", "--no-midi", "--no-clients", "--index-patches"]) == 0
    out_skip = capsys.readouterr().out
    assert "bootstrap skipped" in out_skip

    # [R2-H4 / R2-L11] Dict patches count sums values, fallback sums indexed+unchanged, int skipped is not action-skipped.
    monkeypatch.setattr(
        setup_service,
        "_bootstrap_factory_patches",
        lambda: {
            "action": "index_factory_patches",
            "done": True,
            "patches": {"channel": 40, "mixer": 24},
            "indexed": 50,
            "unchanged": 14,
            "skipped_files": 7,
        },
    )
    assert cli.main(["install", "--no-midi", "--no-clients", "--index-patches"]) == 0
    out_dict = capsys.readouterr().out
    assert "64 preset(s)" in out_dict

    monkeypatch.setattr(
        setup_service,
        "_bootstrap_factory_patches",
        lambda: {"action": "index_factory_patches", "done": True, "indexed": 12, "unchanged": 8},
    )
    assert cli.main(["install", "--no-midi", "--no-clients", "--index-patches"]) == 0
    out_sum = capsys.readouterr().out
    assert "20 preset(s)" in out_sum

    monkeypatch.setattr(
        setup_service,
        "_bootstrap_factory_patches",
        lambda: {"action": "index_factory_patches", "done": False, "skipped": 5, "error": "disk full"},
    )
    assert cli.main(["install", "--no-midi", "--no-clients", "--index-patches"]) == 0
    out_fail = capsys.readouterr().out
    assert "bootstrap failed: disk full" in out_fail
    assert "bootstrap skipped" not in out_fail


def test_doctor_warns_on_legacy_heartbeat_and_welcome_wizard(tmp_path, monkeypatch, capsys):
    from fl_studio_mcp import fl_windows

    fake_home = tmp_path / "home"
    custom_data = tmp_path / "FLData"
    bdir = custom_data / "FL Studio" / "Settings" / "Hardware" / "fLMCP Bridge"
    prdir = custom_data / "FL Studio" / "Settings" / "Piano roll scripts"
    bdir.mkdir(parents=True)
    prdir.mkdir(parents=True)
    bundled = cli.bundled_bridge_dir()
    (bdir / cli.BRIDGE_SCRIPT).write_bytes((bundled / cli.BRIDGE_SCRIPT).read_bytes())
    (prdir / cli.PIANO_ROLL_SCRIPT).write_bytes((bundled / "piano_roll" / cli.PIANO_ROLL_SCRIPT).read_bytes())

    legacy_dir = fake_home / "Documents" / "Image-Line" / "FL Studio" / "Settings" / "Hardware" / "fLMCP Bridge"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "mcp_heartbeat.json").write_text('{"bridge_version":"1.2.0","ts":1700000000}', encoding="utf-8")

    monkeypatch.setattr(cli.Path, "home", lambda: fake_home)
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(custom_data))
    monkeypatch.delenv("FLMCP_BRIDGE_DIR", raising=False)
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [{"fl": "FL Studio 26", "port": "fLMCP", "Type": "-3", "ScriptFolder": "fLMCP Bridge", "Enabled": "1"}])
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(fl_windows, "fl_welcome_wizard_open", lambda **_kw: True)
    monkeypatch.setattr(cli, "_doctor_v1_features", lambda: None)

    rc = cli.main(["doctor"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "found a bridge heartbeat in" in out
    assert "Welcome to FL Studio" in out


def test_ensure_audio_deps_deduplicates_and_accepts_string(monkeypatch):
    import builtins
    from fl_studio_mcp import voice_to_midi

    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name in ("sounddevice", "_flmcp_missing_test_pkg_"):
            raise ImportError(name)
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    msg = voice_to_midi.ensure_audio_deps(need_mic=True, required=("sounddevice", "_flmcp_missing_test_pkg_"))
    assert msg is not None
    assert msg.count("sounddevice") == 1
    assert "_flmcp_missing_test_pkg_" in msg

    msg_str = voice_to_midi.ensure_audio_deps(need_mic=False, required="_flmcp_missing_test_pkg_")  # type: ignore[arg-type]
    assert msg_str is not None and "_flmcp_missing_test_pkg_" in msg_str
