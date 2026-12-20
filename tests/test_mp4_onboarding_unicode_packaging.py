"""Wave MP4-6 tests: international onboarding, CLI Unicode safety, Codex BOM/TOML hygiene,
`.mcpb` manifests, `server.json`, and docs/CI sync.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import shlex
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

from fl_studio_mcp import __version__, cli, codex_config, mac_reg, paths, server, setup_service, state_store

ROOT = Path(__file__).resolve().parents[1]


def _load_docs_checker():
    script = ROOT / "scripts" / "check_docs_sync.py"
    spec = importlib.util.spec_from_file_location("_mp4_check_docs_sync", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. CLI Unicode / cp1252 console safety (Czech & Japanese Windows paths)
# ---------------------------------------------------------------------------


def test_main_reconfigures_both_stdout_and_stderr_and_guards_missing_reconfigure(monkeypatch):
    raw_out = io.BytesIO()
    raw_err = io.BytesIO()
    out_stream = io.TextIOWrapper(raw_out, encoding="cp1252", errors="strict")
    err_stream = io.TextIOWrapper(raw_err, encoding="cp1252", errors="strict")

    monkeypatch.setattr(sys, "stdout", out_stream)
    monkeypatch.setattr(sys, "stderr", err_stream)

    # Calling main(["serve", "--http", "--host", ...]) writes a non-ASCII error to stderr without crashing.
    rc = cli.main(["serve", "--http", "--host", "bad-\u0159-\u592a\u90ce.example"])
    assert rc == 2
    out_stream.flush()
    err_stream.flush()
    assert out_stream.errors == "backslashreplace"
    assert err_stream.errors == "backslashreplace"
    assert b"\\u0159-\\u592a\\u90ce" in raw_err.getvalue()

    # Streams without .reconfigure (or None) must not raise.
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", None)
    cli._ensure_safe_console_streams()


@pytest.mark.parametrize(
    ("label", "user_segment"),
    [
        ("czech", "Ji\u0159\u00ed_Hudba"),
        ("japanese", "\u592a\u90ce_\u97f3\u697d"),
    ],
)
def test_install_config_uninstall_survive_cp1252_with_international_paths(
    tmp_path, monkeypatch, label, user_segment
):
    user_root = tmp_path / user_segment
    fl_user_data = user_root / "Documents" / "Image-Line"
    settings = fl_user_data / "FL Studio" / "Settings"
    settings.mkdir(parents=True)

    claude_cfg = user_root / "AppData" / "Roaming" / "Claude" / "claude_desktop_config.json"
    claude_cfg.parent.mkdir(parents=True)
    # Also verify BOM-encoded JSON config is handled cleanly.
    claude_cfg.write_bytes(b"\xef\xbb\xbf" + json.dumps({"mcpServers": {}}).encode("utf-8"))

    fake_py = user_root / ".venv" / "Scripts" / "python.exe"
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(fl_user_data))
    monkeypatch.delenv("FLMCP_BRIDGE_DIR", raising=False)
    monkeypatch.setattr(cli.sys, "executable", str(fake_py))
    monkeypatch.setattr(cli, "known_clients", lambda: [
        cli.Client("claude-desktop", "Claude Desktop", claude_cfg, "mcpServers"),
    ])
    monkeypatch.setattr(cli, "register_claude_code", lambda *a: "Claude Code: skipped")

    def _run_with_cp1252(fn):
        raw_out = io.BytesIO()
        raw_err = io.BytesIO()
        out_stream = io.TextIOWrapper(raw_out, encoding="cp1252", errors="strict")
        err_stream = io.TextIOWrapper(raw_err, encoding="cp1252", errors="strict")
        monkeypatch.setattr(sys, "stdout", out_stream)
        monkeypatch.setattr(sys, "stderr", err_stream)
        rc = fn()
        out_stream.flush()
        err_stream.flush()
        return rc, raw_out.getvalue().decode("cp1252", errors="strict")

    expected_escape = "\\u0159" if label == "czech" else "\\u592a\\u90ce"

    # Direct cmd_install (without going through cli.main)
    rc_install, out_install = _run_with_cp1252(
        lambda: cli.cmd_install(SimpleNamespace(
            no_midi=True,
            no_clients=False,
            client=["claude-desktop"],
            command="python",
            port="fLMCP",
            install_loopmidi=False,
            index_patches=False,
        ))
    )
    assert rc_install == 0
    assert "fLMCP Bridge" in out_install
    assert expected_escape in out_install
    assert (paths.bridge_dir() / cli.BRIDGE_SCRIPT).is_file()
    assert json.loads(claude_cfg.read_text(encoding="utf-8"))["mcpServers"]["flmcp"]["command"] == str(fake_py)

    # Direct cmd_config (prints raw command/args with Czech/Japanese chars)
    rc_config, out_config = _run_with_cp1252(
        lambda: cli.cmd_config(SimpleNamespace(command="python"))
    )
    assert rc_config == 0
    assert "claude mcp add --scope user flmcp --" in out_config
    assert "[mcp_servers.flmcp]" in out_config
    assert expected_escape in out_config

    # Direct cmd_uninstall
    rc_uninstall, out_uninstall = _run_with_cp1252(
        lambda: cli.cmd_uninstall(SimpleNamespace(keep_clients=False))
    )
    assert rc_uninstall == 0
    assert "removed" in out_uninstall
    assert expected_escape in out_uninstall
    assert not (paths.bridge_dir() / cli.BRIDGE_SCRIPT).exists()


# ---------------------------------------------------------------------------
# 2. Shell quoting in cli.config_snippets()
# ---------------------------------------------------------------------------


def test_config_snippets_quotes_special_chars_on_windows_and_posix(monkeypatch):
    # Plain args stay unquoted on both platforms.
    for plat in ("win32", "darwin", "linux"):
        monkeypatch.setattr(cli.sys, "platform", plat)
        plain = cli.config_snippets("uvx", ["flmcp-studio"])
        assert "claude mcp add --scope user flmcp -- uvx flmcp-studio" in plain

    # Windows copy-paste quoting (PowerShell single-quote escaping): spaces, &, (, ), ', ", backslash, Unicode.
    monkeypatch.setattr(cli.sys, "platform", "win32")
    win_cmd = r"C:\Program Files (x86)\R&D\O'Neil\Jiří\python.exe"
    win_args = ["-m", "fl_studio_mcp", "--tag", "a & b (1)'s", 'say "hi"', r"C:\My Dir\\"]
    win_text = cli.config_snippets(win_cmd, win_args)
    claude_line = next(line for line in win_text.splitlines() if line.startswith("claude mcp add"))
    assert "'C:\\Program Files (x86)\\R&D\\O''Neil\\Jiří\\python.exe'" in claude_line
    assert "'a & b (1)''s'" in claude_line
    assert "'say \"hi\"'" in claude_line
    assert "'C:\\My Dir\\\\'" in claude_line
    assert " -m fl_studio_mcp " in claude_line

    # Verify JSON and Codex TOML sections parse back to exact values.
    json_block = win_text.split("# Claude Desktop / Cursor / Windsurf / most clients\n", 1)[1].split("\n\n# Claude Code")[0]
    assert json.loads(json_block)["mcpServers"]["flmcp"] == {"command": win_cmd, "args": win_args}

    toml_block = win_text.split("# Codex (~/.codex/config.toml)\n", 1)[1]
    toml_data = codex_config._loads()(toml_block)
    assert toml_data["mcp_servers"]["flmcp"] == {"command": win_cmd, "args": win_args}

    # POSIX copy-paste quoting: shlex.split round-trips exact argv.
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    posix_cmd = "/Users/O'Neil/Audio & Mix (v2)/Jiří/python"
    posix_args = ["-m", "fl_studio_mcp", "--label", "rock & roll (live)'s"]
    posix_text = cli.config_snippets(posix_cmd, posix_args)
    posix_claude = next(line for line in posix_text.splitlines() if line.startswith("claude mcp add"))
    parsed_argv = shlex.split(posix_claude)
    assert parsed_argv == [
        "claude", "mcp", "add", "--scope", "user", "flmcp", "--", posix_cmd, *posix_args,
    ]


# ---------------------------------------------------------------------------
# 3. FL version sorting in cli._fl_registry_roots() and mac_reg._fl_version_nodes()
# ---------------------------------------------------------------------------


def test_cli_fl_registry_roots_uses_fl_version_sort_key(monkeypatch):
    keys = ["FL Studio 21", "FL Studio 2024", "FL Studio 26", "Shared", "FL Studio 9", "FL Studio 2025"]

    @contextlib.contextmanager
    def fake_open_key(_hive, subkey):
        assert subkey == r"Software\Image-Line"
        yield keys

    def fake_enum_key(k, idx):
        if idx >= len(k):
            raise OSError("no more items")
        return k[idx]

    fake_winreg = SimpleNamespace(
        HKEY_CURRENT_USER=object(),
        OpenKey=fake_open_key,
        EnumKey=fake_enum_key,
    )
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)

    roots = cli._fl_registry_roots()
    assert roots == [
        r"Software\Image-Line\FL Studio 26",
        r"Software\Image-Line\FL Studio 2025",
        r"Software\Image-Line\FL Studio 2024",
        r"Software\Image-Line\FL Studio 21",
        r"Software\Image-Line\FL Studio 9",
    ]


def test_mac_reg_fl_version_nodes_uses_fl_version_sort_key(tmp_path):
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<XMLReg>
  <Key Name="Key1">
    <Key Name="HKEY_CURRENT_USER">
      <Key Name="Software">
        <Key Name="Image-Line">
          <Key Name="FL Studio 21">
            <Key Name="Devices">
              <Key Name="MIDI input">
                <Key Name="fLMCP"><Value Name="Enabled" Type="2">1</Value></Key>
              </Key>
            </Key>
          </Key>
          <Key Name="FL Studio 2024">
            <Key Name="Devices">
              <Key Name="MIDI input">
                <Key Name="fLMCP"><Value Name="Enabled" Type="2">1</Value></Key>
              </Key>
            </Key>
          </Key>
          <Key Name="FL Studio 26">
            <Key Name="Devices">
              <Key Name="MIDI input">
                <Key Name="fLMCP"><Value Name="Enabled" Type="2">1</Value></Key>
              </Key>
            </Key>
          </Key>
        </Key>
      </Key>
    </Key>
  </Key>
</XMLReg>
"""
    root = ET.fromstring(xml)
    il_node = mac_reg._find_image_line_node(root)
    assert il_node is not None
    nodes = mac_reg._fl_version_nodes(il_node)
    assert [name for _, name, _ in nodes] == ["FL Studio 26", "FL Studio 2024", "FL Studio 21"]

    reg_file = tmp_path / "reg.xml"
    reg_file.write_text(xml, encoding="utf-8")
    rows = mac_reg.fl_midi_inputs_mac(reg_file)
    assert [r["fl"] for r in rows] == ["FL Studio 26", "FL Studio 2024", "FL Studio 21"]


# ---------------------------------------------------------------------------
# 4. cli.journal_status() reconciliation, platform install steps & doctor heading
# ---------------------------------------------------------------------------


def test_journal_status_reconciles_with_server_main_defaults(tmp_path, monkeypatch):
    fake_home = tmp_path / "home"
    bridge = tmp_path / "bridge"
    custom_state = tmp_path / "state"
    custom_journal = tmp_path / "custom.json"
    fake_home.mkdir()
    bridge.mkdir()

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(bridge))
    for var in ("FLMCP_PERSIST_STATE", "FLMCP_STATE_DIR", "FLMCP_JOURNAL_PERSIST", "FLMCP_JOURNAL_PATH"):
        monkeypatch.delenv(var, raising=False)

    # Default (neither env explicitly 0/false): matches server.main() default persistence under state_dir().
    default_status = cli.journal_status()
    assert default_status == {
        "persistent": True,
        "path": str(fake_home / ".flmcp" / "state" / "action_journal.json"),
    }
    # Verify exact parity with server._make_journal() when server.main() defaults FLMCP_PERSIST_STATE="1".
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    j_server = server._make_journal()
    assert str(j_server.persist_path) == default_status["path"]
    monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)
    # Checking journal_status must NOT create ~/.flmcp/state on disk.
    assert not (fake_home / ".flmcp" / "state").exists()

    # Custom FLMCP_STATE_DIR with default persistence.
    monkeypatch.setenv("FLMCP_STATE_DIR", str(custom_state))
    assert cli.journal_status() == {
        "persistent": True,
        "path": str(custom_state / "action_journal.json"),
    }
    monkeypatch.delenv("FLMCP_STATE_DIR", raising=False)

    # Explicit FLMCP_PERSIST_STATE=0 / false disables default persistence.
    for falsy in ("0", "false", "no", "off"):
        monkeypatch.setenv("FLMCP_PERSIST_STATE", falsy)
        assert cli.journal_status() == {"persistent": False, "path": None}
    # Explicit FLMCP_PERSIST_STATE=0 + FLMCP_JOURNAL_PERSIST=1 falls back to bridge_dir().
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.setenv("FLMCP_JOURNAL_PERSIST", "1")
    assert cli.journal_status() == {
        "persistent": True,
        "path": str(bridge / "action_journal.json"),
    }
    monkeypatch.delenv("FLMCP_PERSIST_STATE", raising=False)

    # Explicit FLMCP_JOURNAL_PERSIST=0 / false disables journal persistence even without FLMCP_PERSIST_STATE=0.
    for falsy in ("0", "false"):
        monkeypatch.setenv("FLMCP_JOURNAL_PERSIST", falsy)
        assert cli.journal_status() == {"persistent": False, "path": None}

    # Explicit FLMCP_JOURNAL_PATH overrides falsy FLMCP_JOURNAL_PERSIST.
    monkeypatch.setenv("FLMCP_JOURNAL_PATH", str(custom_journal))
    assert cli.journal_status() == {"persistent": True, "path": str(custom_journal)}


def test_cmd_install_next_steps_mac_iac_only_on_darwin(tmp_path, monkeypatch, capsys):
    user_data = tmp_path / "Image-Line"
    (user_data / "FL Studio" / "Settings").mkdir(parents=True)
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(user_data))
    monkeypatch.delenv("FLMCP_BRIDGE_DIR", raising=False)

    # Windows: no macOS / IAC Driver / Cmd+Opt+Y instructions.
    monkeypatch.setattr(cli.sys, "platform", "win32")
    rc_win = cli.main(["install", "--no-midi", "--no-clients"])
    assert rc_win == 0
    win_out = capsys.readouterr().out
    assert "IAC" not in win_out
    assert "macOS" not in win_out
    assert "Cmd+Opt+Y" not in win_out
    assert "  2. Restart your AI app" in win_out

    # macOS: includes IAC Driver & ComposeWithLLM Cmd+Opt+Y step.
    monkeypatch.setattr(cli.sys, "platform", "darwin")
    rc_mac = cli.main(["install", "--no-midi", "--no-clients"])
    assert rc_mac == 0
    mac_out = capsys.readouterr().out
    assert "IAC Driver" in mac_out
    assert "Cmd+Opt+Y" in mac_out
    assert "  3. Restart your AI app" in mac_out


def test_doctor_features_heading_updated(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FLMCP_PATCH_MINE_DB", str(tmp_path / "missing.sqlite3"))
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.delenv("FLMCP_JOURNAL_PERSIST", raising=False)
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    monkeypatch.setattr(cli, "AUDIO_EXTRA_MODULES", ("json",))
    monkeypatch.setattr(cli, "installed_fl_version", lambda: None)
    cli._doctor_v1_features()
    out = capsys.readouterr().out
    assert "v1.0 features" not in out
    assert "Features & optional extras" in out
    assert "Action Journal is in memory" in out and "FLMCP_PERSIST_STATE" in out


# ---------------------------------------------------------------------------
# 5. codex_config.py: UTF-8 BOM, legacy fl-studio-mcp cleanup & comment hygiene
# ---------------------------------------------------------------------------


def test_codex_config_preserves_utf8_bom_across_install_update_and_uninstall(tmp_path):
    cfg = tmp_path / "config.toml"
    bom = b"\xef\xbb\xbf"
    original = bom + b'model = "o3"\r\n\r\n[features]\r\nfoo = true\r\n'
    cfg.write_bytes(original)

    # Install into BOM file succeeds and preserves leading UTF-8 BOM.
    msg = codex_config.update(cfg, "uvx", ["flmcp-studio"])
    assert msg is not None and "registered flmcp" in msg
    after_install = cfg.read_bytes()
    assert after_install.startswith(bom)
    parsed = codex_config._loads()(after_install.decode("utf-8-sig"))
    assert parsed["mcp_servers"]["flmcp"] == {"command": "uvx", "args": ["flmcp-studio"]}
    assert parsed["features"] == {"foo": True}
    assert cfg.with_name("config.toml.flmcp.bak").read_bytes() == original

    # Update in place preserves BOM.
    codex_config.update(cfg, r"C:\Users\Jiří\python.exe", ["-m", "fl_studio_mcp"])
    after_update = cfg.read_bytes()
    assert after_update.startswith(bom)
    parsed2 = codex_config._loads()(after_update.decode("utf-8-sig"))
    assert parsed2["mcp_servers"]["flmcp"]["command"] == r"C:\Users\Jiří\python.exe"

    # Uninstall restores original bytes (including BOM!).
    rem = codex_config.update(cfg, None, [])
    assert rem is not None and "removed flmcp" in rem
    assert cfg.read_bytes() == original

    # Non-BOM file must NOT acquire a BOM.
    plain = tmp_path / "plain.toml"
    plain.write_bytes(b"[features]\nfoo = true\n")
    codex_config.update(plain, "uvx", ["flmcp-studio"])
    assert not plain.read_bytes().startswith(bom)


def test_codex_config_removes_legacy_fl_studio_mcp_on_install_and_uninstall(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[features]\nfoo = true\n\n'
        '[mcp_servers.fl-studio-mcp]\n'
        '# legacy v0.3 server\n'
        'command = "old-py"\n'
        'args = ["-m", "old"]\n'
        '[mcp_servers.fl-studio-mcp.env]\n'
        'OLD_VAR = "1"\n',
        encoding="utf-8",
    )

    msg = codex_config.update(cfg, "uvx", ["flmcp-studio"])
    assert msg is not None and "registered flmcp" in msg
    text = cfg.read_text(encoding="utf-8")
    data = codex_config._loads()(text)
    assert "fl-studio-mcp" not in data["mcp_servers"]
    assert data["mcp_servers"]["flmcp"] == {"command": "uvx", "args": ["flmcp-studio"]}
    assert "# legacy v0.3 server" not in text

    # Quoted legacy header during uninstall when flmcp is absent.
    cfg2 = tmp_path / "legacy_only.toml"
    cfg2.write_text(
        '[features]\nfoo = true\n\n'
        '[mcp_servers."fl-studio-mcp"]\n'
        '# quoted legacy comment\n'
        'command = "old"\n'
        'args = []\n',
        encoding="utf-8",
    )
    rem = codex_config.update(cfg2, None, [])
    assert rem is not None and "removed fl-studio-mcp" in rem
    text2 = cfg2.read_text(encoding="utf-8")
    data2 = codex_config._loads()(text2)
    assert "mcp_servers" not in data2
    assert data2 == {"features": {"foo": True}}
    assert "# quoted legacy comment" not in text2


def test_codex_config_drops_comments_inside_removed_table_but_keeps_next_section_comment(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        '[features]\n'
        'foo = true\n'
        '\n'
        '[mcp_servers.flmcp]\n'
        '# FL Studio MCP server\n'
        'command = "uvx"\n'
        '# inline note between keys\n'
        'args = ["flmcp-studio"]\n'
        '# trailing note inside flmcp\n'
        '\n'
        '# Comment for other server\n'
        '[mcp_servers.other]\n'
        'command = "other"\n'
        'args = []\n',
        encoding="utf-8",
    )

    rem = codex_config.update(cfg, None, [])
    assert rem is not None and "removed flmcp" in rem
    text = cfg.read_text(encoding="utf-8")
    assert "# FL Studio MCP server" not in text
    assert "# inline note between keys" not in text
    assert "# trailing note inside flmcp" not in text
    assert "# Comment for other server" in text
    assert "\n\n\n" not in text
    parsed = codex_config._loads()(text)
    assert parsed == {
        "features": {"foo": True},
        "mcp_servers": {"other": {"command": "other", "args": []}},
    }

    # Updating flmcp (install) preserves comments & extra settings inside [mcp_servers.flmcp].
    cfg_keep = tmp_path / "keep.toml"
    cfg_keep.write_text(
        '[mcp_servers.flmcp]\n'
        '# keep this comment on update\n'
        'command = "old"\n'
        'args = []\n'
        'startup_timeout_sec = 30\n',
        encoding="utf-8",
    )
    codex_config.update(cfg_keep, "uvx", ["flmcp-studio"])
    updated_text = cfg_keep.read_text(encoding="utf-8")
    assert "# keep this comment on update" in updated_text
    assert codex_config._loads()(updated_text)["mcp_servers"]["flmcp"] == {
        "command": "uvx",
        "args": ["flmcp-studio"],
        "startup_timeout_sec": 30,
    }


# ---------------------------------------------------------------------------
# 6. setup_service.py: valid tool hints & PowerShell 5.1 safe POLYPHONIC_EXTRA_HINT
# ---------------------------------------------------------------------------


def test_setup_service_hints_use_valid_tools_and_powershell51_syntax(tmp_path, monkeypatch):
    # No && in POLYPHONIC_EXTRA_HINT (PowerShell 5.1 rejects &&).
    assert "&&" not in setup_service.POLYPHONIC_EXTRA_HINT
    assert 'pip install "flmcp-studio[polyphonic]"' in setup_service.POLYPHONIC_EXTRA_HINT
    assert "pip install basic-pitch --no-deps" in setup_service.POLYPHONIC_EXTRA_HINT

    # Set up offline fake FL environment.
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "Image-Line"))
    monkeypatch.delenv("FLMCP_BRIDGE_DIR", raising=False)
    paths.settings_dir().mkdir(parents=True)
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(cli, "midi_output_names", lambda: ["fLMCP"])
    monkeypatch.setattr(cli, "fl_midi_inputs", lambda: [])
    monkeypatch.setattr(cli, "loopmidi_exe", lambda: None)
    monkeypatch.setattr(cli, "installed_fl_version", lambda: (26, 2, 0))
    monkeypatch.setattr(cli, "patch_mine_status", lambda: {"path": "pm.sqlite3", "exists": True, "patches": 10})
    monkeypatch.setattr(cli, "audio_extra_status", lambda modules=None: {m: True for m in modules})
    monkeypatch.setattr(setup_service, "capture_backends", lambda: {"platform": "win32"})

    cap = setup_service.capability_report(bridge_info={"bridge_version": "0.1.0"})
    hint = cap["bridge_hint"]
    assert "setup_update_bridge" not in hint
    assert "fl_project(action='setup', args={'action': 'update_bridge'})" in hint
    assert "fl_setup(action='update_bridge')" in hint

    check = setup_service.setup_check()
    joined_steps = "\n".join(check["next_steps"])
    assert "setup_fix" not in joined_steps
    assert "fl_project(action='setup', args={'action': 'fix'})" in joined_steps
    assert "fl_setup(action='fix')" in joined_steps


# ---------------------------------------------------------------------------
# 7. .mcpb manifests, server.json, README, ARCHITECTURE, check_docs_sync, CI, PS1
# ---------------------------------------------------------------------------


def test_mcpb_manifests_and_server_json_defaults_and_config_fields():
    core = json.loads((ROOT / "mcpb" / "manifest.json").read_text(encoding="utf-8"))
    audio = json.loads((ROOT / "mcpb-audio" / "manifest.json").read_text(encoding="utf-8"))
    srv = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))

    # Release metadata remains pinned at __version__ (1.2.1).
    assert core["version"] == audio["version"] == srv["version"] == __version__

    # Core bundle mentions companion audio bundle.
    assert "flmcp-audio-<version>.mcpb" in core["long_description"]

    # Both bundles keep identical server and user_config schemas with journal_persist default true
    # plus optional user_data_dir and allowed_dirs.
    assert core["server"] == audio["server"]
    assert core["user_config"] == audio["user_config"]

    env_map = core["server"]["mcp_config"]["env"]
    assert env_map["FLMCP_JOURNAL_PERSIST"] == "${user_config.journal_persist}"
    assert env_map["FLMCP_USER_DATA_DIR"] == "${user_config.user_data_dir}"
    assert env_map["FLMCP_ALLOWED_DIRS"] == "${user_config.allowed_dirs}"

    uc = core["user_config"]
    assert uc["journal_persist"]["default"] is True
    assert uc["user_data_dir"]["required"] is False and uc["user_data_dir"]["default"] == ""
    assert uc["allowed_dirs"]["required"] is False and uc["allowed_dirs"]["default"] == ""

    # server.json aligns FLMCP_JOURNAL_PERSIST default to true.
    env_vars = {item["name"]: item for item in srv["packages"][0]["environmentVariables"]}
    jp = env_vars["FLMCP_JOURNAL_PERSIST"]
    assert jp.get("default") == "true"
    assert "Default: true" in jp["description"]
    assert "Default: in memory" not in jp["description"]


def test_readme_architecture_ci_ps1_and_docs_sync_hygiene():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    arch = (ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    ps1 = (ROOT / "scripts" / "install_windows.ps1").read_text(encoding="utf-8")

    # README mentions companion audio bundle and unifies Session Console 4.0.
    assert "flmcp-audio-<version>.mcpb" in readme
    assert "Session Console 2.0" not in readme
    assert "Session Console 3.0" not in readme
    assert "Session Console 4.0" in readme

    # README Tools table counts: project=36, mixer=53, audio=24, total sum = 291.
    rows = re.findall(r"^\|\s*`([a-z_]+)`\s*\|\s*(\d+)\s*\|", readme, re.M)
    by_group = {name: int(count) for name, count in rows}
    assert by_group["project"] == 36
    assert by_group["mixer"] == 53
    assert by_group["audio"] == 24
    assert sum(by_group.values()) == 291

    # ARCHITECTURE.md unifies Session Console 4.0 and drops stale (v1.0 & v1.1) heading.
    assert "Session Console 2.0" not in arch
    assert "Session Console 3.0" not in arch
    assert "Session Console 4.0" in arch
    assert "(v1.0 & v1.1)" not in arch

    # CI workflow reflects FLBench (100/100).
    assert ci.count("FLBench (100/100)") == 2
    assert "FLBench (75/75)" not in ci

    # install_windows.ps1 lists Codex CLI in its header.
    assert "Codex CLI" in ps1

    # check_docs_sync catches historical 75/75 and 75 tasks when live count is 100.
    checker = _load_docs_checker()
    assert 75 in checker._HISTORICAL_FLBENCH_COUNTS
    truth = checker.compute_ground_truth()
    assert truth["flbench_tasks"] == 100
    errs_75 = checker._stale_doc_errors("README.md", "FLBench 75/75 (75 tasks).", truth)
    joined_75 = "\n".join(errs_75)
    assert "75/75" in joined_75 and "75 tasks" in joined_75

    # Every owned doc/manifest passes check_docs_sync cleanly.
    assert checker.check_architecture_md(ROOT, truth) == []
    assert checker.check_readme_md(ROOT, truth) == []
    assert checker.check_server_json(ROOT, truth) == []
    assert checker.check_mcpb_manifest(ROOT, "mcpb/manifest.json", truth) == []
    assert checker.check_mcpb_manifest(ROOT, "mcpb-audio/manifest.json", truth) == []
