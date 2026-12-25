"""An extension costs nothing until somebody turns it on: no tools, no search results, no files, no imports."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import pytest
from mcp import Client

from fl_studio_mcp import cli
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import _toolsets

DNB = {"dnb_idea", "dnb_preview", "dnb_build", "dnb_analyze", "dnb_compare", "dnb_sound", "dnb_release",
       "dnb_listen", "dnb_jam", "dnb_jam_change"}


@pytest.fixture(autouse=True)
def _private_state(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path))
    for name in ("FLMCP_TOOLSETS", "FLMCP_DISABLE_TOOLS"):
        monkeypatch.delenv(name, raising=False)


def talk(conversation):
    async def go():
        async with Client(build_app()) as client:
            async def names():
                return {tool.name for tool in (await client.list_tools()).tools}

            async def call(tool, **args):
                reply = await client.call_tool(tool, args)
                assert not reply.is_error, reply.content[0].text
                return json.loads(reply.content[0].text)

            return await conversation(client, names, call)

    return asyncio.run(go())


@pytest.mark.parametrize("selection, dnb", [
    (None, set()), ("all", set()), ("lean", set()), ("core", set()), ("mix", set()), ("all,unsupported", set()),
    ("compact,dnb", DNB), ("all,dnb", DNB), ("dnb", DNB),
])
def test_no_preset_brings_an_extension_along(monkeypatch, selection, dnb):
    if selection:
        monkeypatch.setenv("FLMCP_TOOLSETS", selection)

    async def look(client, names, call):
        return await names(), client.instructions

    names, instructions = talk(look)
    assert {name for name in names if name.startswith("dnb_")} == dnb
    assert ("dnb_jam" in instructions) == bool(dnb)


def test_searches_name_the_extension_but_not_its_tools():
    async def look(client, names, call):
        return [await call("fl_search_tools", query=query) for query in ("jam on a drum and bass track", "talking growl bass", "mute a mixer track")]

    dnb, growl, mixer = talk(look)
    for found in (dnb, growl):
        assert not any(name in json.dumps(found["tools"]) for name in DNB)
        assert "fl_enable_toolsets(enable=['dnb'])" in json.dumps(found["extensions"])
    assert "extensions" not in mixer


def test_an_extension_is_turned_on_and_off_while_the_server_runs():
    async def look(client, names, call):
        before = await names()
        on = await call("fl_enable_toolsets", enable=["dnb"])
        during = await names()
        await call("fl_enable_toolsets", disable=["dnb"])
        return before, on, during, await names()

    before, on, during, after = talk(look)
    assert during - before == DNB and after == before
    assert "dnb_jam" in json.dumps(on["how_to_use"])


def test_the_list_of_toolsets_tells_how_to_turn_an_extension_on():
    async def look(client, names, call):
        return await call("fl_list_toolsets")

    listing = talk(look)
    assert "dnb" not in listing["groups"]
    assert listing["extensions"]["dnb"]["tool_count"] == len(DNB) and listing["extensions"]["dnb"]["enabled_count"] == 0


def test_a_plain_server_loads_nothing_heavy_and_starts_nothing():
    code = ("import sys, threading; from fl_studio_mcp.server import build_app; build_app(); "
            "print([m for m in sys.modules if m in ('numpy', 'scipy', 'soundfile', 'fl_studio_mcp.dnb.jam_server')], "
            "[t.name for t in threading.enumerate() if 'jam' in t.name])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["[]", "[]"]


# --- `flmcp install --with dnb` ----------------------------------------------------------------


def test_the_cli_knows_every_extension():
    assert cli.EXTENSIONS == tuple(name for name, _, _ in _toolsets.EXTENSIONS)


@pytest.mark.parametrize("before, after", [
    (None, "compact,dnb"), ("", "compact,dnb"), ("all", "all,dnb"), ("core, mixer", "core,mixer,dnb"), ("compact,dnb", "compact,dnb"),
])
def test_install_adds_an_extension_to_what_a_client_selects(tmp_path, before, after):
    path = tmp_path / "mcp.json"
    env = {"KEEP": "1"} if before is None else {"KEEP": "1", "FLMCP_TOOLSETS": before}
    path.write_text(json.dumps({"mcpServers": {"flmcp": {"command": "old", "env": env}}}), encoding="utf-8")
    client = cli.Client("cursor", "Cursor", path, "mcpServers")
    cli.write_client_config(client, "py", [], None, ["dnb"])
    assert json.loads(path.read_text(encoding="utf-8"))["mcpServers"]["flmcp"]["env"] == {"KEEP": "1", "FLMCP_TOOLSETS": after}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    cursor = cli.Client("cursor", "Cursor", tmp_path / ".cursor" / "mcp.json", "mcpServers")
    monkeypatch.setattr(cli, "known_clients", lambda: [cursor])
    monkeypatch.setattr(cli, "register_claude_code", lambda *a: f"Claude Code: {a}")
    cli.paths.settings_dir().mkdir(parents=True)
    return cursor


def test_install_with_an_extension(home, capsys):
    ask = ["install", "--no-midi", "--client", "cursor", "--client", "claude-code", "--command", "uvx"]
    assert cli.main([*ask, "--with", "dnb"]) == 0
    entry = json.loads(home.path.read_text(encoding="utf-8"))["mcpServers"]["flmcp"]
    assert entry["args"] == ["--from", "flmcp-studio[audio]", "flmcp-studio"], "the extension needs the audio packages"
    assert entry["env"] == {"FLMCP_TOOLSETS": "compact,dnb"}
    out = capsys.readouterr().out
    assert "['dnb'])" in out and 'FLMCP_TOOLSETS = "compact,dnb"' in out, "Claude Code gets it, Codex users read what to add"
    assert cli.main(ask) == 0
    assert "dnb" not in capsys.readouterr().out
    assert json.loads(home.path.read_text(encoding="utf-8"))["mcpServers"]["flmcp"] == entry, "a plain install keeps it on"


def test_install_without_an_extension_says_nothing_about_it(home, capsys):
    assert cli.main(["install", "--no-midi", "--client", "cursor", "--command", "uvx"]) == 0
    assert "env" not in json.loads(home.path.read_text(encoding="utf-8"))["mcpServers"]["flmcp"]
    assert "dnb" not in capsys.readouterr().out


def test_install_for_no_client_prints_what_to_add(home, capsys):
    assert cli.main(["install", "--no-midi", "--no-clients", "--with", "dnb"]) == 0
    assert "env: FLMCP_TOOLSETS=compact,dnb" in capsys.readouterr().out and not home.path.exists()


def test_install_knows_no_other_extension(home):
    with pytest.raises(SystemExit):
        cli.main(["install", "--with", "house"])


def test_install_codex_preserves_audio_extra_and_handles_case_insensitive_toolsets(tmp_path):
    toml_path = tmp_path / "config.toml"
    toml_path.write_text(
        '[mcp_servers.flmcp]\n'
        'command = "uvx"\n'
        'args = ["--from", "flmcp-studio[audio]", "flmcp-studio"]\n\n'
        '[mcp_servers.flmcp.env]\n'
        'FLMCP_TOOLSETS = "compact,DNB"\n',
        encoding="utf-8",
    )
    codex = cli.Client("codex", "Codex", toml_path, "mcp_servers")
    msg = cli.write_client_config(codex, "uvx", ["flmcp-studio"])
    assert "registered" in msg
    assert '"--from", "flmcp-studio[audio]", "flmcp-studio"' in toml_path.read_text(encoding="utf-8")

    # Case-insensitive merge avoids duplicating DNB/dnb and preserves [audio] extra.
    cursor_path = tmp_path / "mcp.json"
    cursor_path.write_text(
        json.dumps({"mcpServers": {"flmcp": {"command": "uvx", "env": {"FLMCP_TOOLSETS": "compact,DNB"}}}}),
        encoding="utf-8",
    )
    cursor = cli.Client("cursor", "Cursor", cursor_path, "mcpServers")
    cli.write_client_config(cursor, "uvx", ["flmcp-studio"], None, ["dnb"])
    entry = json.loads(cursor_path.read_text(encoding="utf-8"))["mcpServers"]["flmcp"]
    assert entry["env"]["FLMCP_TOOLSETS"] == "compact,DNB"
    assert entry["args"] == ["--from", "flmcp-studio[audio]", "flmcp-studio"]


def test_enable_disable_same_extension_omits_guide_and_search_cache_stays_isolated():
    async def look(client, names, call):
        res = await call("fl_enable_toolsets", enable=["dnb"], disable=["dnb"])
        scoped = await call("fl_search_tools", query="growl bass", group="dnb")
        general = await call("fl_search_tools", query="growl bass")
        return res, scoped, general, await names()

    res, scoped, general, active = talk(look)
    assert "how_to_use" not in res
    assert not any(name in active for name in DNB)
    assert any(t["name"] in DNB for t in scoped["tools"])
    assert not any(t["name"] in DNB for t in general["tools"])


def test_jam_cli_startup_isolation_and_argument_validation(tmp_path, capsys):
    # `flmcp jam` startup path must not import `tools/` or `mcp` or audio libs.
    code = (
        "import sys; from fl_studio_mcp import cli; from fl_studio_mcp.dnb import shelf, jam, jam_server; "
        "bad = [m for m in sys.modules if m == 'mcp' or m.startswith('mcp.') "
        "or m.startswith('fl_studio_mcp.tools') "
        "or m in ('numpy', 'scipy', 'soundfile', 'librosa', 'sounddevice')]; "
        "print(bad)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=True).stdout
    assert out.strip() == "[]"

    # Invalid port / wait / missing track return exit code 2 cleanly (no unhandled OverflowError or FileNotFoundError).
    assert cli.main(["jam", "--folder", str(tmp_path), "--port", "-1"]) == 2
    assert "port must be 0..65535" in capsys.readouterr().err
    assert cli.main(["jam", "--folder", str(tmp_path), "--port", "70000"]) == 2
    assert "port must be 0..65535" in capsys.readouterr().err
    assert cli.main(["jam", "--folder", str(tmp_path), "--wait", "-1"]) == 2
    assert "--wait" in capsys.readouterr().err
    assert cli.main(["jam", "--folder", str(tmp_path), "--wait", "nan"]) == 2
    assert "--wait" in capsys.readouterr().err
    assert cli.main(["jam", "Nonexistent", "--folder", str(tmp_path), "--wait", "0"]) == 2
    assert "no track" in capsys.readouterr().err

    # Traversal track name must not match an unrelated Untitled track.
    untitled = tmp_path / "Untitled"
    untitled.mkdir()
    (untitled / "Untitled.json").write_text(json.dumps({"title": "Untitled", "sections": []}), encoding="utf-8")
    assert cli.main(["jam", "..", "--folder", str(tmp_path), "--wait", "0"]) == 2
    assert "no track" in capsys.readouterr().err
