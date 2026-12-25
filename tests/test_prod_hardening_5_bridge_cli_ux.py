"""Wave PROD-5: bridge sandbox bounds, indexed pyscript matching, CLI upgrade safety, UX polish."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import os
import random
import runpy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fl_studio_mcp import cli, file_bridge, fl_render, fl_windows, prompts, protocol, session_console

ROOT = Path(__file__).resolve().parents[1]
BRIDGE_PATH = ROOT / "fl_bridge" / "device_FLStudioMCP.py"
PYSCRIPT_PATH = ROOT / "fl_bridge" / "piano_roll" / "ComposeWithLLM.pyscript"


def _load_bridge(name: str = "flmcp_prod5_bridge"):
    pytest.importorskip("channels", reason="fl-studio-api-stubs not installed")
    spec = importlib.util.spec_from_file_location(name, BRIDGE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "fl"))
    for name in ("CODEX_HOME", "FLMCP_MIDI_PORT", "FLMCP_BRIDGE_DIR"):
        monkeypatch.delenv(name, raising=False)
    # Client config paths come from these on Windows: never touch the real ones.
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    cli.paths.settings_dir().mkdir(parents=True)
    monkeypatch.setattr(cli, "register_claude_code", lambda *a, **k: "skipped (test)")
    return tmp_path


# ---------------------------------------------------------------------------
# CLI: env preservation, custom port, per-client isolation, CODEX_HOME
# ---------------------------------------------------------------------------


def _cursor(home):
    return next(c for c in cli.known_clients() if c.key == "cursor")


def test_reinstall_preserves_client_env_and_extra_keys(isolated_home):
    client = _cursor(isolated_home)
    client.path.parent.mkdir(parents=True)
    client.path.write_text(json.dumps({"mcpServers": {
        "flmcp": {"command": "old", "args": ["x"], "env": {"FLMCP_TOOLSETS": "all", "KEEP": "1"},
                  "disabled": False},
        "other": {"command": "keep-me"},
    }}), encoding="utf-8")
    assert cli.main(["install", "--no-midi", "--client", "cursor", "--command", "python"]) == 0
    data = json.loads(client.path.read_text(encoding="utf-8"))["mcpServers"]
    assert data["other"] == {"command": "keep-me"}
    entry = data["flmcp"]
    assert entry["env"] == {"FLMCP_TOOLSETS": "all", "KEEP": "1"}
    assert entry["disabled"] is False
    assert entry["command"] != "old"


def test_reinstall_inherits_env_from_legacy_entry(isolated_home):
    client = _cursor(isolated_home)
    client.path.parent.mkdir(parents=True)
    client.path.write_text(json.dumps({"mcpServers": {
        "fl-studio-mcp": {"command": "legacy", "env": {"FLMCP_TIMEOUT": "20"}},
    }}), encoding="utf-8")
    cli.write_client_config(client, "python", ["-m", "fl_studio_mcp"])
    data = json.loads(client.path.read_text(encoding="utf-8"))["mcpServers"]
    assert "fl-studio-mcp" not in data
    assert data["flmcp"]["env"] == {"FLMCP_TIMEOUT": "20"}


def test_custom_port_propagates_to_client_env(isolated_home):
    client = _cursor(isolated_home)
    client.path.parent.mkdir(parents=True)
    client.path.write_text(json.dumps({"mcpServers": {"flmcp": {"command": "o", "env": {"A": "b"}}}}),
                           encoding="utf-8")
    assert cli.main(["install", "--no-midi", "--port", "My Port", "--client", "cursor",
                     "--command", "python"]) == 0
    env = json.loads(client.path.read_text(encoding="utf-8"))["mcpServers"]["flmcp"]["env"]
    assert env == {"A": "b", "FLMCP_MIDI_PORT": "My Port"}


def test_default_port_adds_no_env(isolated_home):
    assert cli._port_env("fLMCP") == {}
    assert cli._port_env("") == {}
    assert cli._port_env("Other") == {"FLMCP_MIDI_PORT": "Other"}


def test_no_clients_prints_env_hint_for_custom_port(isolated_home, capsys):
    assert cli.main(["install", "--no-midi", "--no-clients", "--port", "Bus 2"]) == 0
    out = capsys.readouterr().out
    assert "FLMCP_MIDI_PORT=Bus 2" in out
    assert "--no-clients" in out
    assert cli.main(["install", "--no-midi", "--no-clients"]) == 0
    assert "FLMCP_MIDI_PORT" not in capsys.readouterr().out


def test_unreadable_client_config_is_skipped_and_others_continue(isolated_home, capsys):
    cursor = _cursor(isolated_home)
    vscode = next(c for c in cli.known_clients() if c.key == "vscode")
    cursor.path.parent.mkdir(parents=True)
    vscode.path.parent.mkdir(parents=True, exist_ok=True)
    bad = b"\xff\xfe\x00 not utf-8 \x80"
    cursor.path.write_bytes(bad)
    assert cli.main(["install", "--no-midi", "--client", "cursor", "--client", "vscode",
                     "--command", "python"]) == 0
    assert cursor.path.read_bytes() == bad
    assert "flmcp" in json.loads(vscode.path.read_text(encoding="utf-8"))["servers"]
    out = capsys.readouterr().out
    assert "skipped" in out and "left untouched" in out


def test_uninstall_isolates_a_broken_client(isolated_home, capsys, monkeypatch):
    cursor = _cursor(isolated_home)
    vscode = next(c for c in cli.known_clients() if c.key == "vscode")
    cursor.path.parent.mkdir(parents=True)
    vscode.path.parent.mkdir(parents=True, exist_ok=True)
    cursor.path.write_bytes(b"\xff\xfe\x00\x80")
    vscode.path.write_text(json.dumps({"servers": {"flmcp": {"command": "x"}, "keep": {}}}), encoding="utf-8")
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)  # never run the real `claude` CLI
    assert cli.main(["uninstall"]) == 0
    assert cursor.path.read_bytes() == b"\xff\xfe\x00\x80"
    assert json.loads(vscode.path.read_text(encoding="utf-8"))["servers"] == {"keep": {}}
    assert "skipped" in capsys.readouterr().out


def test_codex_home_selects_codex_config(tmp_path, monkeypatch):
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "custom-codex"))
    client = next(c for c in cli.known_clients() if c.key == "codex")
    assert client.path == tmp_path / "custom-codex" / "config.toml"
    monkeypatch.delenv("CODEX_HOME")
    client = next(c for c in cli.known_clients() if c.key == "codex")
    assert client.path == tmp_path / "home" / ".codex" / "config.toml"


# ---------------------------------------------------------------------------
# Bridge: jog bound, nonce, strict JSON, piano-roll dir
# ---------------------------------------------------------------------------


def test_bridge_jog_is_bounded():
    bridge = _load_bridge()
    assert bridge.MAX_JOG_STEPS == 1000
    for steps in (1001, -1001, 10**9):
        with pytest.raises(ValueError, match="1000"):
            bridge._execute("transport.jog", {"steps": steps})
    for steps in (1000, -1000, 0, 3):
        try:
            bridge._execute("transport.jog", {"steps": steps})
        except ValueError as exc:  # an in-range value must not trip the bound
            assert "between -1000" not in str(exc)


def test_tool_jog_is_bounded_before_the_bridge_is_called(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path / "no-bridge"))

    async def go(client):
        out = []
        for steps in (1001, -1001, 10**6):
            out.append(await client.call_tool("transport_jog", {"steps": steps}))
        return out

    for result in _with_client(go, toolsets="all"):
        assert result.is_error
        assert "-1000" in result.content[0].text and "1000" in result.content[0].text
        assert "bridge unavailable" not in result.content[0].text  # rejected before any bridge call


def test_session_nonce_in_heartbeat_responses_and_command_binding(tmp_path, monkeypatch):
    bridge = _load_bridge("flmcp_prod5_bridge_nonce")
    nonce = bridge._SESSION_NONCE
    assert isinstance(nonce, str) and nonce
    assert bridge._bridge_status()["session_nonce"] == nonce

    command = tmp_path / "cmd.json"
    monkeypatch.setattr(bridge, "COMMAND_FILE", command, raising=False)
    written = {}
    monkeypatch.setattr(bridge, "_read_command", lambda: dict(written["req"]))
    monkeypatch.setattr(bridge, "_last_id", 0, raising=False)
    monkeypatch.setattr(bridge, "_pending_response", None, raising=False)

    # Stale nonce: ignored, no response, id not consumed.
    written["req"] = {"protocol": 2, "id": 5, "action": "meta.ping", "params": {}, "target_nonce": "stale"}
    bridge._poll_command()
    assert bridge._pending_response is None and bridge._last_id == 0

    # Matching nonce: executed and echoed.
    written["req"] = {"protocol": 2, "id": 5, "action": "meta.ping", "params": {}, "target_nonce": nonce}
    bridge._poll_command()
    body = json.loads(bridge._pending_response)
    assert body["id"] == 5 and body["session_nonce"] == nonce and bridge._last_id == 5

    # No nonce at all (old client): still served.
    bridge._pending_response = None
    written["req"] = {"protocol": 2, "id": 6, "action": "meta.ping", "params": {}}
    bridge._poll_command()
    assert json.loads(bridge._pending_response)["id"] == 6


def test_bridge_json_is_strict_and_nonfinite_becomes_null():
    bridge = _load_bridge("flmcp_prod5_bridge_json")
    cleaned = bridge._finite_json({"a": float("nan"), "b": [1.0, float("inf"), {"c": -math.inf}], "d": "x"})
    assert cleaned == {"a": None, "b": [1.0, None, {"c": None}], "d": "x"}
    json.dumps(cleaned, allow_nan=False)


def test_encode_command_rejects_nonfinite_numbers():
    with pytest.raises(ValueError):
        protocol.encode_command(1, {"action": "x", "params": {"v": float("nan")}})
    with pytest.raises(ValueError):
        protocol.encode_command(1, {"action": "x", "params": {"v": float("inf")}})
    assert json.loads(protocol.encode_command(1, {"action": "x", "params": {"v": 1.5}}))["params"]["v"] == 1.5


def test_client_attaches_target_nonce_from_the_heartbeat(tmp_path, monkeypatch):
    from fl_studio_mcp import bridge_client

    sent = []
    real_encode = bridge_client.encode_command

    def spy(request_id, payload):
        sent.append(json.loads(real_encode(request_id, payload)))
        return real_encode(request_id, payload)

    monkeypatch.setattr(bridge_client, "encode_command", spy)
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    client = bridge_client.BridgeClient(timeout=0.3)
    heartbeat = {"protocol": 2, "session_nonce": "abc-123", "ts": time.time()}
    (tmp_path / "mcp_heartbeat.json").write_text(json.dumps(heartbeat), encoding="utf-8")
    try:
        client.call("meta.ping")
    except Exception:
        pass  # nobody answers; only the written command matters
    attached = [m for m in sent if m.get("action") == "meta.ping"]
    assert attached and attached[0]["target_nonce"] == "abc-123"
    src = Path(bridge_client.__file__).read_text(encoding="utf-8")
    assert '"target_nonce": nonce' in src and 'heartbeat.get("session_nonce")' in src


def test_piano_roll_dir_resolution_order(tmp_path, monkeypatch):
    pytest.importorskip("channels", reason="fl-studio-api-stubs not installed")
    for name in ("FLMCP_PIANO_ROLL_DIR", "FLMCP_USER_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    bridge = _load_bridge("flmcp_prod5_bridge_dirs")
    fallback = bridge.SCRIPT_DIR.parent.parent / "Piano roll scripts"
    assert bridge._piano_roll_dir() == fallback

    monkeypatch.setenv("FLMCP_USER_DATA_DIR", str(tmp_path / "ud"))
    assert bridge._piano_roll_dir() == tmp_path / "ud" / "FL Studio" / "Settings" / "Piano roll scripts"

    monkeypatch.setenv("FLMCP_PIANO_ROLL_DIR", str(tmp_path / "pr"))
    assert bridge._piano_roll_dir() == tmp_path / "pr"
    reloaded = _load_bridge("flmcp_prod5_bridge_dirs2")
    assert reloaded.PR_REQUEST == tmp_path / "pr" / "fLMCP_request.json"
    assert reloaded.PR_STATE == tmp_path / "pr" / "fLMCP_state.json"


# ---------------------------------------------------------------------------
# Piano-roll script: bisect index
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pyscript():
    sys.modules.setdefault("flpianoroll", SimpleNamespace())
    return runpy.run_path(str(PYSCRIPT_PATH))


def _naive(criteria, midi, tick, tol):
    return any(m == midi and abs(tick - t) <= tol for m, t in criteria)


def test_near_criterion_matches_the_linear_scan(pyscript):
    rng = random.Random(7)
    criteria = [(rng.randrange(36, 48), rng.randrange(0, 4000)) for _ in range(300)]
    index = pyscript["_index_by_pitch"](criteria)
    near = pyscript["_near_criterion"]
    for _ in range(3000):
        midi, tick, tol = rng.randrange(34, 50), rng.randrange(-20, 4020), rng.choice([0, 1, 6, 12])
        assert near(index, midi, tick, tol) == _naive(criteria, midi, tick, tol)
    assert near(pyscript["_index_by_pitch"]([]), 60, 0, 6) is False
    edge = pyscript["_index_by_pitch"]([(60, 100)])
    assert near(edge, 60, 106, 6) and near(edge, 60, 94, 6)
    assert not near(edge, 60, 107, 6) and not near(edge, 61, 100, 6)


@pytest.mark.timing
def test_indexed_matching_scales_to_19000_notes(pyscript):
    rng = random.Random(11)
    criteria = [(rng.randrange(0, 128), rng.randrange(0, 10**7)) for _ in range(19000)]
    notes = [(rng.randrange(0, 128), rng.randrange(0, 10**7)) for _ in range(19000)]
    start = time.perf_counter()
    index = pyscript["_index_by_pitch"](criteria)
    near = pyscript["_near_criterion"]
    hits = sum(1 for midi, tick in notes if near(index, midi, tick, 6))
    elapsed = time.perf_counter() - start
    assert hits >= 0
    assert elapsed < 0.5  # the quadratic scan takes tens of seconds here


def test_delete_and_edit_use_the_pitch_index():
    src = PYSCRIPT_PATH.read_text(encoding="utf-8")
    assert "_near_criterion(index, n.number, n.time, tol)" in src
    assert "_near_criterion(matches, n.number, n.time, tol)" in src
    assert "any(n.number == midi" not in src


# ---------------------------------------------------------------------------
# macOS repeat fallback
# ---------------------------------------------------------------------------


def test_mac_repeat_fallback_gate(monkeypatch):
    monkeypatch.delenv("FLMCP_MAC_REPEAT_FALLBACK", raising=False)
    assert fl_windows.mac_repeat_fallback_allowed() is False
    assert fl_windows.mac_repeat_fallback_allowed(True) is True
    for value in ("1", "true", "YES", "on"):
        monkeypatch.setenv("FLMCP_MAC_REPEAT_FALLBACK", value)
        assert fl_windows.mac_repeat_fallback_allowed() is True
    monkeypatch.setenv("FLMCP_MAC_REPEAT_FALLBACK", "0")
    assert fl_windows.mac_repeat_fallback_allowed() is False


def _stage_on_mac(monkeypatch, tmp_path, *, env):
    (tmp_path / "ComposeWithLLM.pyscript").write_text("")
    for name, value in (("PR_DIR", tmp_path), ("REQUEST_FILE", tmp_path / "fLMCP_request.json"),
                        ("STATE_FILE", tmp_path / "fLMCP_state.json")):
        monkeypatch.setitem(file_bridge.__dict__, name, value)
    monkeypatch.setattr(file_bridge.sys, "platform", "darwin")
    monkeypatch.setattr(file_bridge, "_LAST_NAMED_RUN", None)
    if env is None:
        monkeypatch.delenv("FLMCP_MAC_REPEAT_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("FLMCP_MAC_REPEAT_FALLBACK", env)
    seen = {}

    def run(script, folder, *, allow_hotkey_fallback=True, **kw):
        seen["allow"] = allow_hotkey_fallback
        if allow_hotkey_fallback:
            return {"ok": True, "trigger": "hotkey", "hotkey_sent": True}
        return {"ok": False, "trigger": None, "reason": "menu item not found"}

    monkeypatch.setattr(fl_windows, "run_piano_roll_script", run)
    result = file_bridge.stage_and_run([{"action": "clear"}], wait_sec=0.05)
    queue = json.loads((tmp_path / "fLMCP_request.json").read_text(encoding="utf-8"))
    return result, queue, seen


def test_mac_without_opt_in_never_presses_the_repeat_hotkey(monkeypatch, tmp_path):
    result, queue, seen = _stage_on_mac(monkeypatch, tmp_path, env=None)
    assert seen["allow"] is False
    assert result["ok"] is False and result["trigger"] is None
    assert queue and queue["request_id"] == result["request_id"]  # still queued for a manual run
    assert "FLMCP_MAC_REPEAT_FALLBACK=1" in json.dumps(result)


def test_mac_opt_in_keeps_an_unacknowledged_request_queued(monkeypatch, tmp_path):
    result, queue, seen = _stage_on_mac(monkeypatch, tmp_path, env="1")
    assert seen["allow"] is True
    assert result["ok"] is False and result["trigger"] == "hotkey"
    assert queue and queue["request_id"] == result["request_id"]
    assert "Tools > Scripts > ComposeWithLLM" in result["note"]


# ---------------------------------------------------------------------------
# Render: atomic multi-format publish
# ---------------------------------------------------------------------------


def test_publish_outputs_roll_back_on_failure(tmp_path, monkeypatch):
    staging = tmp_path / "stage"
    staging.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    old_wav = out / "song.wav"
    old_wav.write_bytes(b"OLD-WAV")
    new_wav, new_mp3 = staging / "n.wav", staging / "n.mp3"
    new_wav.write_bytes(b"NEW-WAV")
    new_mp3.write_bytes(b"NEW-MP3")
    pairs = [(new_wav, old_wav), (new_mp3, out / "song.mp3")]

    real_replace = os.replace

    def flaky(src, dst):
        if str(dst).endswith("song.mp3"):
            raise OSError("disk full")
        return real_replace(src, dst)

    monkeypatch.setattr(fl_render.os, "replace", flaky)
    with pytest.raises(OSError, match="disk full"):
        fl_render._publish_outputs(pairs, staging)
    monkeypatch.setattr(fl_render.os, "replace", real_replace)
    assert old_wav.read_bytes() == b"OLD-WAV"
    assert not (out / "song.mp3").exists()


def test_publish_outputs_success_replaces_everything(tmp_path):
    staging = tmp_path / "stage"
    staging.mkdir()
    old = tmp_path / "song.wav"
    old.write_bytes(b"OLD")
    new = staging / "n.wav"
    new.write_bytes(b"NEW")
    fl_render._publish_outputs([(new, old)], staging)
    assert old.read_bytes() == b"NEW"


def test_validate_destinations_rejects_bad_targets(tmp_path):
    folder = tmp_path / "folder.wav"
    folder.mkdir()
    with pytest.raises(OSError):
        fl_render._validate_destinations([folder])
    with pytest.raises(OSError):
        fl_render._validate_destinations([tmp_path / "missing" / "x.wav"])
    fl_render._validate_destinations([tmp_path / "ok.wav"])


# ---------------------------------------------------------------------------
# Prompts, search ranking, toolsets, resources, console
# ---------------------------------------------------------------------------


def _prompt_text(name: str, *args, **kwargs) -> str:
    fn = getattr(prompts, name)
    out = fn(*args, **kwargs)
    return out if isinstance(out, str) else json.dumps(out, default=str)


def test_match_reference_mix_prompt_uses_the_real_tool_arguments():
    src = (ROOT / "src" / "fl_studio_mcp" / "prompts.py").read_text(encoding="utf-8")
    assert '"audio_path": <bounce wav>' in src
    assert '"target":' in src
    assert 'args={{"dry_run": true}}' in src
    assert "`dry_run=False`" in src


def _run_app(coro_factory):
    from anyio import run

    return run(coro_factory)


def _with_client(fn, toolsets="compact"):
    prior_persist = os.environ.get("FLMCP_PERSIST_STATE")
    prior = os.environ.get("FLMCP_TOOLSETS")
    os.environ["FLMCP_PERSIST_STATE"] = "0"
    os.environ["FLMCP_TOOLSETS"] = toolsets
    try:
        from mcp.client import Client
        from fl_studio_mcp.server import build_app

        async def main():
            async with Client(build_app()) as client:
                return await fn(client)

        return asyncio.run(main())
    finally:
        if prior_persist is None:
            os.environ.pop("FLMCP_PERSIST_STATE", None)
        else:
            os.environ["FLMCP_PERSIST_STATE"] = prior_persist
        if prior is None:
            os.environ.pop("FLMCP_TOOLSETS", None)
        else:
            os.environ["FLMCP_TOOLSETS"] = prior


@pytest.mark.parametrize(("query", "expected"), [
    ("place a clip in playlist", "project_flp_arrange"),
    ("loudness of my song", "audio_loudness_report"),
    ("make my kick louder", "mixer_set_volume_db"),
])
def test_search_ranks_the_intended_tool_first(query, expected):
    async def go(client):
        res = await client.call_tool("fl_search_tools", {"query": query, "limit": 5})
        return [t["name"] for t in res.structured_content["tools"]]

    names = _with_client(go)
    assert names[0] == expected


def test_enable_toolsets_accepts_a_single_string_or_a_list():
    async def go(client):
        single = await client.call_tool("fl_enable_toolsets", {"enable": "mixer"})
        as_list = await client.call_tool("fl_enable_toolsets", {"enable": ["mixer"]})
        disabled = await client.call_tool("fl_enable_toolsets", {"disable": "mixer"})
        return single, as_list, disabled

    single, as_list, disabled = _with_client(go)
    assert not single.is_error and single.structured_content["ok"] is True
    assert "mixer_set_volume_db" in single.structured_content["added"]
    assert not as_list.is_error
    assert not disabled.is_error


def test_toolset_name_coercion_helper():
    from fl_studio_mcp.tools import _toolsets

    assert _toolsets._as_name_list(None) is None
    assert _toolsets._as_name_list("mixer") == ["mixer"]
    assert _toolsets._as_name_list("mixer, audio  playlist") == ["mixer", "audio", "playlist"]
    assert _toolsets._as_name_list(("a", "b")) == ["a", "b"]
    with pytest.raises(ValueError):
        _toolsets._as_name_list(3)


def test_offline_resources_give_a_short_error_without_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path / "no-such-bridge"))

    async def go(client):
        out = []
        for uri in ("fl://status", "fl://mixer", "fl://playlist"):
            res = await client.read_resource(uri)
            out.append(res.contents[0].text)
        return out

    for text in _with_client(go):
        body = json.loads(text)
        assert body["ok"] is False
        assert "bridge unavailable" in body["error"]
        assert "Errno" not in text and "No such file" not in text
        assert str(tmp_path) not in text and ".lock" not in text


def test_resource_error_sanitizer():
    from fl_studio_mcp.resources import project

    payload = project._error_payload(FileNotFoundError(2, "No such file", "/x/y.lock"))
    assert payload == {"ok": False, "error": project.UNAVAILABLE}
    payload = project._error_payload(RuntimeError("[Errno 13] denied: 'C:\\Users\\me\\a.lock'"))
    assert "Errno" not in payload["error"] and "Users" not in payload["error"]
    assert project._error_payload(ValueError(""))["error"] == "ValueError"


def test_console_badge_counts_only_when_truncated():
    tracks = [{"index": i, "name": f"T{i}"} for i in range(30)]
    html = session_console.build_console_html({"mixer_tracks": tracks})
    state = json.loads(html.split('<script type="application/json"', 1)[1].split(">", 1)[1].split("</script>")[0])
    assert len(state["mixer_tracks"]) == 17
    assert state["mixer_tracks_total"] == 30
    html = session_console.build_console_html({"mixer_tracks": tracks[:5], "mixer_tracks_total": 99})
    state = json.loads(html.split('<script type="application/json"', 1)[1].split(">", 1)[1].split("</script>")[0])
    assert "mixer_tracks_total" not in state
    js = (ROOT / "src" / "fl_studio_mcp" / "assets" / "session_console.js").read_text(encoding="utf-8")
    assert '" of " + Math.floor(totalTracks)' in js
    assert 'tracks.length + (tracks.length === 1 ? " track" : " tracks")' in js


def test_console_docs_and_css_polish():
    assert "Session Console 2.0 adds" not in (ROOT / "src/fl_studio_mcp/session_console.py").read_text("utf-8")
    css = (ROOT / "src" / "fl_studio_mcp" / "assets" / "session_console.css").read_text(encoding="utf-8")
    assert "@media (prefers-reduced-motion: reduce)" in css


def test_agents_release_checklist_names_the_audio_bundle():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "mcpb-audio/manifest.json" in text and "mcpb-audio/pyproject.toml" in text


def test_console_server_emits_mixer_tracks_total_when_truncated(monkeypatch):
    from fl_studio_mcp import bridge_client, console_server

    console_server._invalidate_mixer_cache()
    tracks = [{"index": i, "name": f"Track {i}", "volume_db": 0.0, "is_muted": False, "is_solo": False} for i in range(25)]

    class _ManyTracksBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, cmd: str, **_kw):
            if cmd == "mixer.allTracks":
                return {"tracks": tracks}
            return {}

    monkeypatch.setattr(bridge_client, "get_client", lambda: _ManyTracksBridge())
    try:
        st = console_server.collect_console_state(_live_probe=(True, {"tempo": 128.0}))
        assert len(st["mixer_tracks"]) == 17
        assert st["mixer_tracks_total"] == 25
    finally:
        console_server._invalidate_mixer_cache()
