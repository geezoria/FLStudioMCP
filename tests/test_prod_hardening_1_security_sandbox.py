"""Wave PROD-1: embedded-path, preset, script-sandbox, FL-lock, HTTP-auth and release-pipeline hardening."""
from __future__ import annotations

import asyncio
import http.client
import json
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from anyio import create_task_group, fail_after, run, to_thread
from mcp.client import Client

from fl_studio_mcp import bridge_client, console_server, flp_writer, http_auth, path_guard, paths
from fl_studio_mcp import fl_script_studio as studio
from fl_studio_mcp.server import _is_non_blocking_tool_call, _is_truthy_flag, build_app
from fl_studio_mcp.tools.mixer import _helpers as mixer_helpers

ROOT = Path(__file__).resolve().parents[1]
windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows path / Job Object semantics")

VFX_OK = "def onTriggerVoice(incomingVoice):\n    pass\n"
PIANO_OK = "import flpianoroll as flp\n\ndef apply(form):\n    pass\n"


# --------------------------------------------------------------------------- #
# 1. Asset paths embedded in .flp/.fst files
# --------------------------------------------------------------------------- #


@pytest.fixture
def fs_probes(monkeypatch):
    """Record every path that reaches `Path.resolve`, `is_file`, `exists` or `stat`."""
    seen: list[str] = []
    for name in ("resolve", "is_file", "exists", "stat"):
        original = getattr(Path, name)

        def probe(self, *args, _original=original, **kwargs):
            seen.append(str(self))
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(Path, name, probe)
    return seen


def test_embedded_env_vars_stay_literal(tmp_path, monkeypatch, fs_probes):
    secret_dir = tmp_path / "s3cr3t-value"
    secret_dir.mkdir()
    (secret_dir / "kick.wav").write_bytes(b"RIFF")
    monkeypatch.setenv("FLMCP_TEST_API_KEY", str(secret_dir))
    project = tmp_path / "project"
    project.mkdir()
    fs_probes.clear()
    for raw in (r"%FLMCP_TEST_API_KEY%\kick.wav", "$FLMCP_TEST_API_KEY/kick.wav", "${FLMCP_TEST_API_KEY}/kick.wav"):
        assert flp_writer._resolve_asset_path(raw, project, []) is None, raw
    assert fs_probes and not any("s3cr3t-value" in path for path in fs_probes)


def test_embedded_home_tilde_is_not_expanded(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "kick.wav").write_bytes(b"RIFF")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    project = tmp_path / "project"
    project.mkdir()
    assert flp_writer._resolve_asset_path("~/kick.wav", project, []) is None


def test_fl_macros_and_relative_assets_still_resolve(tmp_path, monkeypatch):
    install, project = tmp_path / "fl", tmp_path / "project"
    factory = install / "Data" / "Patches" / "factory.wav"
    factory.parent.mkdir(parents=True)
    factory.write_bytes(b"RIFF")
    project.mkdir()
    (project / "local.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(paths, "fl_install_dir", lambda: install)
    resolve = flp_writer._resolve_asset_path
    assert resolve(r"%FLStudioFactoryData%\Data\Patches\factory.wav", project, []) == factory.resolve()
    assert resolve("local.wav", project, []) == (project / "local.wav").resolve()


@windows_only
@pytest.mark.parametrize(
    "raw",
    [
        r"\\attacker.invalid\share\kick.wav",
        "//attacker.invalid/share/kick.wav",
        r"\\?\UNC\attacker.invalid\share\kick.wav",
        r"\\.\UNC\attacker.invalid\share\kick.wav",
        r"\??\UNC\attacker.invalid\share\kick.wav",
    ],
)
def test_embedded_unc_asset_never_touches_the_network(tmp_path, monkeypatch, fs_probes, raw):
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    assert flp_writer._resolve_asset_path(raw, tmp_path, []) is None
    # Joined onto the project folder the text is a harmless local path, so only network forms count.
    assert not [path for path in fs_probes if path.startswith(("\\\\", "\\??\\"))]


def test_embedded_asset_respects_the_path_guard(tmp_path, monkeypatch):
    allowed, outside = tmp_path / "allowed", tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    (allowed / "in.wav").write_bytes(b"RIFF")
    (outside / "out.wav").write_bytes(b"RIFF")
    monkeypatch.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
    resolve = flp_writer._resolve_asset_path
    assert resolve(str(allowed / "in.wav"), allowed, []) == (allowed / "in.wav").resolve()
    assert resolve(str(outside / "out.wav"), allowed, []) is None


def test_embedded_sensitive_path_is_missing_without_a_stat(tmp_path, monkeypatch):
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    target = Path.home() / ".ssh" / "id_rsa"
    stats: list[str] = []
    original = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: stats.append(str(self)) or original(self))
    assert flp_writer._resolve_asset_path(str(target), tmp_path, []) is None
    assert str(target) not in stats


# --------------------------------------------------------------------------- #
# 2. Mixer preset paths
# --------------------------------------------------------------------------- #


@windows_only
@pytest.mark.parametrize(
    "raw",
    [
        r"\\attacker.invalid\share\x.fst",
        "//attacker.invalid/share/x.fst",
        r"\\?\UNC\attacker.invalid\share\x.fst",
        r"\??\UNC\attacker.invalid\share\x.fst",
    ],
)
@pytest.mark.parametrize("helper", ["_guard_resolved_preset_path", "_guard_preset_arg_if_path_like"])
def test_unc_preset_is_refused_before_any_filesystem_access(monkeypatch, fs_probes, helper, raw):
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    resolved: list[str] = []
    original = path_guard._resolve_path
    monkeypatch.setattr(
        path_guard, "_resolve_path", lambda p, **kw: resolved.append(str(p)) or original(p, **kw)
    )
    with pytest.raises(ValueError):
        getattr(mixer_helpers, helper)(raw)
    assert not any("attacker.invalid" in path for path in resolved + fs_probes)


def test_preset_names_still_pass_through(monkeypatch):
    monkeypatch.delenv(path_guard.ALLOWED_DIRS_ENV, raising=False)
    assert mixer_helpers._guard_preset_arg_if_path_like("Fruity Limiter") == "Fruity Limiter"


# --------------------------------------------------------------------------- #
# 3. Script validator, .fst codec and simulation sandbox
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("token", ["<linebreak>", "<LINEBREAK>", "<LineBreak>"])
def test_linebreak_token_is_rejected_by_validator_and_codec(token):
    code = VFX_OK + f"# harmless{token}import os\n"
    result = studio.validate_fl_script(code, kind="vfx")
    assert result["ok"] is False and "<linebreak>" in result["errors"][0]
    with pytest.raises(ValueError, match="linebreak"):
        studio.build_vfx_fst_bytes(code)


def test_vfx_fst_round_trip_is_exact():
    assert studio.extract_vfx_fst_source(studio.build_vfx_fst_bytes(VFX_OK)) == VFX_OK


@pytest.mark.parametrize(("kind", "body"), [("vfx", VFX_OK), ("piano_roll", PIANO_OK)])
@pytest.mark.parametrize(
    "header",
    [
        "# coding: raw_unicode_escape\n",
        "# -*- coding: raw-unicode-escape -*-\n",
        "# vim: set fileencoding=utf-7 :\n",
        "#!/usr/bin/python\n# coding=latin-1\n",
        "# first line\r\n# coding: unicode_escape\r\n",
        "\ufeff# coding: utf-16\n",
        "\n\n\n# coding: raw_unicode_escape\n",
        "# coding: utf8x\n",
    ],
)
def test_non_utf8_coding_declaration_is_rejected(kind, body, header):
    result = studio.validate_fl_script(header + body, kind=kind)
    assert result["ok"] is False
    assert any("encoding declaration" in error for error in result["errors"])


@pytest.mark.parametrize(("kind", "body"), [("vfx", VFX_OK), ("piano_roll", PIANO_OK)])
@pytest.mark.parametrize(
    "header", ["", "# coding: utf-8\n", "# -*- coding: UTF_8 -*-\n", "# one\n# two\n# coding: latin-1\n"]
)
def test_utf8_or_inert_coding_comment_is_accepted(kind, body, header):
    result = studio.validate_fl_script(header + body, kind=kind)
    assert result["ok"] is True, result["errors"]


def test_fst_encoder_enforces_the_decoder_size_limit():
    assert studio._MAX_VFX_FST_BYTES == 2_097_152
    # Each newline grows to 11 bytes, so a small source can pass the limit once encoded.
    with pytest.raises(ValueError, match="exceeds maximum allowed size"):
        studio.build_vfx_fst_bytes("x = 1" + "\n" * 200_000)


def test_fst_decoder_rejects_an_incomplete_fldt_chunk():
    data = studio.build_vfx_fst_bytes(VFX_OK)
    with pytest.raises(ValueError, match="truncated FLdt"):
        studio.extract_vfx_fst_source(data[:-1])
    pos = data.index(b"FLdt") + 4
    (length,) = struct.unpack_from("<I", data, pos)
    oversized = data[:pos] + struct.pack("<I", length + 1) + data[pos + 4 :]
    with pytest.raises(ValueError, match="truncated FLdt"):
        studio.extract_vfx_fst_source(oversized)


def _worker(code: str, *, timeout_sec: float = 20.0) -> tuple[int, bytes, bytes]:
    return studio._run_confined_worker([sys.executable, "-I", "-c", code], b"", timeout_sec=timeout_sec)


def test_confined_worker_passes_stdin_and_returns_output():
    code = "import sys; d = sys.stdin.buffer.read(); sys.stdout.write(str(len(d))); sys.stderr.write('e'); sys.exit(3)"
    result = studio._run_confined_worker([sys.executable, "-I", "-c", code], b"x" * 300_000, timeout_sec=20.0)
    assert result == (3, b"300000", b"e")


@windows_only
def test_windows_job_caps_worker_memory():
    assert studio._WORKER_MEMORY_LIMIT_BYTES == 256 * 1024 * 1024
    code = "b = bytearray({mib} * 1024 * 1024); print('allocated')"
    returncode, stdout, _ = _worker(code.format(mib=64))
    assert returncode == 0 and b"allocated" in stdout
    returncode, stdout, stderr = _worker(code.format(mib=400))
    assert returncode != 0 and b"allocated" not in stdout and b"MemoryError" in stderr


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_worker_is_killed_as_soon_as_output_passes_the_cap(monkeypatch, stream):
    monkeypatch.setattr(studio, "_MAX_WORKER_STDOUT_BYTES", 256 * 1024)
    monkeypatch.setattr(studio, "_MAX_WORKER_STDERR_BYTES", 256 * 1024)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="output exceeded size limit"):
        _worker(f"import sys\nwhile True: sys.{stream}.write('x' * 65536)", timeout_sec=30.0)
    assert time.monotonic() - started < 20.0  # killed by the cap, not by the deadline


def test_worker_deadline_kills_the_process_tree(tmp_path):
    beat = tmp_path / "beat.txt"
    code = (
        "import time\n"
        "while True:\n"
        f"    open({str(beat)!r}, 'a').write('.')\n"
        "    time.sleep(0.02)\n"
    )
    with pytest.raises(subprocess.TimeoutExpired):
        _worker(code, timeout_sec=3.0)
    assert beat.exists()
    size = beat.stat().st_size
    time.sleep(0.3)
    assert beat.stat().st_size == size


@pytest.mark.parametrize("kind", ["vfx", "piano_roll"])
def test_worker_caps_its_error_message(kind):
    raiser = "raise ValueError('A' * 1_000_000)"
    if kind == "vfx":
        result = studio.simulate_vfx_script(f"def onTriggerVoice(v):\n    {raiser}\n")
    else:
        result = studio.simulate_piano_roll_script(f"import flpianoroll\n\ndef apply(form):\n    {raiser}\n")
    assert result["ok"] is False
    assert "AAAA" in result["error"] and len(result["error"]) <= 4096


# --------------------------------------------------------------------------- #
# 4. fl_state_lock classification
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("raw", [True, "1", "true", "T", "yes", " Y ", "on", "ON", 1, 1.0, 2, 10**400])
def test_truthy_flags_match_pydantic(raw):
    assert _is_truthy_flag(raw) is True


@pytest.mark.parametrize(
    "raw", [False, None, "0", "false", "f", "no", "N", "off", "", 0, 0.0, float("nan"), float("inf"), [], {}]
)
def test_other_flags_are_not_truthy(raw):
    assert _is_truthy_flag(raw) is False


@pytest.mark.parametrize("router", ["fl_flp", "fl_project"])
def test_json_string_args_do_not_bypass_the_fl_lock(router):
    def skips_lock(action: str, args: Any) -> bool:
        return _is_non_blocking_tool_call(router, {"action": action, "args": args})

    assert skips_lock("arrange_song", '{"commit": false}') is True
    assert skips_lock("arrange_song", '{"commit": "n"}') is True
    for args in ('{"commit": true}', '{"commit": "y"}', {"commit": "t"}, {"commit": 1.0}, {"commit": "maybe"}):
        assert skips_lock("arrange_song", args) is False, args
    for args in ("{broken", "[1]", '"text"', "[" * 100_000, ["commit"], 7):
        assert skips_lock("arrange_song", args) is False, args
        assert skips_lock("delivery_pack", args) is False, args
    assert skips_lock("delivery_pack", '{"dry_run": "y", "renderer": "fl"}') is True
    assert skips_lock("delivery_pack", '{"dry_run": false, "renderer": "fl"}') is False
    assert skips_lock("delivery_pack", '{"apply": "y", "renderer": "fl"}') is False


def test_direct_tool_with_json_string_or_unreadable_arguments():
    assert _is_non_blocking_tool_call("project_arrange_song", '{"commit": false}') is True
    assert _is_non_blocking_tool_call("project_arrange_song", '{"commit": true}') is False
    assert _is_non_blocking_tool_call("project_arrange_song", "{broken") is False
    assert _is_non_blocking_tool_call("fl_flp", "{broken") is False


def test_json_string_commit_waits_for_the_lock_end_to_end(monkeypatch):
    from fl_studio_mcp.tools import mixer as mixer_tools

    live_entered, release_live, preview_done, commit_done = (threading.Event() for _ in range(4))

    class HoldingClient:
        def call(self, action: str, **_kw: Any) -> dict[str, Any]:
            live_entered.set()
            release_live.wait(10.0)
            return {"count": 16}

    monkeypatch.setattr(mixer_tools, "get_client", HoldingClient)
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app()) as client, create_task_group() as tg:

            async def arrange(args: str, done: threading.Event) -> None:
                # The tool may reject these arguments: only when it runs matters here.
                await client.call_tool("fl_flp", {"action": "arrange_song", "args": args})
                done.set()

            tg.start_soon(client.call_tool, "fl_mixer", {"action": "count"})
            try:
                assert await to_thread.run_sync(live_entered.wait, 5.0)
                with fail_after(5.0):
                    await arrange('{"commit": false, "sections": "invalid"}', preview_done)
                tg.start_soon(arrange, '{"commit": true, "sections": "invalid"}', commit_done)
                assert not await to_thread.run_sync(commit_done.wait, 0.5)
                release_live.set()
                assert await to_thread.run_sync(commit_done.wait, 5.0)
            finally:
                release_live.set()

    run(exercise)
    assert preview_done.is_set()


# --------------------------------------------------------------------------- #
# 5. HTTP auth and console server
# --------------------------------------------------------------------------- #


def test_bearer_verifier_handles_non_ascii_tokens():
    secret = "correct-horse-battery-staple-0123456789"
    verifier = http_auth.StaticBearerTokenVerifier([secret])
    for token in ("pässwörd", "\udcff", "токен"):
        assert asyncio.run(verifier.verify_token(token)) is None
    assert asyncio.run(verifier.verify_token(secret)) is not None


def _console_request(srv: Any, method: str, path: str, headers: dict[str, bytes | str], body: bytes = b"") -> tuple[int, Any]:
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10.0)
    try:
        conn.request(method, path, body=body or None, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def test_console_rejects_non_ascii_tokens_and_deeply_nested_json():
    with console_server.ConsoleServer(port=0, state_provider=lambda _pp: {}) as srv:
        bad = "t\u00f6ken".encode("latin-1")
        json_type = {"Content-Type": "application/json"}
        for method, path, headers, body in (
            ("GET", "/api/state", {console_server.TOKEN_HEADER: bad}, b""),
            ("GET", "/api/state?token=t%C3%B6ken", {}, b""),
            ("POST", "/api/action", {console_server.TOKEN_HEADER: bad, **json_type}, b"{}"),
        ):
            status, payload = _console_request(srv, method, path, headers, body)
            assert status == 403 and payload["error"] == "invalid_token", (method, path)

        nested = b"[" * 30_000 + b"]" * 30_000
        status, payload = _console_request(
            srv, "POST", "/api/action", {console_server.TOKEN_HEADER: srv.token, **json_type}, nested
        )
        assert status == 400 and payload["error"] == "invalid_json"


@pytest.mark.parametrize("failure", [{"ok": False, "error": "timeout"}, {"ok": False, "tracks": []}, {}, None])
def test_mixer_bridge_error_returns_empty_and_is_not_cached(monkeypatch, failure):
    replies: list[Any] = [failure, {"tracks": [{"index": 1, "track": 1, "name": "Kick", "volume_db": -2.0}]}]

    class FakeBridge:
        def is_available(self) -> bool:
            return True

        def call(self, _action: str, **_kw: Any) -> Any:
            return replies.pop(0)

    bridge = FakeBridge()
    monkeypatch.setattr(bridge_client, "get_client", lambda: bridge)
    monkeypatch.setattr(console_server, "_MIXER_CACHE", None)
    assert console_server._collect_mixer_tracks(True) == []
    assert [track["name"] for track in console_server._collect_mixer_tracks(True)] == ["Kick"]


# --------------------------------------------------------------------------- #
# 6. Release pipeline and Windows installer
# --------------------------------------------------------------------------- #


def _release_jobs() -> dict[str, str]:
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text("utf-8").split("\njobs:\n", 1)[1]
    parts = re.split(r"(?m)^  ([\w-]+):\n", text)
    return dict(zip(parts[1::2], parts[2::2]))


def test_pypi_waits_for_build_and_verify():
    jobs = _release_jobs()
    assert re.search(r"(?m)^    needs: \[build, verify\]$", jobs["pypi"])
    for command in (
        'python -m pip install -e ".[dev]"',
        "ruff check .",
        "python scripts/check_docs_sync.py",
        "python -m py_compile fl_bridge/device_FLStudioMCP.py fl_bridge/piano_roll/ComposeWithLLM.pyscript",
        "pytest -q",
        "node --test tests/js/session_console.test.mjs",
    ):
        assert f"run: {command}\n" in jobs["verify"], command


def test_build_checks_the_changelog_before_publishing(tmp_path):
    build = _release_jobs()["build"]
    match = re.search(r"- name: CHANGELOG\.md has notes[^\n]*\n        run: \|\n((?:          [^\n]*\n)+)", build)
    assert match and match.start() < build.index("uv build")
    script = re.sub(r"(?m)^ {10}", "", match.group(1))

    bash = shutil.which("bash")
    if sys.platform == "win32" or bash is None:
        pytest.skip("the step itself runs in bash on a POSIX runner")
    (tmp_path / "CHANGELOG.md").write_text(
        "## [Unreleased]\n\n## [2.0.0] - today\n\n- Notes\n\n## [1.9.0] - empty\n\n## [1.8.0]\n- Old\n", "utf-8"
    )
    for tag, ok in (("v2.0.0", True), ("v1.8.0", True), ("v1.9.0", False), ("v2x0.0", False), ("v3.0.0", False)):
        env = {"PATH": "/usr/bin:/bin", "GITHUB_REF_NAME": tag, "RUNNER_TEMP": str(tmp_path)}
        proc = subprocess.run([bash, "-e", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert (proc.returncode == 0) is ok, (tag, proc.stdout, proc.stderr)


def test_windows_installer_checks_every_native_exit_code():
    lines = [
        line.strip()
        for line in (ROOT / "scripts" / "install_windows.ps1").read_text("utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    calls = [i for i, line in enumerate(lines) if line.startswith(("& $py", "& $PythonExe"))]
    assert len(calls) == 6
    assert sum("& $" in line for line in lines) == len(calls)  # none hidden inside a one-line block
    for i in calls:
        assert lines[i + 1].startswith("Assert-LastExitCode "), lines[i]
    body = " ".join(lines)
    assert re.search(r"function Assert-LastExitCode.*?if \(\$LASTEXITCODE -ne 0\) \{ throw ", body)


def test_path_guard_blocks_win32_nt_object_namespace_and_unc(monkeypatch):
    from fl_studio_mcp import path_guard

    monkeypatch.setattr(path_guard.sys, "platform", "win32")
    assert path_guard._is_win_device_namespace(r"\??\UNC\attacker.example\share\secret.wav") is True
    assert path_guard._is_win_device_namespace(r"\??\C:\Windows\win.ini") is True
    assert path_guard._parse_win_unc(r"\??\UNC\attacker.example\share\secret.wav") == (
        "attacker.example",
        "share",
        "secret.wav",
    )
    with pytest.raises(ValueError, match="device namespace|UNC|network"):
        path_guard.guard_path(r"\??\UNC\attacker.example\share\secret.wav", mode="read", allow_missing=True)
