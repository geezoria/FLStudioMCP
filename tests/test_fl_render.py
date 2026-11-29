import subprocess
from pathlib import Path

import pytest
from fl_studio_mcp import fl_render
from fl_studio_mcp.tools import project
from test_fl_windows import Registrar


@pytest.fixture
def source(tmp_path, monkeypatch):
    path = tmp_path/"input name.flp"
    path.write_bytes(b"project")
    monkeypatch.setattr(fl_render, "executable", lambda: Path("FL64.exe"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    return path


@pytest.mark.parametrize("platform,prefix", [("win32", "/"), ("darwin", "-")])
def test_render_stages_output_and_handles_spaces(source, monkeypatch, platform, prefix):
    def run(args, **opts):
        assert args[1:3] == [prefix+"Rmix", prefix+"Eflac"]
        assert args[4] == str(source)
        assert opts["timeout"] == 32 and opts["cwd"] == source.parent
        assert opts["stdin"] == opts["stdout"] == subprocess.DEVNULL
        (Path(args[3][2:])/"mix.flac").write_bytes(b"audio")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(fl_render.sys, "platform", platform)
    monkeypatch.setattr(fl_render.subprocess, "run", run)
    out = source.parent/"output audio.flac"
    r = Registrar()
    project.register(r)
    result = r.tools["project_render"](flp_path=str(source), path=str(out), format="flac", timeout_sec=32)
    assert result["ok"] and out.read_bytes() == b"audio"
    assert set(source.parent.iterdir()) == {source, out}


@pytest.mark.parametrize("failure", ["timeout", "no_file", "process_error"])
def test_failed_render_preserves_old_output(source, monkeypatch, failure):
    def run(args, **opts):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(args, 1)
        return subprocess.CompletedProcess(args, int(failure == "process_error"))
    monkeypatch.setattr(fl_render.subprocess, "run", run)
    out = source.with_suffix(".wav")
    out.write_bytes(b"original")
    assert not fl_render.render(source)["ok"]
    assert out.read_bytes() == b"original"
    assert set(source.parent.iterdir()) == {source, out}


def test_validation_and_unsupported_options(source, monkeypatch):
    assert not fl_render.render(source.with_name("missing.flp"))["ok"]
    assert not fl_render.render(source, mode="pattern")["ok"]
    assert not fl_render.render(source, split_mixer_tracks=True)["ok"]
    with pytest.raises(ValueError):
        fl_render.render(source, str(source))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 1)
    assert "running" in fl_render.render(source)["error"]
    monkeypatch.setattr(fl_render, "executable", lambda: None)
    assert "FLMCP_FL_BINARY" in fl_render.render(source)["hint"]
