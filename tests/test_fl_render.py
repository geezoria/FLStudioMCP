import struct
import subprocess
from pathlib import Path

import pytest
from fl_studio_mcp import fl_render, paths
from fl_studio_mcp.tools import project
from test_fl_windows import Registrar


@pytest.fixture
def source(tmp_path, monkeypatch):
    path = tmp_path / "input name.flp"
    path.write_bytes(b"project")
    monkeypatch.setattr(fl_render, "executable", lambda: Path("FL64.exe"))
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    return path


def _valid_wav_bytes(frames: int = 128) -> bytes:
    data_size = frames * 4
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, 44100, 44100 * 4, 4, 16)
    data = struct.pack("<4sI", b"data", data_size) + bytes(data_size)
    return struct.pack("<4sI4s", b"RIFF", 4 + len(fmt) + len(data), b"WAVE") + fmt + data


def test_render_windows_stages_output_and_handles_spaces(source, monkeypatch):
    def run(args, **opts):
        assert args[1:3] == ["/Rmix", "/Eflac"]
        assert args[4] == str(source)
        assert opts["timeout"] == 32 and opts["cwd"] == source.parent
        assert opts["stdin"] == opts["stdout"] == subprocess.DEVNULL
        (Path(args[3][2:]) / "mix.flac").write_bytes(b"audio")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(fl_render.sys, "platform", "win32")
    monkeypatch.setattr(fl_render.subprocess, "run", run)
    out = source.parent / "output audio.flac"
    r = Registrar()
    project.register(r)
    result = r.tools["project_render"](flp_path=str(source), path=str(out), format="flac", timeout_sec=32)
    assert result["ok"] and out.read_bytes() == b"audio"
    assert set(source.parent.iterdir()) == {source, out}


def test_render_darwin_normal_exit_and_stay_open_termination(source, monkeypatch):
    monkeypatch.setattr(fl_render.sys, "platform", "darwin")
    monkeypatch.setattr(fl_render, "_DARWIN_POLL_SEC", 0.01)
    monkeypatch.setattr(fl_render, "_DARWIN_STABLE_SEC", 0.03)

    # Case 1: OsxFL exits cleanly with 0.
    class CleanProc:
        def __init__(self, args, **opts):
            assert args[1:3] == ["-Rmix", "-Eflac"]
            assert args[4] == str(source)
            assert opts["cwd"] == source.parent
            (Path(args[3][2:]) / "mix.flac").write_bytes(b"fLaC" + b"\0" * 100)
            self._rc = 0

        def poll(self):
            return self._rc

        def terminate(self):
            self._rc = -15

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            return self._rc

    monkeypatch.setattr(fl_render.subprocess, "Popen", CleanProc)
    out_flac = source.parent / "mac normal.flac"
    r1 = fl_render.render(source, out_flac, format="flac", timeout_sec=5)
    assert r1["ok"] and out_flac.is_file() and "note" not in r1

    # Case 2: OsxFL finishes writing valid WAV but never exits -> auto-terminated cleanly!
    terminated = []

    class StayOpenProc:
        def __init__(self, args, **opts):
            assert args[1:3] == ["-Rmix", "-Ewav"]
            (Path(args[3][2:]) / "mix.wav").write_bytes(_valid_wav_bytes())
            self._rc = None

        def poll(self):
            return self._rc

        def terminate(self):
            terminated.append(True)
            self._rc = -15

        def kill(self):
            self._rc = -9

        def wait(self, timeout=None):
            return self._rc

    monkeypatch.setattr(fl_render.subprocess, "Popen", StayOpenProc)
    out_wav = source.parent / "mac stayopen.wav"
    r2 = fl_render.render(source, out_wav, format="wav", timeout_sec=5)
    assert r2["ok"] and terminated == [True]
    assert out_wav.read_bytes() == _valid_wav_bytes()
    assert "terminated cleanly" in r2.get("note", "")


@pytest.mark.parametrize("failure", ["timeout", "no_file", "process_error"])
def test_failed_render_preserves_old_output(source, monkeypatch, failure):
    monkeypatch.setattr(fl_render.sys, "platform", "win32")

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


def test_macos_paths_and_reg_xml_discovery(tmp_path, monkeypatch):
    # Simulate macOS FL Studio 2026.app bundle and Image-Line reg.xml.
    fake_fl = tmp_path / "FL Studio 2026.app" / "Contents" / "Resources" / "FL"
    (fake_fl / "Data" / "Patches" / "Packs").mkdir(parents=True)
    (fake_fl / "Data" / "Patches" / "Plugin presets").mkdir(parents=True)
    custom_shared = tmp_path / "CustomImageLine"
    (custom_shared / "FL Studio" / "Audio").mkdir(parents=True)
    fav_samples = tmp_path / "T9Samples"
    fav_samples.mkdir()

    reg_xml = tmp_path / "Library" / "Preferences" / "Image-Line" / "reg.xml"
    reg_xml.parent.mkdir(parents=True)
    reg_xml.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
        <XMLReg>
          <Key Name="Key1">
            <Key Name="HKEY_CURRENT_USER">
              <Key Name="Software">
                <Key Name="Image-Line">
                  <Key Name="Shared">
                    <Key Name="Paths">
                      <Value Name="Shared data" Value="{custom_shared}"/>
                    </Key>
                  </Key>
                  <Key Name="FL Studio 26">
                    <Key Name="Favorite dirs">
                      <Value Name="Count" Value="1"/>
                      <Value Name="0" Value="{fav_samples}"/>
                    </Key>
                  </Key>
                </Key>
              </Key>
            </Key>
          </Key>
        </XMLReg>
        """,
        encoding="utf-8",
    )

    monkeypatch.setattr(paths.sys, "platform", "darwin")
    monkeypatch.setattr(paths.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("FLMCP_USER_DATA_DIR", raising=False)
    monkeypatch.setenv("FLMCP_FL_INSTALL_DIR", str(fake_fl))

    assert paths.fl_install_dir() == fake_fl
    assert paths.user_data_dir() == custom_shared
    preset_sources = [src for src, _ in paths.plugin_preset_dirs()]
    assert preset_sources == ["user", "factory"]
    sdirs = paths.sample_search_dirs()
    assert (fake_fl / "Data" / "Patches" / "Packs").resolve() in sdirs
    assert fav_samples.resolve() in sdirs
