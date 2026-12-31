"""Shared pytest setup: keep the tests away from the FL Studio of this machine and its sample library."""

from __future__ import annotations

import array
import math
import os
import subprocess
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import fl_handoff, fl_render, project_memory
from fl_studio_mcp.dnb import band, library, unmix

# What the tests play besides the voices a generated track uses.
_MORE_SAMPLES = ("Drums/Snares/GM Snare", "Loops/DL Groover")


class _NoFLPopen(subprocess.Popen):
    """`subprocess.Popen` that refuses to start FL Studio."""

    def __init__(self, args: Any, *more: Any, **options: Any) -> None:
        if isinstance(args, (str, bytes, os.PathLike)):
            program = args
        else:
            args = list(args)
            program = args[0] if args else ""
        if os.path.basename(os.fsdecode(program).strip('"')).lower() in (
            "fl64.exe",
            "fl.exe",
            "fl64 (scaled).exe",
            "osxfl",
        ):
            raise AssertionError(f"a test tried to start FL Studio: {args}")
        super().__init__(args, *more, **options)


@pytest.fixture(autouse=True)
def _never_touch_a_real_fl(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Act as if no FL Studio is running, and never start one.

    Someone may be working in FL during the tests, and a `real_fl` test starts one beside
    the others; code that looks for unsaved work in FL must not see either.

    Tests of `fl_handoff` itself fake its Windows calls. Those that need the real
    `find_running_fl` or `_spawn_helper` import it at module level, before this runs.
    A test that renders with the installed FL carries the `real_fl` marker.
    """

    def no_fl() -> fl_handoff.RunningFL:
        raise fl_handoff.HandoffError("fl_not_running", "Start FL Studio first.")

    def no_process(exe, path):
        raise AssertionError(f"a test tried to start {exe} with {path}")

    monkeypatch.setattr(fl_handoff, "find_running_fl", no_fl)
    monkeypatch.setattr(fl_handoff, "_spawn_helper", no_process)
    if request.node.get_closest_marker("real_fl") is None:
        monkeypatch.setattr(subprocess, "Popen", _NoFLPopen)
        monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)


@pytest.fixture(autouse=True)
def _never_touch_the_users_project_memory(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep memories of unnamed projects out of the user's own bridge folder."""
    real = project_memory.memory_path

    def memory_path(flp_path: Any = None, *, project_name: str | None = None, bridge_dir: Any = None) -> Path:
        if not flp_path and bridge_dir is None and "FLMCP_BRIDGE_DIR" not in os.environ:
            bridge_dir = tmp_path_factory.getbasetemp() / "user_bridge"
        return real(flp_path, project_name=project_name, bridge_dir=bridge_dir)

    monkeypatch.setattr(project_memory, "memory_path", memory_path)


@pytest.fixture
def run_fl_with(monkeypatch: pytest.MonkeyPatch) -> Callable[[Callable[..., Any]], None]:
    """Let a `run(args, **opts)` stand in for the command-line FL; it has exited by the first poll."""

    def use(run: Callable[..., Any]) -> None:
        class Proc:
            def __init__(self, args: Any, **opts: Any) -> None:
                self._rc = run(args, **opts).returncode

            def poll(self) -> int:
                return self._rc

        monkeypatch.setattr(fl_render.subprocess, "Popen", Proc)

    return use


@pytest.fixture(autouse=True)
def _no_factory_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """FL Studio's sample library counts as missing; `factory_library` brings a small one."""
    monkeypatch.setattr(library, "packs", lambda: [])


@pytest.fixture(autouse=True)
def _no_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """The networks that listen to songs count as missing, and none is fetched: a file is where their folder would be."""
    monkeypatch.setattr(unmix, "models_dir", lambda: Path(__file__) / "models")


def write_tone(path: Path, midi: float, seconds: float = 0.25, rate: int = 22050) -> Path:
    """A short sine at a MIDI note as a 16-bit WAV."""
    step = 2 * math.pi * 440.0 * 2 ** ((midi - 69) / 12) / rate
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        out.writeframes(array.array("h", (round(16000 * math.sin(step * i)) for i in range(round(seconds * rate)))).tobytes())
    return path


@pytest.fixture(scope="session")
def _small_library(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("Packs")
    for sample in (*_MORE_SAMPLES, *(name.removeprefix(library.FACTORY) for name in band.samples())):
        write_tone(folder / f"{sample}.wav", 60, 0.5)
    for item in library.INSTRUMENTS.values():
        for note in item.notes:
            sample, _ = item.nearest(note)
            write_tone(folder / f"{sample.removeprefix(library.FACTORY)}.wav", note)
    return folder


@pytest.fixture
def factory_library(_small_library: Path, monkeypatch: pytest.MonkeyPatch, _no_factory_library: None) -> Path:
    """A stand-in for FL Studio's sample library: every file the tests use is a short sine.

    Instruments sound at the note their files are listed with.
    """
    monkeypatch.setattr(library, "packs", lambda: [_small_library])
    return _small_library
