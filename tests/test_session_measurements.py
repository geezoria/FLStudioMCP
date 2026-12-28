"""Protect the comparisons from mutable revisions, partial output checks and temp leaks."""
from argparse import Namespace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts import measure_workflows as bench
from scripts.session_cases import _session_digest


def _args(**changes):
    defaults = dict(case="sketch", held=False, base="main", head="HEAD", previous=None, solo=False,
                    extend=None, pairs=1, verbose=False, json=None, scratch_pid=None)
    return Namespace(**(defaults | changes))


def test_roundtrip_requires_explicit_scratch_pid(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["measure_workflows", "roundtrip", "--base", "main"])
    with pytest.raises(SystemExit, match="2"):
        bench.main()
    assert "--scratch-pid" in capsys.readouterr().err


def test_extend_rejects_moving_head(tmp_path, monkeypatch):
    prior = tmp_path / "series.json"
    revisions = {"main^{object}": "1" * 40, "HEAD^{object}": "2" * 40}
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **kw: revisions[cmd[-1]] + "\n")
    monkeypatch.setattr(bench, "snapshot", lambda ref, dest: dest)
    monkeypatch.setattr(bench, "run", lambda *args: {"metrics": {}, "check": "same"})
    bench.compare(_args(json=str(prior)), tmp_path)
    assert json.loads(prior.read_text())["head"] == "2" * 40
    revisions["HEAD^{object}"] = "3" * 40
    with pytest.raises(ValueError, match="different head"):
        bench.compare(_args(extend=str(prior), pairs=2), tmp_path)


@pytest.mark.parametrize("fail", [False, True])
def test_worker_owns_temporary_outputs_even_on_failure(tmp_path, monkeypatch, fail):
    workers = []

    def sketch(cmd, *, cwd, env, **kwargs):
        workers.append(cwd)
        assert all(Path(env[var]) == cwd.resolve() for var in ("TMP", "TEMP", "TMPDIR"))
        (cwd / "preview.wav").write_bytes(b"fixture")
        if fail:
            raise subprocess.CalledProcessError(1, cmd)
        return '{"metrics": {}, "check": "same"}'

    monkeypatch.setattr(bench, "snapshot", lambda ref, dest: dest)
    monkeypatch.setattr(subprocess, "check_output", sketch)
    args = _args(base="work", head="work")
    if fail:
        with pytest.raises(subprocess.CalledProcessError):
            bench.compare(args, tmp_path)
    else:
        bench.compare(args, tmp_path)
    assert workers and all(not folder.exists() for folder in workers)


def test_same_audio_is_insufficient_without_the_same_edits_and_export(tmp_path):
    def digest(root, edit=1, exported=1):
        return _session_digest(["same WAV"], {"drums": edit},
                               {"path": str(root / "test.flp"), "patterns": [exported]}, root)

    assert digest(tmp_path) == digest(tmp_path / "peer")
    assert digest(tmp_path) != digest(tmp_path, edit=2)
    assert digest(tmp_path) != digest(tmp_path, exported=2)
