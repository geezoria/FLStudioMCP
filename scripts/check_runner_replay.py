"""Reproduce the two Python 3.10 CI failures on #44 and 205b68f offline."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile

from session_report import BASE


HEAD = "205b68f9ca6284bf094c7e7312323d5fea3afbdb"
TESTS = [
    "tests/test_dnb_song.py::test_concurrent_model_loads_fetch_once",
    "tests/test_audio_ai_v2.py::test_semantic_query_latency_stays_fast_at_1000_samples",
]


def repeat_loads():
    import pytest

    sys.path.insert(0, str(Path.cwd() / "tests"))
    from test_dnb_song import test_concurrent_model_loads_fetch_once

    passed = 0
    for i in range(100):
        with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
            try:
                test_concurrent_model_loads_fetch_once(Path(tmp), mp)
            except AssertionError:
                print("failed repetition", i)
            else:
                passed += 1
    print(passed, "/ 100")
    return passed != 100


def replay(root):
    refs = (BASE, HEAD)
    env = {}
    for ref in refs:
        tree = root / ref[:7]
        archive = tree.with_suffix(".zip")
        subprocess.run(["git", "archive", "--format=zip", "-o", str(archive), ref], check=True)
        with zipfile.ZipFile(archive) as files:
            files.extractall(tree)
        env[ref] = dict(os.environ, PYTHONPATH=str(tree / "src"), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                        FLMCP_TEST_SHARD="1/1", FLMCP_STATE_DIR=str(tree / "state"),
                        TEMP=str(root), TMP=str(root), TMPDIR=str(root), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        subprocess.run([sys.executable, "-c", "from pathlib import Path; import fl_studio_mcp as m; "
                        "assert Path(m.__file__).resolve().parents[1] == Path.cwd() / 'src'"],
                       env=env[ref], cwd=tree, check=True)
    failed = False
    for pair in range(7):
        for ref in (refs[::-1] if pair % 2 else refs):
            print(pair + 1, ref, flush=True)
            report = root / f"{ref[:7]}-{pair}.xml"
            run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "--tb=short",
                                  f"--junitxml={report}", *TESTS],
                                 cwd=root / ref[:7], env=env[ref])
            cases = ET.parse(report).findall(".//testcase")
            failed |= run.returncode != 0 or len(cases) != len(TESTS) or any(t.find("skipped") is not None for t in cases)
    for ref in refs:
        print("model fixture repetitions", ref, flush=True)
        run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--loads"],
                             cwd=root / ref[:7], env=env[ref])
        failed |= run.returncode != 0
    return failed


if __name__ == "__main__":
    if sys.argv[1:] == ["--loads"]:
        sys.exit(repeat_loads())
    with tempfile.TemporaryDirectory() as folder:
        sys.exit(replay(Path(folder)))
