"""Compare pytest entry points on unpacked sdists. Requires cached uv build dependencies."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import zipfile


def check(revision, folder):
    source = folder / "source"
    archive = folder / "source.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", archive, revision], check=True)
    with zipfile.ZipFile(archive) as files:
        files.extractall(source)
    output = folder / "dist"
    subprocess.run(["uv", "build", "--sdist", "--offline", "--python", sys.executable,
                    "--out-dir", output], cwd=source, check=True)
    package, = output.glob("*.tar.gz")
    subprocess.run([sys.executable, "-m", "tarfile", "-e", package, output], check=True)
    root, = (p for p in output.iterdir() if p.is_dir())
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONUTF8="1", FLMCP_TEST_SHARD="1/1")
    console = Path(sysconfig.get_path("scripts")) / ("pytest.exe" if os.name == "nt" else "pytest")
    results = []
    for launcher in ([console], [sys.executable, "-m", "pytest"]):
        def run(*args):
            return subprocess.run([*launcher, "-q", "-o", "addopts=", *args], cwd=root,
                                  env=env, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        collected = run("--collect-only")
        ids = [line for line in collected.stdout.splitlines() if line.startswith("tests/") and "::" in line]
        success = collected.returncode == 0 and bool(ids)
        if not success:
            print(collected.stdout[-800:])
        if (root / "tests/test_session_measurements.py").is_file():
            tests = run("tests/test_session_measurements.py")
            print(tests.stdout[-500:])
            success &= tests.returncode == 0
        print(revision, launcher, len(ids), "passed" if success else "failed", flush=True)
        results.append(ids if success else [])
    return bool(results[0]) and results[0] == results[1]


if __name__ == "__main__":
    for ref in ("6439e768733058a52e22dc31956e342161cf8e50", "5ab853e", "HEAD"):
        with tempfile.TemporaryDirectory() as path:
            passed = check(ref, Path(path))
            if ref != "5ab853e" and not passed:
                raise SystemExit(f"pytest launchers failed or collected different tests on {ref}")
