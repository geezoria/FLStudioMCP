"""Every place that states the release version must agree with ``__version__``."""
import json
import re
from pathlib import Path

from fl_studio_mcp import __version__

ROOT = Path(__file__).resolve().parents[1]


def _toml_version(path: Path) -> str:
    return re.search(r'(?m)^version\s*=\s*"([^"]+)"', path.read_text(encoding="utf-8")).group(1)


def test_pyproject_version():
    assert _toml_version(ROOT / "pyproject.toml") == __version__


def test_server_json_versions():
    data = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    assert data["version"] == __version__
    assert {p["version"] for p in data["packages"]} == {__version__}


def test_mcpb_bundle_matches_release():
    manifest = json.loads((ROOT / "mcpb" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == __version__
    assert (ROOT / "mcpb" / manifest["icon"]).is_file()
    assert (ROOT / "mcpb" / manifest["server"]["entry_point"]).is_file()
    pyproject = (ROOT / "mcpb" / "pyproject.toml").read_text(encoding="utf-8")
    assert _toml_version(ROOT / "mcpb" / "pyproject.toml") == __version__
    assert f'"flmcp-studio=={__version__}"' in pyproject


def test_mcpb_audio_bundle_matches_release():
    manifest = json.loads((ROOT / "mcpb-audio" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == __version__
    assert (ROOT / "mcpb-audio" / manifest["icon"]).is_file()
    assert (ROOT / "mcpb-audio" / manifest["server"]["entry_point"]).is_file()
    assert (ROOT / "mcpb-audio" / ".mcpbignore").is_file()
    assert (ROOT / "mcpb-audio" / ".mcpbignore").read_text(encoding="utf-8").strip() == (
        ROOT / "mcpb" / ".mcpbignore"
    ).read_text(encoding="utf-8").strip()
    pyproject = (ROOT / "mcpb-audio" / "pyproject.toml").read_text(encoding="utf-8")
    assert _toml_version(ROOT / "mcpb-audio" / "pyproject.toml") == __version__
    assert f'"flmcp-studio[audio]=={__version__}"' in pyproject


def test_sdist_includes_mcpb_audio():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'(?ms)^\[tool\.hatch\.build\.targets\.sdist\]\s.*?^include\s*=\s*\[([^\]]+)\]', text)
    assert match is not None
    entries = re.findall(r'"([^"]+)"', match.group(1))
    assert "mcpb" in entries and "mcpb-audio" in entries
    # Console pytest needs the same import root, isolation and sharding as the checkout.
    assert "conftest.py" in entries and (ROOT / "conftest.py").is_file()
    # Measurement tests import the driver and cases. Roundtrip also needs the scratch guard.
    assert {"scripts/measure_workflows.py", "scripts/session_cases.py", "scripts/check_session_live.py"} <= set(entries)


def test_release_workflow_ships_both_bundles():
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert 'pack mcpb "bundle/flmcp-${GITHUB_REF_NAME#v}.mcpb"' in workflow
    assert 'pack mcpb-audio "bundle/flmcp-audio-${GITHUB_REF_NAME#v}.mcpb"' in workflow
    assert "bundle/*.mcpb" in workflow  # the GitHub release uploads every packed bundle
    for expected in ("BRIDGE_VERSION", "server.json", "mcpb-audio", "manifest.json", "pyproject.toml"):
        assert expected in workflow
