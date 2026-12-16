"""Pytest bridge for the Node.js Session Console frontend suite + asset loader checks."""

from __future__ import annotations

import importlib.resources
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from fl_studio_mcp import session_console as sc

_REPO_ROOT = Path(__file__).resolve().parent.parent
_JS_TEST_FILE = Path(__file__).resolve().parent / "js" / "session_console.test.mjs"


def test_session_console_node_frontend_suite():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    assert _JS_TEST_FILE.is_file(), f"missing JS test suite: {_JS_TEST_FILE}"
    proc = subprocess.run(
        [node, "--test", str(_JS_TEST_FILE)],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"node --test failed (rc={proc.returncode})\n"
        f"--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}"
    )


def test_console_assets_load_via_package_resources_and_filesystem_fallback(monkeypatch):
    sc._load_asset.cache_clear()
    try:
        pkg_html = sc._load_asset("session_console.html")
        pkg_css = sc._load_asset("session_console.css")
        pkg_js = sc._load_asset("session_console.js")
        assert "{{CSP_META}}" in pkg_html and "{{JS}}" in pkg_html
        assert ":root{" in pkg_css
        assert "window.parent.postMessage" in pkg_js

        # Verify LRU cache hits on repeated calls.
        hits_before = sc._load_asset.cache_info().hits
        assert sc._load_asset("session_console.js") is pkg_js
        assert sc._load_asset.cache_info().hits == hits_before + 1

        # Verify Path(__file__).parent / "assets" fallback when importlib.resources fails.
        sc._load_asset.cache_clear()

        def _missing(_pkg: str):
            raise ModuleNotFoundError("simulated missing package resource")

        monkeypatch.setattr(importlib.resources, "files", _missing)
        assert sc._load_asset("session_console.html") == pkg_html
        assert sc._load_asset("session_console.css") == pkg_css
        assert sc._load_asset("session_console.js") == pkg_js
    finally:
        sc._load_asset.cache_clear()


def test_build_console_html_inlines_assets_and_prevents_placeholder_collisions():
    tricky = {
        "project": {
            "name": "{{JS}} {{CSS}} {{CSP_META}} {{INITIAL_STATE}} __PROTOCOL__ __CONSOLE_URI__ __V2_TOOLS__",
        }
    }
    html = sc.build_console_html(tricky)
    assert sc.CONSOLE_CSP_META in html
    assert "media-src data: blob:" in html
    assert re.findall(r"https?://[^\s\"']+", html) == ["http://www.w3.org/2000/svg"]
    assert "<script src=" not in html and "<link " not in html

    match = re.search(r'<script type="application/json" id="flmcp-initial-state">(.*?)</script>', html, re.S)
    assert match is not None
    decoded = json.loads(match.group(1))
    assert decoded["project"]["name"] == tricky["project"]["name"]

    # Outside the JSON state payload, zero template tokens remain unexpanded.
    outside_state = html[: match.start(1)] + html[match.end(1) :]
    for token in ("{{CSP_META}}", "{{CSS}}", "{{INITIAL_STATE}}", "{{JS}}", "__PROTOCOL__", "__CONSOLE_URI__", "__V2_TOOLS__"):
        assert token not in outside_state
