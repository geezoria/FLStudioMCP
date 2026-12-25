"""`import soundfile` must not reach the WMI query that can close foreign handles (Python 3.12.0-3.13.3)."""
from __future__ import annotations

import subprocess
import sys

import pytest

AFFECTED = sys.platform == "win32" and (3, 12) <= sys.version_info[:3] < (3, 13, 4)


@pytest.mark.skipif(not AFFECTED, reason="only the affected Python versions on Windows are guarded")
@pytest.mark.parametrize("first", [
    "import fl_studio_mcp, platform",
    "import platform, fl_studio_mcp",
    "import _wmi, fl_studio_mcp, platform",
])
def test_platform_answers_without_wmi(first: str) -> None:
    code = (
        f"{first}\n"
        "import sys\n"
        "wmi = sys.modules.get('_wmi')\n"
        "if wmi: wmi.exec_query = None\n"  # calling it would raise a TypeError
        "assert platform.machine() and platform.uname().system == 'Windows'\n"
        "assert platform.processor()\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(AFFECTED, reason="the guard is on here")
def test_other_pythons_are_left_alone() -> None:
    code = "import sys, fl_studio_mcp\nassert '_wmi' not in sys.modules or sys.modules['_wmi'] is not None"
    assert subprocess.run([sys.executable, "-c", code], timeout=120).returncode == 0
