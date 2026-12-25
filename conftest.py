"""Start every test file with fresh process-wide state.

CI runs the files in parallel (`pytest -n auto --dist loadfile`), so which files share a
process, and in what order, changes from run to run. Without this, a file could see the
closed job manager or the filled journal that another one left behind.
"""

from __future__ import annotations

import os
import sys

import pytest


def pytest_collection_modifyitems(config, items):
    """Run one part of the suite when `FLMCP_TEST_SHARD` says so: `2/3` is the second of three parts."""
    part, _, parts = os.environ.get("FLMCP_TEST_SHARD", "1/1").partition("/")
    index, count = int(part) - 1, int(parts)
    if not 0 <= index < count:
        raise pytest.UsageError(f"FLMCP_TEST_SHARD={part}/{parts} is not a part of the suite")
    files = sorted({item.path for item in items})
    mine = set(files[index::count])
    config.hook.pytest_deselected(items=[item for item in items if item.path not in mine])
    items[:] = [item for item in items if item.path in mine]


@pytest.fixture(scope="module", autouse=True)
def _fresh_shared_state():
    def loaded(name: str):
        # Only what is already imported can hold state, and importing more would slow small runs down.
        return sys.modules.get(f"fl_studio_mcp.{name}")

    with pytest.MonkeyPatch.context() as env:
        # Forget what is in memory, never what a developer's own state folder holds.
        for var in ("FLMCP_STATE_DIR", "FLMCP_PERSIST_STATE"):
            env.delenv(var, raising=False)
        if jobs := loaded("job_manager"):
            jobs.reset_job_manager(wait=True)
        if takes := loaded("variations"):
            takes.reset_takes_store()
        if sync := loaded("project_sync"):
            sync.reset_sync_tracker()
        if console := loaded("session_console"):
            console.clear_telemetry()
        if journal := loaded("action_journal"):
            journal._DEFAULT_JOURNAL = None
        if server := loaded("console_server"):
            server._invalidate_mixer_cache()
            server._invalidate_health_cache()
        if project := loaded("tools.project"):
            project._TX_MANAGER = project.flp_transaction.default_manager(persist_pending=False)
    yield
