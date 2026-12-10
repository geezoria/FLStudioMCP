"""FLBench: registry shape, filtering, Markdown output and a full offline run."""

from __future__ import annotations

import collections
import json
import subprocess
import sys
from pathlib import Path

import pytest

from fl_studio_mcp import flbench
from fl_studio_mcp.flbench import BENCHMARK_TASKS, CATEGORIES, format_markdown_report, run_flbench

ROOT = Path(__file__).resolve().parents[1]


def test_registry_has_40_unique_tasks_in_8_categories() -> None:
    assert len(BENCHMARK_TASKS) == 40
    ids = [t.id for t in BENCHMARK_TASKS]
    assert len(set(ids)) == 40
    counts = collections.Counter(t.category for t in BENCHMARK_TASKS)
    assert set(counts) == set(CATEGORIES)
    assert len(CATEGORIES) == 8
    assert all(n == 5 for n in counts.values())
    for task in BENCHMARK_TASKS:
        assert task.id.startswith(task.category + ".")
        assert task.title and callable(task.run)


def test_category_and_task_filters() -> None:
    report = run_flbench(categories=["composition"])
    assert report["total"] == 5
    assert set(report["by_category"]) == {"composition"}
    assert all(r["category"] == "composition" for r in report["results"])

    one = run_flbench(task_ids=["reliability.action_journal"])
    assert one["total"] == 1 and one["results"][0]["id"] == "reliability.action_journal"

    with pytest.raises(ValueError, match="Unknown categories"):
        run_flbench(categories=["nope"])
    with pytest.raises(ValueError, match="Unknown task ids"):
        run_flbench(task_ids=["nope.task"])


def test_failures_are_captured_not_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(tmp: Path) -> dict:
        flbench._check(False, "deliberate")
        return {}

    fake = flbench.BenchmarkTask("composition.fake", "composition", "Fake", boom)
    monkeypatch.setattr(flbench, "BENCHMARK_TASKS", (fake,))
    report = run_flbench()
    assert report["ok"] is False and report["failed"] == 1 and report["pass_rate"] == 0.0
    row = report["results"][0]
    assert row["passed"] is False and "deliberate" in row["error"]
    md = format_markdown_report(report)
    assert "### Failures" in md and "deliberate" in md


def test_markdown_report_formats_cleanly() -> None:
    report = run_flbench(categories=["sound_design"])
    md = format_markdown_report(report)
    assert md.startswith("## FLBench")
    assert "5/5 tasks passed (100.0%)" in md
    assert "| Sound design | 5/5 | 100.0% |" in md
    assert md.count("✅") == 5 and "❌" not in md
    for line in md.splitlines():
        if line.startswith("|"):
            assert line.endswith("|")
    json.dumps(report)  # the report is JSON-serialisable


def test_full_run_is_40_of_40() -> None:
    report = run_flbench()
    failures = {r["id"]: r["error"] for r in report["results"] if not r["passed"]}
    assert not failures, failures
    assert report["ok"] is True
    assert report["total"] == 40 and report["passed"] == 40 and report["failed"] == 0
    assert report["pass_rate"] == 100.0
    assert set(report["by_category"]) == set(CATEGORIES)
    assert report["total_ms"] < 120_000


def test_cli_markdown_and_strict(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_flbench.py"), "--category", "reliability",
         "--task", "reliability.action_journal", "--json", str(out), "--markdown", "--strict"],
        capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert "## FLBench" in proc.stdout
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["total"] == 1 and data["passed"] == 1
