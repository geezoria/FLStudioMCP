#!/usr/bin/env python3
"""Run the unified fLMCP quantitative benchmark suite and compare against a baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fl_studio_mcp.bench_suite import (
    ALL_PILLARS,
    format_comparison_markdown,
    run_benchmark_suite,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run fLMCP quantitative benchmark suite.")
    parser.add_argument(
        "--only",
        action="append",
        help=f"Run only specific pillar(s): {', '.join(ALL_PILLARS)} (repeatable or comma-separated).",
    )
    parser.add_argument("--save", type=Path, help="Save JSON benchmark report to this path.")
    parser.add_argument("--compare", type=Path, help="Compare results against a saved baseline JSON file.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON report to stdout.")
    args = parser.parse_args(argv)

    selected: list[str] | None = None
    if args.only:
        selected = []
        for raw in args.only:
            for item in raw.split(","):
                item = item.strip()
                if item:
                    selected.append(item)

    report = run_benchmark_suite(pillars=selected)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.as_json:
        print(json.dumps(report, indent=2))
    elif args.compare:
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
        print(format_comparison_markdown(baseline, report))
    else:
        print(f"fLMCP v{report['flmcp_version']} Benchmark ({report['platform']}, Py {report['python']}, {report['total_duration_sec']}s)")
        for pname, pdata in report["pillars"].items():
            print(f"\n[{pname}] ({pdata.get('duration_sec')}s)")
            for k, v in pdata.items():
                if k in ("pillar", "duration_sec"):
                    continue
                print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
