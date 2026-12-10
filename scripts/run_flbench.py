"""Run FLBench, fLMCP's offline engine self-test & benchmark suite (50 tasks, 10 categories).

    python scripts/run_flbench.py                      # all tasks, text summary
    python scripts/run_flbench.py --markdown           # README-ready scorecard
    python scripts/run_flbench.py --category mixing_audio --task discovery.search_tools
    python scripts/run_flbench.py --json flbench.json --strict
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fl_studio_mcp.flbench import CATEGORIES, format_markdown_report, run_flbench, strict_exit_code  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", action="append", choices=CATEGORIES, help="Run only this category (repeatable).")
    parser.add_argument("--task", action="append", help="Run only this task id (repeatable).")
    parser.add_argument("--json", type=Path, help="Write the full JSON report to this path.")
    parser.add_argument("--markdown", action="store_true", help="Print a Markdown scorecard instead of plain text.")
    parser.add_argument("--strict", action="store_true", help="Exit with status 1 if any task fails or none ran.")
    args = parser.parse_args(argv)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:  # Windows consoles default to cp1252, which lacks ✅/❌/≤
        reconfigure(encoding="utf-8", errors="replace")

    try:
        report = run_flbench(categories=args.category, task_ids=args.task)
    except ValueError as exc:
        parser.error(str(exc))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    if args.markdown:
        sys.stdout.write(format_markdown_report(report))
    else:
        for r in report["results"]:
            status = "PASS" if r["passed"] else "FAIL"
            line = f"[{status}] {r['id']:<36} {r['elapsed_ms']:>8.0f} ms  {r['title']}"
            if r["error"]:
                line += f"\n         {r['error']}"
            print(line)
        print()
        for cat, row in report["by_category"].items():
            print(f"{cat:<16} {row['passed']}/{row['total']}  ({row['pass_rate']:.1f}%)")
        print(
            f"\nFLBench {report['version']}: {report['passed']}/{report['total']} passed "
            f"({report['pass_rate']:.1f}%) in {report['total_ms'] / 1000.0:.1f} s"
        )

    # A filter that selects nothing (0/0) must not pass as green.
    return strict_exit_code(report) if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
