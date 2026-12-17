"""Run fLMCP end-to-end agent trajectory benchmarks (offline or live LLM).

Examples:
    python scripts/eval_agent_trajectories.py --list
    python scripts/eval_agent_trajectories.py --offline --strict
    python scripts/eval_agent_trajectories.py --offline --markdown
    python scripts/eval_agent_trajectories.py --offline --only discovery.search_and_schema_grounding,security.disabled_router_isolation --json
    python scripts/eval_agent_trajectories.py --provider anthropic --model claude-sonnet-4-20250514 --strict
    python scripts/eval_agent_trajectories.py --provider openai --model gpt-4o --markdown
    python scripts/eval_agent_trajectories.py --provider gemini --model gemini-2.5-pro --strict
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fl_studio_mcp.agent_eval import (  # noqa: E402
    DEFAULT_PROVIDER_MODELS,
    TRAJECTORY_SCENARIOS,
    format_eval_markdown,
    run_live_llm_trajectories,
    run_offline_trajectories,
    strict_exit_code,
)


def _parse_only_ids(raw_values: list[str] | None) -> list[str] | None:
    if not raw_values:
        return None
    out: list[str] = []
    seen: set[str] = set()
    for entry in raw_values:
        for part in entry.split(","):
            token = part.strip()
            if token and token not in seen:
                seen.add(token)
                out.append(token)
    return out or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministic offline scripted trajectories against the real compact MCP server (default).",
    )
    parser.add_argument(
        "--provider",
        choices=sorted(DEFAULT_PROVIDER_MODELS),
        default=None,
        help="Run real LLM tool-use trajectories via 'anthropic', 'openai', or 'gemini'.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model ID for --provider (defaults to provider's flagship model when omitted).",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=10,
        help="Maximum LLM tool-use turns per scenario in live mode (default 10).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds per LLM API turn in live mode (default 60.0).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Optional custom API endpoint URL override for --provider live mode.",
    )
    parser.add_argument(
        "--only",
        action="append",
        help="Run only matching scenario id(s); repeatable and comma-separated.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all registered trajectory scenarios and exit.",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Emit the full JSON report to stdout (or write to PATH if provided).",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print a Markdown scorecard table.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 0 only when 100%% of selected trajectories pass (and >= 1 ran).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")

    if args.list:
        for idx, scenario in enumerate(TRAJECTORY_SCENARIOS, start=1):
            print(f"{idx:>2}. [{scenario.category:<9}] {scenario.id:<48} {scenario.title}")
        return 0

    if args.offline and args.provider:
        parser.error("Choose either --offline or --provider, not both.")
    if args.json == "-" and args.markdown:
        parser.error(
            "Cannot combine --json (stdout) with --markdown; pass --json PATH to write JSON alongside --markdown."
        )
    if args.model is not None and not args.provider:
        parser.error("--model requires --provider and cannot be combined with --offline.")
    if args.base_url is not None and not args.provider:
        parser.error("--base-url requires --provider and cannot be combined with --offline.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number of seconds.")

    scenario_ids = _parse_only_ids(args.only)

    try:
        if args.provider:
            report = run_live_llm_trajectories(
                args.provider,
                args.model,
                scenario_ids=scenario_ids,
                max_turns=args.max_turns,
                timeout_sec=args.timeout,
                base_url=args.base_url,
            )
        else:
            report = run_offline_trajectories(scenario_ids=scenario_ids)
    except ValueError as exc:
        parser.error(str(exc))

    json_to_stdout = args.json == "-"
    if args.json and not json_to_stdout:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")

    if json_to_stdout:
        sys.stdout.write(json.dumps(report, indent=2, default=str) + "\n")
    elif args.markdown:
        sys.stdout.write(format_eval_markdown(report))
    else:
        for row in report["per_scenario"]:
            status = "PASS" if row["passed"] else "FAIL"
            routers = ",".join(row["routers_used"] or row["discovery_tools_used"] or ["-"])
            line = (
                f"[{status}] {row['id']:<48} turns={row['turns']:<2} calls={row['tool_calls']:<2} "
                f"1st={row['first_try_success_rate'] * 100:>5.1f}%  {row['duration_ms']:>7.0f} ms  [{routers}]"
            )
            if row["error"]:
                line += f"\n       ERROR: {row['error']}"
            print(line)
        print(
            f"\nAgent Trajectory Eval ({report['mode']}): {report['passed']}/{report['total']} passed "
            f"({report['pass_rate_pct']:.1f}%), 1st-try accuracy {report['first_try_tool_accuracy'] * 100:.1f}%, "
            f"routers {len(report['routers_covered'])}/11, discovery {len(report['discovery_tools_covered'])}/4, "
            f"schema {report['schema_chars']:,} chars in {report['total_duration_ms'] / 1000.0:.2f} s"
        )

    return strict_exit_code(report) if args.strict else 0


if __name__ == "__main__":
    raise SystemExit(main())
