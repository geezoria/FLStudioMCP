"""Verify that fLMCP documentation and manifests stay synchronized with live code.

Computes live ground truth from `fl_studio_mcp.server.build_app()` and
`fl_studio_mcp.flbench` (compact tool count, flat supported tool count,
resource count, prompt count, and FLBench task/category counts), then checks:

- `docs/TOOLS.md` matches `scripts/gen_tools_doc.py` output verbatim and states
  the live tool/resource/prompt counts.
- `docs/ARCHITECTURE.md` states the live counts and contains no stale historical
  counts (`253`, `188`, `8 resources`, `8 prompts`, `50/50`, etc.).
- `README.md`, `server.json`, `mcpb/manifest.json`, and `mcpb-audio/manifest.json`
  match the live flat capability count and compact tool count.

Usage:
    python scripts/check_docs_sync.py
    python scripts/check_docs_sync.py --json

Exit codes:
    0  All documentation and manifests are in sync.
    1  One or more files are stale or inconsistent.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import importlib.util
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

_HISTORICAL_FLAT_COUNTS: tuple[int, ...] = (253, 188)
_HISTORICAL_FLBENCH_COUNTS: tuple[int, ...] = (65, 70, 75)


def _load_gen_tools_doc() -> Any:
    script = ROOT / "scripts" / "gen_tools_doc.py"
    spec = importlib.util.spec_from_file_location("_flmcp_gen_tools_doc", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def _collect_live_truth() -> dict[str, Any]:
    from fl_studio_mcp import flbench, server
    from fl_studio_mcp.tools._compact import ROUTER_DEFS

    saved_toolsets = os.environ.get("FLMCP_TOOLSETS")
    saved_disable = os.environ.get("FLMCP_DISABLE_TOOLS")
    prev_disable_level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        os.environ.pop("FLMCP_DISABLE_TOOLS", None)

        os.environ["FLMCP_TOOLSETS"] = "compact"
        compact_app = server.build_app()
        compact_tools = await compact_app.list_tools()

        os.environ["FLMCP_TOOLSETS"] = "all"
        all_app = server.build_app()
        flat_tools = await all_app.list_tools()
        resources = await all_app.list_resources()
        prompts = await all_app.list_prompts()
    finally:
        logging.disable(prev_disable_level)
        if saved_toolsets is None:
            os.environ.pop("FLMCP_TOOLSETS", None)
        else:
            os.environ["FLMCP_TOOLSETS"] = saved_toolsets
        if saved_disable is None:
            os.environ.pop("FLMCP_DISABLE_TOOLS", None)
        else:
            os.environ["FLMCP_DISABLE_TOOLS"] = saved_disable

    return {
        "compact_tools": len(compact_tools),
        "compact_routers": len(ROUTER_DEFS),
        "flat_tools": len(flat_tools),
        "resources": len(resources),
        "prompts": len(prompts),
        "flbench_tasks": len(flbench.BENCHMARK_TASKS),
        "flbench_categories": len(flbench.CATEGORIES),
    }


def compute_ground_truth() -> dict[str, Any]:
    """Compute exact live counts from `server.build_app()` and `flbench`."""
    return asyncio.run(_collect_live_truth())


def _render_tools_doc_clean() -> str:
    """Invoke `scripts/gen_tools_doc.py`'s renderer while restoring env vars and logging."""
    saved_toolsets = os.environ.get("FLMCP_TOOLSETS")
    saved_disable = os.environ.get("FLMCP_DISABLE_TOOLS")
    prev_disable_level = logging.root.manager.disable
    try:
        gen = _load_gen_tools_doc()
        return asyncio.run(gen._render())
    finally:
        logging.disable(prev_disable_level)
        if saved_toolsets is None:
            os.environ.pop("FLMCP_TOOLSETS", None)
        else:
            os.environ["FLMCP_TOOLSETS"] = saved_toolsets
        if saved_disable is None:
            os.environ.pop("FLMCP_DISABLE_TOOLS", None)
        else:
            os.environ["FLMCP_DISABLE_TOOLS"] = saved_disable


_FLAT_COUNT_RE = re.compile(
    r"\b(\d+)\*{0,2}\s+(?:capabilities|flat\s+(?:typed\s+)?(?:tools?|actions?))\b",
    re.IGNORECASE,
)


def _mismatched_flat_count_errors(rel_path: str, text: str, truth: dict[str, Any]) -> list[str]:
    """Reject any mismatched capability / flat tool / flat action count against live `flat_tools`."""
    flat_n = truth.get("flat_tools")
    if flat_n is None:
        return []
    errors: list[str] = []
    seen: set[int] = set()
    for match in _FLAT_COUNT_RE.finditer(text):
        found_n = int(match.group(1))
        if found_n != flat_n and found_n not in seen:
            seen.add(found_n)
            errors.append(
                f"{rel_path} contains mismatched flat capability count '{match.group(0)}' (live: {flat_n})"
            )
    return errors


def _stale_doc_errors(rel_path: str, text: str, truth: dict[str, Any]) -> list[str]:
    """Reject stale compact tool, domain router, flat capability, and FLBench counts in documentation."""
    errors: list[str] = []
    compact_n = truth["compact_tools"]
    router_n = truth.get("compact_routers")
    bench_n = truth.get("flbench_tasks")
    if bench_n is None:
        from fl_studio_mcp import flbench

        bench_n = len(flbench.BENCHMARK_TASKS)
    router_stale = router_n != 10 if router_n is not None else compact_n != 14

    stale_patterns: list[tuple[str, str, bool]] = [
        (
            f"stale compact tool count '14 ... tools' (live: {compact_n})",
            r"\b14\*{0,2}\s+(?:(?:default|compact|focused|core|router|discovery|\+)\s+){0,4}tools?\b",
            compact_n != 14,
        ),
        (
            f"stale router count '10 domain routers' (live: {router_n if router_n is not None else compact_n - 4})",
            r"\b10\*{0,2}\s+domain\s+routers?\b",
            router_stale,
        ),
    ]
    for old_bench in _HISTORICAL_FLBENCH_COUNTS:
        stale_patterns.append((
            f"stale FLBench count '{old_bench}/{old_bench}' (live: {bench_n}/{bench_n})",
            rf"\b{old_bench}/{old_bench}\b",
            bench_n != old_bench,
        ))
        stale_patterns.append((
            f"stale FLBench count '{old_bench} tasks' (live: {bench_n} tasks)",
            rf"\b{old_bench}\*{{0,2}}\s+tasks?\b",
            bench_n != old_bench,
        ))
    for desc, pat, active in stale_patterns:
        if active and re.search(pat, text, re.IGNORECASE):
            errors.append(f"{rel_path} contains {desc}")
    errors.extend(_mismatched_flat_count_errors(rel_path, text, truth))
    return errors


def check_tools_md(root: Path, truth: dict[str, Any]) -> list[str]:
    """Verify `docs/TOOLS.md` matches live `gen_tools_doc` output and live counts."""
    errors: list[str] = []
    path = root / "docs" / "TOOLS.md"
    if not path.is_file():
        return [f"docs/TOOLS.md is missing ({path})"]

    current = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    expected = _render_tools_doc_clean().replace("\r\n", "\n")
    if current != expected:
        diff_lines = list(
            difflib.unified_diff(
                current.splitlines(),
                expected.splitlines(),
                fromfile="docs/TOOLS.md (current)",
                tofile="docs/TOOLS.md (expected)",
                n=2,
                lineterm="",
            )
        )
        preview = "\n".join(diff_lines[:24])
        if len(diff_lines) > 24:
            preview += f"\n... ({len(diff_lines) - 24} more diff lines)"
        errors.append(
            "docs/TOOLS.md is stale — run: python scripts/gen_tools_doc.py\n" + preview
        )

    compact_n = truth["compact_tools"]
    router_n = truth.get("compact_routers")
    flat_n = truth["flat_tools"]
    res_n = truth["resources"]
    prompt_n = truth["prompts"]
    required_tools_counts: list[tuple[str, str]] = [
        (f"{compact_n} default tools", rf"\b{compact_n}\s+default\s+tools\b"),
        (f"{flat_n} flat actions", rf"\b{flat_n}\s+flat\s+actions\b"),
        (f"{res_n} resources", rf"\b{res_n}\s+resources\b"),
        (f"{prompt_n} prompts", rf"\b{prompt_n}\s+prompts\b"),
    ]
    if router_n is not None:
        required_tools_counts.append((f"{router_n} domain routers", rf"\b{router_n}\s+domain\s+routers?\b"))
    for label, pattern in required_tools_counts:
        if not re.search(pattern, current):
            errors.append(f"docs/TOOLS.md is missing expected live count: {label}")
    errors.extend(_stale_doc_errors("docs/TOOLS.md", current, truth))
    return errors


def check_architecture_md(root: Path, truth: dict[str, Any]) -> list[str]:
    """Verify `docs/ARCHITECTURE.md` states live counts and has no stale counts."""
    errors: list[str] = []
    path = root / "docs" / "ARCHITECTURE.md"
    if not path.is_file():
        return [f"docs/ARCHITECTURE.md is missing ({path})"]

    text = path.read_text(encoding="utf-8")
    compact_n = truth["compact_tools"]
    flat_n = truth["flat_tools"]
    res_n = truth["resources"]
    prompt_n = truth["prompts"]
    bench_n = truth["flbench_tasks"]

    # Reject stale historical numbers unless live truth actually equals them.
    for old_flat in _HISTORICAL_FLAT_COUNTS:
        if old_flat != flat_n and re.search(rf"\b{old_flat}\b", text):
            errors.append(
                f"docs/ARCHITECTURE.md contains stale capability count '{old_flat}' (live: {flat_n})"
            )

    stale_patterns: list[tuple[str, str, bool]] = [
        ("stale resource count '8 resources'", r"\b8\s+resources?\b", res_n != 8),
        ("stale prompt count '8 prompts'", r"\b8\s+(?:guided\s+|built-in\s+)?prompts?\b", prompt_n != 8),
        ("stale FLBench count '50/50'", r"\b50/50\b", bench_n != 50),
        ("stale FLBench count '50 tasks'", r"\b50\s+tasks?\b", bench_n != 50),
    ]
    for desc, pat, active in stale_patterns:
        if active and re.search(pat, text, re.IGNORECASE):
            errors.append(f"docs/ARCHITECTURE.md contains {desc}")
    errors.extend(_stale_doc_errors("docs/ARCHITECTURE.md", text, truth))

    # Require live counts to be stated cleanly.
    required_patterns: tuple[tuple[str, str], ...] = (
        (f"compact tool count ({compact_n})", rf"\*\*?{compact_n}\*\*?\s+(?:default\s+)?(?:compact\s+)?tools?\b"),
        (
            f"flat capability count ({flat_n})",
            rf"\*\*?{flat_n}\s+(?:capabilities|flat\b)|all\s+\*\*?{flat_n}\*\*?\s+(?:capabilities|flat\b)",
        ),
        (f"resource count ({res_n})", rf"\*\*?{res_n}\s+resources?\*\*?|\b{res_n}\s+resources?\b"),
        (f"prompt count ({prompt_n})", rf"\*\*?{prompt_n}\s+(?:guided\s+)?prompts?\*\*?|\b{prompt_n}\s+(?:guided\s+)?prompts?\b"),
        (f"FLBench task count ({bench_n}/{bench_n})", rf"\b{bench_n}/{bench_n}\b"),
    )
    for label, pat in required_patterns:
        if not re.search(pat, text, re.IGNORECASE):
            errors.append(f"docs/ARCHITECTURE.md does not state live {label}")
    return errors


def check_readme_md(root: Path, truth: dict[str, Any]) -> list[str]:
    """Verify `README.md` matches live compact, capability, resource, prompt, and FLBench counts."""
    errors: list[str] = []
    path = root / "README.md"
    if not path.is_file():
        return [f"README.md is missing ({path})"]

    text = path.read_text(encoding="utf-8")
    compact_n = truth["compact_tools"]
    flat_n = truth["flat_tools"]
    res_n = truth["resources"]
    prompt_n = truth["prompts"]
    bench_n = truth["flbench_tasks"]

    checks: tuple[tuple[str, str], ...] = (
        (f"compact tool count ({compact_n})", rf"\b{compact_n}\s+(?:focused|compact|default)?\s*tools?\b"),
        (f"flat capability count ({flat_n})", rf"\b{flat_n}\s+(?:capabilities|individual\s+typed\s+tools|flat\b)"),
        (f"resource count ({res_n})", rf"\b{res_n}\s+resources?\b"),
        (f"prompt count ({prompt_n})", rf"\b{prompt_n}\s+(?:guided\s+)?prompts?\b"),
        (f"FLBench task count ({bench_n}/{bench_n})", rf"\b{bench_n}/{bench_n}\b"),
    )
    for label, pat in checks:
        if not re.search(pat, text, re.IGNORECASE):
            errors.append(f"README.md does not match live {label}")
    errors.extend(_stale_doc_errors("README.md", text, truth))
    return errors


def check_server_json(root: Path, truth: dict[str, Any]) -> list[str]:
    """Verify `server.json` matches live compact and flat capability counts."""
    errors: list[str] = []
    path = root / "server.json"
    if not path.is_file():
        return [f"server.json is missing ({path})"]

    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return [f"server.json is invalid JSON: {exc}"]

    compact_n = truth["compact_tools"]
    flat_n = truth["flat_tools"]
    desc = str(data.get("description") or "")

    if not re.search(rf"\b{compact_n}\s+tools?\b", desc):
        errors.append(f"server.json description does not match live compact tool count ({compact_n}): {desc!r}")
    if not re.search(rf"\b{flat_n}\s+capabilities\b", desc):
        errors.append(f"server.json description does not match live capability count ({flat_n}): {desc!r}")

    for old_flat in _HISTORICAL_FLAT_COUNTS:
        if old_flat != flat_n and re.search(rf"\b{old_flat}\b", raw):
            errors.append(f"server.json contains stale capability count '{old_flat}' (live: {flat_n})")
    errors.extend(_mismatched_flat_count_errors("server.json", raw, truth))

    # Also check FLMCP_TOOLSETS env description if present.
    for pkg in data.get("packages") or []:
        for env in pkg.get("environmentVariables") or []:
            if env.get("name") == "FLMCP_TOOLSETS":
                env_desc = str(env.get("description") or "")
                if not re.search(rf"\b{compact_n}\s+tools?\b", env_desc):
                    errors.append(
                        f"server.json FLMCP_TOOLSETS description does not match live compact tool count "
                        f"({compact_n}): {env_desc!r}"
                    )
    return errors


def check_mcpb_manifest(root: Path, rel_path: str, truth: dict[str, Any]) -> list[str]:
    """Verify an `.mcpb` manifest matches live compact and flat capability counts."""
    errors: list[str] = []
    path = root / rel_path
    if not path.is_file():
        return [f"{rel_path} is missing ({path})"]

    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        return [f"{rel_path} is invalid JSON: {exc}"]

    compact_n = truth["compact_tools"]
    flat_n = truth["flat_tools"]

    long_desc = str(data.get("long_description") or "")
    toolsets_desc = str(((data.get("user_config") or {}).get("toolsets") or {}).get("description") or "")
    combined = f"{long_desc}\n{toolsets_desc}"

    if not re.search(rf"\b{compact_n}\s+(?:compact\s+router|tools?)\b", combined):
        errors.append(f"{rel_path} does not match live compact tool count ({compact_n})")
    if not re.search(rf"\b{flat_n}\s+(?:capabilities|flat\s+typed\s+tools|flat\s+tools)\b", combined):
        errors.append(f"{rel_path} does not match live capability/flat tool count ({flat_n})")
    if toolsets_desc:
        if not re.search(rf"\b{compact_n}\s+tools?\b", toolsets_desc):
            errors.append(
                f"{rel_path} user_config.toolsets.description missing live compact count ({compact_n}): "
                f"{toolsets_desc!r}"
            )
        if not re.search(rf"\b{flat_n}\s+flat\s+tools?\b", toolsets_desc):
            errors.append(
                f"{rel_path} user_config.toolsets.description missing live flat tool count ({flat_n}): "
                f"{toolsets_desc!r}"
            )

    for old_flat in _HISTORICAL_FLAT_COUNTS:
        if old_flat != flat_n and re.search(rf"\b{old_flat}\b", raw):
            errors.append(f"{rel_path} contains stale capability count '{old_flat}' (live: {flat_n})")
    errors.extend(_mismatched_flat_count_errors(rel_path, raw, truth))
    return errors


def check_all(
    root: Path | None = None,
    *,
    truth: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run every documentation and manifest sync check against live ground truth."""
    repo_root = (root or ROOT).resolve()
    live = dict(truth) if truth is not None else compute_ground_truth()

    by_file: dict[str, list[str]] = {
        "docs/TOOLS.md": check_tools_md(repo_root, live),
        "docs/ARCHITECTURE.md": check_architecture_md(repo_root, live),
        "README.md": check_readme_md(repo_root, live),
        "server.json": check_server_json(repo_root, live),
        "mcpb/manifest.json": check_mcpb_manifest(repo_root, "mcpb/manifest.json", live),
        "mcpb-audio/manifest.json": check_mcpb_manifest(repo_root, "mcpb-audio/manifest.json", live),
    }
    errors = [err for errs in by_file.values() for err in errs]
    return {
        "ok": not errors,
        "truth": live,
        "by_file": by_file,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--json", action="store_true", help="Print the sync report as JSON.")
    args = parser.parse_args(argv)

    report = check_all()
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1

    t = report["truth"]
    print(
        f"Live ground truth: {t['compact_tools']} compact tools, {t['flat_tools']} flat capabilities, "
        f"{t['resources']} resources, {t['prompts']} prompts, "
        f"FLBench {t['flbench_tasks']}/{t['flbench_tasks']} ({t['flbench_categories']} categories)"
    )
    for rel, errs in report["by_file"].items():
        if errs:
            print(f"FAIL  {rel}")
            for err in errs:
                for line in err.splitlines():
                    print(f"      {line}")
        else:
            print(f"PASS  {rel}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
