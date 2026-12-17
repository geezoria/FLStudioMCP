"""Automated documentation and manifest sync checks (`scripts/check_docs_sync.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_checker():
    script = ROOT / "scripts" / "check_docs_sync.py"
    spec = importlib.util.spec_from_file_location("_test_check_docs_sync", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_docs_and_manifests_in_sync():
    checker = _load_checker()
    report = checker.check_all(ROOT)
    assert report["ok"], "Documentation drift detected:\n" + "\n".join(report["errors"])


def test_ground_truth_counts_consistent():
    checker = _load_checker()
    truth = checker.compute_ground_truth()
    assert truth["compact_tools"] >= 15
    assert truth["compact_routers"] >= 11
    assert truth["flat_tools"] > truth["compact_tools"]
    assert truth["resources"] >= 10
    assert truth["prompts"] >= 12
    assert truth["flbench_tasks"] >= 75
    assert truth["flbench_categories"] >= 15


def test_stale_architecture_counts_detected(tmp_path):
    checker = _load_checker()
    truth = {
        "compact_tools": 14,
        "flat_tools": 273,
        "resources": 10,
        "prompts": 12,
        "flbench_tasks": 65,
        "flbench_categories": 13,
    }
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "ARCHITECTURE.md").write_text(
        "14 default compact tools covering 253 capabilities, 8 resources, 8 prompts, FLBench 50/50.\n",
        encoding="utf-8",
    )
    errs = checker.check_architecture_md(tmp_path, truth)
    joined = "\n".join(errs)
    assert "253" in joined
    assert "8 resources" in joined
    assert "8 prompts" in joined
    assert "50/50" in joined
    assert "273" in joined


def test_stale_server_json_and_manifests_detected(tmp_path):
    checker = _load_checker()
    truth = {
        "compact_tools": 14,
        "flat_tools": 273,
        "resources": 10,
        "prompts": 12,
        "flbench_tasks": 65,
        "flbench_categories": 13,
    }
    (tmp_path / "server.json").write_text(
        json.dumps({"description": "FL Studio: 14 tools/253 capabilities."}),
        encoding="utf-8",
    )
    srv_errs = checker.check_server_json(tmp_path, truth)
    assert srv_errs and any("253" in e or "273" in e for e in srv_errs)

    mcpb_dir = tmp_path / "mcpb"
    mcpb_dir.mkdir()
    (mcpb_dir / "manifest.json").write_text(
        json.dumps({
            "long_description": "14 compact router tools covering 253 capabilities.",
            "user_config": {"toolsets": {"description": "compact (default: 14 tools), all (253 flat tools)"}},
        }),
        encoding="utf-8",
    )
    mcpb_errs = checker.check_mcpb_manifest(tmp_path, "mcpb/manifest.json", truth)
    assert mcpb_errs and any("253" in e or "273" in e for e in mcpb_errs)


def test_stale_compact_router_and_flbench_counts_detected(tmp_path):
    checker = _load_checker()
    truth = {
        "compact_tools": 15,
        "compact_routers": 11,
        "flat_tools": 273,
        "resources": 10,
        "prompts": 12,
        "flbench_tasks": 70,
        "flbench_categories": 14,
    }
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    # Even when live counts appear elsewhere in the doc, leftover stale 14 tools /
    # 10 domain routers / 65/65 counts must be caught across README, ARCHITECTURE, and TOOLS.
    (docs_dir / "ARCHITECTURE.md").write_text(
        "**15** default compact tools (11 domain routers, **273 capabilities**, 10 resources, 12 prompts, "
        "FLBench 70/70).\n"
        "Leftover: Default `compact` mode exposes **14 tools** (4 discovery + 10 domain routers) and 65/65.\n",
        encoding="utf-8",
    )
    arch_joined = "\n".join(checker.check_architecture_md(tmp_path, truth))
    assert "14 ... tools" in arch_joined
    assert "10 domain routers" in arch_joined
    assert "65/65" in arch_joined

    (tmp_path / "README.md").write_text(
        "15 focused tools, 11 domain routers, 273 capabilities, 10 resources, 12 guided prompts, FLBench 70/70.\n"
        "Leftover: 14 focused tools, 10 domain routers, FLBench 65/65.\n",
        encoding="utf-8",
    )
    readme_joined = "\n".join(checker.check_readme_md(tmp_path, truth))
    assert "14 ... tools" in readme_joined
    assert "10 domain routers" in readme_joined
    assert "65/65" in readme_joined

    # Competitor comparison mentions (e.g. "14 multi-action tools") and macOS 14.2+ / 14 categories must pass.
    (tmp_path / "README.md").write_text(
        "15 focused tools, 11 domain routers, 273 capabilities, 10 resources, 12 guided prompts, "
        "FLBench 70/70 across 14 categories on macOS 14.2+.\n"
        "| Tools | 15 compact tools | 61 | 90 | 14 multi-action tools |\n",
        encoding="utf-8",
    )
    assert checker.check_readme_md(tmp_path, truth) == []

    (docs_dir / "TOOLS.md").write_text(
        "15 default tools (`FLMCP_TOOLSETS=compact`: 4 discovery + 10 domain routers) "
        "covering all 273 flat actions, plus 10 resources and 12 prompts.\n"
        "Stale line: 14 default tools, FLBench 65/65.\n",
        encoding="utf-8",
    )
    tools_joined = "\n".join(checker.check_tools_md(tmp_path, truth))
    assert "14 ... tools" in tools_joined
    assert "10 domain routers" in tools_joined
    assert "65/65" in tools_joined
    assert "11 domain routers" in tools_joined


def test_stale_70_flbench_counts_detected(tmp_path):
    checker = _load_checker()
    truth_75 = {
        "compact_tools": 15,
        "compact_routers": 11,
        "flat_tools": 276,
        "resources": 10,
        "prompts": 12,
        "flbench_tasks": 75,
        "flbench_categories": 15,
    }
    stale_errs = checker._stale_doc_errors(
        "README.md",
        "FLBench passes **70/70** tasks (70 tasks across 14 categories) and old 65/65 (65 tasks).\n",
        truth_75,
    )
    joined = "\n".join(stale_errs)
    assert "70/70" in joined and "75/75" in joined
    assert "70 tasks" in joined and "75 tasks" in joined
    assert "65/65" in joined and "65 tasks" in joined

    # Dynamic fallback to live len(flbench.BENCHMARK_TASKS) when flbench_tasks is omitted.
    fallback_errs = checker._stale_doc_errors(
        "README.md",
        "FLBench **70/70** (70 tasks).\n",
        {"compact_tools": 15, "compact_routers": 11},
    )
    fallback_joined = "\n".join(fallback_errs)
    assert "70/70" in fallback_joined and "70 tasks" in fallback_joined

    # Clean 75/75 doc text must pass with zero stale errors.
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (tmp_path / "README.md").write_text(
        "15 focused tools, 11 domain routers, 276 capabilities, 10 resources, 12 guided prompts, "
        "FLBench **75/75** (75 tasks across 15 categories).\n",
        encoding="utf-8",
    )
    assert checker.check_readme_md(tmp_path, truth_75) == []

    (docs_dir / "ARCHITECTURE.md").write_text(
        "**15** default compact tools (11 domain routers, **276 capabilities**, 10 resources, 12 prompts, "
        "FLBench **75/75** across 15 categories).\n",
        encoding="utf-8",
    )
    assert checker.check_architecture_md(tmp_path, truth_75) == []

    # When truth says 70 tasks, 70/70 and 70 tasks must NOT be flagged as stale.
    truth_70 = {**truth_75, "flbench_tasks": 70, "flbench_categories": 14}
    assert checker._stale_doc_errors("README.md", "FLBench 70/70 (70 tasks).\n", truth_70) == []


def test_mismatched_flat_capability_counts_rejected_across_all_docs(tmp_path):
    """[MR3-M8] Any mismatched flat capability/tool/action count (!= flat_tools) must fail sync checks."""
    checker = _load_checker()
    truth_278 = {
        "compact_tools": 15,
        "compact_routers": 11,
        "flat_tools": 278,
        "resources": 10,
        "prompts": 12,
        "flbench_tasks": 75,
        "flbench_categories": 15,
    }
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    # Even when 278 capabilities appears later in docs/ARCHITECTURE.md, a stale 273 on line 7 must fail.
    (docs_dir / "ARCHITECTURE.md").write_text(
        "**15** default compact tools (11 domain routers covering **273 capabilities**, "
        "or all **273** flat typed tools), **10 resources**, **12 prompts**, FLBench 75/75.\n"
        "Later paragraph: **278 capabilities**.\n",
        encoding="utf-8",
    )
    arch_errs = checker.check_architecture_md(tmp_path, truth_278)
    assert any("273" in e and "278" in e for e in arch_errs), arch_errs

    # README with mismatched count alongside live count must also fail.
    (tmp_path / "README.md").write_text(
        "15 focused tools, 11 domain routers, 278 capabilities, 10 resources, 12 guided prompts, FLBench 75/75.\n"
        "Old note: 274 flat typed tools and 275 flat actions.\n",
        encoding="utf-8",
    )
    readme_errs = checker.check_readme_md(tmp_path, truth_278)
    assert any("274" in e for e in readme_errs) and any("275" in e for e in readme_errs), readme_errs

    # server.json and mcpb manifest with mismatched secondary counts must also fail.
    (tmp_path / "server.json").write_text(
        json.dumps({"description": "15 tools covering 278 capabilities (legacy: 273 flat tools)."}),
        encoding="utf-8",
    )
    srv_errs = checker.check_server_json(tmp_path, truth_278)
    assert any("273" in e for e in srv_errs), srv_errs

    mcpb_dir = tmp_path / "mcpb"
    mcpb_dir.mkdir()
    (mcpb_dir / "manifest.json").write_text(
        json.dumps({
            "long_description": "15 compact router tools covering 278 capabilities (stale: 273 flat typed tools).",
            "user_config": {"toolsets": {"description": "compact (15 tools), all (278 flat tools)"}},
        }),
        encoding="utf-8",
    )
    mcpb_errs = checker.check_mcpb_manifest(tmp_path, "mcpb/manifest.json", truth_278)
    assert any("273" in e for e in mcpb_errs), mcpb_errs

    # Clean 278 counts pass cleanly.
    (docs_dir / "ARCHITECTURE.md").write_text(
        "**15** default compact tools (11 domain routers covering **278 capabilities**, "
        "or all **278** flat typed tools), **10 resources**, **12 prompts**, FLBench 75/75.\n",
        encoding="utf-8",
    )
    assert checker.check_architecture_md(tmp_path, truth_278) == []
