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
    assert truth["compact_tools"] >= 10
    assert truth["flat_tools"] > truth["compact_tools"]
    assert truth["resources"] >= 10
    assert truth["prompts"] >= 12
    assert truth["flbench_tasks"] >= 65
    assert truth["flbench_categories"] >= 13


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
