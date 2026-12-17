"""Tests for `fl_studio_mcp.agent_eval` and `scripts/eval_agent_trajectories.py`.

Covers:
1. Full 20/20 offline trajectory eval execution through compact MCP mode.
2. Complete coverage of all 11 domain routers + all 4 discovery tools.
3. >= 95% first-try accuracy (excluding intentional security/validation probes).
4. Zero state leakage into `~/.flmcp/state` and clean restoration of singletons.
5. Lazy-import and stdout-cleanliness guarantees for `agent_eval`.
6. Markdown scorecard formatting (`format_eval_markdown`).
7. Mocked HTTP multi-turn tool-use wire-format loops for Anthropic, OpenAI, and Gemini.
8. CLI entry point (`--list`, `--only`, `--json`, `--markdown`, `--strict`).
"""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import agent_eval, job_manager, server as server_mod, variations
from fl_studio_mcp.tools import project as project_tools

EXPECTED_SCENARIO_IDS: tuple[str, ...] = (
    "discovery.search_and_schema_grounding",
    "compose.dark_uk_drill_progression_and_808",
    "flp.compile_zero_silence_beat",
    "flp.linked_filter_sweep_automation",
    "flp.bus_routing_and_sidechain",
    "flp.odd_meter_7_8_and_surgical_edit",
    "flp.multitrack_midi_to_flp_orchestration",
    "flp.blueprint_song_arranger_preserves_vocals",
    "audio.one_click_drum_kit_and_preview",
    "audio.stem_separation_and_loudness",
    "audio.vocal_sibilance_and_chain_plan",
    "mixer.ears_pro_section_analysis_and_eq2_fit",
    "mixer.bulk_redos_and_validation_recovery",
    "live_mock.transport_patterns_channels_workflow",
    "live_mock.plugins_and_fsc_score_workflow",
    "ux.session_console_takes_and_jobs",
    "ux.style_dna_and_project_memory",
    "ux.setup_check_and_offline_selftest",
    "security.adversarial_path_injection_blocked",
    "security.disabled_router_isolation",
)


def _snapshot_dir(path: Path) -> dict[str, tuple[int, int]]:
    if not path.exists():
        return {}
    return {
        str(p.relative_to(path)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in path.rglob("*")
        if p.is_file()
    }


def test_scenario_registry_matches_20_required_ids() -> None:
    ids = tuple(s.id for s in agent_eval.TRAJECTORY_SCENARIOS)
    assert len(ids) == 20
    assert ids == EXPECTED_SCENARIO_IDS
    assert len(set(ids)) == 20


def test_agent_eval_lazy_imports_and_no_stdout() -> None:
    """Importing `agent_eval` must not eagerly pull heavy audio deps or print to stdout."""
    code = (
        "import sys\n"
        "import fl_studio_mcp.agent_eval as ae\n"
        "heavy = [m for m in ('numpy', 'scipy', 'soundfile', 'librosa', 'sounddevice', "
        "'torch', 'demucs', 'basic_pitch', 'dearpygui') if m in sys.modules]\n"
        "assert not heavy, f'heavy deps imported eagerly: {heavy!r}'\n"
        "assert len(ae.TRAJECTORY_SCENARIOS) == 20\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    assert res.stdout == "", f"unexpected stdout during import: {res.stdout!r}"


def test_run_offline_trajectories_full_20_of_20_and_zero_state_leak() -> None:
    home_state = Path.home() / ".flmcp" / "state"
    before_state = _snapshot_dir(home_state)
    existed_before = home_state.exists()

    prev_tx = project_tools._TX_MANAGER
    prev_takes = variations._STORE
    prev_jobs = job_manager._default
    prev_cfg = server_mod._DURABLE_STATE_CONFIG

    report = agent_eval.run_offline_trajectories()

    # Singletons and ~/.flmcp/state must remain untouched after running all 20 scenarios.
    assert project_tools._TX_MANAGER is prev_tx
    assert variations._STORE is prev_takes
    assert job_manager._default is prev_jobs
    assert server_mod._DURABLE_STATE_CONFIG == prev_cfg
    assert home_state.exists() == existed_before
    assert _snapshot_dir(home_state) == before_state

    # 20/20 passed (100%).
    assert report["ok"] is True, [r for r in report["per_scenario"] if not r["passed"]]
    assert report["mode"] == "offline"
    assert report["total"] == 20
    assert report["passed"] == 20
    assert report["failed"] == 0
    assert report["pass_rate"] == 1.0
    assert report["pass_rate_pct"] == 100.0
    assert report["first_try_success_rate"] >= 0.95
    assert report["first_try_tool_accuracy"] >= 0.95
    assert report["schema_chars"] > 1000
    assert report["total_prompt_chars"] > 0

    # All 11 domain routers + all 4 discovery tools exercised.
    assert set(report["routers_covered"]) == agent_eval.COMPACT_ROUTER_NAMES
    assert set(report["discovery_tools_covered"]) == agent_eval.DISCOVERY_TOOL_NAMES

    # Verify required per-scenario fields and per-scenario accuracy.
    required_keys = {
        "id",
        "passed",
        "turns",
        "tool_calls",
        "validation_errors",
        "first_try_success_rate",
        "schema_chars",
        "duration_ms",
        "routers_used",
        "error",
    }
    for row in report["per_scenario"]:
        assert required_keys.issubset(row.keys()), f"missing keys in {row['id']}"
        assert row["passed"] is True, f"{row['id']} failed: {row['error']}"
        assert row["turns"] >= 1
        assert row["tool_calls"] >= 1
        assert row["first_try_success_rate"] >= 0.95, f"low accuracy on {row['id']}: {row}"
        assert row["schema_chars"] > 0
        assert row["duration_ms"] >= 0.0
        assert row["error"] is None

    # Markdown scorecard format check.
    md = agent_eval.format_eval_markdown(report)
    assert "## fLMCP Agent Trajectory Eval" in md
    assert "| Scenario | Status | Turns | Calls | 1st-Try | Val Err | Routers | Time |" in md
    assert "| --- | :---: | ---: | ---: | ---: | ---: | --- | ---: |" in md
    assert "**20/20 trajectories passed (100.0%)**" in md
    for sid in EXPECTED_SCENARIO_IDS:
        assert f"`{sid}`" in md
    assert "### Failures" not in md


def test_format_eval_markdown_renders_failures_and_live_header() -> None:
    fake_report = {
        "mode": "live_llm",
        "provider": "anthropic",
        "model": "claude-sonnet-4-20250514",
        "version": "1.1.0",
        "total": 2,
        "passed": 1,
        "failed": 1,
        "pass_rate": 0.5,
        "pass_rate_pct": 50.0,
        "first_try_tool_accuracy": 0.75,
        "avg_turns": 3.5,
        "schema_chars": 25000,
        "total_duration_ms": 1234.0,
        "routers_covered": ["fl_compose"],
        "discovery_tools_covered": ["fl_ping"],
        "per_scenario": [
            {
                "id": "discovery.search_and_schema_grounding",
                "passed": True,
                "turns": 3,
                "tool_calls": 4,
                "validation_errors": 0,
                "first_try_success_rate": 1.0,
                "routers_used": ["fl_compose"],
                "discovery_tools_used": ["fl_ping"],
                "duration_ms": 400.0,
                "error": None,
            },
            {
                "id": "flp.compile_zero_silence_beat",
                "passed": False,
                "turns": 4,
                "tool_calls": 3,
                "validation_errors": 1,
                "first_try_success_rate": 0.5,
                "routers_used": ["fl_flp"],
                "discovery_tools_used": [],
                "duration_ms": 834.0,
                "error": "TrajectoryFailure: sample missing",
            },
        ],
    }
    md = agent_eval.format_eval_markdown(fake_report)
    assert "anthropic/claude-sonnet-4-20250514" in md
    assert "| `flp.compile_zero_silence_beat` | FAIL |" in md
    assert "### Failures" in md
    assert "TrajectoryFailure: sample missing" in md
    assert agent_eval.strict_exit_code(fake_report) == 1
    assert agent_eval.strict_exit_code({"total": 0, "failed": 0}) == 1
    assert agent_eval.strict_exit_code({"total": 1, "failed": 0}) == 0


# ---------------------------------------------------------------------------
# Live LLM wire-format adapter unit tests (Anthropic, OpenAI, Gemini)
# ---------------------------------------------------------------------------


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_exc: Any) -> bool:
        return False


def _install_mock_http(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Patch `urllib.request.urlopen` to record requests and replay scripted JSON responses."""
    recorded: list[dict[str, Any]] = []
    queue = list(responses)

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 60.0) -> _FakeHTTPResponse:
        body_raw = req.data.decode("utf-8") if isinstance(req.data, (bytes, bytearray)) else ""
        recorded.append({
            "url": req.full_url,
            "headers": {k.lower(): v for k, v in req.header_items()},
            "body": json.loads(body_raw) if body_raw else {},
            "timeout": timeout,
        })
        assert queue, f"unexpected extra HTTP call #{len(recorded)} to {req.full_url}"
        return _FakeHTTPResponse(queue.pop(0))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    return recorded


def test_live_llm_anthropic_wire_format_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = _install_mock_http(monkeypatch, [
        # Turn 1: model invokes discovery tools
        {
            "id": "msg_1",
            "stop_reason": "tool_use",
            "content": [
                {"type": "tool_use", "id": "tu_1", "name": "fl_ping", "input": {}},
                {"type": "tool_use", "id": "tu_2", "name": "fl_list_toolsets", "input": {}},
                {"type": "tool_use", "id": "tu_3", "name": "fl_search_tools", "input": {"query": "chord_notes"}},
            ],
        },
        # Turn 2: model invokes grounded router + action
        {
            "id": "msg_2",
            "stop_reason": "tool_use",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tu_4",
                    "name": "fl_compose",
                    "input": {"action": "chord_notes", "args": {"root": "C4", "quality": "min7"}},
                }
            ],
        },
        # Turn 3: model finishes with plain text
        {
            "id": "msg_3",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "Cm7 notes are [60, 63, 67, 70]."}],
        },
    ])

    report = agent_eval.run_live_llm_trajectories(
        "anthropic",
        "claude-sonnet-4-20250514",
        scenario_ids=["discovery.search_and_schema_grounding"],
        api_key="test-anthropic-key",
        max_turns=5,
    )

    assert report["ok"] is True
    assert report["mode"] == "live_llm"
    assert report["provider"] == "anthropic"
    assert report["pass_rate"] == 1.0
    assert report["first_try_tool_accuracy"] == 1.0
    assert report["avg_turns"] == 3.0
    assert report["total_prompt_chars"] > 0

    assert len(recorded) == 3
    first_req = recorded[0]
    assert first_req["url"] == "https://api.anthropic.com/v1/messages"
    assert first_req["headers"]["x-api-key"] == "test-anthropic-key"
    assert first_req["headers"]["anthropic-version"] == "2023-06-01"
    assert len(first_req["body"]["tools"]) == 15
    assert all("input_schema" in t for t in first_req["body"]["tools"])

    # Turn 2 request must contain real MCP tool_result blocks from Turn 1.
    turn2_user = recorded[1]["body"]["messages"][-1]["content"]
    assert len(turn2_user) == 3
    assert all(b["type"] == "tool_result" and b["is_error"] is False for b in turn2_user)
    assert "gen_chord_notes" in turn2_user[2]["content"]

    # Turn 3 request must contain real Cm7 MIDI notes from Turn 2.
    turn3_user = recorded[2]["body"]["messages"][-1]["content"]
    assert "[60, 63, 67, 70]" in turn3_user[0]["content"]


def test_live_llm_openai_wire_format_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = _install_mock_http(monkeypatch, [
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "fl_ping", "arguments": "{}"}},
                        {"id": "call_2", "type": "function", "function": {"name": "fl_list_toolsets", "arguments": "{}"}},
                        {
                            "id": "call_3",
                            "type": "function",
                            "function": {"name": "fl_search_tools", "arguments": json.dumps({"query": "chord_notes"})},
                        },
                    ],
                }
            }]
        },
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_4",
                            "type": "function",
                            "function": {
                                "name": "fl_compose",
                                "arguments": json.dumps({"action": "chord_notes", "args": {"root": "C4", "quality": "min7"}}),
                            },
                        }
                    ],
                }
            }]
        },
        {
            "choices": [{
                "message": {"role": "assistant", "content": "Done: C4 min7 = [60, 63, 67, 70]."}
            }]
        },
    ])

    report = agent_eval.run_live_llm_trajectories(
        "openai",
        "gpt-4o",
        scenario_ids=["discovery.search_and_schema_grounding"],
        api_key="test-openai-key",
        max_turns=5,
    )

    assert report["ok"] is True
    assert report["provider"] == "openai"
    assert report["pass_rate"] == 1.0
    assert report["first_try_tool_accuracy"] == 1.0
    assert len(recorded) == 3

    first_req = recorded[0]
    assert first_req["url"] == "https://api.openai.com/v1/chat/completions"
    assert first_req["headers"]["authorization"] == "Bearer test-openai-key"
    assert len(first_req["body"]["tools"]) == 15
    assert all(t["type"] == "function" and "parameters" in t["function"] for t in first_req["body"]["tools"])

    turn2_tool_msgs = [m for m in recorded[1]["body"]["messages"] if m.get("role") == "tool"]
    assert len(turn2_tool_msgs) == 3
    assert turn2_tool_msgs[2]["tool_call_id"] == "call_3"
    assert "gen_chord_notes" in turn2_tool_msgs[2]["content"]


def test_live_llm_gemini_wire_format_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded = _install_mock_http(monkeypatch, [
        {
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "fl_ping", "args": {}}},
                        {"functionCall": {"name": "fl_list_toolsets", "args": {}}},
                        {"functionCall": {"name": "fl_search_tools", "args": {"query": "chord_notes"}}},
                    ],
                }
            }]
        },
        {
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "name": "fl_compose",
                                "args": {"action": "chord_notes", "args": {"root": "C4", "quality": "min7"}},
                            }
                        }
                    ],
                }
            }]
        },
        {
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{"text": "Cm7 verified: [60, 63, 67, 70]."}],
                }
            }]
        },
    ])

    report = agent_eval.run_live_llm_trajectories(
        "gemini",
        "gemini-2.5-pro",
        scenario_ids=["discovery.search_and_schema_grounding"],
        api_key="test-gemini-key",
        max_turns=5,
    )

    assert report["ok"] is True
    assert report["provider"] == "gemini"
    assert report["pass_rate"] == 1.0
    assert report["first_try_tool_accuracy"] == 1.0
    assert len(recorded) == 3

    first_req = recorded[0]
    assert first_req["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    assert first_req["headers"]["x-goog-api-key"] == "test-gemini-key"
    decls = first_req["body"]["tools"][0]["functionDeclarations"]
    assert len(decls) == 15
    # Sanitized Gemini parameter schemas must not leak unsupported JSON Schema keywords.
    dumped = json.dumps(decls)
    assert '"anyOf"' not in dumped
    assert '"additionalProperties"' not in dumped

    turn2_parts = recorded[1]["body"]["contents"][-1]["parts"]
    assert len(turn2_parts) == 3
    assert all("functionResponse" in p for p in turn2_parts)
    assert turn2_parts[2]["functionResponse"]["name"] == "fl_search_tools"


def test_live_llm_validation_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(env_key, raising=False)

    with pytest.raises(ValueError, match="Unsupported provider"):
        agent_eval.run_live_llm_trajectories("bogus", "m", api_key="k")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="API key required"):
        agent_eval.run_live_llm_trajectories("anthropic", "claude-sonnet-4-20250514")

    with pytest.raises(ValueError, match="max_turns"):
        agent_eval.run_live_llm_trajectories("openai", "gpt-4o", api_key="k", max_turns=0)

    with pytest.raises(ValueError, match="Unknown scenario"):
        agent_eval.run_offline_trajectories(["does.not.exist"])


def test_eval_cli_script_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_agent_trajectories.py"
    spec = importlib.util.spec_from_file_location("_test_eval_cli", script)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    # --list
    assert cli_mod.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert "discovery.search_and_schema_grounding" in listed
    assert "security.disabled_router_isolation" in listed

    # --only repeatable + comma-separated + --json file + --markdown + --strict
    out_json = tmp_path / "eval_report.json"
    rc = cli_mod.main([
        "--offline",
        "--only", "discovery.search_and_schema_grounding,security.disabled_router_isolation",
        "--only", "ux.setup_check_and_offline_selftest",
        "--json", str(out_json),
        "--markdown",
        "--strict",
    ])
    assert rc == 0
    md_out = capsys.readouterr().out
    assert "| `discovery.search_and_schema_grounding` | PASS |" in md_out
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["total"] == 3 and data["passed"] == 3
