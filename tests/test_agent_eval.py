"""Tests for `fl_studio_mcp.agent_eval` and `scripts/eval_agent_trajectories.py`.

Covers:
1. Full 30/30 offline trajectory eval execution through compact MCP mode.
2. Complete coverage of all 11 domain routers + all 4 discovery tools.
3. 100% first-try accuracy (excluding intentional security/validation probes).
4. Response payload-size telemetry (`mean_response_chars`, `p95_response_chars`, `max_response_chars`).
5. Zero state leakage into `~/.flmcp/state` and clean restoration of singletons.
6. Lazy-import and stdout-cleanliness guarantees for `agent_eval`.
7. Markdown scorecard formatting (`format_eval_markdown`).
8. Mocked HTTP multi-turn tool-use wire-format loops for Anthropic, OpenAI, and Gemini.
9. CLI entry point (`--list`, `--only`, `--json`, `--markdown`, `--strict`).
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

from fl_studio_mcp import (
    agent_eval,
    job_manager,
    project_sync,
    server as server_mod,
    session_console,
    variations,
)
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
    "v20.compile_and_instant_flp_preview",
    "v20.preview_catches_broken_flp_and_recovers",
    "v20.crate_digger_opaque_semantic_search",
    "v20.multi_stem_bass_chords_groove_deconstruct",
    "v20.remix_to_flp_with_bass_chords_and_preview",
    "v20.vfx_and_piano_roll_script_workflow",
    "v20.script_sandbox_attack_blocked",
    "v20.closed_loop_sound_design_dryrun_and_mock",
    "v20.closed_loop_mix_convergence_dryrun_and_mock",
    "v20.adversarial_v20_path_guard_blocked",
)


def _snapshot_dir(path: Path) -> dict[str, tuple[int, int]]:
    if not path.exists():
        return {}
    return {
        str(p.relative_to(path)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in path.rglob("*")
        if p.is_file()
    }


def test_scenario_registry_matches_30_required_ids() -> None:
    ids = tuple(s.id for s in agent_eval.TRAJECTORY_SCENARIOS)
    assert len(ids) == 30
    assert ids == EXPECTED_SCENARIO_IDS
    assert len(set(ids)) == 30


def test_agent_eval_lazy_imports_and_no_stdout() -> None:
    """Importing `agent_eval` must not eagerly pull heavy audio deps or print to stdout."""
    code = (
        "import sys\n"
        "import fl_studio_mcp.agent_eval as ae\n"
        "heavy = [m for m in ('numpy', 'scipy', 'soundfile', 'librosa', 'sounddevice', "
        "'torch', 'demucs', 'basic_pitch', 'dearpygui', 'pedalboard', 'onnxruntime', "
        "'audio_separator', 'transformers') if m in sys.modules]\n"
        "assert not heavy, f'heavy deps imported eagerly: {heavy!r}'\n"
        "assert len(ae.TRAJECTORY_SCENARIOS) == 30\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    assert res.stdout == "", f"unexpected stdout during import: {res.stdout!r}"


def test_run_offline_trajectories_full_30_of_30_and_zero_state_leak() -> None:
    home_state = Path.home() / ".flmcp" / "state"
    before_state = _snapshot_dir(home_state)
    existed_before = home_state.exists()

    prev_tx = project_tools._TX_MANAGER
    prev_takes = variations._STORE
    prev_jobs = job_manager._default
    prev_cfg = server_mod._DURABLE_STATE_CONFIG

    report = agent_eval.run_offline_trajectories()

    # Singletons and ~/.flmcp/state must remain untouched after running all 30 scenarios.
    assert project_tools._TX_MANAGER is prev_tx
    assert variations._STORE is prev_takes
    assert job_manager._default is prev_jobs
    assert server_mod._DURABLE_STATE_CONFIG == prev_cfg
    assert home_state.exists() == existed_before
    assert _snapshot_dir(home_state) == before_state

    # 30/30 passed (100%) with 100% first-try success.
    assert report["ok"] is True, [r for r in report["per_scenario"] if not r["passed"]]
    assert report["mode"] == "offline"
    assert report["total"] == 30
    assert report["passed"] == 30
    assert report["failed"] == 0
    assert report["pass_rate"] == 1.0
    assert report["pass_rate_pct"] == 100.0
    assert report["first_try_success_rate"] == 1.0
    assert report["first_try_tool_accuracy"] == 1.0
    assert report["schema_chars"] > 1000
    assert report["total_prompt_chars"] > 0

    # UX response payload budget telemetry reported and reasonable.
    assert isinstance(report["mean_response_chars"], float) and report["mean_response_chars"] > 0
    assert isinstance(report["p95_response_chars"], int) and report["p95_response_chars"] > 0
    assert isinstance(report["max_response_chars"], int) and report["max_response_chars"] >= report["p95_response_chars"]
    assert report["p95_response_chars"] < 30_000, f"p95 tool response payload too bloated: {report['p95_response_chars']}"
    assert report["max_response_chars"] < 250_000, f"max tool response payload unexpectedly huge: {report['max_response_chars']}"

    # All 11 domain routers + all 4 discovery tools exercised.
    assert set(report["routers_covered"]) == agent_eval.COMPACT_ROUTER_NAMES
    assert set(report["discovery_tools_covered"]) == agent_eval.DISCOVERY_TOOL_NAMES

    # Verify required per-scenario fields and per-scenario accuracy + payload stats.
    required_keys = {
        "id",
        "passed",
        "turns",
        "tool_calls",
        "validation_errors",
        "first_try_success_rate",
        "schema_chars",
        "call_response_chars",
        "mean_response_chars",
        "p95_response_chars",
        "max_response_chars",
        "duration_ms",
        "routers_used",
        "error",
    }
    for row in report["per_scenario"]:
        assert required_keys.issubset(row.keys()), f"missing keys in {row['id']}"
        assert row["passed"] is True, f"{row['id']} failed: {row['error']}"
        assert row["turns"] >= 1
        assert row["tool_calls"] >= 1
        assert row["first_try_success_rate"] == 1.0, f"non-100% accuracy on {row['id']}: {row}"
        assert row["schema_chars"] > 0
        assert len(row["call_response_chars"]) == row["tool_calls"]
        assert all(isinstance(v, int) and v > 0 for v in row["call_response_chars"])
        assert row["mean_response_chars"] > 0
        assert 0 < row["p95_response_chars"] <= row["max_response_chars"]
        assert row["duration_ms"] >= 0.0
        assert row["error"] is None

    # Markdown scorecard format check.
    md = agent_eval.format_eval_markdown(report)
    assert "## fLMCP Agent Trajectory Eval" in md
    assert "Response chars (mean/p95/max):" in md
    assert f"**{report['mean_response_chars']:,.1f} / {report['p95_response_chars']:,} / {report['max_response_chars']:,}**" in md
    assert "| Scenario | Status | Turns | Calls | 1st-Try | Val Err | Max Resp | Routers | Time |" in md
    assert "| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |" in md
    assert "**30/30 trajectories passed (100.0%)**" in md
    for sid in EXPECTED_SCENARIO_IDS:
        assert f"`{sid}`" in md
    assert "### Failures" not in md


def test_response_payload_telemetry_aggregation_and_markdown() -> None:
    """Verify exact mean/p95/max response-char telemetry aggregation and markdown rendering."""
    # 20 calls: 18 at 100 chars, 1 at 5000 chars (95th percentile), 1 at 20000 chars (max).
    rows = [
        {
            "id": "s1",
            "passed": True,
            "turns": 1,
            "tool_calls": 10,
            "non_probe_calls": 10,
            "validation_errors": 0,
            "first_try_success_rate": 1.0,
            "schema_chars": 1000,
            "prompt_chars": 200,
            "call_response_chars": [100] * 10,
            "mean_response_chars": 100.0,
            "p95_response_chars": 100,
            "max_response_chars": 100,
            "duration_ms": 10.0,
            "routers_used": ["fl_flp"],
            "discovery_tools_used": [],
            "error": None,
        },
        {
            "id": "s2",
            "passed": True,
            "turns": 1,
            "tool_calls": 10,
            "non_probe_calls": 10,
            "validation_errors": 0,
            "first_try_success_rate": 1.0,
            "schema_chars": 1000,
            "prompt_chars": 200,
            "call_response_chars": [100] * 8 + [5000, 20000],
            "mean_response_chars": 2580.0,
            "p95_response_chars": 20000,
            "max_response_chars": 20000,
            "duration_ms": 12.0,
            "routers_used": ["fl_audio"],
            "discovery_tools_used": [],
            "error": None,
        },
    ]
    report = agent_eval._aggregate_report(
        rows, mode="offline", provider=None, model=None, total_duration_ms=22.0,
    )
    assert report["mean_response_chars"] == pytest.approx(1340.0)
    assert report["p95_response_chars"] == 5000
    assert report["max_response_chars"] == 20000
    md = agent_eval.format_eval_markdown(report)
    assert "Response chars (mean/p95/max): **1,340.0 / 5,000 / 20,000**" in md
    assert "| `s2` | PASS | 1 | 10 | 100% | 0 | 20,000 |" in md

    # Legacy/minimal rows without `call_response_chars` degrade cleanly to zeros.
    empty_rep = agent_eval._aggregate_report(
        [], mode="offline", provider=None, model=None, total_duration_ms=0.0,
    )
    assert empty_rep["mean_response_chars"] == 0.0
    assert empty_rep["p95_response_chars"] == 0
    assert empty_rep["max_response_chars"] == 0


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
    # Gemini v1beta declarations must emit `parametersJsonSchema` (never legacy `parameters`),
    # preserving empty `properties: {}`, `args` objects, `anyOf`, and `additionalProperties`.
    assert all("parametersJsonSchema" in d and "parameters" not in d for d in decls)
    by_name = {d["name"]: d["parametersJsonSchema"] for d in decls}
    assert by_name["fl_list_toolsets"].get("properties") == {}
    ping = by_name["fl_ping"]["properties"]
    assert set(ping) == {"include_notes"}
    assert ping["include_notes"]["type"] == "boolean" and ping["include_notes"]["default"] is True
    assert "args" in (by_name["fl_compose"].get("properties") or {})
    dumped = json.dumps(decls)
    assert '"anyOf"' in dumped
    assert '"additionalProperties"' in dumped

    turn2_parts = recorded[1]["body"]["contents"][-1]["parts"]
    assert len(turn2_parts) == 3
    assert all("functionResponse" in p for p in turn2_parts)
    assert turn2_parts[2]["functionResponse"]["name"] == "fl_search_tools"
    assert isinstance(turn2_parts[2]["functionResponse"]["response"]["result"], str)
    assert "gen_chord_notes" in turn2_parts[2]["functionResponse"]["response"]["result"]


def test_gemini_response_capping_and_error_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """[M7] Gemini functionResponse.response.result is capped via _serialize_tool_output and sends error text on is_error."""
    huge = "x" * 20_000
    assert agent_eval._serialize_tool_output({"blob": huge}, "", False).endswith("...[truncated]")
    assert len(agent_eval._serialize_tool_output({"blob": huge}, "", False)) == 12_000 + len("...[truncated]")
    assert agent_eval._serialize_tool_output({"path": Path("demo.flp")}, "", False) == '{"path": "demo.flp"}'
    assert agent_eval._serialize_tool_output({"ignored": 1}, "real tool error text", True) == "real tool error text"
    err_trunc = agent_eval._serialize_tool_output({}, "E" * 15_000, True)
    assert err_trunc.endswith("...[truncated]") and len(err_trunc) == 12_000 + len("...[truncated]")

    recorded = _install_mock_http(monkeypatch, [
        {
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        # Trigger an MCP validation error so res.is_error is True.
                        {"functionCall": {"name": "fl_compose", "args": {"action": "nonexistent_action_xyz"}}},
                        # Large payload from fl_search_tools with high limit.
                        {"functionCall": {"name": "fl_search_tools", "args": {"query": "", "limit": 200}}},
                    ],
                }
            }]
        },
        {
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{"text": "Done"}],
                }
            }]
        },
    ])

    agent_eval.run_live_llm_trajectories(
        "gemini",
        "gemini-2.5-pro",
        scenario_ids=["discovery.search_and_schema_grounding"],
        api_key="test-gemini-key",
        max_turns=3,
    )
    assert len(recorded) == 2
    turn2_parts = recorded[1]["body"]["contents"][-1]["parts"]
    err_resp = turn2_parts[0]["functionResponse"]["response"]
    assert err_resp["is_error"] is True
    assert isinstance(err_resp["result"], str)
    assert "nonexistent_action_xyz" in err_resp["result"]
    big_resp = turn2_parts[1]["functionResponse"]["response"]
    assert big_resp["is_error"] is False
    assert isinstance(big_resp["result"], str)
    assert len(big_resp["result"]) <= 12_000 + len("...[truncated]")


def test_openai_malformed_json_returns_tool_error_without_calling_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """[L14] Malformed OpenAI tool JSON sends a role='tool' error back instead of calling the tool with {}."""
    recorded = _install_mock_http(monkeypatch, [
        {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": "call_bad_json", "type": "function", "function": {"name": "fl_compose", "arguments": "{bad json"}},
                        {"id": "call_bad_type", "type": "function", "function": {"name": "fl_compose", "arguments": "[1, 2]"}},
                        {"id": "call_ok_1", "type": "function", "function": {"name": "fl_ping", "arguments": "{}"}},
                        {"id": "call_ok_2", "type": "function", "function": {"name": "fl_list_toolsets", "arguments": "{}"}},
                        {"id": "call_ok_3", "type": "function", "function": {"name": "fl_search_tools", "arguments": json.dumps({"query": "chord_notes"})}},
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
                            "id": "call_recover",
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
                "message": {"role": "assistant", "content": "Recovered: [60, 63, 67, 70]."}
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
    assert report["total_validation_errors"] == 2
    assert len(recorded) == 3

    turn2_tool_msgs = {
        m["tool_call_id"]: m["content"]
        for m in recorded[1]["body"]["messages"]
        if m.get("role") == "tool"
    }
    assert "Invalid JSON arguments" in turn2_tool_msgs["call_bad_json"]
    assert "expected JSON object" in turn2_tool_msgs["call_bad_type"]
    # Neither malformed call invoked fl_compose with {} (which would have returned help/unknown action).
    assert "action" not in turn2_tool_msgs["call_bad_json"] or "Invalid JSON arguments" in turn2_tool_msgs["call_bad_json"]


def test_http_post_json_wraps_timeout_and_decode_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """[L14] _http_post_json wraps TimeoutError and JSONDecodeError in RuntimeError with URL context."""
    url = "https://example.invalid/v1/test"

    def _raise_timeout(*_a: Any, **_kw: Any) -> Any:
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_timeout)
    with pytest.raises(RuntimeError, match=r"example\.invalid/v1/test.*timed out"):
        agent_eval._http_post_json(url, {"a": 1}, {}, timeout_sec=1.5)

    class _BadJsonResp:
        def read(self) -> bytes:
            return b"<html>502 bad gateway</html>"

        def __enter__(self) -> _BadJsonResp:
            return self

        def __exit__(self, *_exc: Any) -> bool:
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: _BadJsonResp())
    with pytest.raises(RuntimeError, match=r"Invalid JSON response from https://example\.invalid/v1/test"):
        agent_eval._http_post_json(url, {"a": 1}, {}, timeout_sec=1.5)


def test_agent_eval_preserves_host_project_sync_and_session_console_state(tmp_path: Path) -> None:
    """[H3] _run_scenario snapshots/resets/restores project_sync._default and session_console sync & telemetry."""
    outer_tracker = project_sync.ProjectSyncTracker(persist=False)
    outer_flp = tmp_path / "host_song.flp"
    outer_flp.write_bytes(b"FLhd\x06\x00\x00\x00\x00\x00\x00\x00\x60\x00FLdt\x00\x00\x00\x00")
    outer_tracker.record_live_baseline(outer_flp, version_id="v0001", fl_title="host_song.flp - FL Studio 2026")
    outer_sync = {"state": "in_sync", "project_name": "host_song.flp"}
    outer_meters = {"integrated_lufs": -11.5, "true_peak_dbtp": -1.2, "correlation": 0.92}

    with project_sync._default_lock:
        saved_tracker = project_sync._default
        project_sync._default = outer_tracker
    with session_console._TELEMETRY_LOCK:
        saved_tel = dict(session_console._TELEMETRY)
        saved_sync = session_console._SYNC_STATE
    try:
        session_console.clear_telemetry()
        session_console.record_meters(outer_meters)
        session_console.record_sync_state(outer_sync)
        before_tel = session_console.latest_telemetry()

        # Run scenarios that write FLPs (calling project_sync) and record audio loudness / console state.
        report = agent_eval.run_offline_trajectories(
            scenario_ids=[
                "flp.compile_zero_silence_beat",
                "audio.stem_separation_and_loudness",
                "ux.session_console_takes_and_jobs",
            ]
        )
        assert report["ok"] is True

        # Host project_sync tracker must be untouched and contain zero leaked temp FLP paths.
        with project_sync._default_lock:
            assert project_sync._default is outer_tracker
        assert len(outer_tracker._projects) == 1
        assert all("flmcp_eval_" not in k for k in outer_tracker._projects)

        # Host session_console telemetry & sync state must be restored verbatim.
        assert session_console.get_sync_state() == outer_sync
        assert session_console.latest_telemetry() == before_tel
    finally:
        with project_sync._default_lock:
            project_sync._default = saved_tracker
        with session_console._TELEMETRY_LOCK:
            session_console._TELEMETRY.clear()
            session_console._TELEMETRY.update(saved_tel)
            session_console._SYNC_STATE = saved_sync


def test_patches_18_setup_forwards_kwargs_including_test_audio_loopback(tmp_path: Path) -> None:
    """[M11] _patches_18_setup forwards **kwargs (including test_audio_loopback) and bounds timeout."""
    import contextlib
    from fl_studio_mcp import setup_service

    seen: list[dict[str, Any]] = []
    orig = setup_service.setup_self_test

    def _spy(**kwargs: Any) -> dict[str, Any]:
        seen.append(dict(kwargs))
        return {"ok": True, "steps": []}

    ctx = agent_eval.TrajectoryContext(scenario_id="ux.setup_check_and_offline_selftest", tmp=tmp_path)
    with agent_eval._patched(setup_service, "setup_self_test", _spy):
        with contextlib.ExitStack() as stack:
            agent_eval._patches_18_setup(ctx, stack)
            res = setup_service.setup_self_test(
                test_piano_roll=False,
                test_audio_loopback=True,
                timeout_sec=15.0,
                timeout=30.0,
            )
            assert res == {"ok": True, "steps": []}
    assert setup_service.setup_self_test is orig
    assert seen == [{"test_piano_roll": False, "test_audio_loopback": True, "timeout_sec": 0.2, "timeout": 0.2}]


def test_live_llm_validation_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(env_key, raising=False)

    with pytest.raises(ValueError, match="Unsupported provider"):
        agent_eval.run_live_llm_trajectories("bogus", "m", api_key="k")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="API key required"):
        agent_eval.run_live_llm_trajectories("anthropic", "claude-sonnet-4-20250514")

    with pytest.raises(ValueError, match="max_turns"):
        agent_eval.run_live_llm_trajectories("openai", "gpt-4o", api_key="k", max_turns=0)

    with pytest.raises(ValueError, match="timeout_sec"):
        agent_eval.run_live_llm_trajectories("openai", "gpt-4o", api_key="k", timeout_sec=0)

    with pytest.raises(ValueError, match="Unknown scenario"):
        agent_eval.run_offline_trajectories(["does.not.exist"])


def test_eval_cli_script_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    assert "v20.adversarial_v20_path_guard_blocked" in listed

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

    # [L14] Conflicting flag combos rejected cleanly with argparse error (SystemExit 2).
    for bad_argv in (
        ["--offline", "--provider", "openai"],
        ["--offline", "--json", "--markdown"],
        ["--offline", "--model", "gpt-4o"],
        ["--model", "gpt-4o"],
        ["--offline", "--base-url", "https://example.invalid"],
        ["--provider", "openai", "--timeout", "0"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            cli_mod.main(bad_argv)
        assert exc_info.value.code == 2
        capsys.readouterr()

    # [L14] --timeout and --base-url forward cleanly into run_live_llm_trajectories.
    forwarded: list[dict[str, Any]] = []

    def _fake_live(provider: str, model: str | None = None, **kwargs: Any) -> dict[str, Any]:
        forwarded.append({"provider": provider, "model": model, **kwargs})
        return {
            "ok": True, "mode": "live_llm", "provider": provider, "model": model, "version": "1.2.0",
            "total": 1, "passed": 1, "failed": 0, "pass_rate": 1.0, "pass_rate_pct": 100.0,
            "first_try_tool_accuracy": 1.0, "avg_turns": 1.0, "schema_chars": 100,
            "total_duration_ms": 10.0, "routers_covered": [], "discovery_tools_covered": ["fl_ping"],
            "per_scenario": [],
        }

    monkeypatch.setattr(cli_mod, "run_live_llm_trajectories", _fake_live)
    rc_live = cli_mod.main([
        "--provider", "gemini",
        "--model", "gemini-2.5-pro",
        "--timeout", "12.5",
        "--base-url", "https://proxy.example/v1beta/models/gemini:generateContent",
        "--only", "discovery.search_and_schema_grounding",
        "--strict",
    ])
    assert rc_live == 0
    capsys.readouterr()
    assert forwarded == [{
        "provider": "gemini",
        "model": "gemini-2.5-pro",
        "scenario_ids": ["discovery.search_and_schema_grounding"],
        "max_turns": 10,
        "timeout_sec": 12.5,
        "base_url": "https://proxy.example/v1beta/models/gemini:generateContent",
    }]


# ---------------------------------------------------------------------------
# End-to-End Multi-Provider Error Recovery & Ambiguous Producer Prompt Tests
# ---------------------------------------------------------------------------


def _make_provider_turn(
    provider: str,
    turn_idx: int,
    calls: list[tuple[str, dict[str, Any]]] | None = None,
    *,
    final_text: str = "Completed.",
) -> dict[str, Any]:
    """Build a realistic provider HTTP JSON response for Anthropic, OpenAI, or Gemini."""
    if provider == "anthropic":
        if not calls:
            return {
                "id": f"msg_{turn_idx}",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": final_text}],
            }
        return {
            "id": f"msg_{turn_idx}",
            "stop_reason": "tool_use",
            "content": [
                {"type": "tool_use", "id": f"tu_{turn_idx}_{i}", "name": name, "input": args}
                for i, (name, args) in enumerate(calls, start=1)
            ],
        }
    if provider == "openai":
        if not calls:
            return {"choices": [{"message": {"role": "assistant", "content": final_text}}]}
        return {
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{turn_idx}_{i}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for i, (name, args) in enumerate(calls, start=1)
                    ],
                }
            }]
        }
    if provider == "gemini":
        if not calls:
            return {"candidates": [{"content": {"role": "model", "parts": [{"text": final_text}]}}]}
        return {
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": name, "args": args}}
                        for name, args in calls
                    ],
                }
            }]
        }
    raise AssertionError(f"Unexpected provider: {provider!r}")


def _assert_provider_request_wire_schema(provider: str, req: dict[str, Any], api_key: str) -> None:
    if provider == "anthropic":
        assert req["url"] == "https://api.anthropic.com/v1/messages"
        assert req["headers"]["x-api-key"] == api_key
        assert req["headers"]["anthropic-version"] == "2023-06-01"
        tools = req["body"]["tools"]
        assert len(tools) == 15
        assert all("input_schema" in t for t in tools)
    elif provider == "openai":
        assert req["url"] == "https://api.openai.com/v1/chat/completions"
        assert req["headers"]["authorization"] == f"Bearer {api_key}"
        tools = req["body"]["tools"]
        assert len(tools) == 15
        assert all(t["type"] == "function" and "parameters" in t["function"] for t in tools)
    elif provider == "gemini":
        assert req["url"].endswith(":generateContent")
        assert req["headers"]["x-goog-api-key"] == api_key
        decls = req["body"]["tools"][0]["functionDeclarations"]
        assert len(decls) == 15
        assert all("parametersJsonSchema" in d and "parameters" not in d for d in decls)
    else:
        raise AssertionError(f"Unexpected provider: {provider!r}")


def _extract_last_turn_tool_results(provider: str, req_body: dict[str, Any]) -> list[tuple[bool | None, str]]:
    """Return `[(is_error_or_None, content_text), ...]` sent to the provider for the previous turn."""
    if provider == "anthropic":
        blocks = req_body["messages"][-1]["content"]
        return [(bool(b["is_error"]), str(b["content"])) for b in blocks if b.get("type") == "tool_result"]
    if provider == "openai":
        msgs = req_body["messages"]
        tail: list[tuple[bool | None, str]] = []
        for msg in reversed(msgs):
            if msg.get("role") != "tool":
                break
            tail.append((None, str(msg.get("content") or "")))
        return list(reversed(tail))
    if provider == "gemini":
        parts = req_body["contents"][-1]["parts"]
        out: list[tuple[bool | None, str]] = []
        for p in parts:
            resp = p["functionResponse"]["response"]
            out.append((bool(resp["is_error"]), str(resp["result"])))
        return out
    raise AssertionError(f"Unexpected provider: {provider!r}")


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_live_llm_all_providers_error_recovery_and_stateful_progression(
    provider: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 3 real HTTP loops propagate fLMCP self-healing ToolError hints and verify stateful recovery."""
    home_state = Path.home() / ".flmcp" / "state"
    before_state = _snapshot_dir(home_state)

    recorded = _install_mock_http(monkeypatch, [
        # Turn 1: model makes a bad action alias and omits a required arg -> triggers self-healing ToolErrors!
        _make_provider_turn(provider, 1, [
            ("fl_transport", {"action": "change_bpm_alias", "args": {"bpm": 134.0}}),
            ("fl_channels", {"action": "route_to_mixer", "args": {"index": 0}}),
        ]),
        # Turn 2: model reads fLMCP's hints, corrects both calls, and advances project state.
        _make_provider_turn(provider, 2, [
            ("fl_transport", {"action": "set_tempo", "args": {"bpm": 134.0}}),
            ("fl_patterns", {"action": "create", "args": {"name": "Drill Hook"}}),
            ("fl_channels", {"action": "set_step_sequence", "args": {"index": 0, "steps": [1, 0, 0, 0] * 4}}),
            ("fl_channels", {"action": "route_to_mixer", "args": {"index": 0, "mixer_track": 1}}),
        ]),
        # Turn 3: model reads back created pattern/channel state and finishes playlist edits.
        _make_provider_turn(provider, 3, [
            ("fl_patterns", {"action": "select", "args": {"index": 2}}),
            ("fl_patterns", {"action": "list", "args": {}}),
            ("fl_channels", {"action": "all", "args": {}}),
            ("fl_playlist", {"action": "set_track_name", "args": {"track": 1, "name": "Drums"}}),
            ("fl_playlist", {"action": "add_marker", "args": {"position_bars": 1.0, "name": "Intro"}}),
            ("fl_playlist", {"action": "list_markers", "args": {}}),
        ]),
        # Turn 4: plain text completion.
        _make_provider_turn(provider, 4, final_text="Recovered from validation errors and updated FL state."),
    ])

    api_key = f"test-{provider}-key"
    report = agent_eval.run_live_llm_trajectories(
        provider,  # type: ignore[arg-type]
        scenario_ids=["live_mock.transport_patterns_channels_workflow"],
        api_key=api_key,
        max_turns=6,
    )

    assert report["ok"] is True, report["per_scenario"]
    assert report["passed"] == 1 and report["failed"] == 0
    assert report["total_validation_errors"] == 2
    assert report["mean_response_chars"] > 0
    assert 0 < report["p95_response_chars"] <= report["max_response_chars"]
    row = report["per_scenario"][0]
    assert row["turns"] == 4
    assert row["tool_calls"] == 12
    assert row["details"]["bpm"] == 134.0
    assert row["details"]["patterns"] == 2
    assert row["details"]["markers"] == 1

    assert len(recorded) == 4
    _assert_provider_request_wire_schema(provider, recorded[0], api_key)

    # Turn 2 wire request must carry BOTH real fLMCP self-healing ToolError hints from Turn 1.
    turn2_results = _extract_last_turn_tool_results(provider, recorded[1]["body"])
    assert len(turn2_results) == 2
    err0_flag, err0_text = turn2_results[0]
    err1_flag, err1_text = turn2_results[1]
    if provider in ("anthropic", "gemini"):
        assert err0_flag is True and err1_flag is True
    assert "Unknown fl_transport action" in err0_text and "set_tempo" in err0_text
    assert "Expected args for fl_channels(action='route_to_mixer')" in err1_text
    assert "mixer_track" in err1_text

    # Turn 3 wire request must reflect real stateful MCP tool outputs from Turn 2.
    turn3_results = _extract_last_turn_tool_results(provider, recorded[2]["body"])
    assert len(turn3_results) == 4
    joined_t3 = "\n".join(txt for _, txt in turn3_results)
    assert "134.0" in joined_t3
    assert "Drill Hook" in joined_t3
    assert '"mixer_track": 1' in joined_t3

    # Turn 4 wire request must contain final playlist & marker readbacks.
    turn4_results = _extract_last_turn_tool_results(provider, recorded[3]["body"])
    assert len(turn4_results) == 6
    joined_t4 = "\n".join(txt for _, txt in turn4_results)
    assert "Drums" in joined_t4 and "Intro" in joined_t4
    assert _snapshot_dir(home_state) == before_state


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_live_llm_ambiguous_producer_prompt_resolves_within_budget(
    provider: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous producer prompt resolves via fl_search_tools -> compact router actions within turn cap."""
    home_state = Path.home() / ".flmcp" / "state"
    before_state = _snapshot_dir(home_state)

    def _setup_ambiguous(ctx: agent_eval.TrajectoryContext) -> None:
        assert ctx.mock_bridge is not None
        ctx.mock_bridge.channels[0]["name"] = "808 Bass"
        ctx.mock_bridge.channels[1]["name"] = "Lead Synth"
        ctx.mock_bridge.plugin_name_by_channel = {0: "Serum", 1: "Serum"}
        base_params = [
            {"idx": 0, "name": "MasterVol", "value": 0.75, "value_string": "-3.0 dB"},
            {"idx": 1, "name": "Fil Cutoff", "value": 0.72, "value_string": "3.4 kHz"},
            {"idx": 2, "name": "Fil Reso", "value": 0.30, "value_string": "30%"},
            {"idx": 3, "name": "Env1 Atk", "value": 0.30, "value_string": "30 ms"},
            {"idx": 4, "name": "Dist Drive", "value": 0.25, "value_string": "25%"},
            {"idx": 5, "name": "Rev Mix", "value": 0.25, "value_string": "25%"},
        ]
        ctx.mock_bridge.plugin_params = {
            ("channel", 0, -1): [dict(p) for p in base_params],
            ("channel", 1, -1): [dict(p) for p in base_params],
        }

    async def _noop_offline(_ctx: agent_eval.TrajectoryContext) -> None:
        pass

    def _verify_ambiguous(ctx: agent_eval.TrajectoryContext) -> dict[str, Any]:
        assert ctx.mock_bridge is not None
        searches = [c for c in ctx.find_calls("fl_search_tools") if not c["is_error"]]
        agent_eval._check(len(searches) >= 1, "expected fl_search_tools grounding call")
        shapes = [c for c in ctx.find_calls("fl_plugins", "shape_sound") if not c["is_error"]]
        agent_eval._check(len(shapes) >= 2, f"expected >= 2 fl_plugins shape_sound calls: {shapes}")
        macros_used = {(c["arguments"].get("args") or {}).get("macro") for c in shapes}
        agent_eval._check({"punchier", "darker"} <= macros_used, f"expected punchier & darker macros: {macros_used}")
        # Verify per-channel isolation: ch0 (punchier) boosts drive & trims attack without changing cutoff;
        # ch1 (darker) lowers cutoff & drive without changing attack.
        ch0 = {p["name"]: p["value"] for p in ctx.mock_bridge.plugin_params[("channel", 0, -1)]}
        ch1 = {p["name"]: p["value"] for p in ctx.mock_bridge.plugin_params[("channel", 1, -1)]}
        agent_eval._check(ch0["Dist Drive"] > 0.25, f"bass drive did not increase: {ch0}")
        agent_eval._check(ch0["Env1 Atk"] < 0.30, f"bass attack did not tighten: {ch0}")
        agent_eval._check(ch0["Fil Cutoff"] == 0.72, f"bass cutoff aliased from synth: {ch0}")
        agent_eval._check(ch1["Fil Cutoff"] < 0.72, f"synth cutoff was not darkened: {ch1}")
        agent_eval._check(ch1["Dist Drive"] < 0.25, f"synth drive was not tamed by darker: {ch1}")
        agent_eval._check(ch1["Env1 Atk"] == 0.30, f"synth attack aliased from bass: {ch1}")
        agent_eval._check(ctx.turns <= 5, f"exceeded turn budget: {ctx.turns}")
        return {"cutoff_after": ch1["Fil Cutoff"], "drive_after": ch0["Dist Drive"]}

    ambiguous_scenario = agent_eval.TrajectoryScenario(
        id="ambiguous.make_bass_hit_harder_and_darken_synth",
        category="live_mock",
        title="Resolve ambiguous producer intent via search -> semantic map -> shape_sound",
        prompt=lambda _ctx: "Make the bass hit harder and darken the synth.",
        setup=_setup_ambiguous,
        offline_script=_noop_offline,
        verify=_verify_ambiguous,
        use_mock_bridge=True,
    )
    monkeypatch.setitem(agent_eval.SCENARIO_BY_ID, ambiguous_scenario.id, ambiguous_scenario)
    monkeypatch.setattr(
        agent_eval,
        "TRAJECTORY_SCENARIOS",
        (*agent_eval.TRAJECTORY_SCENARIOS, ambiguous_scenario),
    )

    recorded = _install_mock_http(monkeypatch, [
        # Turn 1: model grounds ambiguous prompt via fl_search_tools and inspects channels.
        _make_provider_turn(provider, 1, [
            ("fl_search_tools", {"query": "shape_sound"}),
            ("fl_channels", {"action": "all", "args": {}}),
        ]),
        # Turn 2: model inspects semantic controls on the synth channel.
        _make_provider_turn(provider, 2, [
            ("fl_plugins", {"action": "semantic_map", "args": {"channel": 1}}),
        ]),
        # Turn 3: model executes grounded compact router macros for both bass and synth.
        _make_provider_turn(provider, 3, [
            ("fl_plugins", {"action": "shape_sound", "args": {"channel": 0, "macro": "punchier", "intensity": 0.6, "dry_run": False}}),
            ("fl_plugins", {"action": "shape_sound", "args": {"channel": 1, "macro": "darker", "intensity": 0.6, "dry_run": False}}),
        ]),
        # Turn 4: final answer.
        _make_provider_turn(provider, 4, final_text="Boosted punch/drive on 808 Bass and darkened Lead Synth cutoff."),
    ])

    api_key = f"ambig-{provider}-key"
    report = agent_eval.run_live_llm_trajectories(
        provider,  # type: ignore[arg-type]
        scenario_ids=[ambiguous_scenario.id],
        api_key=api_key,
        max_turns=5,
    )

    assert report["ok"] is True, report["per_scenario"]
    assert report["total_validation_errors"] == 0
    assert report["first_try_tool_accuracy"] == 1.0
    row = report["per_scenario"][0]
    assert row["turns"] == 4 <= 5
    assert "fl_search_tools" in row["discovery_tools_used"]
    assert {"fl_channels", "fl_plugins"} <= set(row["routers_used"])

    assert len(recorded) == 4
    _assert_provider_request_wire_schema(provider, recorded[0], api_key)
    turn2_results = _extract_last_turn_tool_results(provider, recorded[1]["body"])
    assert "fl_plugins" in turn2_results[0][1] and "shape_sound" in turn2_results[0][1]
    assert "808 Bass" in turn2_results[1][1] and "Lead Synth" in turn2_results[1][1]
    turn3_results = _extract_last_turn_tool_results(provider, recorded[2]["body"])
    assert "curated_unverified_vst" in turn3_results[0][1]
    assert _snapshot_dir(home_state) == before_state


# ---------------------------------------------------------------------------
# Wave WF-4 Regression Tests (WR2-M1 façade parity & WR2-L2 loops/mock bridge)
# ---------------------------------------------------------------------------


def test_wr2_l2_anthropic_and_gemini_reject_non_dict_args_and_gemini_base_url_and_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Anthropic non-dict input (list, str) returns tool_result error without calling MCP tool.
    anth_recorded = _install_mock_http(monkeypatch, [
        {
            "id": "msg_1",
            "stop_reason": "tool_use",
            "content": [
                {"type": "tool_use", "id": "tu_bad_list", "name": "fl_compose", "input": ["not", "dict"]},
                {"type": "tool_use", "id": "tu_bad_str", "name": "fl_compose", "input": "not-a-dict"},
                {"type": "tool_use", "id": "tu_ok_1", "name": "fl_ping", "input": {}},
                {"type": "tool_use", "id": "tu_ok_2", "name": "fl_list_toolsets", "input": {}},
                {"type": "tool_use", "id": "tu_ok_3", "name": "fl_search_tools", "input": {"query": "chord_notes"}},
            ],
        },
        {
            "id": "msg_2",
            "stop_reason": "tool_use",
            "content": [
                {
                    "type": "tool_use",
                    "id": "tu_recover",
                    "name": "fl_compose",
                    "input": {"action": "chord_notes", "args": {"root": "C4", "quality": "min7"}},
                }
            ],
        },
        {"id": "msg_3", "stop_reason": "end_turn", "content": [{"type": "text", "text": "Done."}]},
    ])
    anth_report = agent_eval.run_live_llm_trajectories(
        "anthropic",
        "claude-sonnet-4-20250514",
        scenario_ids=["discovery.search_and_schema_grounding"],
        api_key="anth-key",
        max_turns=5,
    )
    assert anth_report["ok"] is True
    assert anth_report["total_validation_errors"] == 2
    t2_blocks = {b["tool_use_id"]: b for b in anth_recorded[1]["body"]["messages"][-1]["content"]}
    assert t2_blocks["tu_bad_list"]["is_error"] is True and "expected JSON object" in t2_blocks["tu_bad_list"]["content"]
    assert t2_blocks["tu_bad_str"]["is_error"] is True and "expected JSON object" in t2_blocks["tu_bad_str"]["content"]

    # 2. Gemini non-dict args rejection + trailing-slash base_url normalization + fc.id preservation.
    gem_recorded = _install_mock_http(monkeypatch, [
        {
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"id": "fc_bad", "name": "fl_compose", "args": [1, 2]}},
                        {"functionCall": {"id": "fc_1", "name": "fl_ping", "args": {}}},
                        {"functionCall": {"name": "fl_list_toolsets", "args": {}}},
                        {"functionCall": {"id": "fc_3", "name": "fl_search_tools", "args": {"query": "chord_notes"}}},
                    ],
                }
            }]
        },
        {
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{
                        "functionCall": {
                            "id": "fc_4",
                            "name": "fl_compose",
                            "args": {"action": "chord_notes", "args": {"root": "C4", "quality": "min7"}},
                        }
                    }],
                }
            }]
        },
        {"candidates": [{"content": {"role": "model", "parts": [{"text": "Done."}]}}]},
    ])
    gem_report = agent_eval.run_live_llm_trajectories(
        "gemini",
        "gemini-2.5-pro",
        scenario_ids=["discovery.search_and_schema_grounding"],
        api_key="gem-key",
        base_url="https://proxy.example/v1beta/models/gemini:generateContent///",
        max_turns=5,
    )
    assert gem_report["ok"] is True
    assert gem_report["total_validation_errors"] == 1
    assert gem_recorded[0]["url"] == "https://proxy.example/v1beta/models/gemini:generateContent"
    gem_t2 = [p["functionResponse"] for p in gem_recorded[1]["body"]["contents"][-1]["parts"]]
    assert gem_t2[0]["id"] == "fc_bad" and gem_t2[0]["response"]["is_error"] is True
    assert "expected JSON object" in gem_t2[0]["response"]["result"]
    assert gem_t2[1]["id"] == "fc_1" and gem_t2[1]["response"]["is_error"] is False
    assert "id" not in gem_t2[2]
    assert gem_t2[3]["id"] == "fc_3"


def test_wr2_l2_mock_bridge_plugin_params_isolated_per_target() -> None:
    bridge = agent_eval.InMemoryMockBridge()
    assert isinstance(bridge.plugin_params, dict)
    assert ("channel", 0, -1) in bridge.plugin_params and ("channel", 1, -1) in bridge.plugin_params

    bridge.call("plugins.setParam", location="channel", index=0, slot=-1, param=2, value=0.91)
    bridge.call("plugins.setParam", location="mixer", index=1, slot=0, param=2, value=0.12)

    ch0 = bridge.call("plugins.getParam", location="channel", index=0, slot=-1, param=2)
    ch1 = bridge.call("plugins.getParam", location="channel", index=1, slot=-1, param=2)
    mx1 = bridge.call("plugins.getParam", location="mixer", index=1, slot=0, param=2)
    assert ch0["value"] == pytest.approx(0.91)
    assert ch1["value"] == pytest.approx(0.50)
    assert mx1["value"] == pytest.approx(0.12)


def test_wr2_m1_agent_eval_facade_monkeypatch_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Patching agent_eval._run_scenario takes effect in run_offline_trajectories.
    seen_runs: list[str] = []

    def _fake_run(scenario: agent_eval.TrajectoryScenario, **_kw: Any) -> dict[str, Any]:
        seen_runs.append(scenario.id)
        return {
            "id": scenario.id, "category": scenario.category, "title": scenario.title,
            "passed": True, "turns": 1, "tool_calls": 1, "non_probe_calls": 1,
            "validation_errors": 0, "first_try_success_rate": 1.0, "schema_chars": 100,
            "prompt_chars": 50, "duration_ms": 1.0, "routers_used": [], "discovery_tools_used": [],
            "details": {}, "error": None,
        }

    with monkeypatch.context() as mp:
        mp.setattr(agent_eval, "_run_scenario", _fake_run)
        rep = agent_eval.run_offline_trajectories(["discovery.search_and_schema_grounding"])
        assert rep["ok"] is True and seen_runs == ["discovery.search_and_schema_grounding"]

    # 2. Patching agent_eval._http_post_json takes effect in live loops.
    http_urls: list[str] = []

    def _fake_post(url: str, _payload: dict[str, Any], _headers: dict[str, str], *, timeout_sec: float = 60.0) -> dict[str, Any]:
        http_urls.append(url)
        return {"id": "m", "stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}]}

    with monkeypatch.context() as mp:
        mp.setattr(agent_eval, "_http_post_json", _fake_post)
        agent_eval.run_live_llm_trajectories(
            "anthropic",
            scenario_ids=["discovery.search_and_schema_grounding"],
            api_key="k",
            max_turns=2,
        )
        assert http_urls == ["https://api.anthropic.com/v1/messages"]

    # 3. Patching agent_eval._run_anthropic_loop & InMemoryMockBridge takes effect in _run_scenario.
    called_loop: list[str] = []
    bridge_instances: list[Any] = []

    class _CustomMockBridge(agent_eval.InMemoryMockBridge):
        def __init__(self) -> None:
            super().__init__()
            bridge_instances.append(self)

    async def _fake_loop(ctx: agent_eval.TrajectoryContext, **_kw: Any) -> None:
        called_loop.append(ctx.scenario_id)

    with monkeypatch.context() as mp:
        mp.setattr(agent_eval, "InMemoryMockBridge", _CustomMockBridge)
        mp.setattr(agent_eval, "_run_anthropic_loop", _fake_loop)
        agent_eval.run_live_llm_trajectories(
            "anthropic",
            scenario_ids=["live_mock.transport_patterns_channels_workflow"],
            api_key="k",
            max_turns=1,
        )
        assert called_loop == ["live_mock.transport_patterns_channels_workflow"]
        assert len(bridge_instances) == 1
