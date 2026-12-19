"""Isolated offline runner, multi-provider live LLM loops, and Markdown scorecard formatter.

Supports deterministic offline trajectories and live Anthropic, OpenAI, and Gemini
tool-calling loops over pure stdlib `urllib.request`. Python 3.10+ compatible.
Never imports heavy audio deps eagerly and never prints to stdout.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

from .. import __version__
from ._mock_bridge import (
    _ISOLATED_ENV_KEYS,
    _PROVIDER_API_KEY_ENVS,
    COMPACT_ROUTER_NAMES,
    DEFAULT_PROVIDER_MODELS,
    DISCOVERY_TOOL_NAMES,
    _env,
    _patched,
)
from ._scenarios_core import TrajectoryContext, TrajectoryScenario, _extract_result_text

log = logging.getLogger(__name__)


def _pkg() -> Any:
    """Resolve the package façade dynamically so monkeypatching `agent_eval.*` works."""
    return sys.modules[__package__]


def _record_arg_error(ctx: TrajectoryContext, name: str, raw_args: Any, error: str) -> None:
    ctx.calls.append({
        "turn": ctx.turns,
        "tool": name,
        "arguments": {"_raw_arguments": raw_args},
        "is_error": True,
        "is_validation_error": True,
        "expected_error": False,
        "payload": {"error": error},
        "text": error,
        "content_types": ["text"],
        "duration_ms": 0.0,
        "response_chars": len(error),
    })


def _serialized_response_chars(call: dict[str, Any]) -> int:
    """Measure the unclipped serialized response character count for one tool call."""
    if call.get("is_error"):
        text = str(call.get("text") or "")
        encoded = text if text else json.dumps({"error": call.get("payload")}, default=str)
    else:
        payload = call.get("payload")
        if isinstance(payload, (dict, list)):
            encoded = json.dumps(payload, default=str)
        elif payload is not None:
            encoded = str(payload)
        else:
            encoded = str(call.get("text") or "")
    return len(encoded)


def _summarize_response_chars(samples: list[int]) -> tuple[float, int, int]:
    """Return `(mean_response_chars, p95_response_chars, max_response_chars)`."""
    if not samples:
        return 0.0, 0, 0
    ordered = sorted(int(v) for v in samples)
    mean_val = round(sum(ordered) / len(ordered), 1)
    p95_idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return mean_val, ordered[p95_idx], ordered[-1]


# ---------------------------------------------------------------------------
# Provider wire-format adapters (Anthropic, OpenAI, Gemini — stdlib urllib)
# ---------------------------------------------------------------------------


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            log.debug("Could not read HTTP error body from %s", url, exc_info=True)
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Request to {url} failed: {exc.reason}") from exc
    except TimeoutError as exc:
        raise RuntimeError(f"Request to {url} timed out after {timeout_sec:g}s: {exc}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON response from {url}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected non-object JSON response from {url}")
    return parsed


def _tool_to_dict(tool: Any) -> dict[str, Any]:
    if isinstance(tool, dict):
        return {
            "name": str(tool["name"]),
            "description": str(tool.get("description") or ""),
            "input_schema": dict(tool.get("input_schema") or tool.get("inputSchema") or {"type": "object", "properties": {}}),
        }
    return {
        "name": str(tool.name),
        "description": str(getattr(tool, "description", "") or ""),
        "input_schema": dict(getattr(tool, "input_schema", None) or {"type": "object", "properties": {}}),
    }


def _serialize_tool_output(payload: Any, text: str, is_error: bool) -> str:
    if is_error:
        encoded = text or json.dumps({"error": payload}, default=str)
    elif isinstance(payload, (dict, list)):
        encoded = json.dumps(payload, default=str)
    else:
        encoded = str(payload if payload is not None else text)
    if len(encoded) > 12_000:
        return encoded[:12_000] + "...[truncated]"
    return encoded


async def _run_anthropic_loop(
    ctx: TrajectoryContext,
    *,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_turns: int,
    timeout_sec: float,
    base_url: str | None,
) -> None:
    url = (base_url or "https://api.anthropic.com/v1/messages").rstrip("/")
    tool_defs = [
        {"name": d["name"], "description": d["description"], "input_schema": d["input_schema"]}
        for d in (_tool_to_dict(t) for t in ctx.tools)
    ]
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    for _ in range(max_turns):
        ctx.next_turn()
        req_body = {
            "model": model,
            "max_tokens": 2048,
            "system": system_prompt,
            "tools": tool_defs,
            "messages": messages,
        }
        ctx.prompt_chars += len(json.dumps(req_body))
        resp = _pkg()._http_post_json(url, req_body, headers, timeout_sec=timeout_sec)
        blocks = resp.get("content") or []
        messages.append({"role": "assistant", "content": blocks})
        tool_uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
        if not tool_uses:
            break
        results: list[dict[str, Any]] = []
        for tu in tool_uses:
            name = str(tu.get("name") or "")
            raw_input = tu.get("input")
            if raw_input is not None and not isinstance(raw_input, dict):
                err = f"Invalid arguments for tool {name!r}: expected JSON object, got {type(raw_input).__name__}"
                _record_arg_error(ctx, name, raw_input, err)
                results.append({
                    "type": "tool_result",
                    "tool_use_id": str(tu.get("id") or ""),
                    "content": json.dumps({"error": err}),
                    "is_error": True,
                })
                continue
            call_args = raw_input if isinstance(raw_input, dict) else {}
            res, payload = await ctx.call(name, call_args, new_turn=False)
            results.append({
                "type": "tool_result",
                "tool_use_id": str(tu.get("id") or ""),
                "content": _serialize_tool_output(payload, _extract_result_text(res), bool(res.is_error)),
                "is_error": bool(res.is_error),
            })
        messages.append({"role": "user", "content": results})


async def _run_openai_loop(
    ctx: TrajectoryContext,
    *,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_turns: int,
    timeout_sec: float,
    base_url: str | None,
) -> None:
    url = (base_url or "https://api.openai.com/v1/chat/completions").rstrip("/")
    tool_defs = [
        {
            "type": "function",
            "function": {
                "name": d["name"],
                "description": d["description"],
                "parameters": d["input_schema"],
            },
        }
        for d in (_tool_to_dict(t) for t in ctx.tools)
    ]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "content-type": "application/json",
    }
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    for _ in range(max_turns):
        ctx.next_turn()
        req_body = {
            "model": model,
            "tools": tool_defs,
            "messages": messages,
        }
        ctx.prompt_chars += len(json.dumps(req_body))
        resp = _pkg()._http_post_json(url, req_body, headers, timeout_sec=timeout_sec)
        choices = resp.get("choices") or []
        if not choices:
            break
        msg = choices[0].get("message") or {}
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            break
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            parse_error: str | None = None
            parsed_args: Any = None
            if isinstance(raw_args, str):
                if raw_args.strip():
                    try:
                        parsed_args = json.loads(raw_args)
                    except ValueError as exc:
                        parse_error = f"Invalid JSON arguments for tool {name!r}: {exc}"
                else:
                    parsed_args = {}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            elif raw_args is None:
                parsed_args = {}
            else:
                parse_error = (
                    f"Invalid arguments for tool {name!r}: expected JSON object, got {type(raw_args).__name__}"
                )

            if parse_error is None and not isinstance(parsed_args, dict):
                parse_error = (
                    f"Invalid JSON arguments for tool {name!r}: expected JSON object, got {type(parsed_args).__name__}"
                )

            if parse_error is not None:
                _record_arg_error(ctx, name, raw_args, parse_error)
                messages.append({
                    "role": "tool",
                    "tool_call_id": str(tc.get("id") or ""),
                    "content": json.dumps({"error": parse_error}),
                })
                continue

            res, payload = await ctx.call(name, parsed_args, new_turn=False)
            messages.append({
                "role": "tool",
                "tool_call_id": str(tc.get("id") or ""),
                "content": _serialize_tool_output(payload, _extract_result_text(res), bool(res.is_error)),
            })


async def _run_gemini_loop(
    ctx: TrajectoryContext,
    *,
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    max_turns: int,
    timeout_sec: float,
    base_url: str | None,
) -> None:
    url = (base_url or f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent").rstrip("/")
    fn_decls = [
        {
            "name": d["name"],
            "description": d["description"],
            "parametersJsonSchema": d["input_schema"],
        }
        for d in (_tool_to_dict(t) for t in ctx.tools)
    ]
    headers = {
        "x-goog-api-key": api_key,
        "content-type": "application/json",
    }
    contents: list[dict[str, Any]] = [
        {"role": "user", "parts": [{"text": user_prompt}]},
    ]
    for _ in range(max_turns):
        ctx.next_turn()
        req_body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "tools": [{"functionDeclarations": fn_decls}],
            "contents": contents,
        }
        ctx.prompt_chars += len(json.dumps(req_body))
        resp = _pkg()._http_post_json(url, req_body, headers, timeout_sec=timeout_sec)
        candidates = resp.get("candidates") or []
        if not candidates:
            break
        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        contents.append({"role": "model", "parts": parts})
        fn_calls = [p["functionCall"] for p in parts if isinstance(p, dict) and isinstance(p.get("functionCall"), dict)]
        if not fn_calls:
            break
        response_parts: list[dict[str, Any]] = []
        for fc in fn_calls:
            name = str(fc.get("name") or "")
            fc_id = fc.get("id")
            raw_args = fc.get("args")
            if raw_args is not None and not isinstance(raw_args, dict):
                err = f"Invalid arguments for tool {name!r}: expected JSON object, got {type(raw_args).__name__}"
                _record_arg_error(ctx, name, raw_args, err)
                fn_resp: dict[str, Any] = {
                    "name": name,
                    "response": {"is_error": True, "result": json.dumps({"error": err})},
                }
                if fc_id:
                    fn_resp["id"] = fc_id
                response_parts.append({"functionResponse": fn_resp})
                continue
            call_args = raw_args if isinstance(raw_args, dict) else {}
            res, payload = await ctx.call(name, call_args, new_turn=False)
            fn_resp = {
                "name": name,
                "response": {
                    "is_error": bool(res.is_error),
                    "result": _serialize_tool_output(payload, _extract_result_text(res), bool(res.is_error)),
                },
            }
            if fc_id:
                fn_resp["id"] = fc_id
            response_parts.append({"functionResponse": fn_resp})
        contents.append({"role": "user", "parts": response_parts})


# ---------------------------------------------------------------------------
# Core isolated scenario runner & scorecard aggregation
# ---------------------------------------------------------------------------


def _select_scenarios(scenario_ids: list[str] | None) -> list[TrajectoryScenario]:
    pkg = _pkg()
    scenarios = pkg.TRAJECTORY_SCENARIOS
    by_id = pkg.SCENARIO_BY_ID
    if not scenario_ids:
        return list(scenarios)
    unknown = sorted(set(scenario_ids) - set(by_id))
    if unknown:
        raise ValueError(f"Unknown scenario id(s): {unknown}. Available: {[s.id for s in scenarios]}")
    wanted = set(scenario_ids)
    matched = [s for s in scenarios if s.id in wanted]
    if len(matched) < len(wanted):
        seen = {s.id for s in matched}
        matched.extend(by_id[sid] for sid in scenario_ids if sid not in seen and sid in by_id)
    return matched


def _compute_call_metrics(calls: list[dict[str, Any]]) -> tuple[int, int, int, float]:
    """Return `(tool_calls, non_probe_calls, validation_errors, first_try_success_rate)`."""
    total_calls = len(calls)
    val_errors = sum(1 for c in calls if c["is_validation_error"])
    non_probe = [c for c in calls if not c["expected_error"]]
    if not non_probe:
        return total_calls, 0, val_errors, 1.0
    ok_non_probe = sum(1 for c in non_probe if not c["is_error"])
    rate = round(ok_non_probe / len(non_probe), 4)
    return total_calls, len(non_probe), val_errors, rate


def _run_scenario(
    scenario: TrajectoryScenario,
    *,
    mode: Literal["offline", "live_llm"],
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_turns: int = 10,
    timeout_sec: float = 60.0,
    base_url: str | None = None,
) -> dict[str, Any]:
    import anyio
    from mcp.client import Client

    from .. import (
        factory_patches,
        flp_transaction,
        job_manager,
        project_sync,
        server as server_mod,
        session_console,
        variations,
    )
    from ..tools import project as project_tools

    start = time.perf_counter()
    passed = False
    error: str | None = None
    details: dict[str, Any] = {}
    ctx: TrajectoryContext | None = None

    with tempfile.TemporaryDirectory(prefix="flmcp_eval_", ignore_cleanup_errors=True) as raw_tmp:
        tmp = Path(raw_tmp).resolve()
        isolation: dict[str, str | None] = {k: None for k in _ISOLATED_ENV_KEYS}
        isolation.update({
            "FLMCP_BRIDGE_DIR": str(tmp / "_bridge"),
            "FLMCP_PLUGIN_MAP_CACHE": str(tmp / "_plugin_maps.json"),
            "FLMCP_PATCH_STORE_DIR": str(tmp / "_patches"),
            "FLMCP_PATCH_MINE_DB": str(tmp / "_patch_mine.sqlite3"),
            "FLMCP_CHECKPOINT_DIR": str(tmp / "_checkpoints"),
            "FLMCP_SAMPLE_INDEX_DB": str(tmp / "_samples.sqlite3"),
            "FLMCP_MAC_REG_XML": str(tmp / "_reg.xml"),
            "FLMCP_USER_DATA_DIR": str(tmp / "_user_data"),
            "FLMCP_PROFILE_PATH": str(tmp / "_profile.json"),
            "FLMCP_STATE_DIR": str(tmp / "_state"),
            "FLMCP_PERSIST_STATE": "0",
            "FLMCP_JOURNAL_PERSIST": "0",
            "FLMCP_TOOLSETS": "compact",
            "FLMCP_DISABLE_TOOLS": None,
            "FLMCP_ALLOWED_DIRS": str(tmp),
        })
        if scenario.env_overrides is not None:
            isolation.update(scenario.env_overrides(tmp))

        prev_tx_mgr = project_tools._TX_MANAGER
        with variations._STORE_LOCK:
            prev_takes_store = variations._STORE
        with job_manager._default_lock:
            prev_job_mgr = job_manager._default
        with project_sync._default_lock:
            prev_sync_tracker = project_sync._default
        with session_console._TELEMETRY_LOCK:
            prev_telemetry = copy.deepcopy(session_console._TELEMETRY)
            prev_sync_state = copy.deepcopy(session_console._SYNC_STATE)
        with server_mod._DURABLE_STATE_LOCK:
            prev_durable_cfg = server_mod._DURABLE_STATE_CONFIG

        ctx = TrajectoryContext(scenario_id=scenario.id, tmp=tmp)

        with _env(**isolation):
            try:
                project_tools._TX_MANAGER = flp_transaction.default_manager(persist_pending=False)
                with variations._STORE_LOCK:
                    variations._STORE = variations.TakesStore(persist=False)
                with job_manager._default_lock:
                    job_manager._default = job_manager.BackgroundJobManager(max_workers=2, persist=False)
                with project_sync._default_lock:
                    project_sync._default = None
                with server_mod._DURABLE_STATE_LOCK:
                    server_mod._DURABLE_STATE_CONFIG = (False, None)
                session_console.clear_telemetry()

                pkg = _pkg()
                with contextlib.ExitStack() as stack:
                    stack.enter_context(_patched(project_tools, "_fl_closed", lambda: True))
                    if scenario.use_mock_bridge:
                        ctx.mock_bridge = pkg.InMemoryMockBridge()
                        pkg._patch_mock_bridge(stack, ctx.mock_bridge)
                    if scenario.setup is not None:
                        scenario.setup(ctx)
                    if scenario.extra_patches is not None:
                        scenario.extra_patches(ctx, stack)

                    async def _execute() -> None:
                        app = server_mod.build_app()
                        async with Client(app) as client:
                            ctx.client = client
                            tools = (await client.list_tools()).tools
                            ctx.tools = list(tools)
                            ctx.schema_chars = len(
                                json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools])
                            )
                            user_prompt = scenario.prompt(ctx)
                            if mode == "offline":
                                ctx.prompt_chars = len(user_prompt) + ctx.schema_chars
                                await scenario.offline_script(ctx)
                            else:
                                sys_prompt = (
                                    "You are an expert FL Studio producer controlling fLMCP in compact mode. "
                                    "Use the 15 provided MCP tools accurately to fulfill the user's request.\n\n"
                                    + str(getattr(app, "instructions", "") or "")
                                )
                                assert provider is not None and model is not None and api_key is not None
                                loop_fn = {
                                    "anthropic": pkg._run_anthropic_loop,
                                    "openai": pkg._run_openai_loop,
                                    "gemini": pkg._run_gemini_loop,
                                }.get(provider)
                                if loop_fn is None:
                                    raise ValueError(f"Unsupported provider: {provider!r}")
                                await loop_fn(
                                    ctx, model=model, api_key=api_key, system_prompt=sys_prompt,
                                    user_prompt=user_prompt, max_turns=max_turns,
                                    timeout_sec=timeout_sec, base_url=base_url,
                                )

                    anyio.run(_execute)
                    details = scenario.verify(ctx) or {}
                    passed = True
            except Exception as exc:  # noqa: BLE001 - every failure becomes a structured scorecard row
                error = f"{type(exc).__name__}: {exc}"
                log.debug("Trajectory %s failed", scenario.id, exc_info=True)
            finally:
                try:
                    factory_patches.clear_cache()
                    with job_manager._default_lock:
                        cur_job_mgr = job_manager._default
                    if cur_job_mgr is not prev_job_mgr and cur_job_mgr is not None:
                        with cur_job_mgr._lock:
                            cur_job_mgr._persist = False
                        try:
                            cur_job_mgr.shutdown(wait=True)
                        except Exception:
                            log.debug("BackgroundJobManager shutdown error", exc_info=True)
                finally:
                    try:
                        with project_sync._default_lock:
                            cur_sync_tracker = project_sync._default
                            if cur_sync_tracker is not prev_sync_tracker and cur_sync_tracker is not None:
                                with cur_sync_tracker._lock:
                                    cur_sync_tracker._persist = False
                            project_sync._default = prev_sync_tracker
                    finally:
                        try:
                            with session_console._TELEMETRY_LOCK:
                                session_console._TELEMETRY.clear()
                                session_console._TELEMETRY.update(copy.deepcopy(prev_telemetry))
                                session_console._SYNC_STATE = copy.deepcopy(prev_sync_state)
                        finally:
                            with job_manager._default_lock:
                                job_manager._default = prev_job_mgr
                            with variations._STORE_LOCK:
                                variations._STORE = prev_takes_store
                            project_tools._TX_MANAGER = prev_tx_mgr
                            with server_mod._DURABLE_STATE_LOCK:
                                server_mod._DURABLE_STATE_CONFIG = prev_durable_cfg

    duration_ms = round((time.perf_counter() - start) * 1000.0, 1)
    calls = ctx.calls if ctx is not None else []
    tool_calls, non_probe_calls, val_errors, first_try = _compute_call_metrics(calls)
    call_response_chars: list[int] = []
    for call_row in calls:
        n_chars = _serialized_response_chars(call_row)
        call_row["response_chars"] = n_chars
        call_response_chars.append(n_chars)
    mean_resp_chars, p95_resp_chars, max_resp_chars = _summarize_response_chars(call_response_chars)
    routers_used = sorted({c["tool"] for c in calls if c["tool"] in COMPACT_ROUTER_NAMES})
    discovery_used = sorted({c["tool"] for c in calls if c["tool"] in DISCOVERY_TOOL_NAMES})
    return {
        "id": scenario.id,
        "category": scenario.category,
        "title": scenario.title,
        "passed": passed,
        "turns": ctx.turns if ctx is not None else 0,
        "tool_calls": tool_calls,
        "non_probe_calls": non_probe_calls,
        "validation_errors": val_errors,
        "first_try_success_rate": first_try,
        "schema_chars": ctx.schema_chars if ctx is not None else 0,
        "prompt_chars": ctx.prompt_chars if ctx is not None else 0,
        "call_response_chars": call_response_chars,
        "mean_response_chars": mean_resp_chars,
        "p95_response_chars": p95_resp_chars,
        "max_response_chars": max_resp_chars,
        "duration_ms": duration_ms,
        "routers_used": routers_used,
        "discovery_tools_used": discovery_used,
        "details": details,
        "error": error,
    }


def _aggregate_report(
    rows: list[dict[str, Any]],
    *,
    mode: Literal["offline", "live_llm"],
    provider: str | None,
    model: str | None,
    total_duration_ms: float,
) -> dict[str, Any]:
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    failed = total - passed
    total_calls = sum(int(r["tool_calls"]) for r in rows)
    total_val_errs = sum(int(r["validation_errors"]) for r in rows)
    total_non_probe = sum(int(r["non_probe_calls"]) for r in rows)
    weighted_ok = sum(float(r["first_try_success_rate"]) * int(r["non_probe_calls"]) for r in rows)
    first_try_overall = round(weighted_ok / total_non_probe, 4) if total_non_probe > 0 else 1.0
    avg_turns = round(sum(int(r["turns"]) for r in rows) / total, 2) if total > 0 else 0.0
    total_prompt_chars = sum(int(r["prompt_chars"]) for r in rows)
    schema_chars = max((int(r["schema_chars"]) for r in rows), default=0)
    all_resp_chars: list[int] = []
    for row in rows:
        per_call = row.get("call_response_chars")
        if isinstance(per_call, list) and per_call:
            all_resp_chars.extend(int(v) for v in per_call)
    mean_resp_chars, p95_resp_chars, max_resp_chars = _summarize_response_chars(all_resp_chars)
    routers_covered = sorted({rt for r in rows for rt in r["routers_used"]})
    discovery_covered = sorted({dt for r in rows for dt in r["discovery_tools_used"]})
    return {
        "ok": total > 0 and passed == total,
        "mode": mode,
        "provider": provider,
        "model": model,
        "version": __version__,
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "pass_rate_pct": round(100.0 * passed / total, 1) if total else 0.0,
        "first_try_success_rate": first_try_overall,
        "first_try_tool_accuracy": first_try_overall,
        "avg_turns": avg_turns,
        "total_tool_calls": total_calls,
        "total_validation_errors": total_val_errs,
        "total_prompt_chars": total_prompt_chars,
        "schema_chars": schema_chars,
        "mean_response_chars": mean_resp_chars,
        "p95_response_chars": p95_resp_chars,
        "max_response_chars": max_resp_chars,
        "total_duration_ms": round(total_duration_ms, 1),
        "routers_covered": routers_covered,
        "discovery_tools_covered": discovery_covered,
        "per_scenario": rows,
    }


def run_offline_trajectories(scenario_ids: list[str] | None = None) -> dict[str, Any]:
    """Run deterministic offline producer trajectories through real compact MCP tools."""
    pkg = _pkg()
    selected = pkg._select_scenarios(scenario_ids)
    t0 = time.perf_counter()
    rows = [pkg._run_scenario(s, mode="offline") for s in selected]
    return pkg._aggregate_report(
        rows,
        mode="offline",
        provider=None,
        model=None,
        total_duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


def run_live_llm_trajectories(
    provider: Literal["anthropic", "openai", "gemini"],
    model: str | None = None,
    *,
    scenario_ids: list[str] | None = None,
    api_key: str | None = None,
    max_turns: int = 10,
    timeout_sec: float = 60.0,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Run real LLM multi-turn tool-use trajectories against the real compact MCP server."""
    prov = str(provider).strip().lower()
    if prov not in DEFAULT_PROVIDER_MODELS:
        raise ValueError(f"Unsupported provider {provider!r}; choose from {sorted(DEFAULT_PROVIDER_MODELS)}")
    if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
        raise ValueError("max_turns must be an integer >= 1")
    if (
        isinstance(timeout_sec, bool)
        or not isinstance(timeout_sec, (int, float))
        or not math.isfinite(timeout_sec)
        or timeout_sec <= 0
    ):
        raise ValueError("timeout_sec must be a positive finite number")
    resolved_model = (model or DEFAULT_PROVIDER_MODELS[prov]).strip()
    resolved_key = api_key
    if not resolved_key:
        for env_name in _PROVIDER_API_KEY_ENVS[prov]:
            val = os.environ.get(env_name, "").strip()
            if val:
                resolved_key = val
                break
    if not resolved_key:
        envs = " or ".join(_PROVIDER_API_KEY_ENVS[prov])
        raise ValueError(f"API key required for provider {prov!r}: pass api_key=... or set {envs}")

    pkg = _pkg()
    selected = pkg._select_scenarios(scenario_ids)
    t0 = time.perf_counter()
    rows = [
        pkg._run_scenario(
            s,
            mode="live_llm",
            provider=prov,
            model=resolved_model,
            api_key=resolved_key,
            max_turns=max_turns,
            timeout_sec=timeout_sec,
            base_url=base_url,
        )
        for s in selected
    ]
    return pkg._aggregate_report(
        rows,
        mode="live_llm",
        provider=prov,
        model=resolved_model,
        total_duration_ms=(time.perf_counter() - t0) * 1000.0,
    )


def format_eval_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown scorecard table for an agent trajectory eval report."""
    mode = report.get("mode", "offline")
    if mode == "live_llm":
        header = f"## fLMCP Agent Trajectory Eval — {report.get('provider')}/{report.get('model')} (v{report.get('version', '?')})"
    else:
        header = f"## fLMCP Agent Trajectory Eval — Offline Compact Mode (v{report.get('version', '?')})"
    mean_resp = float(report.get("mean_response_chars") or 0.0)
    p95_resp = int(report.get("p95_response_chars") or 0)
    max_resp = int(report.get("max_response_chars") or 0)
    lines = [
        header,
        "",
        f"**{report['passed']}/{report['total']} trajectories passed ({report['pass_rate_pct']:.1f}%)** | "
        f"1st-try accuracy: **{report['first_try_tool_accuracy'] * 100:.1f}%** | "
        f"Avg turns: **{report['avg_turns']:.2f}** | "
        f"Compact schema: **{report['schema_chars']:,} chars** | "
        f"Response chars (mean/p95/max): **{mean_resp:,.1f} / {p95_resp:,} / {max_resp:,}** | "
        f"Routers: **{len(report.get('routers_covered') or [])}/11** | "
        f"Discovery: **{len(report.get('discovery_tools_covered') or [])}/4** | "
        f"Time: **{report['total_duration_ms'] / 1000.0:.2f} s**",
        "",
        "| Scenario | Status | Turns | Calls | 1st-Try | Val Err | Max Resp | Routers | Time |",
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for row in report.get("per_scenario") or []:
        mark = "PASS" if row["passed"] else "FAIL"
        routers = ", ".join(row.get("routers_used") or row.get("discovery_tools_used") or ["-"])
        row_max_resp = int(row.get("max_response_chars") or 0)
        lines.append(
            f"| `{row['id']}` | {mark} | {row['turns']} | {row['tool_calls']} | "
            f"{row['first_try_success_rate'] * 100:.0f}% | {row['validation_errors']} | "
            f"{row_max_resp:,} | {routers} | {row['duration_ms']:.0f} ms |"
        )
    failures = [r for r in (report.get("per_scenario") or []) if not r["passed"]]
    if failures:
        lines += ["", "### Failures", ""]
        for row in failures:
            err = str(row.get("error") or "").replace("\n", " ")
            lines.append(f"- `{row['id']}`: {err}")
    return "\n".join(lines) + "\n"


def strict_exit_code(report: dict[str, Any]) -> int:
    """Exit code for `--strict`: 0 only when at least one scenario ran and 100% passed."""
    return 0 if report.get("total", 0) > 0 and report.get("failed", 0) == 0 else 1
