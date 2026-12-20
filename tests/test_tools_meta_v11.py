"""v1.1 meta tools: fl_ping capabilities, fl_setup, background jobs, takes, console state and rollback elicitation."""

from __future__ import annotations

import threading
from typing import Any

import pytest
from anyio import run
from mcp import types
from mcp.client import Client

from fl_studio_mcp import action_journal, job_manager, session_console, setup_service, variations
from fl_studio_mcp.server import (
    OFFLINE_NON_BLOCKING_TOOLS,
    _is_non_blocking_tool_call,
    build_app,
)
from fl_studio_mcp.tools import meta as meta_tools, mixer as mixer_tools

NEW_TOOLS = ("fl_setup", "fl_job_list", "fl_job_status", "fl_job_cancel", "fl_job_result",
             "fl_take_list", "fl_take_keep", "fl_take_discard")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))
    store = variations.TakesStore()
    monkeypatch.setattr(variations, "get_takes_store", lambda: store)
    mgr = job_manager.BackgroundJobManager(max_workers=2)
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: mgr)
    session_console.clear_telemetry()
    yield
    mgr.shutdown(wait=False)
    session_console.clear_telemetry()


class Offline:
    def is_connected(self) -> bool:
        return False

    def call(self, *a: Any, **k: Any) -> Any:
        raise ConnectionError("offline")

    def ping(self) -> Any:
        raise ConnectionError("offline")


class Recorder:
    """A bridge that answers every call and records it."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def is_connected(self) -> bool:
        return True

    def call(self, action: str, **params: Any) -> Any:
        self.calls.append((action, params))
        if action == "patterns.list":
            return {
                "ok": True,
                "patterns": [
                    {"index": 5, "name": "bass_v1"},
                    {"index": 6, "name": "bass_v2"},
                    {"index": 7, "name": "bass_v3"},
                ],
            }
        return {"ok": True}

    def ping(self) -> dict[str, Any]:
        return {"bridge_version": "0.0.1", "fl_version": "26.1"}


def _elicit(action: str, *, confirmed: bool = True, log: list | None = None):
    async def callback(context: Any, params: types.ElicitRequestParams) -> types.ElicitResult:
        if log is not None:
            log.append(params.message)
        content = {"confirmed": confirmed} if action == "accept" else None
        return types.ElicitResult(action=action, content=content)
    return callback


# --------------------------------------------------------------------------- #
# Console wiring
# --------------------------------------------------------------------------- #

def test_console_tool_names_include_v2_buttons():
    flat = meta_tools.console_tool_names(False)
    assert flat["take_keep"] == "fl_take_keep"
    assert flat["take_discard"] == "fl_take_discard"
    assert flat["job_cancel"] == "fl_job_cancel"
    assert flat["checkpoint_rollback"] == "fl_rollback"
    compact = meta_tools.console_tool_names(True)
    actions = meta_tools.console_tool_actions(True)
    for kind in ("take_keep", "take_discard", "job_cancel"):
        assert compact[kind] == "fl_project"
        assert actions[kind] == kind
    assert compact["diff"] == "fl_flp" and actions["diff"] == "version_diff"
    assert compact["rollback"] == "fl_flp" and actions["rollback"] == "version_rollback"
    assert set(compact) == set(actions) == set(flat)
    assert meta_tools.console_tool_actions(False) == {}
    # The console's built-in defaults agree with the flat names.
    for kind, name in session_console.V2_DEFAULT_TOOLS.items():
        assert flat[kind] == name


def test_compact_router_exposes_new_meta_actions(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise():
        async with Client(build_app()) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            assert not set(NEW_TOOLS) & names
            help_ = (await client.call_tool("fl_project", {"action": "help"})).structured_content
            routed = {a["action"]: a["tool"] for a in help_["actions"]}
            flp_help = (await client.call_tool("fl_flp", {"action": "help"})).structured_content
            flp_routed = {a["action"]: a["tool"] for a in flp_help["actions"]}
            for kind, action in meta_tools.console_tool_actions(True).items():
                router = meta_tools.console_tool_names(True)[kind]
                if router == "fl_project":
                    assert action in routed, action
                elif router == "fl_flp":
                    assert action in flp_routed, action
            for action in ("setup", "job_list", "job_status", "job_cancel", "job_result",
                           "take_list", "take_keep", "take_discard"):
                assert routed[action] == f"fl_{action}"
            listed = (await client.call_tool(
                "fl_project", {"action": "job_list", "args": {}})).structured_content
            assert listed == {"ok": True, "count": 0, "active_count": 0, "jobs": []}

    run(exercise)


def test_new_tools_annotations_and_schema_quality():
    async def exercise():
        async with Client(build_app()) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            for name in NEW_TOOLS:
                tool = tools[name]
                assert tool.title and len(tool.description or "") >= 120
                assert "\n        " not in tool.description
                props = (tool.input_schema or {}).get("properties") or {}
                assert "ctx" not in props
                for pname, pspec in props.items():
                    assert pspec.get("description", "").strip(), f"{name}.{pname}"
                assert tool.annotations.open_world_hint is False
            for name in ("fl_job_list", "fl_job_status", "fl_job_result", "fl_take_list"):
                assert tools[name].annotations.read_only_hint is True
            for name in ("fl_take_keep", "fl_take_discard"):
                assert tools[name].annotations.destructive_hint is True
            assert tools["fl_setup"].annotations.read_only_hint is False
            assert "ctx" not in (tools["fl_rollback"].input_schema or {}).get("properties", {})
            assert tools["fl_setup"].input_schema["properties"]["action"]["enum"] == [
                "check", "fix", "install_bridge", "update_bridge", "self_test"]

    run(exercise)


# --------------------------------------------------------------------------- #
# fl_ping
# --------------------------------------------------------------------------- #

def test_fl_ping_adds_capabilities_and_keeps_old_keys(monkeypatch):
    seen: list[Any] = []

    def report(*, bridge_info=None):
        seen.append(bridge_info)
        return {"server_version": "x", "bridge_version": (bridge_info or {}).get("bridge_version")}

    monkeypatch.setattr(meta_tools, "get_client", Recorder)
    monkeypatch.setattr(setup_service, "capability_report", report)

    async def exercise():
        async with Client(build_app()) as client:
            ping = (await client.call_tool("fl_ping")).structured_content
            assert {"midi_bridge", "piano_roll", "available_capabilities", "capabilities"} <= set(ping)
            assert ping["midi_bridge"]["online"] is True
            assert ping["capabilities"]["bridge_version"] == "0.0.1"

    run(exercise)
    assert seen and seen[0]["online"] is True


def test_fl_ping_survives_capability_failure(monkeypatch):
    def boom(**_k):
        raise RuntimeError("probe exploded")

    monkeypatch.setattr(meta_tools, "get_client", Offline)
    monkeypatch.setattr(setup_service, "capability_report", boom)

    async def exercise():
        async with Client(build_app()) as client:
            res = await client.call_tool("fl_ping")
            assert not res.is_error
            ping = res.structured_content
            assert ping["midi_bridge"]["online"] is False
            assert ping["capabilities"] == {"ok": False, "error": "RuntimeError: probe exploded"}

    run(exercise)


# --------------------------------------------------------------------------- #
# fl_setup
# --------------------------------------------------------------------------- #

@pytest.fixture
def setup_calls(monkeypatch):
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake(name):
        def fn(**kw):
            calls.append((name, kw))
            return {"ok": True, "action": name, **kw}
        return fn

    monkeypatch.setattr(setup_service, "setup_check", fake("check"))
    monkeypatch.setattr(setup_service, "setup_fix", fake("fix"))
    monkeypatch.setattr(setup_service, "setup_install_bridge", fake("install_bridge"))
    monkeypatch.setattr(setup_service, "setup_update_bridge", fake("update_bridge"))
    monkeypatch.setattr(setup_service, "setup_self_test", fake("self_test"))
    return calls


def test_fl_setup_dispatch_without_elicitation(setup_calls):
    async def exercise():
        async with Client(build_app()) as client:
            assert (await client.call_tool("fl_setup", {})).structured_content["action"] == "check"
            fixed = (await client.call_tool("fl_setup", {"action": "fix", "dry_run": True})).structured_content
            assert fixed == {"ok": True, "action": "fix", "dry_run": True}
            fixed_patches = (await client.call_tool(
                "fl_setup", {"action": "fix", "dry_run": False, "index_factory_patches": True},
            )).structured_content
            assert fixed_patches == {"ok": True, "action": "fix", "dry_run": False, "index_factory_patches": True}
            # A client without elicitation still runs the action (fallback_approve).
            inst = (await client.call_tool(
                "fl_setup", {"action": "install_bridge", "force_while_running": True})).structured_content
            assert inst["action"] == "install_bridge" and "confirmation" not in inst
            await client.call_tool("fl_setup", {"action": "update_bridge"})
            tested = (await client.call_tool(
                "fl_setup", {"action": "self_test", "test_piano_roll": True},
            )).structured_content
            assert tested == {"ok": True, "action": "self_test", "test_piano_roll": True}
            bad = await client.call_tool("fl_setup", {"action": "nuke"})
            assert bad.is_error

    run(exercise)
    assert setup_calls == [
        ("check", {}),
        ("fix", {"dry_run": True}),
        ("fix", {"dry_run": False, "index_factory_patches": True}),
        ("install_bridge", {"dry_run": False, "force_while_running": True}),
        ("update_bridge", {"dry_run": False}),
        ("self_test", {"test_piano_roll": True}),
    ]


def test_fl_setup_elicitation_accept_and_decline(setup_calls):
    prompts: list[str] = []

    async def exercise():
        async with Client(build_app(), mode="legacy", elicitation_callback=_elicit("decline", log=prompts)) as client:
            declined = (await client.call_tool("fl_setup", {"action": "fix"})).structured_content
            assert declined["ok"] is False and declined["cancelled"] is True
            assert declined["confirmation"] == "decline"
            # dry runs, checks and live self_test never ask
            await client.call_tool("fl_setup", {"action": "fix", "dry_run": True})
            await client.call_tool("fl_setup", {"action": "check"})
            await client.call_tool("fl_setup", {"action": "self_test"})
        async with Client(build_app(), mode="legacy", elicitation_callback=_elicit("accept", log=prompts)) as client:
            done = (await client.call_tool("fl_setup", {"action": "update_bridge"})).structured_content
            assert done["action"] == "update_bridge" and done["confirmation"] == "elicited"
        async with Client(build_app(), mode="legacy", elicitation_callback=_elicit("accept", confirmed=False)) as client:
            unticked = (await client.call_tool("fl_setup", {"action": "fix"})).structured_content
            assert unticked["cancelled"] is True and unticked["confirmation"] == "unconfirmed"

    run(exercise)
    assert [name for name, _ in setup_calls] == ["fix", "check", "self_test", "update_bridge"]
    assert len(prompts) == 2 and "Repair" in prompts[0] and "Update" in prompts[1]


# --------------------------------------------------------------------------- #
# Background jobs
# --------------------------------------------------------------------------- #

def test_job_tools_list_status_result_cancel():
    mgr = job_manager.get_job_manager()
    release = threading.Event()

    def quick(job_ctx):
        return {"answer": 42}

    def slow(job_ctx):
        release.wait(5)
        job_ctx.check_cancelled() if hasattr(job_ctx, "check_cancelled") else None
        return {"slow": True}

    done_id = mgr.submit("analysis", quick, label="quick")["job_id"]
    mgr.result(done_id, 5)
    slow_id = mgr.submit("render", slow, label="slow")["job_id"]

    async def exercise():
        async with Client(build_app()) as client:
            listed = (await client.call_tool("fl_job_list", {})).structured_content
            assert listed["count"] == 2 and listed["active_count"] == 1
            assert [j["job_id"] for j in listed["jobs"]] == [slow_id, done_id]
            assert all("result" not in j for j in listed["jobs"])
            active = (await client.call_tool(
                "fl_job_list", {"include_finished": False})).structured_content
            assert [j["job_id"] for j in active["jobs"]] == [slow_id]

            status = (await client.call_tool("fl_job_status", {"job_id": done_id})).structured_content
            assert status["job"]["status"] == "completed" and status["job"]["result"] == {"answer": 42}
            waited = (await client.call_tool(
                "fl_job_result", {"job_id": slow_id, "wait_sec": 0.05})).structured_content
            assert waited["done"] is False

            cancelled = (await client.call_tool("fl_job_cancel", {"job_id": slow_id})).structured_content
            assert cancelled["ok"] is True and cancelled["job"]["cancel_requested"] is True
            assert {j["job_id"] for j in cancelled["jobs"]} == {slow_id, done_id}
            again = (await client.call_tool("fl_job_cancel", {"job_id": done_id})).structured_content
            assert again["ok"] is False and "already" in again["reason"]

            missing = await client.call_tool("fl_job_status", {"job_id": "nope"})
            assert missing.is_error

    try:
        run(exercise)
    finally:
        release.set()


def test_job_result_waits_off_the_event_loop():
    mgr = job_manager.get_job_manager()
    release = threading.Event()
    job_id = mgr.submit("render", lambda job_ctx: (release.wait(5), {"ok": 1})[1])["job_id"]

    async def exercise():
        from anyio import create_task_group, sleep

        async with Client(build_app()) as client:
            out: dict[str, Any] = {}

            async def waiter():
                out["res"] = (await client.call_tool(
                    "fl_job_result", {"job_id": job_id, "wait_sec": 5})).structured_content

            async with create_task_group() as tg:
                tg.start_soon(waiter)
                await sleep(0.05)
                # The loop stays free while fl_job_result waits.
                listed = (await client.call_tool("fl_job_list", {})).structured_content
                assert listed["active_count"] == 1
                release.set()
            assert out["res"]["done"] is True and out["res"]["job"]["result"] == {"ok": 1}

    try:
        run(exercise)
    finally:
        release.set()


# --------------------------------------------------------------------------- #
# Takes
# --------------------------------------------------------------------------- #

def _compose_batch() -> list[str]:
    batch = variations.get_takes_store().register_batch(kind="compose", label="bass", takes=[
        {"label": "bass_v1", "pattern_index": 5, "owned_pattern": True},
        {"label": "bass_v2", "pattern_index": 6, "owned_pattern": True},
        {"label": "bass_v3", "pattern_index": 7, "owned_pattern": True},
    ])
    return [t["take_id"] for t in batch["takes"]]


def test_take_list_keep_discard_flow(monkeypatch, tmp_path):
    bridge = Recorder()
    monkeypatch.setattr(meta_tools, "get_client", lambda: bridge)
    ids = _compose_batch()
    extra = _compose_batch()
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"")

    async def exercise():
        async with Client(build_app()) as client:
            listed = (await client.call_tool("fl_take_list", {})).structured_content
            assert listed["count"] == 6
            only = (await client.call_tool("fl_take_list", {"batch_id": ids[0].rsplit("-", 1)[0]})).structured_content
            assert [t["take_id"] for t in only["takes"]] == ids

            discarded = (await client.call_tool("fl_take_discard", {"take_id": extra[0]})).structured_content
            assert discarded["ok"] is True and discarded["fl_applied"] is True
            assert discarded["cleared_pattern"] == 5
            assert {t["take_id"]: t["status"] for t in discarded["takes"]}[extra[0]] == "discarded"

            kept = (await client.call_tool(
                "fl_take_keep", {"take_id": ids[1], "flp_path": str(flp)})).structured_content
            assert kept["ok"] is True and kept["fl_applied"] is True
            assert sorted(kept["discarded"]) == [ids[0], ids[2]]
            statuses = {t["take_id"]: t["status"] for t in kept["takes"]}
            assert statuses[ids[1]] == "kept" and statuses[ids[0]] == "discarded"

            resolved = (await client.call_tool(
                "fl_take_list", {"include_resolved": True})).structured_content
            assert resolved["count"] == 6
            pending = (await client.call_tool("fl_take_list", {})).structured_content
            assert sorted(t["take_id"] for t in pending["takes"]) == sorted(extra[1:])

            bad = await client.call_tool("fl_take_discard", {"take_id": ids[1]})
            assert bad.is_error and "kept take" in bad.content[0].text
            unknown = await client.call_tool("fl_take_keep", {"take_id": "zzz-1"})
            assert unknown.is_error

    run(exercise)
    assert ("patterns.select", {"index": 6}) in bridge.calls
    assert ("patterns.clear", {"index": 5}) in bridge.calls
    cached = session_console.latest_telemetry()["takes"]
    assert {t["take_id"]: t["status"] for t in cached}[ids[1]] == "kept"


def test_take_keep_offline_still_keeps(monkeypatch, tmp_path):
    monkeypatch.setattr(meta_tools, "get_client", Offline)
    ids = _compose_batch()
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"")

    async def exercise():
        async with Client(build_app()) as client:
            kept = (await client.call_tool(
                "fl_take_keep", {"take_id": ids[0], "discard_others": False, "flp_path": str(flp)},
            )).structured_content
            assert kept["ok"] is True and kept["fl_applied"] is False
            assert kept["bridge_errors"] and "hint" in kept
            assert kept["take"]["status"] == "kept" and kept["discarded"] == []

    run(exercise)


# --------------------------------------------------------------------------- #
# Session console state
# --------------------------------------------------------------------------- #

def test_session_console_state_has_ab_audio_takes_and_jobs(monkeypatch, tmp_path):
    monkeypatch.setattr(meta_tools, "get_client", Offline)
    ids = _compose_batch()
    session_console.record_takes([{"take_id": "ext-1", "label": "External", "kind": "plugin"}])
    with session_console._TELEMETRY_LOCK:
        session_console._TELEMETRY["ab_audio"] = {"label_a": "Before", "label_b": "After"}
    mgr = job_manager.get_job_manager()
    job_id = mgr.submit("analysis", lambda job_ctx: 1, label="done")["job_id"]
    mgr.result(job_id, 5)

    async def exercise():
        async with Client(build_app()) as client:
            res = await client.call_tool(
                "fl_session_console", {"project_path": str(tmp_path / "Song.flp"), "include_html": True})
            assert not res.is_error
            data = res.structured_content
            assert data["ab_audio"] == {"label_a": "Before", "label_b": "After"}
            take_ids = [t["take_id"] for t in data["takes"]]
            assert take_ids[:3] == ids and "ext-1" in take_ids
            assert [j["job_id"] for j in data["jobs"]] == [job_id]
            assert data["tools"]["take_keep"] == "fl_take_keep"
            assert data["tools"]["job_cancel"] == "fl_job_cancel"
            assert "ext-1" in data["html"]

    run(exercise)


def test_session_console_state_without_takes_or_jobs(monkeypatch, tmp_path):
    monkeypatch.setattr(meta_tools, "get_client", Offline)

    async def exercise():
        async with Client(build_app()) as client:
            data = (await client.call_tool(
                "fl_session_console", {"project_path": str(tmp_path / "Song.flp")})).structured_content
            assert "takes" not in data and "ab_audio" not in data
            assert data["jobs"] == []

    run(exercise)


# --------------------------------------------------------------------------- #
# fl_rollback global-undo elicitation
# --------------------------------------------------------------------------- #

@pytest.fixture
def undo_bridge(monkeypatch):
    calls: list[tuple[str, dict[str, Any]]] = []

    class Stub:
        def call(self, action, **params):
            calls.append((action, params))
            return {"ok": True}

    monkeypatch.setattr(mixer_tools, "get_client", Stub)
    monkeypatch.setattr(action_journal, "get_client", Stub)
    return calls


def _rollback_once(callback) -> tuple[dict[str, Any], dict[str, Any]]:
    out: dict[str, Any] = {}

    async def exercise():
        kwargs: dict[str, Any] = {"mode": "legacy", "elicitation_callback": callback} if callback else {}
        async with Client(build_app(), **kwargs) as client:
            await client.call_tool("mixer_mute", {"track": 1, "muted": True})
            preview = (await client.call_tool("fl_rollback", {})).structured_content
            out["preview"] = preview
            out["result"] = (await client.call_tool("fl_rollback", {"dry_run": False})).structured_content

    run(exercise)
    return out["preview"], out["result"]


def test_rollback_without_elicitation_keeps_blocked_behavior(undo_bridge):
    preview, result = _rollback_once(None)
    assert preview["plan"][0]["reason"] == action_journal.GLOBAL_UNDO_REASON
    assert result["ok"] is False and result["results"][0]["skipped"] is True
    assert "global_undo_confirmation" not in result
    assert ("project.undo", {}) not in undo_bridge


def test_rollback_elicitation_accept_runs_global_undo(undo_bridge):
    prompts: list[str] = []
    _preview, result = _rollback_once(_elicit("accept", log=prompts))
    assert result["ok"] is True and result["global_undo_confirmation"] == "elicited"
    assert ("project.undo", {}) in undo_bridge
    assert len(prompts) == 1 and "global Undo" in prompts[0] and "mixer_mute" in prompts[0]


def test_rollback_elicitation_decline_stays_blocked(undo_bridge):
    _preview, result = _rollback_once(_elicit("decline"))
    assert result["ok"] is False and result["results"][0]["reason"] == action_journal.GLOBAL_UNDO_REASON
    assert result["global_undo_confirmation"] == "decline"
    assert ("project.undo", {}) not in undo_bridge


# --------------------------------------------------------------------------- #
# Server wiring
# --------------------------------------------------------------------------- #

def test_lock_classification_for_new_tools():
    for name in ("fl_job_list", "fl_job_status", "fl_job_cancel", "fl_job_result", "fl_take_list"):
        assert name in OFFLINE_NON_BLOCKING_TOOLS
        assert _is_non_blocking_tool_call(name, {}) is True
    for name in ("fl_take_keep", "fl_take_discard"):
        assert name not in OFFLINE_NON_BLOCKING_TOOLS
        assert _is_non_blocking_tool_call(name, {"take_id": "a-1"}) is False
        assert _is_non_blocking_tool_call("fl_project", {"action": name[3:], "args": {}}) is False
    assert _is_non_blocking_tool_call("fl_setup", {"action": "check"}) is True
    assert _is_non_blocking_tool_call("fl_setup", {"action": "install_bridge"}) is False
    assert _is_non_blocking_tool_call("fl_setup", {"action": "self_test"}) is False
    assert _is_non_blocking_tool_call("fl_project", {"action": "take_list"}) is True
    assert _is_non_blocking_tool_call("fl_project", {"action": "setup", "args": {"action": "fix"}}) is False
    assert _is_non_blocking_tool_call("fl_project", {"action": "setup", "args": {"action": "self_test"}}) is False


def test_console_resource_meta_and_instructions(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise():
        app = build_app()
        async with Client(app) as client:
            resources = (await client.list_resources()).resources
            console = next(r for r in resources if str(r.uri) == session_console.CONSOLE_RESOURCE_URI)
            assert console.meta == session_console.CONSOLE_RESOURCE_META
            read = await client.read_resource(session_console.CONSOLE_RESOURCE_URI)
            text = read.contents[0].text
            assert "media-src data: blob:" in text
            assert '"take_keep": "fl_project"' in text or '"take_keep":"fl_project"' in text
            init = client.initialize_result if hasattr(client, "initialize_result") else None
            instructions = getattr(getattr(init, "instructions", None), "strip", lambda: "")()
            if not instructions:
                instructions = app.instructions or ""
            for needle in ("fl_setup", "fl_job_result", "fl_take_keep", "fl://profile", "fl://telemetry",
                           "project_midi_to_flp", "audio_build_kit", "mixer_balance"):
                assert needle in instructions, needle

    run(exercise)
