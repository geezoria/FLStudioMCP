"""Tests for the in-session write journal and rollback workflows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import action_journal
from fl_studio_mcp.action_journal import ActionJournal
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import mixer as mixer_tools


def test_journal_strategies_and_history_filters():
    j = ActionJournal(max_entries=10)
    j.mark_read_only("mixer_peaks")
    assert j.record("mixer_peaks", {}) is None
    assert j.record("fl_history", {}) is None

    e1 = j.record("mixer_set_volume_db", {"track": 1, "db": -3.0}, result={"volume_db": -3.0, "previous_db": 0.0})
    e2 = j.record("mixer_apply_intent", {"track": 1, "intent": "de_mud", "dry_run": True}, result={"ok": True, "dry_run": True})
    e3 = j.record("mixer_apply_intent", {"track": 1, "intent": "de_mud", "dry_run": False}, result={"ok": True, "checkpoint": "pre-intent-1"})
    e4 = j.record("mixer_load_effect", {"track": 2, "plugin": "Fruity Limiter"}, result={"ok": True, "loaded": [{"slot": 3}]})
    e5 = j.record("pattern_rename", {"index": 1, "name": "Verse"}, result={"ok": True})
    e6 = j.record("project_save", {}, result={"ok": True})
    e7 = j.record("mixer_route", {"src_track": 1, "dst_track": 99}, ok=False, error="out of range")
    e8 = j.record("plugin_next_preset", {"index": 0, "slot": -1, "location": "channel"}, result={"ok": True})

    assert e1.strategy == "inverse" and e1.inverse == ("mixer.setVolumeDb", {"track": 1, "db": 0.0})
    assert e2.strategy == "noop"
    assert e3.strategy == "checkpoint" and e3.checkpoint == "pre-intent-1"
    assert e4.strategy == "inverse" and e4.inverse == ("mixer.setSlot", {"track": 2, "slot": 3, "enabled": False})
    assert e5.strategy == "fl_undo"
    assert e6.strategy == "manual"
    assert e7.strategy == "noop" and not e7.ok
    assert e8.strategy == "inverse" and e8.inverse == ("plugins.prevPreset", {"index": 0, "slot": -1, "location": "channel"})

    hist = j.history(limit=20, include_failed=False)
    assert hist["returned"] == 7
    assert hist["rollbackable_count"] == 5
    mixer_only = j.history(tool_prefix="mixer_")
    assert all(row["tool"].startswith("mixer_") for row in mixer_only["entries"])


def test_journal_rollback_executes_in_reverse_order(monkeypatch):
    calls = []
    restored = []
    monkeypatch.setattr(action_journal, "get_client", lambda: SimpleNamespace(
        call=lambda action, **params: calls.append((action, params)) or {"ok": True},
    ))
    monkeypatch.setattr(action_journal.mix_session, "restore", lambda name, dry_run=False: restored.append(name) or {"ok": True})

    j = ActionJournal()
    e_cp = j.record("mixer_apply_chain", {"track": 1, "chain": "vocal_clean", "dry_run": False}, result={"ok": True, "checkpoint": "cp-1"})
    j.record("pattern_move", {"direction": 1}, result={"ok": True})
    j.record("channel_set_name", {"index": 0, "name": "Kick"}, result={"ok": True})

    preview = j.rollback(steps=3, dry_run=True)
    assert preview["ok"] and preview["dry_run"] and [s["strategy"] for s in preview["plan"]] == ["fl_undo", "inverse", "checkpoint"]
    assert not calls and not restored

    executed = j.rollback(entry_id=e_cp.id, dry_run=False)
    assert executed["ok"] and executed["count"] == 3
    assert calls == [("project.undo", {}), ("patterns.move", {"direction": -1})]
    assert restored == ["cp-1"]
    assert j.history(include_rolled_back=False)["returned"] == 0

    with pytest.raises(ValueError, match="not found"):
        j.rollback(entry_id=e_cp.id, dry_run=True)
    with pytest.raises(ValueError, match="either steps or entry_id"):
        j.rollback(steps=1, entry_id=1)


def test_journal_skips_fl_undo_when_disabled():
    j = ActionJournal()
    j.record("channel_set_name", {"index": 0, "name": "Lead"}, result={"ok": True})
    out = j.rollback(steps=1, dry_run=False, allow_fl_undo=False)
    assert not out["ok"] and out["results"][0]["skipped"] is True


def test_journal_partial_failure_with_checkpoint_is_rollbackable_and_empty_macro_is_noop(monkeypatch):
    restored = []
    monkeypatch.setattr(action_journal.mix_session, "restore", lambda name, dry_run=False: restored.append(name) or {"ok": True})

    j = ActionJournal()
    empty = j.record("mixer_auto_fix", {"dry_run": False}, result={"ok": True, "dry_run": False, "planned": []})
    assert empty.strategy == "noop"

    partial = j.record(
        "mixer_apply_chain",
        {"track": 2, "chain": "vocal_clean", "dry_run": False},
        result={"ok": False, "checkpoint": "pre-chain-partial", "error": "step 2 failed"},
    )
    assert not partial.ok and partial.strategy == "checkpoint" and partial.checkpoint == "pre-chain-partial"
    assert j.history()["rollbackable_count"] == 1

    done = j.rollback(steps=1, dry_run=False)
    assert done["ok"] and restored == ["pre-chain-partial"]


def test_journal_middleware_records_live_mcp_writes_only(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    class StubClient:
        def call(self, action, **params):
            if action == "mixer.count":
                return {"count": 16}
            if action == "mixer.mute":
                return {"ok": True, "track": params["track"], "is_muted": params["muted"]}
            return {"ok": True}

    monkeypatch.setattr(mixer_tools, "get_client", StubClient)

    async def exercise():
        async with Client(build_app()) as client:
            # Read-only call must NOT enter journal.
            r1 = await client.call_tool("mixer_count", {})
            assert not r1.is_error
            # Write call MUST enter journal.
            r2 = await client.call_tool("mixer_mute", {"track": 1, "muted": True})
            assert not r2.is_error
            hist = (await client.call_tool("fl_history", {})).structured_content
            assert [e["tool"] for e in hist["entries"]] == ["mixer_mute"]
            assert hist["entries"][0]["ok"] is True

    run(exercise)


def test_journal_tool_lists_match_catalog_and_patch_morph_list_is_noop(monkeypatch):
    monkeypatch.setenv("FLMCP_TOOLSETS", "all,unsupported")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    catalog_names = {t.name for t in run(build_app().list_tools)}
    unknown = (action_journal._MANUAL_TOOLS | action_journal._NON_JOURNALED_TOOLS) - catalog_names
    assert not unknown, f"Stale tool names in action_journal: {sorted(unknown)}"

    j = ActionJournal()
    e_list = j.record("plugin_patch_morph", {"action": "list"}, result={"ok": True, "count": 0, "snapshots": []})
    e_snap = j.record("plugin_patch_morph", {"action": "snapshot", "name": "s1"}, result={"ok": True, "name": "s1"})
    assert e_list.strategy == "noop"
    assert e_snap.strategy == "manual"
    assert j.history()["rollbackable_count"] == 0
