"""Tests for the in-session write journal and rollback workflows."""

from __future__ import annotations

import json
import stat
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import action_journal, state_store
from fl_studio_mcp.action_journal import ActionJournal
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import mixer as mixer_tools


@pytest.fixture(autouse=True)
def _isolate_state_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(tmp_path / "_flmcp_state"))
    monkeypatch.delenv(state_store.PERSIST_STATE_ENV, raising=False)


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

    executed = j.rollback(entry_id=e_cp.id, dry_run=False, allow_global_undo=True)
    assert executed["ok"] and executed["count"] == 3 and executed["skipped"] == []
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
    monkeypatch.setenv("FLMCP_TOOLSETS", "all,unsupported,dnb")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    catalog_names = {t.name for t in run(build_app().list_tools)}
    unknown = (action_journal._MANUAL_TOOLS | action_journal._NON_JOURNALED_TOOLS) - catalog_names
    assert not unknown, f"Stale tool names in action_journal: {sorted(unknown)}"

    j = ActionJournal()
    e_list = j.record("plugin_patch_morph", {"action": "list"}, result={"ok": True, "count": 0, "snapshots": []})
    e_snap = j.record("plugin_patch_morph", {"action": "snapshot", "name": "s1"}, result={"ok": True, "name": "s1"})
    e_eq_plan = j.record("mixer_fit_eq2_master", {"audio_path": "mix.wav", "target": "dnb", "apply": False}, result={"ok": True})
    e_eq_apply = j.record(
        "mixer_fit_eq2_master",
        {"audio_path": "mix.wav", "target": "dnb", "apply": True},
        result={"ok": True, "applied": True, "checkpoint": "pre-eq2-master-1"},
    )
    assert e_list.strategy == "noop"
    assert e_snap.strategy == "manual"
    assert e_eq_plan.strategy == "noop"
    assert e_eq_apply.strategy == "checkpoint" and e_eq_apply.checkpoint == "pre-eq2-master-1"
    assert j.history()["rollbackable_count"] == 1


def test_fl_undo_requires_global_undo_opt_in(monkeypatch):
    calls = []
    monkeypatch.setattr(action_journal, "get_client", lambda: SimpleNamespace(
        call=lambda action, **params: calls.append((action, params)) or {"ok": True},
    ))
    j = ActionJournal()
    e_undo = j.record("channel_set_name", {"index": 0, "name": "Lead"}, result={"ok": True})
    e_inv = j.record("pattern_move", {"direction": 1}, result={"ok": True})
    assert e_undo.strategy == "fl_undo"
    # Still counted as rollbackable (FLBench task 36 relies on this).
    assert j.history()["rollbackable_count"] == 2

    preview = j.rollback(steps=2, dry_run=True)
    undo_step = next(s for s in preview["plan"] if s["id"] == e_undo.id)
    assert undo_step["actionable"] is False and undo_step["requires_opt_in"] is True
    assert undo_step["reason"] == action_journal.GLOBAL_UNDO_REASON
    assert "allow_global_undo=True" in preview["hint"]

    out = j.rollback(steps=2, dry_run=False)
    assert not out["ok"] and out["skipped"] == [e_undo.id]
    assert calls == [("patterns.move", {"direction": -1})]  # no project.undo fired
    skipped = next(r for r in out["results"] if r["id"] == e_undo.id)
    assert skipped["skipped"] is True and skipped["reason"] == "global_undo_requires_opt_in"
    assert "may undo manual edits" in skipped["hint"] and "allow_global_undo=True" in out["hint"]
    entries = {e["id"]: e for e in j.history()["entries"]}
    assert entries[e_inv.id]["rolled_back"] and not entries[e_undo.id]["rolled_back"]

    opted = j.rollback(steps=1, dry_run=False, allow_global_undo=True)
    assert opted["ok"] and calls[-1] == ("project.undo", {})
    assert "hint" not in opted

    # allow_fl_undo=False still wins over allow_global_undo=True.
    j.record("channel_set_name", {"index": 1, "name": "Bass"}, result={"ok": True})
    off = j.rollback(steps=1, dry_run=False, allow_fl_undo=False, allow_global_undo=True)
    assert off["results"][0]["skipped"] and off["results"][0]["reason"].startswith("Requires manual revert")
    assert calls[-1] == ("project.undo", {}) and len(calls) == 2


def test_rollback_stops_at_a_blocked_entry_unless_skip_blocked(monkeypatch):
    calls = []
    restored = []
    monkeypatch.setattr(action_journal, "get_client", lambda: SimpleNamespace(
        call=lambda action, **params: calls.append((action, params)) or {"ok": True},
    ))
    monkeypatch.setattr(action_journal.mix_session, "restore",
                        lambda name, dry_run=False: restored.append(name) or {"ok": True})
    j = ActionJournal()
    e_cp = j.record("mixer_apply_chain", {"track": 1, "chain": "x", "dry_run": False},
                    result={"ok": True, "checkpoint": "cp-1"})
    e_manual = j.record("project_save", {}, result={"ok": True})
    e_inv = j.record("pattern_move", {"direction": 1}, result={"ok": True})
    assert e_manual.strategy == "manual"

    # Newest first: the inverse runs, the manual entry blocks, the checkpoint is left alone.
    out = j.rollback(steps=3, dry_run=False)
    assert not out["ok"] and out["skipped"] == [e_manual.id]
    assert out["stopped_at"] == e_manual.id and out["not_attempted"] == [e_cp.id]
    assert [r["id"] for r in out["results"]] == [e_inv.id, e_manual.id]
    assert calls == [("patterns.move", {"direction": -1})] and restored == []
    assert "skip_blocked=True" in out["hint"]
    rolled = {e["id"]: e["rolled_back"] for e in j.history()["entries"]}
    assert rolled == {e_inv.id: True, e_manual.id: False, e_cp.id: False}

    # Opting in skips the blocked entry and keeps going.
    out = j.rollback(steps=2, dry_run=False, skip_blocked=True)
    assert out["skipped"] == [e_manual.id] and restored == ["cp-1"]
    assert "stopped_at" not in out and "skip_blocked" not in out.get("hint", "")

    # A blocked entry that is the oldest target stops nothing: no stop hint.
    j2 = ActionJournal()
    j2.record("project_save", {}, result={"ok": True})
    j2.record("pattern_move", {"direction": 1}, result={"ok": True})
    tail = j2.rollback(steps=2, dry_run=False)
    assert tail["skipped"] == [1] and "stopped_at" not in tail and "hint" not in tail


def test_unreadable_journal_is_not_overwritten_and_merges_when_readable(monkeypatch, tmp_path):
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    path = tmp_path / "journal.json"
    first = ActionJournal(persist_path=path)
    for i in range(3):
        first.record("pattern_rename", {"index": i}, result={"ok": True})
    before = path.read_bytes()

    real_read = type(path).read_text
    locked = {"on": True}

    def read_text(self, *a, **k):
        if self == path and locked["on"]:
            raise PermissionError(32, "The process cannot access the file because it is being used")
        return real_read(self, *a, **k)

    monkeypatch.setattr(type(path), "read_text", read_text)
    j = ActionJournal(persist_path=path)  # restart while an AV scanner holds the file
    assert j._load_failed and "being used" in j._load_error and j.quarantined_path is None
    e_new = j.record("pattern_move", {"direction": 1}, result={"ok": True})
    assert e_new.id == 1  # nothing to number after yet
    assert path.read_bytes() == before  # still locked: the history is not replaced

    locked["on"] = False
    e_next = j.record("channel_set_name", {"index": 0, "name": "Kick"}, result={"ok": True})
    assert not j._load_failed
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [row["id"] for row in data["entries"]] == [1, 2, 3, 4, 5] and data["next_id"] == 6
    assert [row["tool"] for row in data["entries"]] == ["pattern_rename"] * 3 + ["pattern_move", "channel_set_name"]
    assert (e_new.id, e_next.id) == (4, 5)
    prior = {e["id"]: e.get("from_prior_session", False) for e in j.history()["entries"]}
    assert prior == {1: True, 2: True, 3: True, 4: False, 5: False}
    assert j.record("pattern_rename", {}, result={"ok": True}).id == 6


def test_journal_is_memory_only_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    j = ActionJournal()
    assert j.persist_path is None
    j.record("pattern_rename", {"index": 1, "name": "A"}, result={"ok": True})
    assert not list(tmp_path.iterdir())


def test_journal_persists_across_restarts(monkeypatch, tmp_path):
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    restored = []
    monkeypatch.setattr(action_journal.mix_session, "restore",
                        lambda name, dry_run=False: restored.append(name) or {"ok": True})
    path = tmp_path / "sub" / "journal.json"
    j = ActionJournal(persist_path=path)
    e1 = j.record("mixer_set_volume_db", {"track": 1, "db": -3.0}, result={"previous_db": 0.0})
    e2 = j.record("mixer_apply_chain", {"track": 1, "chain": "x", "dry_run": False},
                  result={"ok": True, "checkpoint": "cp-7"})
    j.record("project_save", {}, result={"ok": True})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["version"] == 1 and data["next_id"] == 4 and len(data["entries"]) == 3
    assert not [p for p in path.parent.iterdir() if p.name not in {"journal.json", ".locks"}]  # temp file replaced

    j2 = ActionJournal(persist_path=path)
    hist = j2.history()
    assert hist["total_recorded"] == 3 and hist["rollbackable_count"] == 2
    entries = {e.id: e for e in j2._entries}
    assert entries[e1.id].inverse == ("mixer.setVolumeDb", {"track": 1, "db": 0.0})
    assert entries[e2.id].checkpoint == "cp-7"
    assert j2.record("pattern_rename", {"index": 1}, result={"ok": True}).id == 4

    # Persisted entries from a prior server session require explicit allow_prior_session=True.
    blocked = j2.rollback(entry_id=e2.id, dry_run=False, skip_blocked=True)
    assert not blocked["ok"] and blocked["skipped"] == [4, 3, e2.id] and restored == []
    assert any(r.get("reason") == action_journal.PRIOR_SESSION_REASON for r in blocked["results"])

    # The newer fl_undo row (4) can't be reverted without the global-undo opt-in, so the
    # rollback stops there instead of restoring cp-7 underneath it.
    stopped = j2.rollback(entry_id=e2.id, dry_run=False, allow_prior_session=True)
    assert not stopped["ok"] and stopped["skipped"] == [4] and restored == []
    assert stopped["stopped_at"] == 4 and stopped["not_attempted"] == [3, 2]
    assert "skip_blocked=True" in stopped["hint"]
    done = j2.rollback(entry_id=e2.id, dry_run=False, allow_prior_session=True, skip_blocked=True)
    assert done["skipped"] == [4, 3] and restored == ["cp-7"] and "stopped_at" not in done
    j3 = ActionJournal(persist_path=path)
    assert {e["id"]: e["rolled_back"] for e in j3.history()["entries"]}[e2.id] is True
    assert j3.mark_rolled_back(e1.id) and not j3.mark_rolled_back(999)
    assert ActionJournal(persist_path=path).history(include_rolled_back=False)["returned"] == 2

    assert j3.clear() == 4
    assert json.loads(path.read_text(encoding="utf-8"))["entries"] == []
    assert ActionJournal(persist_path=path).record("pattern_rename", {}, result={"ok": True}).id == 5


def test_journal_env_var_enables_persistence(monkeypatch, tmp_path):
    path = tmp_path / "env_journal.json"
    monkeypatch.setenv("FLMCP_JOURNAL_PATH", str(path))
    j = ActionJournal()
    assert j.persist_path == path
    j.record("pattern_rename", {"index": 1, "name": "A"}, result={"ok": True})
    assert len(json.loads(path.read_text(encoding="utf-8"))["entries"]) == 1


def test_default_journal_path_lives_in_bridge_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    assert action_journal.default_journal_path() == tmp_path / "action_journal.json"


@pytest.mark.parametrize("content", [b"{not json", b"\xff\xfe\x00garbage", b'{"entries": 5}'])
def test_corrupt_journal_is_quarantined(monkeypatch, tmp_path, content):
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    path = tmp_path / "journal.json"
    path.write_bytes(content)
    j = ActionJournal(persist_path=path)
    assert j.history()["total_recorded"] == 0
    assert j.quarantined_path is not None and j.quarantined_path.read_bytes() == content
    assert not path.exists()
    j.record("pattern_rename", {"index": 1}, result={"ok": True})
    assert len(json.loads(path.read_text(encoding="utf-8"))["entries"]) == 1


def test_invalid_rows_are_skipped_on_load(monkeypatch, tmp_path):
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    path = tmp_path / "journal.json"
    good = {"id": 3, "timestamp": "t", "tool": "pattern_rename", "args": {}, "ok": True, "strategy": "fl_undo"}
    path.write_text(json.dumps({"version": 1, "next_id": 9, "entries": [
        good,
        {"id": "x", "tool": "a", "strategy": "fl_undo"},
        {"id": 4, "tool": "a", "strategy": "bogus"},
        {"id": 5, "tool": "a", "strategy": "inverse", "inverse": None},
        {"id": 6, "tool": "a", "strategy": "checkpoint"},
        {"id": 7, "tool": "a", "strategy": ["unhashable"]},
        "nope",
    ]}), encoding="utf-8")
    j = ActionJournal(persist_path=path)
    assert [e["id"] for e in j.history()["entries"]] == [3]
    assert j.quarantined_path is None
    assert j.record("pattern_rename", {}, result={"ok": True}).id == 9


def test_save_failure_never_raises(monkeypatch, tmp_path):
    monkeypatch.delenv("FLMCP_JOURNAL_PATH", raising=False)
    j = ActionJournal(persist_path=tmp_path / "journal.json")
    monkeypatch.setattr(action_journal.os, "replace",
                        lambda *a: (_ for _ in ()).throw(PermissionError("locked")))
    assert j.record("pattern_rename", {}, result={"ok": True}) is not None
    assert not [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]


def test_mcp_fl_rollback_forwards_skip_blocked(monkeypatch):
    from fl_studio_mcp.tools import patterns as pattern_tools

    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)
    calls = []

    class StubClient:
        def call(self, action, **params):
            calls.append((action, params))
            return {"ok": True}

    monkeypatch.setattr(pattern_tools, "get_client", StubClient)
    monkeypatch.setattr(mixer_tools, "get_client", StubClient)
    monkeypatch.setattr(action_journal, "get_client", StubClient)

    async def exercise():
        async with Client(build_app()) as client:
            await client.call_tool("pattern_move", {"direction": 1})
            await client.call_tool("mixer_mute", {"track": 1, "muted": True})
            hist = (await client.call_tool("fl_history", {})).structured_content
            older_id = hist["entries"][-1]["id"]
            # Default skip_blocked=False stops at the newer blocked fl_undo (mixer_mute).
            stopped = (await client.call_tool(
                "fl_rollback", {"entry_id": older_id, "dry_run": False},
            )).structured_content
            assert stopped["ok"] is False and stopped["stopped_at"] == hist["entries"][0]["id"]
            assert older_id in stopped["not_attempted"]
            # Explicit skip_blocked=True skips the blocked entry and runs the older inverse.
            continued = (await client.call_tool(
                "fl_rollback", {"entry_id": older_id, "dry_run": False, "skip_blocked": True},
            )).structured_content
            assert ("patterns.move", {"direction": -1}) in calls
            assert older_id not in continued.get("skipped", [])

    run(exercise)


def test_journal_lock_target_uses_private_state_locks_dir_and_falls_back_safely(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "private_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_root))
    jpath_in = state_root / "sub" / "journal.json"

    ns, lock_dir = action_journal._journal_lock_target(jpath_in)
    assert ns.startswith("journal_")
    assert lock_dir == state_root / ".locks"
    assert lock_dir.is_dir()
    assert str(Path(tempfile.gettempdir()) / "flmcp-locks") not in str(lock_dir)

    # Journals outside state_root keep locks in persist_path.parent / ".locks" (never polluting state_root).
    jpath_ext = tmp_path / "custom" / "journal.json"
    ns_ext, lock_dir_ext = action_journal._journal_lock_target(jpath_ext)
    assert ns_ext.startswith("journal_")
    assert lock_dir_ext == jpath_ext.parent / ".locks"
    assert lock_dir_ext.is_dir()

    # When state_dir is blocked by a regular file, fall back safely to persist_path.parent / ".locks".
    blocked_state = tmp_path / "not_a_dir"
    blocked_state.write_text("file", encoding="utf-8")
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(blocked_state))
    ns2, lock_dir2 = action_journal._journal_lock_target(jpath_ext)
    assert ns2 == ns_ext
    assert lock_dir2 == jpath_ext.parent / ".locks"
    assert lock_dir2.is_dir()

    # Symlink rejection via lstat check in _ensure_private_lock_dir.
    fake_symlink = tmp_path / "sym_locks"
    fake_symlink.mkdir()
    real_lstat = action_journal.os.lstat

    def symlink_lstat(p):
        if Path(p) == fake_symlink:
            return SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_uid=0)
        return real_lstat(p)

    monkeypatch.setattr(action_journal.os, "lstat", symlink_lstat)
    assert action_journal._ensure_private_lock_dir(fake_symlink, check_parent=False) is False


def test_journal_explicit_path_locks_even_when_persist_state_disabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    state_root = tmp_path / "locks_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_root))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")
    jpath = tmp_path / "explicit" / "journal.json"
    monkeypatch.setenv(action_journal.JOURNAL_PATH_ENV, str(jpath))

    seen_calls: list[dict[str, object]] = []
    real_state_lock = state_store.state_lock

    def spy_lock(ns: str, **kwargs: object):
        seen_calls.append({"ns": ns, **kwargs})
        return real_state_lock(ns, **kwargs)

    monkeypatch.setattr(state_store, "state_lock", spy_lock)
    j = ActionJournal()
    e = j.record("pattern_rename", {"index": 1}, result={"ok": True})
    assert e is not None and e.id == 1
    assert seen_calls and seen_calls[-1]["always_lock"] is True
    lock_files = list((jpath.parent / ".locks").glob(".journal_*.lock"))
    assert len(lock_files) == 1


def test_journal_record_and_clear_handle_lock_oserror_safely(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    jpath = tmp_path / "journal.json"
    j = ActionJournal(persist_path=jpath)
    j.record("pattern_rename", {"index": 1}, result={"ok": True})
    j.record("pattern_rename", {"index": 2}, result={"ok": True})
    before = jpath.read_bytes()

    for exc in (PermissionError("lock dir unwritable"), TimeoutError("lock busy")):
        def fail_lock(*_a: object, _exc: BaseException = exc, **_k: object):
            raise _exc

        monkeypatch.setattr(state_store, "state_lock", fail_lock)
        # clear() MUST return 0 and leave entries intact when lock fails.
        assert j.clear() == 0
        assert j.history()["total_recorded"] == 2
        assert jpath.read_bytes() == before

        # record() MUST never raise on OSError / PermissionError.
        e = j.record("pattern_rename", {"index": 3}, result={"ok": True})
        assert e is not None and e.id >= 3
        # Pop the extra in-memory entry to keep count clean for next iteration.
        j._entries.pop()
        j._next_id -= 1


def test_journal_clear_persists_cleared_at_and_blocks_stale_peer_resurrection(tmp_path: Path) -> None:
    jpath = tmp_path / "shared_journal.json"
    peer_a = ActionJournal(persist_path=jpath)
    peer_a.record("pattern_rename", {"index": 1, "name": "Old1"}, result={"ok": True})
    peer_a.record("pattern_rename", {"index": 2, "name": "Old2"}, result={"ok": True})

    peer_b = ActionJournal(persist_path=jpath)
    assert peer_b.clear() == 2
    saved = json.loads(jpath.read_text(encoding="utf-8"))
    assert saved["entries"] == []
    assert isinstance(saved.get("cleared_at"), float)

    # Stale Peer A still has Old1 & Old2 in memory; recording a new entry MUST NOT resurrect them!
    e_new = peer_a.record("pattern_rename", {"index": 3, "name": "Fresh"}, result={"ok": True})
    assert e_new is not None
    after = json.loads(jpath.read_text(encoding="utf-8"))
    assert [row["args"]["name"] for row in after["entries"]] == ["Fresh"]
    assert after["entries"][0]["id"] == e_new.id
    assert isinstance(after.get("cleared_at"), float)

    reloaded = ActionJournal(persist_path=jpath)
    assert [e["args"]["name"] for e in reloaded.history()["entries"]] == ["Fresh"]


class _UndoClient:
    """FL's undo history: `project.undo` steps back until `depth` runs out."""

    def __init__(self, depth):
        self.depth = depth
        self.undone = 0

    def call(self, action, **_params):
        if action == "project.undoHistory":
            return {"count": 9, "position": self.undone, "last": "Edit"}
        assert action == "project.undo"
        before = {"count": 9, "position": self.undone, "last": "Edit"}
        self.undone = min(self.depth, self.undone + 1)
        return {"ok": True, "history_before": before}


def _loaded_instrument(journal, undo_steps=3):
    return journal.record("channel_load_instrument", {"plugin": "Sytrus", "name": "Pad", "mixer_track": 4},
                          result={"ok": True, "index": 2, "undo_steps": undo_steps})


def test_rollback_undoes_every_step_of_one_call(monkeypatch):
    client = _UndoClient(depth=9)
    monkeypatch.setattr(action_journal, "get_client", lambda: client)
    j = ActionJournal()
    entry = _loaded_instrument(j)
    assert entry.strategy == "fl_undo" and entry.as_dict()["undo_steps"] == 3
    assert j.rollback(steps=1, dry_run=True, allow_global_undo=True)["plan"][0]["undo_steps"] == 3
    out = j.rollback(steps=1, dry_run=False, allow_global_undo=True)
    assert out["ok"] is True and client.undone == 3
    assert action_journal.JournalEntry.from_json(entry.to_json()).undo_steps == 3


@pytest.mark.parametrize("reported", [None, 0, -2, 11, True, "3", 2.0])
def test_implausible_undo_steps_count_as_one(reported):
    entry = _loaded_instrument(ActionJournal(), undo_steps=reported)
    assert entry.undo_steps == 1 and "undo_steps" not in entry.as_dict()


def test_rollback_fails_when_the_undo_history_does_not_move(monkeypatch):
    from fl_studio_mcp import undo_history

    monkeypatch.setattr(undo_history, "_CONFIRM_SEC", 0.0)
    client = _UndoClient(depth=0)
    monkeypatch.setattr(action_journal, "get_client", lambda: client)
    j = ActionJournal()
    _loaded_instrument(j, undo_steps=1)
    out = j.rollback(steps=1, dry_run=False, allow_global_undo=True)
    assert out["ok"] is False and "did not move" in json.dumps(out)

    # Stopping halfway says so: another rollback would undo older edits as well.
    client = _UndoClient(depth=2)
    j = ActionJournal()
    _loaded_instrument(j)
    out = j.rollback(steps=1, dry_run=False, allow_global_undo=True)
    assert out["ok"] is False and "FL undid 2 of 3 steps" in json.dumps(out)


def test_partial_fl_undo_downgrades_to_manual_and_persists(monkeypatch, tmp_path):
    from fl_studio_mcp import undo_history

    monkeypatch.setattr(undo_history, "_CONFIRM_SEC", 0.0)
    persist_path = tmp_path / "journal.json"
    client = _UndoClient(depth=2)
    monkeypatch.setattr(action_journal, "get_client", lambda: client)

    j = ActionJournal(persist_path=persist_path)
    _loaded_instrument(j, undo_steps=3)

    first = j.rollback(steps=1, dry_run=False, allow_global_undo=True)
    assert first["ok"] is False and client.undone == 2

    # Entry is downgraded to manual so a repeated rollback cannot undo older edits.
    entry = j.history()["entries"][0]
    assert entry["strategy"] == "manual" and entry["rolled_back"] is False
    assert "Partially rolled back (2 of 3 FL undo steps ran)" in entry["note"]

    # Repeating rollback in-memory or after reload must NOT call project.undo again.
    client.depth = 9
    second = j.rollback(steps=1, dry_run=False, allow_global_undo=True)
    assert second["ok"] is False and client.undone == 2

    reloaded = ActionJournal(persist_path=persist_path)
    assert reloaded.history()["entries"][0]["strategy"] == "manual"
    third = reloaded.rollback(steps=1, dry_run=False, allow_global_undo=True, allow_prior_session=True)
    assert third["ok"] is False and client.undone == 2
