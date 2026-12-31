"""Tests for the Takes & Variations Engine (`variations`)."""

from __future__ import annotations

import threading
import wave
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import project_memory, state_store, variations

PARAM_NAMES = ["Filter cutoff", "Filter resonance", "Amp attack", "Amp decay", "Amp release", "Master volume",
               "Coarse pitch", "Drive", "Chorus mix", "Reverb mix", "Unison detune"]


@pytest.fixture(autouse=True)
def _isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))
    monkeypatch.setattr(variations, "_STORE", None)


class FakePatterns:
    """Bridge stand-in for pattern calls."""

    def __init__(self, used: int = 1) -> None:
        self.used = used
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail: set[str] = set()

    def call(self, method: str, **params: Any) -> Any:
        self.calls.append((method, params))
        if method in self.fail:
            raise RuntimeError("Operation unsafe at current time")
        if method == "patterns.create":
            self.used += 1
            return {"index": self.used, "name": params["name"]}
        if method == "patterns.clone":
            self.used += 1
            return {"source_index": params["index"], "new_index": self.used, "name": params["new_name"]}
        if method in ("patterns.clear", "patterns.select"):
            return {"ok": True, "index": params["index"]}
        raise AssertionError(method)

    def methods(self, name: str) -> list[dict[str, Any]]:
        return [p for m, p in self.calls if m == name]


class FakePlugin:
    """A plugin with named float params behind the bridge's plugins.* calls."""

    def __init__(self, name: str = "Sytrus") -> None:
        self.name = name
        self.values = {i: round(0.3 + 0.04 * i, 4) for i in range(len(PARAM_NAMES))}
        self.undo: list[str] = []

    def call(self, method: str, **p: Any) -> Any:
        if method == "plugins.name":
            return {"name": self.name}
        if method == "plugins.paramCount":
            return {"count": len(PARAM_NAMES)}
        if method == "plugins.params":
            off, lim = p["offset"], p["limit"]
            return {"params": [{"idx": i, "name": PARAM_NAMES[i], "value": self.values[i]}
                               for i in range(off, min(len(PARAM_NAMES), off + lim))]}
        if method == "plugins.getParam":
            return {"value": self.values[p["param"]]}
        if method == "plugins.setParam":
            self.values[p["param"]] = float(p["value"])
            return {"ok": True}
        if method == "project.saveUndo":
            self.undo.append(p["name"])
            return {"ok": True}
        raise AssertionError(method)

    def call_batch(self, calls):
        rows = []
        for method, params in calls:
            try:
                rows.append({"ok": True, "result": self.call(method, **params)})
            except Exception as exc:  # noqa: BLE001
                rows.append({"ok": False, "error": str(exc)})
        return rows


def _src_notes() -> list[dict[str, Any]]:
    # Am | F | C | G, one whole-bar triad each.
    chords = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)]
    return [{"midi": m, "time_bars": float(b), "duration_bars": 1.0, "velocity": 0.8}
            for b, triad in enumerate(chords) for m in triad]


def _kicks() -> list[dict[str, Any]]:
    return [{"midi": 36, "time_bars": b + s / 16, "duration_bars": 0.0625, "velocity": 1.0}
            for b in range(4) for s in (0, 7, 10)]


# ---------------------------------------------------------------------------
# TakesStore
# ---------------------------------------------------------------------------


def test_store_register_list_keep_discard_flow(tmp_path):
    store = variations.TakesStore()
    batch = store.register_batch(kind="compose", label="bass x3",
                                 takes=[{"label": f"bass_v{i}", "seed": i, "pattern_index": 4 + i,
                                         "owned_pattern": True} for i in range(1, 4)])
    ids = [t["take_id"] for t in batch["takes"]]
    assert [t["index"] for t in batch["takes"]] == [1, 2, 3]
    assert all(t["status"] == "pending" for t in batch["takes"])
    assert len(store.list_takes()) == 3

    bridge = FakePatterns(used=7)
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"")
    res = store.keep_take(ids[1], call_bridge=bridge, flp_path=flp)
    assert res["ok"] and res["take"]["status"] == "kept"
    assert sorted(res["discarded"]) == [ids[0], ids[2]]
    assert sorted(p["index"] for p in bridge.methods("patterns.clear")) == [5, 7]
    assert bridge.methods("patterns.select") == [{"index": 6}]
    assert store.list_takes() == []
    statuses = {t["take_id"]: t["status"] for t in store.list_takes(include_resolved=True)}
    assert statuses == {ids[0]: "discarded", ids[1]: "kept", ids[2]: "discarded"}
    mem = project_memory.load_memory(flp_path=flp)
    assert res["memory_path"] == str(project_memory.memory_path(flp))
    assert not res.get("warnings")
    assert mem["decisions"][-1]["details"]["take_id"] == ids[1]
    assert "Kept bass_v2" in mem["decisions"][-1]["summary"]

    again = store.keep_take(ids[1], log_memory=False)
    assert again["already_kept"] is True
    with pytest.raises(ValueError, match="discarded"):
        store.keep_take(ids[0])
    with pytest.raises(ValueError, match="kept take"):
        store.discard_take(ids[1])
    with pytest.raises(ValueError, match="Unknown take"):
        store.keep_take("nope-1")


def test_keep_without_discarding_and_switching_the_kept_take():
    store = variations.TakesStore()
    batch = store.register_batch(kind="compose", takes=[{"label": "a"}, {"label": "b"}, {"label": "c"}])
    a, b, _c = (t["take_id"] for t in batch["takes"])
    store.keep_take(a, discard_others=False, log_memory=False)
    store.keep_take(b, discard_others=False, log_memory=False)
    status = {t["label"]: t["status"] for t in store.list_takes(include_resolved=True)}
    assert status == {"a": "pending", "b": "kept", "c": "pending"}


def test_discard_clears_only_patterns_we_created():
    store = variations.TakesStore()
    batch = store.register_batch(kind="compose", takes=[
        {"label": "mine", "pattern_index": 9, "owned_pattern": True},
        {"label": "theirs", "pattern_index": 1},
    ])
    bridge = FakePatterns()
    r1 = store.discard_take(batch["takes"][0]["take_id"], call_bridge=bridge)
    r2 = store.discard_take(batch["takes"][1]["take_id"], call_bridge=bridge)
    assert r1["cleared_pattern"] == 9 and r2["cleared_pattern"] is None
    assert bridge.methods("patterns.clear") == [{"index": 9}]


def test_bridge_errors_are_collected_not_raised():
    store = variations.TakesStore()
    batch = store.register_batch(kind="compose", takes=[
        {"label": "a", "pattern_index": 3, "owned_pattern": True},
        {"label": "b", "pattern_index": 4, "owned_pattern": True},
    ])
    bridge = FakePatterns()
    bridge.fail = {"patterns.clear"}
    res = store.keep_take(batch["takes"][0]["take_id"], call_bridge=bridge, log_memory=False)
    assert res["ok"] is False and "unsafe" in res["bridge_errors"][0]
    assert res["take"]["status"] == "kept"


def _three_takes(store):
    batch = store.register_batch(kind="compose", takes=[
        {"label": n, "pattern_index": 4 + i, "owned_pattern": True} for i, n in enumerate("abc")
    ])
    return [t["take_id"] for t in batch["takes"]]


def _statuses(store):
    return {t["take_id"]: t["status"] for t in store.list_takes(include_resolved=True)}


def test_other_takes_survive_a_winner_that_fl_did_not_take():
    store = variations.TakesStore()
    a, b, c = _three_takes(store)
    bridge = FakePatterns(used=7)
    bridge.fail = {"patterns.select"}
    res = store.keep_take(b, call_bridge=bridge, log_memory=False)
    assert not res["ok"] and res["discarded"] == [] and "left alone" in res["warnings"][-1]
    assert bridge.methods("patterns.clear") == []
    assert _statuses(store) == {a: "pending", b: "kept", c: "pending"}

    bridge.fail = set()
    again = store.keep_take(b, call_bridge=bridge, log_memory=False)
    assert again["ok"] and sorted(again["discarded"]) == sorted([a, c])
    assert sorted(again["applied"]["cleared_patterns"]) == [4, 6]
    used = [action for action, _ in bridge.calls if action in ("patterns.select", "patterns.clear")]
    assert used == ["patterns.select", "patterns.select", "patterns.clear", "patterns.clear"]


@pytest.mark.parametrize("outcome", [False, OSError("disk full")])
def test_other_takes_survive_a_commit_that_failed(outcome):
    store = variations.TakesStore()
    a, b, c = _three_takes(store)
    bridge = FakePatterns(used=7)

    def commit(take, kind):
        assert take["take_id"] == b and kind == "compose"
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    if isinstance(outcome, Exception):
        with pytest.raises(OSError, match="disk full"):
            store.keep_take(b, call_bridge=bridge, log_memory=False, before_discard=commit)
    else:
        assert store.keep_take(b, call_bridge=bridge, log_memory=False, before_discard=commit)["discarded"] == []
    assert bridge.methods("patterns.clear") == []
    assert _statuses(store) == {a: "pending", b: "kept", c: "pending"}


def test_console_payload_is_compact_and_newest_first(tmp_path):
    store = variations.TakesStore()
    wav = tmp_path / "t.wav"
    wav.write_bytes(b"RIFF")
    store.register_batch(kind="compose", takes=[{"label": "old", "notes": [{"midi": 1}], "note_count": 1}])
    store.register_batch(kind="plugin", takes=[{"label": "new", "snapshot_name": "s_v1", "audio_path": str(wav),
                                                "param_summary": {"changed": 2, "top": [
                                                    {"control": "filter_cutoff", "delta": 0.1}]}}])
    rows = store.console_takes_payload()
    assert [r["label"] for r in rows] == ["new", "old"]
    assert "notes" not in rows[1]
    assert "audio_uri" not in rows[0] and rows[0]["audio_path"] == str(wav)
    assert "filter_cutoff" in rows[0]["summary"]
    assert rows[1]["summary"].startswith("1 notes")


def test_store_is_thread_safe_and_bounded():
    store = variations.TakesStore(max_batches=50)

    def worker():
        for _ in range(20):
            b = store.register_batch(kind="compose", takes=[{"label": "x"}, {"label": "y"}])
            store.list_takes()
            try:
                store.keep_take(b["takes"][0]["take_id"], log_memory=False)
            except ValueError:
                pass  # evicted by another thread

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({t["batch_id"] for t in store.list_takes(include_resolved=True)}) == 50


def test_get_takes_store_is_process_wide():
    assert variations.get_takes_store() is variations.get_takes_store()


def test_register_validates_kind():
    with pytest.raises(ValueError):
        variations.TakesStore().register_batch(kind="video", takes=[{}])
    with pytest.raises(ValueError):
        variations.TakesStore().register_batch(kind="plugin", takes=[])


# ---------------------------------------------------------------------------
# Compose variations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["bass_locked", "countermelody", "harmony_pad"])
def test_compose_takes_are_distinct(role):
    store = variations.TakesStore()
    res = variations.generate_compose_variations(role=role, count=6, source_notes=_src_notes(),
                                                 kick_notes=_kicks(), dry_run=True, store=store)
    takes = res["takes"]
    assert len(takes) == 6 and res["staged"] is False
    prints = {variations._fingerprint(t["notes"]) for t in takes}
    assert len(prints) == 6
    assert len({t["treatment"] for t in takes}) == 6
    assert all(t["notes"] and t["notes_preview"] for t in takes)
    for t in takes:
        assert all(0 <= n["time_bars"] < 4 and 0 <= n["midi"] <= 127 for n in t["notes"])
    assert res["console_takes"][0]["batch_id"] == res["batch_id"]
    assert store.get_batch(res["batch_id"])["meta"]["role"] == role


def test_compose_without_source_uses_a_default_progression():
    res = variations.generate_compose_variations(role="harmony_pad", count=2, key="C", scale="major",
                                                 dry_run=True, store=variations.TakesStore())
    assert res["key"] == "C major" and res["progression"].startswith("C | G | Am | F")


def test_drum_variation_needs_source_notes():
    with pytest.raises(ValueError, match="drum notes"):
        variations.generate_compose_variations(role="drum_variation", dry_run=True)
    drums = _kicks() + [{"midi": 38, "time_bars": b + 0.5, "duration_bars": 0.0625, "velocity": 0.9}
                        for b in range(4)]
    res = variations.generate_compose_variations(role="drum_variation", count=3, source_notes=drums,
                                                 dry_run=True, store=variations.TakesStore())
    assert len({variations._fingerprint(t["notes"]) for t in res["takes"]}) == 3


@pytest.mark.parametrize("count", [1, 7, True, 3.0])
def test_count_is_validated(count):
    with pytest.raises(ValueError, match="count"):
        variations.generate_compose_variations(role="countermelody", count=count, dry_run=True)


def test_compose_staging_creates_patterns_stages_and_captures(tmp_path):
    bridge = FakePatterns(used=2)
    staged: list[dict[str, Any]] = []

    def stage(notes, *, channel=None, pattern=None):
        staged.append({"n": len(notes), "channel": channel, "pattern": pattern})
        return {"ok": True}

    def capture(take, *, output_dir=None):
        path = Path(output_dir) / f"{take['label']}.wav"
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes(b"\x00\x00" * 2205)
        return {"ok": True, "path": str(path)}

    store = variations.TakesStore()
    res = variations.generate_compose_variations(
        role="bass_locked", count=3, source_notes=_src_notes(), kick_notes=_kicks(), call_bridge=bridge,
        stage_notes_fn=stage, capture_fn=capture, target_channel=4, output_dir=tmp_path, store=store)
    assert res["staged"] is True
    assert [p["name"] for p in bridge.methods("patterns.create")] == ["bass_locked_v1", "bass_locked_v2",
                                                                       "bass_locked_v3"]
    assert [s["pattern"] for s in staged] == [3, 4, 5]
    assert {s["channel"] for s in staged} == {4}
    assert [t["pattern_index"] for t in res["takes"]] == [3, 4, 5]
    assert all(t["owned_pattern"] for t in res["takes"])
    assert len(res["_media"]) == 3 and res["_media"][0]["kind"] == "audio"
    assert bridge.methods("patterns.select") == [{"index": 3}]

    keep = store.keep_take(res["takes"][2]["take_id"], call_bridge=bridge, log_memory=False)
    assert sorted(p["index"] for p in bridge.methods("patterns.clear")) == [3, 4]
    assert keep["applied"]["selected_pattern"] == 5


def test_compose_clones_the_base_pattern():
    bridge = FakePatterns(used=5)
    res = variations.generate_compose_variations(
        role="countermelody", count=2, source_notes=_src_notes(), call_bridge=bridge,
        stage_notes_fn=lambda notes, **kw: {"ok": True}, base_pattern=2, store=variations.TakesStore())
    clones = bridge.methods("patterns.clone")
    assert [c["index"] for c in clones] == [2, 2]
    assert [c["new_name"] for c in clones] == ["countermelody_v1", "countermelody_v2"]
    assert [t["pattern_index"] for t in res["takes"]] == [6, 7]


def test_compose_dry_run_and_half_wiring_touch_nothing():
    bridge = FakePatterns()
    res = variations.generate_compose_variations(role="countermelody", source_notes=_src_notes(),
                                                 call_bridge=bridge, stage_notes_fn=lambda *a, **k: None,
                                                 dry_run=True, store=variations.TakesStore())
    assert bridge.calls == [] and res["staged"] is False
    res2 = variations.generate_compose_variations(role="countermelody", source_notes=_src_notes(),
                                                  call_bridge=bridge, store=variations.TakesStore())
    assert bridge.calls == [] and any("stage_notes_fn" in w for w in res2["warnings"])


# ---------------------------------------------------------------------------
# Plugin variations
# ---------------------------------------------------------------------------


def test_plugin_variations_dry_run_is_pure_in_memory():
    plugin = FakePlugin()
    before = dict(plugin.values)
    store = variations.TakesStore()
    res = variations.generate_plugin_variations(call_bridge=plugin, index=3, count=4, amount=0.3, dry_run=True,
                                                store=store)
    assert plugin.values == before
    assert res["dry_run"] is True and res["active_take_id"] is None
    assert res["baseline_snapshot"] is None
    assert len(res["takes"]) == 4
    assert not plugin.undo  # dry_run must not mutate FL or push undo
    for t in res["takes"]:
        assert t["param_summary"]["changed"] > 0
        assert "level" not in t["param_summary"]["groups"] and "pitch" not in t["param_summary"]["groups"]
    # Live run writes tagged snapshots that are independent mutations of the same baseline.
    live = variations.generate_plugin_variations(call_bridge=plugin, index=3, count=4, amount=0.3, dry_run=False,
                                                 store=variations.TakesStore())
    names = [t["snapshot_name"] for t in live["takes"]]
    assert len(set(names)) == 4 and all(n.startswith("Sytrus_") and n.endswith(f"_v{i}")
                                        for i, n in enumerate(names, 1))
    assert live["baseline_snapshot"].startswith("Sytrus_") and live["baseline_snapshot"].endswith("_base")
    assert plugin.undo
    from fl_studio_mcp import sound_design

    snaps = [sound_design.load_patch_snapshot(n)["params"] for n in names]
    assert len({tuple(sorted(s.items())) for s in snaps}) == 4
    base = sound_design.load_patch_snapshot(live["baseline_snapshot"])["params"]
    plan2 = sound_design.plan_mutate_patch(
        sound_design.map_plugin_controls(FakePlugin(), index=3), amount=0.3, seed=102)
    touched2 = {str(c["param"]): c["after"] for c in plan2["changes"]}
    for k, v in snaps[1].items():
        assert v == pytest.approx(touched2.get(k, base[k]), abs=1e-4)


def test_plugin_variations_keep_restores_the_winner():
    plugin = FakePlugin()
    store = variations.TakesStore()
    res = variations.generate_plugin_variations(call_bridge=plugin.call, index=0, count=3, store=store)
    assert res["active_take_id"] == res["takes"][-1]["take_id"]
    from fl_studio_mcp import sound_design

    winner = res["takes"][0]
    keep = store.keep_take(winner["take_id"], call_bridge=plugin.call, log_memory=False)
    assert keep["ok"], keep
    want = sound_design.load_patch_snapshot(winner["snapshot_name"])["params"]
    assert {str(k): round(v, 5) for k, v in plugin.values.items()} == pytest.approx(want)
    assert len(keep["discarded"]) == 2


def test_plugin_variations_restore_baseline_after_a_failure():
    plugin = FakePlugin()
    before = dict(plugin.values)
    real = plugin.call
    reads = {"n": 0}

    # The full parameter read behind each snapshot save: mapping (1), baseline (2), v1 (3).
    # Failing the v2 snapshot leaves v1/v2 writes applied, which must be rolled back.
    def call(method, **p):
        if method == "plugins.params":
            reads["n"] += 1
            if reads["n"] == 4:
                raise RuntimeError("bridge timeout")
        return real(method, **p)

    plugin.call = call  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="timeout"):
        variations.generate_plugin_variations(call_bridge=plugin, index=1, count=3, store=variations.TakesStore())
    assert plugin.values == before


def test_plugin_variations_validate_arguments():
    plugin = FakePlugin()
    with pytest.raises(ValueError, match="count"):
        variations.generate_plugin_variations(call_bridge=plugin, index=0, count=8)
    with pytest.raises(ValueError, match="amount"):
        variations.generate_plugin_variations(call_bridge=plugin, index=0, amount=0.9)
    with pytest.raises(ValueError, match="location"):
        variations.generate_plugin_variations(call_bridge=plugin, index=0, location="playlist")
    with pytest.raises(ValueError, match="call_bridge"):
        variations.generate_plugin_variations(call_bridge=None, index=0)


def test_keep_plugin_take_refuses_a_different_plugin():
    plugin = FakePlugin()
    store = variations.TakesStore()
    res = variations.generate_plugin_variations(call_bridge=plugin, index=0, count=2, store=store)
    plugin.name = "3x Osc"
    keep = store.keep_take(res["takes"][0]["take_id"], call_bridge=plugin, log_memory=False)
    assert keep["ok"] is False and "Sytrus" in keep["bridge_errors"][0]


def test_takes_store_merges_per_take_id_without_clobbering_peers(tmp_path: Path):
    state_root = tmp_path / "takes_merge"
    s1 = variations.TakesStore(persist=True, state_dir=state_root)
    batch = s1.register_batch(
        kind="compose",
        label="shared x3",
        takes=[
            {"label": "v1", "pattern_index": 2, "owned_pattern": True},
            {"label": "v2", "pattern_index": 3, "owned_pattern": True},
            {"label": "v3", "pattern_index": 4, "owned_pattern": True},
        ],
    )
    bid = batch["batch_id"]
    t1, t2, t3 = (t["take_id"] for t in batch["takes"])

    # Peer loads the batch before either peer resolves anything.
    s2 = variations.TakesStore(persist=True, state_dir=state_root)

    # Peer 1 discards t1; Peer 2 keeps t2 (without discarding others).
    s1.discard_take(t1)
    s2.keep_take(t2, discard_others=False, log_memory=False)

    reloaded = variations.TakesStore(persist=True, state_dir=state_root)
    statuses = {t["take_id"]: t["status"] for t in reloaded.get_batch(bid)["takes"]}
    assert statuses == {t1: "discarded", t2: "kept", t3: "pending"}

    # Switching the kept take on a persisted store demotes the previous winner cleanly.
    reloaded.keep_take(t3, discard_others=False, log_memory=False)
    after_switch = variations.TakesStore(persist=True, state_dir=state_root)
    switched = {t["take_id"]: t["status"] for t in after_switch.get_batch(bid)["takes"]}
    assert switched == {t1: "discarded", t2: "pending", t3: "kept"}


def test_takes_store_clear_persists_tombstones_blocks_resurrection_and_catches_oserror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
):
    state_root = tmp_path / "takes_clear"
    s1 = variations.TakesStore(persist=True, state_dir=state_root)
    b1 = s1.register_batch(kind="compose", label="Old Batch", takes=[{"label": "a"}, {"label": "b"}])

    s2 = variations.TakesStore(persist=True, state_dir=state_root)
    s2.clear()
    saved = state_store.load_state("takes", base_dir=state_root)
    assert saved is not None
    assert saved["batches"] == []
    assert isinstance(saved.get("cleared_at"), float)
    assert b1["batch_id"] in saved.get("cleared_batch_ids", [])

    # Stale s1 still holds b1 in memory; registering b2 MUST NOT resurrect b1 on disk!
    b2 = s1.register_batch(kind="compose", label="New Batch", takes=[{"label": "c"}, {"label": "d"}])
    reloaded = variations.TakesStore(persist=True, state_dir=state_root)
    labels = {t["label"] for t in reloaded.list_takes(include_resolved=True)}
    assert labels == {"c", "d"}
    assert reloaded.get_batch(b2["batch_id"])["label"] == "New Batch"
    with pytest.raises(ValueError, match="Unknown takes batch"):
        reloaded.get_batch(b1["batch_id"])

    # OSError during persistence is caught cleanly without crashing callers.
    monkeypatch.setattr(
        variations.state_store,
        "update_state",
        lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("disk read-only")),
    )
    b3 = reloaded.register_batch(kind="compose", label="Mem Fallback", takes=[{"label": "e"}, {"label": "f"}])
    assert b3["label"] == "Mem Fallback"
    reloaded.clear()
