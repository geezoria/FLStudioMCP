"""Verify adapter behavior through public operations, including recovery after a lost reply."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from fl_studio_mcp import mix_session, sound_design, variations
from fl_studio_mcp.tools import plugins
from test_fl_windows import Registrar


class Host:
    """Offsets select rows, parameter IDs select controls. Some adapters only page directly."""

    def __init__(self, mode):
        self.mode = mode
        self.rows = [dict(idx=10, name="Filter 1 Cutoff", value=.25, value_string="25%"),
                     dict(idx=12, name="Unmapped Widget", value=.41, value_string="41%")]
        self.fault = None
        self.interrupt_at = None
        self.writes = []
        self.reads = []
        self.calls = []

    def call(self, action, **p):
        self.calls.append(action)
        if action == "project.metadata":
            return {"mixer_tracks": 2, "title": "Session"}
        if action == "mixer.checkpointTrack":
            return {"index": 0, "name": "Master", "routes": {}, "eq": {},
                    "slots": {"0": {"name": "Serum", "enabled": True, "mix": .8}}}
        if action == "project.saveUndo":
            return {"ok": True}
        if action == "plugins.name":
            return {"name": "Serum"}
        if action == "plugins.paramCount":
            return {"count": len(self.rows)}
        if action == "plugins.params":
            start = p.get("offset", 0)
            items = deepcopy(self.rows[start:start + p.get("limit", 128)])
            total = len(self.rows)
            if self.writes:
                if self.fault == "count":
                    total += 1
                if self.fault == "moved":
                    items[0]["idx"] += 1
                if self.fault == "label":
                    items[0]["name"] = "Replacement"
            for row in items:
                i = row["idx"]
                if i not in p.get("value_indices", [i]):
                    row.pop("value")
                    continue
                self.reads.append((len(self.writes), i))
                if self.interrupt_at and len(self.writes) >= self.interrupt_at:
                    if self.fault == "target" and i == 10:
                        raise RuntimeError("unreadable cutoff")
                    if i == 12 and (len(self.writes) < 2 * self.interrupt_at or self.fault == "persistent"):
                        raise RuntimeError("unreadable sibling")
            return {"total": total, "params": items}
        if action in ("plugins.getParam", "plugins.setParam"):
            row = next(r for r in self.rows if r["idx"] == p["param"])
            if action == "plugins.setParam":
                self.writes.append(p["param"])
                if self.fault != "ignored":
                    row["value"] = p["value"]
            return {"ok": True, **row}
        raise AssertionError(action)

    def call_batch(self, actions):
        replies = []
        for action, p in actions:
            if action == "plugins.params" and self.mode == "empty":
                result = {"total": 0, "params": []}
            else:
                result = self.call(action, **p)
                if action == "plugins.params" and self.fault == "conflict":
                    result["params"][0]["name"] = "Another layout"
            replies.append({"ok": True, "result": result})
        if actions[0][0] == "plugins.setParam" and len(self.writes) == self.interrupt_at:
            raise TimeoutError("lost reply")
        return replies


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "map.json"))
    monkeypatch.setenv("FLMCP_CHECKPOINT_DIR", str(tmp_path / "checkpoints"))
    reg = Registrar()
    plugins.register(reg)
    return reg.tools


@pytest.mark.parametrize("mode", ["forward", "empty"])
@pytest.mark.parametrize("case", ["changed", "late", "duplicate", "layout", "empty"])
def test_adapter_checkpoint(api, monkeypatch, mode, case):
    host = Host(mode)
    monkeypatch.setattr(mix_session, "get_client", lambda: host)
    if case == "late":
        host.rows.extend(dict(idx=500+i*3, name=f"Macro {i}", value=.42) for i in range(130))
    if case == "duplicate":
        host.rows[-1]["idx"] = 10
        with pytest.raises(ValueError):
            mix_session.save("First")
        assert not mix_session._path("First").exists()
        return
    if case == "empty":
        host.rows.clear()
        assert mix_session.save("First") and not mix_session.diff("First")["changes"]
        return
    mix_session.save("First")
    target = host.rows[-1 if case == "late" else 0]
    original = deepcopy(host.rows)
    target["value"] = .86
    if case == "layout":
        host.rows[1]["name"] = "Changed"
        assert not mix_session.restore("First")["ok"] and not host.writes
        return
    assert len(mix_session.diff("First")["changes"]) == 1
    assert mix_session.restore("First")["ok"]
    assert host.writes == [target["idx"]] and host.rows == original
    assert not mix_session.diff("First")["changes"]


@pytest.mark.parametrize("operation", ["checkpoint", "patch"])
def test_adapter_disagreement(api, monkeypatch, operation):
    host = Host("forward")
    host.fault = "conflict"
    monkeypatch.setattr(mix_session, "get_client", lambda: host)
    monkeypatch.setattr(plugins, "get_client", lambda: host)
    with pytest.raises(ValueError):
        if operation == "checkpoint":
            mix_session.save("First")
        else:
            api["plugin_patch_morph"](action="snapshot", name="First", index=0)
    assert not host.writes


@pytest.mark.parametrize("kind", ["absent", "none"])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("operation", ["patch", "map"])
def test_direct_only_reader(api, monkeypatch, kind, sparse, operation):
    host = Host("forward")
    if not sparse:
        for i, row in enumerate(host.rows):
            row["idx"] = i
    client = SimpleNamespace(call=host.call)
    if kind == "none":
        client.call_batch = None
    monkeypatch.setattr(plugins, "get_client", lambda: client)
    if operation == "patch":
        api["plugin_patch_morph"](action="snapshot", name="First", index=0)
        assert sound_design.load_patch_snapshot("First")["params"] == {
            str(r["idx"]): r["value"] for r in host.rows}
    else:
        result = api["plugin_map_controls"](index=0, refresh=True)
        assert result["controls"]["filter_cutoff"]["value"] == .25
    assert not host.writes


@pytest.mark.parametrize("mode", ["forward", "empty"])
@pytest.mark.parametrize("fault", [None, "count", "moved", "label", "ignored"])
def test_adapter_semantic_readback(api, monkeypatch, mode, fault):
    host = Host(mode)
    host.rows[0]["name"] = "Fil Cutoff"
    host.fault = fault
    monkeypatch.setattr(plugins, "get_client", lambda: host)
    result = api["plugin_shape_sound"](channel=0, controls={"cutoff": .86})
    assert host.writes == [10]
    assert result["ok"] == result["all_verified"] == (fault is None)
    if not fault:
        assert result["applied"][0]["after"] == .86 and (1, 10) in host.reads


@pytest.mark.parametrize("mode", ["forward", "empty"])
@pytest.mark.parametrize("route", ["design", "variation"])
@pytest.mark.parametrize("fault", [None, "target", "label", "persistent"])
def test_adapter_recovery(api, monkeypatch, mode, route, fault):
    host = Host(mode)
    host.fault = fault
    host.interrupt_at = 1
    monkeypatch.setattr(plugins, "get_client", lambda: host)
    monkeypatch.setattr(sound_design, "audition_channel_sound", lambda *a, **k: dict(
        ok=True, silent=False, centroid_hz=500., attack_ms=90., sub_ratio=.35,
        high_ratio=.12, crest_db=7., stereo_width=.2))
    if route == "design":
        result = api["plugin_design_to_target"](channel=0, intent="bright_lead",
                                               max_iterations=1, dry_run=False)
        assert not result["ok"] and "lost reply" in result["apply_error"]
        verified = result["rolled_back_to_best"]
    else:
        with pytest.raises((RuntimeError, ValueError, TimeoutError), match="lost reply") as error:
            variations.generate_plugin_variations(call_bridge=host, index=0, count=2,
                                                  store=variations.TakesStore())
        verified = "Could not restore baseline" not in str(error.value)
    if fault in ("target", "label"):
        assert host.writes == [10]
    else:
        assert host.writes == [10, 10]
        assert host.rows[0]["value"] == .25 and host.rows[1]["value"] == .41
        assert (1, 12) not in host.reads and (2, 12) in host.reads
    assert verified == (fault is None)


@pytest.mark.parametrize("mode", ["forward", "empty"])
def test_adapter_second_batch(api, monkeypatch, mode):
    host = Host(mode)
    host.rows.extend(dict(idx=500+i*3, name=f"Macro {i}", value=.25) for i in range(132))
    selected = [r for r in host.rows if r["idx"] != 12][:33] + host.rows[-1:]
    host.interrupt_at = len(selected)
    ids = [r["idx"] for r in selected]
    monkeypatch.setattr(sound_design, "classify_parameters", lambda rows: {
        str(i): {"idx": i, "name": r["name"], "group": "filter"} for i, r in zip(ids, selected)
    })
    monkeypatch.setattr(sound_design, "plan_mutate_patch", lambda *a, **k: {
        "changes": [dict(param=i, after=.5) for i in ids]})
    with pytest.raises((RuntimeError, TimeoutError), match="lost reply") as error:
        variations.generate_plugin_variations(call_bridge=host, index=0, count=2, store=variations.TakesStore())
    assert host.writes == ids * 2 and all(r["value"] == .25 for r in selected)
    assert "Could not restore baseline" not in str(error.value)
    assert (2 * len(ids), 12) in host.reads


class TestPageFormats:
    """Keep the original direct and split-count formats on the same path as native pages."""

    @pytest.fixture(params=["index", "separate", "both"])
    def pages(self, request, monkeypatch):
        send = Host.call

        def call(self, action, **p):
            page = send(self, action, **p)
            if action == "plugins.params":
                if request.param in ("index", "both"):
                    for row in page["params"]:
                        row["index"] = row.pop("idx")
                if request.param in ("separate", "both"):
                    page.pop("total")
            return page

        monkeypatch.setattr(Host, "call", call)

    @pytest.mark.parametrize("mode", ["forward", "empty"])
    @pytest.mark.parametrize("operation", ["checkpoint", "patch", "shape", "recovery", "variation", "long"])
    def test_roundtrip(self, api, monkeypatch, pages, operation, mode):
        if operation == "checkpoint":
            test_adapter_checkpoint(api, monkeypatch, mode, "late")
        elif operation == "patch":
            host = Host(mode)
            monkeypatch.setattr(plugins, "get_client", lambda: host)
            assert api["plugin_map_controls"](index=0)["controls"]["filter_cutoff"]["value"] == .25
            api["plugin_patch_morph"](action="snapshot", name="First", index=0)
            assert sound_design.load_patch_snapshot("First")["params"] == {"10": .25, "12": .41}
        elif operation == "shape":
            test_adapter_semantic_readback(api, monkeypatch, mode, None)
        elif operation == "long":
            test_adapter_second_batch(api, monkeypatch, mode)
        else:
            test_adapter_recovery(api, monkeypatch, mode, "design" if operation == "recovery" else "variation", None)

    @pytest.mark.parametrize("route", ["snapshot", "semantic", "after"])
    @pytest.mark.parametrize("fault", ["aliases", "bool", "negative", "count", "split", "absent", "failed", "short"])
    def test_contradiction(self, api, monkeypatch, route, fault):
        host = Host("forward")
        host.rows[0]["name"] = "Fil Cutoff"
        send = host.call

        def call(action, **p):
            reply = send(action, **p)
            if route == "after" and not host.writes:
                return reply
            if action == "plugins.params":
                item = reply["params"][0]
                if fault == "aliases":
                    item["index"] = item["idx"] + 1
                elif fault == "bool":
                    item["index"] = True
                elif fault == "negative":
                    item["idx"] = -1
                elif fault == "count":
                    reply["count"] = reply["total"] + 1
                elif fault == "short":
                    reply["params"].pop()
                elif fault == "split":
                    reply["count"] = reply.pop("total")
                else:
                    reply.pop("total")
            if action == "plugins.paramCount":
                if fault == "split":
                    return {"count": 3}
                return {} if fault == "absent" else {"ok": False, "error": "failed", "count": 2}
            return reply

        monkeypatch.setattr(host, "call", call)
        monkeypatch.setattr(plugins, "get_client", lambda: host)
        if route == "after":
            result = api["plugin_shape_sound"](channel=0, controls={"cutoff": .86})
            assert host.writes == [10] and not result["ok"] and not result["all_verified"]
        else:
            with pytest.raises(ValueError):
                if route == "snapshot":
                    api["plugin_patch_morph"](action="snapshot", name="First", index=0)
                else:
                    api["plugin_shape_sound"](channel=0, controls={"cutoff": .86})
            assert "project.saveUndo" not in host.calls and not host.writes
