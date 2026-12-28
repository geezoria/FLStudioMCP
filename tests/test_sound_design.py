"""Tests for universal VST/Synth semantic control mapping, sound shaping, and patch morphing."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import sound_design, variations
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import plugins as plugin_tools


def _serum_inventory() -> list[dict]:
    return [
        {"idx": 0, "name": "Master Vol", "value": 0.75, "value_string": "-3.0 dB"},
        {"idx": 1, "name": "Osc A Level", "value": 0.80, "value_string": "80%"},
        {"idx": 2, "name": "Osc A Detune", "value": 0.25, "value_string": "0.25"},
        {"idx": 3, "name": "Osc A WT Pos", "value": 0.40, "value_string": "40%"},
        {"idx": 4, "name": "Osc A Coarse", "value": 0.50, "value_string": "0 st"},
        {"idx": 5, "name": "Sub Osc Level", "value": 0.30, "value_string": "30%"},
        {"idx": 6, "name": "Noise Level", "value": 0.10, "value_string": "10%"},
        {"idx": 7, "name": "Filter 1 Cutoff", "value": 0.50, "value_string": "1.2 kHz"},
        {"idx": 8, "name": "Filter 1 Resonance", "value": 0.20, "value_string": "20%"},
        {"idx": 9, "name": "Filter 1 Drive", "value": 0.10, "value_string": "10%"},
        {"idx": 10, "name": "Filter Env Amt", "value": 0.30, "value_string": "30%"},
        {"idx": 11, "name": "Filter Attack", "value": 0.40, "value_string": "40 ms"},   # must NOT hijack amp_attack!
        {"idx": 12, "name": "LFO Cutoff Mod", "value": 0.10, "value_string": "10%"},    # must NOT hijack filter_cutoff!
        {"idx": 13, "name": "Env 1 Attack", "value": 0.10, "value_string": "5 ms"},
        {"idx": 14, "name": "Env 1 Decay", "value": 0.50, "value_string": "300 ms"},
        {"idx": 15, "name": "Env 1 Sustain", "value": 0.70, "value_string": "70%"},
        {"idx": 16, "name": "Env 1 Release", "value": 0.35, "value_string": "220 ms"},
        {"idx": 17, "name": "Portamento Time", "value": 0.05, "value_string": "10 ms"},
        {"idx": 18, "name": "Distortion Drive", "value": 0.15, "value_string": "15%"},
        {"idx": 19, "name": "Chorus Mix", "value": 0.10, "value_string": "10%"},
        {"idx": 20, "name": "Delay Mix", "value": 0.10, "value_string": "10%"},
        {"idx": 21, "name": "Reverb Mix", "value": 0.15, "value_string": "15%"},
        {"idx": 22, "name": "Stereo Width", "value": 0.50, "value_string": "100%"},
    ]


class FakeSynthClient:
    def __init__(self, plugin_name: str = "Serum"):
        self.plugin_name = plugin_name
        self.params = [dict(p) for p in _serum_inventory()]
        self.param_scans = 0
        self.rows_read = 0

    def call(self, action, **p):
        if action == "plugins.name":
            return {"name": self.plugin_name}
        if action == "plugins.paramCount":
            return {"count": len(self.params)}
        if action == "plugins.findParam":
            self.rows_read += len(self.params)
            return {"matches": [dict(p) for p in self.params if p.get("name") is not None]}
        if action == "plugins.params":
            self.param_scans += 1
            off = p.get("offset", 0)
            lim = p.get("limit", 128)
            self.rows_read += len(self.params[off : off + lim])
            return {"total": len(self.params), "params": self.params[off : off + lim]}
        if action == "plugins.getParam":
            self.rows_read += 1
            row = self.params[p["param"]]
            return {"value": row["value"], "value_string": row["value_string"]}
        return {"ok": True}

    def call_batch(self, actions):
        out = []
        for act, p in actions:
            if act in ("plugins.params", "plugins.name", "plugins.paramCount", "plugins.findParam", "plugins.getParam"):
                out.append({"ok": True, "result": self.call(act, **p)})
            elif act == "plugins.setParam":
                self.params[p["param"]]["value"] = float(p["value"])
                out.append({"ok": True, "result": {}})
            else:
                out.append({"ok": True, "result": {}})
        return out


@pytest.mark.parametrize("forward", [False, True])
@pytest.mark.parametrize("case", ["linked", "manual", "restore", "morph", "mapped", "address", "duplicate", "bad_value", "late"])
def test_sparse_plugin_backup(tmp_path, monkeypatch, forward, case):
    """Direct reads use ordinal offsets but writes use the plug-in's own IDs."""
    from test_fl_windows import Registrar

    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    rows = [{"idx": 10, "name": "Fil Cutoff", "value": .25},
            {"idx": 11, "name": "Unmapped Widget", "value": .41}]
    if case not in ("linked", "manual"):
        rows[0]["name"] = "Filter 1 Cutoff"
        rows += [dict(idx=100+i*2, name="", value=.31) for i in range(129)]
    initial = {str(r["idx"]): r["value"] for r in rows}
    writes = []

    class Adapter(FakeSynthClient):
        def call(self, action, **p):
            if action == "plugins.getParam":
                return dict(next(r for r in rows if r["idx"] == p["param"]))
            if action == "plugins.setParam":
                row = next(r for r in rows if r["idx"] == p["param"])
                writes.append(row["idx"])
                row["value"] = p["value"]
                if case in ("linked", "manual") and row is rows[0]:
                    rows[1]["value"] = .75
                if case == "late" and len(writes) == 32:
                    rows[32]["idx"] += 1
                return {"ok": True}
            return super().call(action, **p)

        def call_batch(self, actions):
            return [{"ok": True, "result": {"params": [], "total": 0}
                     if not forward and a == "plugins.params" else self.call(a, **p)}
                    for a, p in actions]

    def audition(*args, **kwargs):
        if writes:
            raise RuntimeError("interrupted audition")
        return dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

    adapter = Adapter()
    adapter.params = rows
    monkeypatch.setattr(plugin_tools, "get_client", lambda: adapter)
    monkeypatch.setattr(sound_design, "audition_channel_sound", audition)
    reg = Registrar()
    plugin_tools.register(reg)
    patch = reg.tools["plugin_patch_morph"]
    if case in ("linked", "manual"):
        result = reg.tools["plugin_design_to_target"](channel=0, intent="bright_lead",
                                                       max_iterations=1, dry_run=False)
        name = result["backup_snapshot"]
        assert writes == [10, 10] and rows[1]["value"] == .75
        if case == "linked":
            assert not result["ok"] and not result["rolled_back_to_best"]
            return
    elif case in ("duplicate", "bad_value"):
        if case == "duplicate":
            rows[-1]["idx"] = 10
        else:
            rows[-1]["value"] = -1
        with pytest.raises(ValueError):
            patch(action="snapshot", name="A", index=0)
        assert not writes and not (tmp_path / "patches" / "A.json").exists()
        return
    elif case == "mapped":
        sound_design.save_patch_snapshot(adapter, "A", index=0, mapped_only=True)
        assert sound_design.load_patch_snapshot("A")["params"] == {"10": .25}
        return
    else:
        name = patch(action="snapshot", name="A", index=0)["name"]
        for r in rows:
            r["value"] = .75
    assert sound_design.load_patch_snapshot(name)["params"] == initial
    if case in ("address", "late"):
        if case == "address":
            rows[-1]["idx"] += 1
        with pytest.raises(ValueError):
            patch(action="restore", name=name, index=0, dry_run=False)
        assert len(writes) == (32 if case == "late" else 0)
        return
    if case == "morph":
        patch(action="snapshot", name="B", index=0)
        receipt = patch(action="morph", snapshot_a=name, snapshot_b="B", index=0, t=0., dry_run=False)
    else:
        receipt = patch(action="restore", name=name, index=0, dry_run=False)
    assert receipt["ok"] and {str(r["idx"]): r["value"] for r in rows} == initial


def test_classify_parameters_respects_exclusions():
    mapped = sound_design.classify_parameters(_serum_inventory())
    assert mapped["filter_cutoff"]["idx"] == 7
    assert mapped["filter_resonance"]["idx"] == 8
    assert mapped["amp_attack"]["idx"] == 13  # NOT idx 11 (Filter Attack)!
    assert mapped["amp_decay"]["idx"] == 14
    assert mapped["amp_sustain"]["idx"] == 15
    assert mapped["amp_release"]["idx"] == 16
    assert mapped["osc_detune"]["idx"] == 2
    assert mapped["osc_pitch"]["idx"] == 4
    assert mapped["reverb_mix"]["idx"] == 21
    assert mapped["master_volume"]["idx"] == 0


def test_map_cache_shape_mutate_and_morph_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    client_stub = FakeSynthClient("Serum")
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client_stub)
    classify = Mock(wraps=sound_design.classify_parameters)
    monkeypatch.setattr(sound_design, "classify_parameters", classify)

    async def exercise():
        async with Client(build_app()) as mcp:
            # Classify once. Check every live label and value exactly once per call.
            m1 = (await mcp.call_tool("fl_plugins", {"action": "map_controls", "args": {"index": 0}})).structured_content
            assert m1["ok"] and not m1["from_cache"] and m1["mapped_count"] >= 18
            assert client_stub.param_scans == 1 and client_stub.rows_read == len(client_stub.params)
            m2 = (await mcp.call_tool("fl_plugins", {"action": "map_controls", "args": {"index": 0}})).structured_content
            assert m2["ok"] and m2["from_cache"] is True
            classify.assert_called_once()
            assert client_stub.param_scans == 2 and client_stub.rows_read == 2 * len(client_stub.params)

            # Save Snapshot A ("init").
            s_a = (await mcp.call_tool("fl_plugins", {"action": "patch_morph", "args": {"action": "snapshot", "name": "init_pad", "index": 0}})).structured_content
            assert s_a["ok"] and s_a["param_count"] == len(client_stub.params)

            # Shape sound into warm_pad with lock_groups=['amp_env'] -> amp_attack stays untouched!
            orig_attack = client_stub.params[13]["value"]
            shaped = (await mcp.call_tool("fl_plugins", {
                "action": "shape_sound",
                "args": {"index": 0, "intent": "warm_pad", "lock_groups": ["amp_env"], "dry_run": False},
            })).structured_content
            assert shaped["ok"] and shaped["backup_snapshot"].startswith("pre-shape-warm_pad-")
            assert client_stub.params[13]["value"] == orig_attack  # locked!
            assert client_stub.params[21]["value"] > 0.35          # reverb raised!

            # Save Snapshot B ("warm").
            s_b = (await mcp.call_tool("fl_plugins", {"action": "patch_morph", "args": {"action": "snapshot", "name": "warm_pad_v1", "index": 0}})).structured_content
            assert s_b["ok"]

            # Morph halfway (t=0.5) between init_pad and warm_pad_v1!
            morphed = (await mcp.call_tool("fl_plugins", {
                "action": "patch_morph",
                "args": {"action": "morph", "snapshot_a": "init_pad", "snapshot_b": "warm_pad_v1", "t": 0.5, "dry_run": False},
            })).structured_content
            assert morphed["ok"] and morphed["applied_count"] > 0
            # Midpoint of reverb_mix (0.15 and warm value) sits cleanly between them.
            assert 0.15 < client_stub.params[21]["value"] < 0.52

            # Mutate keeps pitch & level locked by default!
            pitch_before = client_stub.params[4]["value"]
            vol_before = client_stub.params[0]["value"]
            mut = (await mcp.call_tool("fl_plugins", {
                "action": "patch_morph",
                "args": {"action": "mutate", "index": 0, "amount": 0.25, "seed": 7, "dry_run": False},
            })).structured_content
            assert mut["ok"] and mut["locked_groups"] == ["level", "pitch"]
            assert client_stub.params[4]["value"] == pitch_before
            assert client_stub.params[0]["value"] == vol_before

            # Restore Snapshot A returns exact initial reverb_mix.
            rest = (await mcp.call_tool("fl_plugins", {
                "action": "patch_morph",
                "args": {"action": "restore", "name": "init_pad", "index": 0, "dry_run": False},
            })).structured_content
            assert rest["ok"] and abs(client_stub.params[21]["value"] - 0.15) < 1e-4

            # Cross-plugin morph fails clearly.
            sa = sound_design.load_patch_snapshot("init_pad")
            sb = {**sa, "plugin": "Vital"}
            with pytest.raises(ValueError, match="different plugins"):
                sound_design.plan_morph_patches(sa, sb, t=0.5)

    run(exercise)


def test_audition_sends_nonzero_midi_velocity_and_stereo_spread_maps_cleanly(tmp_path, monkeypatch):
    from fl_studio_mcp import live_audio, sample_library

    # Regression: "Stereo Spread" must map to stereo_width, never osc_detune.
    mapped = sound_design.classify_parameters([
        {"idx": 0, "name": "Stereo Spread", "value": 0.5},
        {"idx": 1, "name": "Unison Detune", "value": 0.3},
    ])
    assert mapped["stereo_width"]["idx"] == 0
    assert mapped["osc_detune"]["idx"] == 1

    # Regression: audition_channel_sound must pass integer MIDI velocity >= 1 (not 0.85 -> int 0!).
    calls = []

    class AuditionClient:
        def call(self, action, **p):
            calls.append((action, p))
            return {"ok": True}

    wav = tmp_path / "aud.wav"
    wav.write_bytes(b"RIFF")
    monkeypatch.setattr(live_audio, "capture_live", lambda *a, **kw: {"ok": True, "path": str(wav), "temporary": False, "silent_capture": False})
    monkeypatch.setattr(sample_library, "_extract_features", lambda _p: {
        "centroid_hz": 1200.0, "sub_ratio": 0.2, "high_ratio": 0.3,
        "crest_db": 8.0, "rms_dbfs": -14.0, "attack_ms": 10.0,
    })
    res = sound_design.audition_channel_sound(AuditionClient(), channel=0, note=60, velocity=0.85)
    assert res["ok"] is True
    assert calls[0] == ("channels.triggerNote", {"index": 0, "note": 60, "velocity": 108})
    assert calls[1] == ("channels.triggerNote", {"index": 0, "note": 60, "velocity": 0})


def test_patch_morph_restore_rejects_empty_slot(tmp_path, monkeypatch):
    from fl_studio_mcp.tools import plugins as plugins_mod

    monkeypatch.setenv("FLMCP_BRIDGE_DIR", str(tmp_path))
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    class EmptySlotClient:
        def call(self, action, **p):
            if action == "plugins.name":
                return {"ok": False, "error": "no plugin at slot"}
            if action == "plugins.paramCount":
                return {"ok": True, "count": 1}
            if action == "plugins.paramInfo":
                return {"ok": True, "name": "Cutoff", "value": 0.5, "value_str": "50%"}
            return {"ok": True}

    # Save a valid snapshot first, then verify restore fails when live slot is empty.
    snap_client = FakeSynthClient()
    sound_design.save_patch_snapshot(snap_client, "serum_init", index=0)
    monkeypatch.setattr(plugins_mod, "get_client", lambda: EmptySlotClient())

    async def exercise():
        async with Client(build_app()) as mcp:
            res = await mcp.call_tool("fl_plugins", {
                "action": "patch_morph",
                "args": {"action": "restore", "name": "serum_init", "index": 0, "dry_run": True},
            })
            assert res.is_error
            assert "no plugin" in str(res.content).lower()

    run(exercise)


def test_same_name_and_count_cannot_move_a_cutoff_plan_to_master_volume(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    client = FakeSynthClient()
    before = sound_design.map_plugin_controls(client, index=2)
    assert before["controls"]["filter_cutoff"]["idx"] == 7
    client.params[7]["name"], client.params[0]["name"] = client.params[0]["name"], client.params[7]["name"]
    after = sound_design.map_plugin_controls(client, index=2)
    assert not after["from_cache"]
    assert after["controls"]["filter_cutoff"]["idx"] == 0
    assert after["controls"]["filter_cutoff"]["value"] == .75


@pytest.mark.parametrize("warm", [False, True])
def test_bad_value_never_publishes_zero_in_a_patch(tmp_path, monkeypatch, warm):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    client = FakeSynthClient()
    if warm:
        sound_design.map_plugin_controls(client, index=2)
    client.params[7]["value"] = float("nan")
    with pytest.raises(ValueError, match="parameter 7"):
        sound_design.save_patch_snapshot(client, "Lead", index=2, mapped_only=warm)
    assert not (tmp_path / "patches" / "Lead.json").exists()


def test_warm_mapping_observes_new_roles_on_previously_unmapped_controls(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    client = FakeSynthClient()
    client.params = [{"idx": i, "value": .5, "name": label}
                     for i, label in enumerate(["Cutoff", "Macro 1", "Macro 2"])]
    old = sound_design.map_plugin_controls(client, index=0)
    assert old["controls"]["filter_cutoff"]["idx"] == 0
    client.params[1]["name"], client.params[2]["name"] = "Filter 1 Cutoff", "Resonance"
    warm = sound_design.map_plugin_controls(client, index=0)
    fresh = sound_design.map_plugin_controls(client, index=0, refresh=True)
    assert not warm["from_cache"]
    assert warm["controls"] == fresh["controls"]
    assert warm["controls"]["filter_cutoff"]["idx"] == 1
    assert warm["controls"]["filter_resonance"]["idx"] == 2
    assert (sound_design.plan_shape_sound(warm, intent="warm_pad")
            == sound_design.plan_shape_sound(fresh, intent="warm_pad"))


@pytest.mark.parametrize("count", [3, 1025, 16385])
def test_full_patch_keeps_unnamed_rows_and_never_saves_a_prefix(tmp_path, monkeypatch, count):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    client = FakeSynthClient()
    client.params = [{"idx": i, "value": .25, "name": ""} for i in range(count)]
    if count > 3:
        client.params[-1]["name"] = "Filter 1 Cutoff"
    if count > 16384:
        with pytest.raises(ValueError, match="16385"):
            sound_design.save_patch_snapshot(client, "Large", index=0)
        assert not (tmp_path / "patches" / "Large.json").exists() and client.param_scans == 1
        return
    receipt = sound_design.save_patch_snapshot(client, "Large", index=0)
    patch = sound_design.load_patch_snapshot("Large")
    assert receipt["param_count"] == count
    assert patch["params"] == {str(i): .25 for i in range(count)}
    if count > 3:
        assert patch["controls"]["filter_cutoff"]["idx"] == 1024


def test_shape_rejects_layout_change_between_plan_and_backup(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    client = FakeSynthClient()
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)
    original = sound_design.plan_shape_sound
    before = [p["value"] for p in client.params]

    def swap(mapped, **kwargs):
        plan = original(mapped, **kwargs)
        assert any(c["param"] == 7 for c in plan["changes"])
        client.params[7]["name"], client.params[0]["name"] = client.params[0]["name"], client.params[7]["name"]
        return plan

    monkeypatch.setattr(sound_design, "plan_shape_sound", swap)

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            reply = await mcp.call_tool("fl_plugins", {"action": "shape_sound", "args": {
                "index": 0, "intent": "brighter", "dry_run": False}})
            assert reply.is_error and "changed after planning" in reply.content[0].text
            assert before == [p["value"] for p in client.params]

    run(exercise)


@pytest.mark.parametrize("action,count", [("restore", 3), ("morph", 3), ("variation", 1025), ("mapped", 23)])
def test_changed_layout_cannot_retarget_a_saved_patch(tmp_path, monkeypatch, action, count):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    client = FakeSynthClient()
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)
    if action != "mapped":
        client.params = [{"idx": i, "value": .95, "name": f"Macro {i}"} for i in range(count)]
        client.params[-1]["name"] = ""
    sound_design.save_patch_snapshot(client, "old", index=0, mapped_only=action == "mapped")
    client.params[-1].update(name="Master Vol", value=.12)
    sound_design.save_patch_snapshot(client, "current", index=0)
    client.call = Mock(wraps=client.call)
    client.call_batch = Mock(wraps=client.call_batch)

    async def exercise():
        args = (dict(action="morph", snapshot_a="current", snapshot_b="old")
                if action == "morph" else dict(action="restore", name="old"))
        async with Client(build_app(toolsets="compact")) as mcp:
            for dry_run in (False, True):
                reply = await mcp.call_tool("fl_plugins", {"action": "patch_morph", "args": {
                    "index": 0, "dry_run": dry_run, **args}})
                assert reply.is_error and "layout" in reply.content[0].text

    if action == "variation":
        with pytest.raises(ValueError, match="layout"):
            variations.restore_snapshot(client, "old", index=0)
    else:
        run(exercise)
    assert client.params[-1]["value"] == .12
    assert all(c.args[0] != "project.saveUndo" for c in client.call.call_args_list)
    assert all(a != "plugins.setParam" for c in client.call_batch.call_args_list for a, _ in c.args[0])


def test_blank_plugin_cannot_publish_patch(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    client = FakeSynthClient(" \t ")
    with pytest.raises(ValueError, match="(?i)no plugin"):
        sound_design.save_patch_snapshot(client, "Lead", index=0)
    assert not (tmp_path / "patches" / "Lead.json").exists()
    assert not (tmp_path / "cache.json").exists()


@pytest.mark.parametrize("action", ["restore", "morph"])
@pytest.mark.parametrize("legacy", [False, True])
def test_patch_requires_identity_before_any_undo_or_write(tmp_path, monkeypatch, action, legacy):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    client = FakeSynthClient()
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)
    path = Path(sound_design.save_patch_snapshot(client, "lost", index=0)["path"])
    data = json.loads(path.read_text(encoding="utf-8"))
    data["plugin"] = ""
    if legacy:
        data.pop("layout_sha256", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    client.plugin_name = "Different"
    client.params[7]["value"] = .01
    client.call = Mock(wraps=client.call)
    client.call_batch = Mock(wraps=client.call_batch)

    async def exercise():
        args = (dict(action="morph", snapshot_a="lost", snapshot_b="lost")
                if action == "morph" else dict(action="restore", name="lost"))
        async with Client(build_app(toolsets="compact")) as mcp:
            reply = await mcp.call_tool("fl_plugins", {"action": "patch_morph", "args": {
                "index": 0, "dry_run": False, **args}})
            assert reply.is_error and "plugin" in reply.content[0].text.lower()

    run(exercise)
    assert client.params[7]["value"] == .01
    assert all(c.args[0] != "project.saveUndo" for c in client.call.call_args_list)
    assert all(a != "plugins.setParam" for c in client.call_batch.call_args_list for a, _ in c.args[0])


@pytest.mark.parametrize("operation", ["restore", "legacy", "morph"])
@pytest.mark.parametrize("bad", [-1, 1.01, True])
def test_bad_saved_patch_value_cannot_reach_undo(tmp_path, monkeypatch, operation, bad):
    client, _ = _session_synth(tmp_path, monkeypatch)
    sound_design.save_patch_snapshot(client, "before", index=0)
    path = Path(sound_design.save_patch_snapshot(client, "later", index=0)["path"])
    data = json.loads(path.read_text(encoding="utf-8"))
    data["params"]["1"] = bad
    if operation == "legacy":
        data.pop("layout_sha256", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    client.call = Mock(wraps=client.call)
    args = (dict(action="morph", snapshot_a="before", snapshot_b="later")
            if operation == "morph" else dict(action="restore", name="later"))

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            return await mcp.call_tool("fl_plugins", {"action": "patch_morph", "args": {
                "index": 0, "dry_run": False, **args}})

    reply = run(exercise)
    assert not client.writes and all(c.args[0] != "project.saveUndo" for c in client.call.call_args_list)
    assert reply.is_error and "parameter 1" in reply.content[0].text.lower()


def test_legacy_patch_without_layout_still_restores(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    client = FakeSynthClient()
    path = Path(sound_design.save_patch_snapshot(client, "lead", index=0)["path"])
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("layout_sha256", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    client.params[7]["value"] = .01
    assert variations.restore_snapshot(client, "lead", index=0)["ok"]
    assert client.params[7]["value"] == .5


def _late_cutoff(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    client = FakeSynthClient()
    client.params = [{"idx": i, "value": .5, "name": ""} for i in range(2049)]
    client.params[0].update(name="Master Vol", value=.12)
    client.params[-1].update(name="Filter 1 Cutoff", value=.25)
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)

    def swap():
        client.params[0].update(name="Filter 1 Cutoff", value=.25)
        client.params[-1].update(name="Master Vol", value=.12)

    return client, swap


@pytest.mark.parametrize("when", ["baseline", "capture"])
def test_variations_reject_reassigned_controls(tmp_path, monkeypatch, when):
    client, swap = _late_cutoff(tmp_path, monkeypatch)
    original = sound_design.save_patch_snapshot

    def save(client, name, **kwargs):
        if when == "baseline" and name.endswith("_base"):
            swap()
        return original(client, name, **kwargs)

    monkeypatch.setattr(sound_design, "save_patch_snapshot", save)
    with pytest.raises(ValueError, match="layout|changed after planning"):
        variations.generate_plugin_variations(
            call_bridge=client, index=0, count=2, store=variations.TakesStore(),
            capture_fn=lambda *args, **kwargs: swap() if when == "capture" else None,
        )
    assert client.params[-1]["value"] == .12


@pytest.mark.parametrize("swap_at", [1, 2, "shorter"])
def test_design_checks_layout_after_audition_even_on_rollback(tmp_path, monkeypatch, swap_at):
    client, swap = _late_cutoff(tmp_path, monkeypatch)
    calls = []

    def audition(*args, **kwargs):
        calls.append(True)
        if len(calls) == swap_at:
            swap()
        if swap_at == "shorter":
            client.params = client.params[:1]
        return {"ok": True, "silent": len(calls) > 1, "centroid_hz": 500., "attack_ms": 90.,
                "sub_ratio": .35, "high_ratio": .12, "crest_db": 7., "stereo_width": .2}

    monkeypatch.setattr(sound_design, "audition_channel_sound", audition)

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            result = await mcp.call_tool("fl_plugins", {"action": "design_to_target", "args": {
                "channel": 0, "intent": "bright_lead", "max_iterations": 2, "dry_run": False}})
            assert len(calls) == (1 if swap_at == "shorter" else swap_at)
            assert client.params[-1]["value"] == .12
            assert result.is_error or not result.structured_content["ok"]
            assert "layout" in str(result.content).lower()
            assert not (result.structured_content or {}).get("rolled_back_to_best")

    run(exercise)


@pytest.mark.parametrize("operation", ["design", "semantic", "shape", "variations"])
def test_unmapped_change_after_semantic_limit(tmp_path, monkeypatch, operation):
    client, _ = _late_cutoff(tmp_path, monkeypatch)
    client.params[0]["name"] = "Fil Cutoff" if operation == "semantic" else "Filter 1 Cutoff"
    client.params[-1]["name"] = "Macro X"
    if operation == "semantic":
        monkeypatch.setattr(sound_design, "map_plugin_controls", lambda *a, **kw: {"plugin": "Serum", "controls": {}})
    before = [p["value"] for p in client.params]
    original = sound_design.save_patch_snapshot
    saves = []

    def save(*args, **kwargs):
        saves.append(True)
        client.params[-1]["name"] = "Macro Y"
        return original(*args, **kwargs)

    monkeypatch.setattr(sound_design, "save_patch_snapshot", save)
    monkeypatch.setattr(sound_design, "audition_channel_sound", lambda *a, **kw: dict(
        ok=True, silent=False, centroid_hz=500., attack_ms=90., sub_ratio=.35,
        high_ratio=.12, crest_db=7., stereo_width=.2))

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            action, args = ("shape_sound", dict(index=0, intent="brighter")) if operation == "shape" else (
                "design_to_target", dict(channel=0, intent="bright_lead", max_iterations=1))
            result = await mcp.call_tool("fl_plugins", {"action": action, "args": dict(args, dry_run=False)})
            assert result.is_error and "changed" in str(result.content)

    if operation == "variations":
        with pytest.raises(ValueError, match="changed"):
            variations.generate_plugin_variations(call_bridge=client, index=0, count=2, store=variations.TakesStore())
    else:
        run(exercise)
    assert len(saves) == 1 and not list((tmp_path / "patches").glob("*.json"))
    assert [p["value"] for p in client.params] == before


@pytest.mark.parametrize("count", [2, 114, 2049])
def test_design_reads_one_inventory_before_first_audition(tmp_path, monkeypatch, count):
    client, _ = _late_cutoff(tmp_path, monkeypatch)
    client.params = client.params[:count]
    client.params[0]["name"] = "Filter 1 Cutoff"
    # Keep direct requests separate from calls internal to FakeSynthClient.call_batch.
    exchanges = []

    class Observed:
        def call(self, action, **params):
            exchanges.append(action)
            return client.call(action, **params)

        def call_batch(self, actions):
            exchanges.append("batch")
            return client.call_batch(actions)

    def audition(*args, **kwargs):
        raise RuntimeError("stop before backup")

    monkeypatch.setattr(plugin_tools, "get_client", Observed)
    monkeypatch.setattr(sound_design, "audition_channel_sound", audition)

    async def exercise():
        observations = []
        async with Client(build_app(toolsets="compact")) as mcp:
            for _ in range(3):
                exchanges.clear()
                client.rows_read = 0
                result = await mcp.call_tool("fl_plugins", {"action": "design_to_target", "args": {
                    "channel": 0, "intent": "bright_lead", "max_iterations": 1, "dry_run": False}})
                assert result.is_error and "stop before backup" in str(result.content)
                observations.append((len(exchanges), client.rows_read))
        assert observations == [((count + 127) // 128, count)] * 3, observations

    run(exercise)


@pytest.mark.parametrize("semantic_only", [False, True])
@pytest.mark.parametrize("delta", [0., .0001, .00001, .0000001])
def test_design_detects_small_manual_changes(tmp_path, monkeypatch, semantic_only, delta):
    client = FakeSynthClient()
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    if semantic_only:
        monkeypatch.setattr(sound_design, "map_plugin_controls", lambda *a, **kw: {
            "plugin": "Serum", "controls": {}})
    cutoff = client.params[7]
    cutoff.update(name="Fil Cutoff" if semantic_only else "Filter 1 Cutoff",
                  value=.2 if delta else .234567891)
    auditions, writes = [], []
    batch = client.call_batch

    def observe(actions):
        writes.extend(p for a, p in actions if a == "plugins.setParam")
        return batch(actions)

    def audition(*args, **kwargs):
        if not auditions:
            cutoff["value"] += delta
        auditions.append(True)
        return dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

    monkeypatch.setattr(sound_design, "audition_channel_sound", audition)
    monkeypatch.setattr(client, "call_batch", observe)

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            return await mcp.call_tool("fl_plugins", {"action": "design_to_target", "args": {
                "channel": 0, "intent": "bright_lead", "max_iterations": 2, "dry_run": False}})

    result = run(exercise)
    if delta:
        assert not writes, len(writes)
        assert len(auditions) == 1 and cutoff["value"] == .2 + delta
        assert result.is_error and "changed during audition" in str(result.content)
        assert not list((tmp_path / "patches").glob("*.json"))
    else:
        assert not result.is_error and result.structured_content["ok"], result.content
        assert writes and result.structured_content["backup_snapshot"]


def test_failed_backup_cleans_only_its_own_audition(tmp_path, monkeypatch):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    client = FakeSynthClient()
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)
    monkeypatch.setattr(plugin_tools.tempfile, "gettempdir", lambda: str(tmp_path))
    other = tmp_path / "fLMCP_auditions" / "other.wav"
    other.parent.mkdir()
    other.write_bytes(b"keep")

    def audition(*args, output_path, **kwargs):
        output_path.write_bytes(b"scratch")
        return {"path": str(other)}

    monkeypatch.setattr(plugin_tools, "_audition_channel_with_wav", audition)
    monkeypatch.setattr(sound_design, "save_patch_snapshot", Mock(side_effect=PermissionError("read-only")))

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            reply = await mcp.call_tool("fl_plugins", {"action": "shape_sound", "args": {
                "index": 0, "intent": "brighter", "dry_run": False, "audition": True}})
            assert reply.is_error and "read-only" in reply.content[0].text

    run(exercise)
    assert other.read_bytes() == b"keep"
    assert list(other.parent.rglob("*.wav")) == [other]


@pytest.mark.parametrize("case", ["swap", "explicit", "other_path", "partial", "registered", "response_failure"])
def test_variation_recording_ownership(tmp_path, monkeypatch, case):
    from fl_studio_mcp import live_audio

    client = FakeSynthClient()
    store = variations.TakesStore()
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setattr(variations, "get_takes_store", lambda: store)
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)
    monkeypatch.setattr(plugin_tools.tempfile, "gettempdir", lambda: str(tmp_path))
    other = tmp_path / "fLMCP_takes" / "other.wav"
    other.parent.mkdir()
    other.write_bytes(b"keep")
    outputs = []

    def capture(*args, output_path, **kwargs):
        outputs.append(output_path)
        output_path.write_bytes(b"scratch")
        if case == "partial":
            raise RuntimeError("interrupted recording")
        if len(outputs) == 2 and case not in ("registered", "response_failure"):
            client.plugin_name = "Different"
        return {"ok": True, "path": str(other if case == "other_path" else output_path)}

    monkeypatch.setattr(live_audio, "capture_live", capture)
    monkeypatch.setattr(plugin_tools, "_ensure_pcm_wav", lambda path: path)
    args = {"index": 0, "count": 2, "audition": True}
    if case == "explicit":
        args["output_dir"] = str(tmp_path / "producer")
    if case == "response_failure":
        def broken_payload():
            raise RuntimeError("interrupted console response")

        monkeypatch.setattr(store, "console_takes_payload", broken_payload)

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            reply = await mcp.call_tool("fl_plugins", {"action": "variations", "args": args})
            if case == "response_failure":
                assert reply.is_error and "interrupted console response" in str(reply.content)
                assert {Path(t["audio_path"]) for t in store.list_takes()} == set(outputs)
            elif case in ("partial", "registered"):
                assert reply.structured_content["ok"]
                if case == "partial":
                    assert "interrupted recording" in str(reply.structured_content["warnings"])
                else:
                    assert [Path(t["audio_path"]) for t in reply.structured_content["takes"]] == outputs
            else:
                assert reply.is_error and "plugin" in str(reply.content).lower()
                assert not store.list_takes()

    run(exercise)
    assert len(set(outputs)) == 2 and other.read_bytes() == b"keep"
    assert list((tmp_path / "patches").glob("*_base.json"))
    for path in outputs:
        if case in ("registered", "explicit", "response_failure"):
            assert path.read_bytes() == b"scratch"
        else:
            assert not path.exists()


@pytest.mark.parametrize("operation", ["restore", "morph", "variation"])
@pytest.mark.parametrize("replace", ["name", "layout"])
def test_swap_between_write_batches_stops_before_replacement(tmp_path, monkeypatch, operation, replace):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    count = 2049 if operation == "variation" else 33
    written = []

    class ClientWithSwap(FakeSynthClient):
        def call_batch(self, actions):
            result = super().call_batch(actions)
            written.extend(p["param"] for a, p in actions if a == "plugins.setParam")
            if len(written) == 32 and any(a == "plugins.setParam" for a, _ in actions):
                if replace == "name":
                    self.plugin_name = "Different"
                else:
                    self.params[32]["name"] = "Master Volume"
                self.params[32]["value"] = .12
            return result

    client = ClientWithSwap()
    client.params = [dict(idx=i, value=.95, name=f"Macro {i}") for i in range(count)]
    client.params[32]["name"] = ""
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)
    sound_design.save_patch_snapshot(client, "old", index=0)

    async def exercise():
        args = (dict(action="morph", snapshot_a="old", snapshot_b="old")
                if operation == "morph" else dict(action="restore", name="old"))
        async with Client(build_app(toolsets="compact")) as mcp:
            reply = await mcp.call_tool("fl_plugins", {"action": "patch_morph", "args": {
                "index": 0, "dry_run": False, **args}})
            assert reply.is_error and "32" in reply.content[0].text

    if operation == "variation":
        with pytest.raises(ValueError, match="32"):
            variations.restore_snapshot(client, "old", index=0)
    else:
        run(exercise)
    assert written == list(range(32))
    assert client.params[32]["value"] == .12


@pytest.mark.parametrize("operation", ["shape", "design", "variation"])
def test_terminal_capture_cannot_claim_a_replacement_plugin(tmp_path, monkeypatch, operation):
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    client = FakeSynthClient()
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)
    calls = []

    def audition(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            client.plugin_name = "Different"
            for param in client.params:
                param["value"] = .12
            return dict(ok=True, silent=False, centroid_hz=3600., attack_ms=10., sub_ratio=.10,
                        high_ratio=.52, crest_db=10.5, stereo_width=.65, spectral_peakiness=.28)
        return dict(ok=True, silent=False, centroid_hz=500., attack_ms=90., sub_ratio=.35,
                    high_ratio=.12, crest_db=7., stereo_width=.2, spectral_peakiness=.1)

    monkeypatch.setattr(sound_design, "audition_channel_sound", audition)

    async def exercise():
        if operation == "shape":
            action, args = "shape_sound", dict(index=0, intent="brighter", audition=True)
        else:
            action, args = "design_to_target", dict(channel=0, intent="bright_lead", max_iterations=1)
        async with Client(build_app(toolsets="compact")) as mcp:
            reply = await mcp.call_tool("fl_plugins", {"action": action, "args": {**args, "dry_run": False}})
            assert reply.is_error or not reply.structured_content["ok"]
            assert not (reply.structured_content or {}).get("converged")
            assert "plugin" in str(reply.content).lower()

    if operation == "variation":
        with pytest.raises(ValueError, match="plugin"):
            variations.generate_plugin_variations(
                call_bridge=client, index=0, count=2, store=variations.TakesStore(), capture_fn=audition,
            )
    else:
        run(exercise)
    assert len(calls) == 2
    assert all(p["value"] == .12 for p in client.params)


@pytest.mark.parametrize("failure", ["timeout", "truncated", "inner"])
def test_missing_setter_confirmations_are_not_retried(failure):
    client = Mock()
    changes = [dict(param=i, after=.5) for i in range(65)]
    accepted = {"ok": True, "result": {}}
    if failure == "timeout":
        client.call_batch.side_effect = [[accepted] * 32, TimeoutError("no response")]
        with pytest.raises(RuntimeError, match="32 applied, 32 unconfirmed, 1 not attempted"):
            sound_design.apply_param_changes(client, index=0, slot=-1, location="channel", changes=changes)
    else:
        rows = [accepted] * 31
        if failure == "inner":
            rows.append({"ok": True, "result": {"ok": False, "error": "refused"}})
        client.call_batch.side_effect = [[accepted] * 32, rows]
        reports = sound_design.apply_param_changes(client, index=0, slot=-1, location="channel", changes=changes)
        receipt = sound_design.write_receipt(reports, len(changes))
        assert not receipt["ok"] and receipt["applied_count"] == 63 and receipt["unattempted_count"] == 1
        assert receipt["failed_count"] == int(failure == "inner")
        assert receipt["unconfirmed_count"] == int(failure == "truncated")
    assert client.call_batch.call_count == 2


@pytest.mark.parametrize("failure,expected", [("invalid", 0), ("timeout", 32), ("before-second", 32)])
def test_variations_only_reset_dispatched_batches(tmp_path, monkeypatch, failure, expected):
    client, store = _session_synth(tmp_path, monkeypatch)
    client.params = [dict(idx=i, name=f"Macro {i}", value=.2, value_string="0.2") for i in range(33)]
    monkeypatch.setattr(sound_design, "classify_parameters", lambda rows: {
        str(i): {"idx": i, "name": p["name"], "group": "filter"} for i, p in enumerate(rows)
    })
    changes = [dict(param=i, after=.5) for i in range(33)]
    if failure == "invalid":
        changes[-1]["after"] = -1
    monkeypatch.setattr(sound_design, "plan_mutate_patch", lambda *a, **k: {"changes": changes})
    send = client.call_batch

    def interrupt(actions):
        if failure == "before-second" and actions[-1][1].get("offset") == 32:
            raise TimeoutError("interrupted check")
        result = send(actions)
        if failure == "timeout" and len(client.writes) == 32 and actions[0][0] == "plugins.setParam":
            raise TimeoutError("lost reply")
        return result

    monkeypatch.setattr(client, "call_batch", interrupt)
    with pytest.raises((ValueError, RuntimeError), match="Invalid value|interrupted check|lost reply"):
        variations.generate_plugin_variations(call_bridge=client, index=0, count=2, store=store)
    assert [w["param"] for w in client.writes] == list(range(expected)) * 2
    assert all(p["value"] == .2 for p in client.params)
    assert not store.list_takes()


def _session_synth(tmp_path, monkeypatch):
    class TrackedSynth(FakeSynthClient):
        def __init__(self):
            super().__init__()
            self.writes = []
            self.params = [dict(idx=i, name=n, value=.2, value_string="0.2")
                           for i, n in enumerate(("Filter 1 Cutoff", "Filter 1 Resonance"))]

        def call_batch(self, actions):
            replies = super().call_batch(actions)
            self.writes.extend(p for a, p in actions if a == "plugins.setParam")
            return replies

    client = TrackedSynth()
    store = variations.TakesStore()
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "cache.json"))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setattr(variations, "get_takes_store", lambda: store)
    monkeypatch.setattr(plugin_tools, "get_client", lambda: client)
    monkeypatch.setattr(plugin_tools.tempfile, "gettempdir", lambda: str(tmp_path))
    return client, store


def _session_action(action, **kwargs):
    args = {
        "shape_sound": dict(index=0, intent="brighter"),
        "design_to_target": dict(channel=0, intent="bright_lead", max_iterations=1),
        "variations": dict(index=0, count=2),
    }[action]

    async def exercise():
        async with Client(build_app(toolsets="compact")) as mcp:
            return await mcp.call_tool("fl_plugins", {"action": action, "args": {**args, "dry_run": False, **kwargs}})

    return run(exercise)


@pytest.mark.parametrize("action", ["shape_sound", "variations", "design_to_target"])
@pytest.mark.parametrize("fault", ["label", "name"])
def test_post_edit_recovery_names_backup_and_writes(tmp_path, monkeypatch, action, fault):
    from fl_studio_mcp import live_audio

    client, store = _session_synth(tmp_path, monkeypatch)
    if action == "design_to_target":
        client.params = _serum_inventory()
    auditions = []

    def audition(*args, **kwargs):
        auditions.append(len(client.writes))
        if len(auditions) == 2:
            if fault == "label":
                client.params[1]["name"] = "Master Gain"
            else:
                client.plugin_name = "Different"
        return dict(ok=True, silent=False, centroid_hz=500., attack_ms=90., sub_ratio=.35,
                    high_ratio=.12, crest_db=7., stereo_width=.2, spectral_peakiness=.1)

    monkeypatch.setattr(sound_design, "audition_channel_sound", audition)
    monkeypatch.setattr(live_audio, "capture_live", audition)
    reply = _session_action(action, **({} if action == "design_to_target" else {"audition": True}))
    assert len(auditions) == 2 and len(client.writes) == auditions[-1] > 0
    if action != "design_to_target":
        assert len(client.writes) == (2 if action == "shape_sound" else 4)
    assert reply.is_error or not reply.structured_content["ok"]
    assert not store.list_takes()
    pattern = {"shape_sound": "pre-shape-*", "variations": "*_base", "design_to_target": "pre-design-*"}[action]
    path, = (tmp_path / "patches").glob(pattern + ".json")
    text = reply.content[0].text
    assert "no edits applied" not in text.lower()
    assert path.stem in text and f"{len(client.writes)} acknowledged" in text, text
    assert ("layout" if fault == "label" else "Different") in text
    assert sound_design.load_patch_snapshot(path.stem)["plugin"] == "Serum"


@pytest.mark.parametrize("stage", ["audition", "second_snapshot", "registered"])
def test_interrupted_edit_recovery(tmp_path, monkeypatch, stage):
    client, store = _session_synth(tmp_path, monkeypatch)
    if stage == "audition":
        def listen(*args, **kwargs):
            if client.writes:
                raise RuntimeError("interruption")
            return {"ok": True}

        monkeypatch.setattr(sound_design, "audition_channel_sound", listen)
        reply = _session_action("shape_sound", audition=True)
    else:
        original = sound_design.save_patch_snapshot

        def save(client, name, **kwargs):
            if stage == "second_snapshot" and name.endswith("_v2"):
                raise RuntimeError("interruption")
            return original(client, name, **kwargs)

        monkeypatch.setattr(sound_design, "save_patch_snapshot", save)
        if stage == "registered":
            monkeypatch.setattr(store, "console_takes_payload", Mock(side_effect=RuntimeError("interruption")))
        reply = _session_action("variations", audition=False)
    assert reply.is_error
    text = reply.content[0].text
    assert "interruption" in text and "no edits applied" not in text.lower()
    pattern = "pre-shape-*" if stage == "audition" else "*_base"
    path, = (tmp_path / "patches").glob(pattern + ".json")
    assert path.stem in text and f"{2 if stage == 'audition' else 4} acknowledged" in text
    if stage == "second_snapshot":
        assert [p["value"] for p in client.params] == [.2, .2]
        assert "reset writes were acknowledged" in text
    else:
        assert client.params[0]["value"] != .2
    assert len(store.list_takes()) == (2 if stage == "registered" else 0)


@pytest.mark.parametrize("action", ["shape_sound", "variations"])
@pytest.mark.parametrize("change", ["format", "missing", "early_missing", "label", "value", "small_change"])
def test_optional_display_during_planning(tmp_path, monkeypatch, action, change):
    client, _ = _session_synth(tmp_path, monkeypatch)
    call = client.call

    def read(method, **params):
        result = call(method, **params)
        if method == "plugins.params" and client.param_scans == (1 if change == "early_missing" else 2):
            row = dict(result["params"][0])
            if change == "format":
                row["value_string"] = "20%"
            elif change.endswith("missing"):
                row.update(value_string=None, warning="display temporarily unavailable")
            elif change == "label":
                row["name"] = "Master Gain"
            elif change == "small_change":
                row.update(value=.20001, value_string="20.001%")
            else:
                row["value"] = .9
            result["params"][0] = row
        return result

    monkeypatch.setattr(client, "call", read)
    reply = _session_action(action, audition=False)
    if change in ("label", "value", "small_change"):
        assert reply.is_error and "changed after planning" in reply.content[0].text
        assert not client.writes
        return
    assert not reply.is_error and reply.structured_content["ok"], reply.content
    assert len(client.writes) == (2 if action == "shape_sound" else 4)
    assert client.params[0]["value"] != .2
    if change.endswith("missing"):
        assert "display temporarily unavailable" in reply.structured_content["warnings"]


@pytest.mark.parametrize("stage", ["before", "after", "both"])
def test_locked_audition_does_not_replace_failure(tmp_path, monkeypatch, caplog, stage):
    from fl_studio_mcp import live_audio

    client, _ = _session_synth(tmp_path, monkeypatch)
    paths = []
    locked = set()
    unlink = Path.unlink

    def remove(path, **kwargs):
        if path in locked:
            raise PermissionError("recording locked")
        return unlink(path, **kwargs)

    def listen(seconds, *, output_path, **kwargs):
        paths.append(output_path)
        output_path.write_bytes(b"unfinished")
        if stage == "both" or stage == ("after" if client.writes else "before"):
            locked.add(output_path)
        if client.writes or stage == "before":
            raise RuntimeError("interrupted during capture")
        return {"ok": True, "path": str(output_path)}

    monkeypatch.setattr(Path, "unlink", remove)
    monkeypatch.setattr(live_audio, "capture_live", listen)
    reply = _session_action("shape_sound", audition=True)
    text = reply.content[0].text
    assert reply.is_error and "interrupted during capture" in text, text
    if stage == "before":
        assert not client.writes
    else:
        backup, = (tmp_path / "patches").glob("pre-shape-*.json")
        assert len(client.writes) == 2 and "2 acknowledged" in text and backup.stem in text
    assert {p for p in paths if p.exists()} == locked
    assert all(p.name in caplog.text for p in locked)


@pytest.mark.parametrize("stage", ["before", "after", "both"])
def test_audition_lost_at_note_off(tmp_path, monkeypatch, stage):
    import wave
    from fl_studio_mcp import live_audio

    client, _ = _session_synth(tmp_path, monkeypatch)
    trigger = client.call
    paths = []
    missing = []

    def listen(seconds, *, output_path, **kwargs):
        with wave.open(str(output_path), "wb") as stream:
            stream.setparams((1, 2, 44100, 0, "NONE", ""))
            stream.writeframes(bytes(2048))
        paths.append(output_path)
        return {"ok": True, "path": str(output_path)}

    def call(action, **p):
        if action == "channels.triggerNote" and p["velocity"] == 0:
            if stage == "both" or stage == ("after" if client.writes else "before"):
                paths[-1].unlink()
                missing.append(paths[-1])
        return trigger(action, **p)

    monkeypatch.setattr(client, "call", call)
    monkeypatch.setattr(live_audio, "capture_live", listen)
    reply = _session_action("shape_sound", audition=True)
    assert not reply.is_error and len(client.writes) == len(paths) == 2
    data = reply.structured_content
    assert data["ok"] and len(data["warnings"]) == len(missing) > 0
    for key, path in zip(("audition_before", "audition_after"), paths, strict=True):
        assert data[key]["ok"] == path.exists()
        if path in missing:
            assert data[key]["path"] is None and any(path.name in msg for msg in data["warnings"])


def test_missing_shape_media_is_reported(tmp_path, monkeypatch):
    client, _ = _session_synth(tmp_path, monkeypatch)
    paths = [tmp_path / "before.wav", tmp_path / "after.wav"]

    def audition(*args, **kwargs):
        if client.writes:
            paths[0].unlink()
            return {"ok": True, "path": str(paths[1])}
        paths[0].write_bytes(b"scratch")
        return {"ok": True, "path": str(paths[0])}

    monkeypatch.setattr(sound_design, "audition_channel_sound", audition)
    reply = _session_action("shape_sound", audition=True)
    assert not reply.is_error and reply.structured_content["ok"]
    assert len(client.writes) == 2
    warnings = reply.structured_content["warnings"]
    assert len(warnings) == 2
    assert all(any(path.name in msg for msg in warnings) for path in paths)


@pytest.mark.parametrize("missing", [1, 2])
def test_missing_variation_media_is_reported(tmp_path, monkeypatch, missing):
    from fl_studio_mcp import live_audio

    client, store = _session_synth(tmp_path, monkeypatch)
    paths = []
    payload = store.console_takes_payload

    def capture(*args, output_path, **kwargs):
        paths.append(output_path)
        output_path.write_bytes(b"scratch")
        return {"ok": True, "path": str(output_path)}

    def lose_audio():
        assert len(paths) == len(store.list_takes()) == 2
        for path in paths[:missing]:
            path.unlink()
        return payload()

    monkeypatch.setattr(live_audio, "capture_live", capture)
    monkeypatch.setattr(plugin_tools, "_ensure_pcm_wav", lambda path: path)
    monkeypatch.setattr(store, "console_takes_payload", lose_audio)
    reply = _session_action("variations", audition=True)
    assert not reply.is_error and reply.structured_content["ok"], reply.content
    assert len(client.writes) == 4 and len(store.list_takes()) == 2
    warnings = reply.structured_content["warnings"]
    assert len(warnings) == missing
    for take in reply.structured_content["takes"][:missing]:
        assert any("attach audio" in msg and take["label"] in msg for msg in warnings)
