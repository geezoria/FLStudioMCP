"""Tests for sidechain/send/auto-fix macros, named FX presets, and new calibrated FX intents."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from fl_studio_mcp import fx_intents, mix_macros, plugin_database
from fl_studio_mcp.tools import mixer as mixer_tools
from test_fl_windows import Registrar


def _mixer_tool(name):
    reg = Registrar()
    mixer_tools.register(reg)
    return reg.tools[name]


def test_new_fx_intents_stock_and_third_party():
    for name, plugin, names in (
        ("de_ess", fx_intents.EQ, ["Band 6 type", "Band 6 freq", "Band 6 level"]),
        ("saturate_warm", fx_intents.CLIP, ["Threshold", "Post gain"]),
        ("stereo_widen", fx_intents.STEREO, ["Stereo separation"]),
        ("mono_bass", fx_intents.STEREO, ["Stereo separation"]),
    ):
        v, _, _ = fx_intents.settings(name, 1.0, None, None)
        inv = [{"name": n, "idx": i} for i, n in enumerate(names)]
        matched = fx_intents.bind(name, plugin, inv, v)
        assert len(matched) == len(names), (name, matched)

    # Calibrated FL Stereo Enhancer positions match fx_chains.py live-verified values.
    v_w, _, _ = fx_intents.settings("stereo_widen", 1.0, None, None)
    assert fx_intents._stock_targets("stereo_widen", fx_intents.STEREO, v_w)["Stereo separation"] == {
        "value": 0.35, "display": "30% separated",
    }
    v_m, _, _ = fx_intents.settings("mono_bass", 1.0, None, None)
    assert fx_intents._stock_targets("mono_bass", fx_intents.STEREO, v_m)["Stereo separation"] == {
        "value": 1.0, "display": "100% merged",
    }

    # Third-party saturator & stereo imager aliases.
    v_sat, _, _ = fx_intents.settings("saturate_warm", 1.0, None, None)
    sat_tp = fx_intents.bind("saturate_warm", "Decapitator", [{"name": "Drive", "idx": 0}], v_sat)
    assert sat_tp == [{"name": "Drive", "param": 0, "target": "4.5 dB"}]
    wid_tp = fx_intents.bind("mono_bass", "Ozone Imager", [{"name": "Stereo Width", "idx": 2}], v_m)
    assert wid_tp == [{"name": "Stereo Width", "param": 2, "target": "0%"}]


def test_mixer_load_effect_resolves_named_preset(tmp_path, monkeypatch):
    fst = tmp_path / "Cathedral.fst"
    fst.write_bytes(b"fst")
    entry = plugin_database.PresetEntry("Cathedral", "Fruity Reeverb 2", "effect", "factory", "", fst)
    monkeypatch.setattr(plugin_database, "resolve_preset", lambda preset, plugin=None, kind="effect": entry)

    seen = []
    client = SimpleNamespace(call=lambda action, **p: seen.append((action, p)) or {"ok": True, "loaded": [{"slot": 0, "name": "Fruity Reeverb 2"}]})
    monkeypatch.setattr(mixer_tools, "get_client", lambda: client)

    res = _mixer_tool("mixer_load_effect")(track=2, plugin="Fruity Reeverb 2", preset="Cathedral")
    assert res["ok"] and res["plugin"] == "Fruity Reeverb 2"
    assert res["preset"]["name"] == "Cathedral"
    assert seen[0][1]["preset"] == str(fst)


def test_mixer_setup_sidechain_dry_run_and_apply(tmp_path, monkeypatch):
    lim_fst = tmp_path / "Fruity Limiter.fst"
    lim_fst.write_bytes(b"fst")
    monkeypatch.setattr(plugin_database, "resolve", lambda name, kind="effect": SimpleNamespace(name=name, path=lim_fst))

    saved_kwargs = []
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: saved_kwargs.append((name, kw)))

    class Client:
        def __init__(self):
            self.calls = []
            self.loaded = False

        def call(self, action, **p):
            self.calls.append((action, p))
            if action == "mixer.fxSlots":
                return {"slots": [{"slot": i, "valid": (i == 0 and self.loaded), "name": "Fruity Limiter" if (i == 0 and self.loaded) else None} for i in range(10)]}
            if action == "mixer.loadEffect":
                self.loaded = True
                return {"ok": True, "loaded": [{"slot": 0, "name": "Fruity Limiter"}]}
            if action == "plugins.findParam":
                return {"matches": [
                    {"idx": 0, "name": "Comp threshold"},
                    {"idx": 1, "name": "Comp ratio"},
                    {"idx": 2, "name": "Comp attack time"},
                    {"idx": 3, "name": "Comp release time"},
                ]}
            if action in ("plugins.setParamValue", "plugins.getParam"):
                return {"verified": True, "value_string": p.get("target")}
            return {"ok": True}

    client = Client()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: client)

    preview = _mixer_tool("mixer_setup_sidechain")(source_track=1, target_track=2, style="pump", dry_run=True)
    assert preview["ok"] and preview["dry_run"] and preview["route"]["level"] == 0.0
    assert preview["compressor"]["mode"] == "auto_load"
    assert not saved_kwargs

    done = _mixer_tool("mixer_setup_sidechain")(source_track=1, target_track=2, style="duck", dry_run=False)
    assert done["ok"] and done["sidechain_input_bound"] is False and "note" in done
    assert saved_kwargs[0][1]["track_indices"] == [1, 2]
    assert ("mixer.route", {"src_track": 1, "dst_track": 2, "enabled": True}) in client.calls
    assert ("mixer.setSendLevel", {"src_track": 1, "dst_track": 2, "level": 0.0}) in client.calls

    with pytest.raises(ValueError, match="Master"):
        _mixer_tool("mixer_setup_sidechain")(source_track=0, target_track=1)


def test_mixer_setup_send_allocates_free_return_and_blocks_feedback(tmp_path, monkeypatch):
    rev_fst = tmp_path / "Fruity Reeverb 2.fst"
    rev_fst.write_bytes(b"fst")
    monkeypatch.setattr(plugin_database, "resolve", lambda name, kind="effect": SimpleNamespace(name=name, path=rev_fst))

    class Client:
        def __init__(self):
            self.batches = []

        def call(self, action, **p):
            if action == "mixer.allTracks":
                assert p.get("include_empty") is True and p.get("layout") is True
                return {"tracks": [
                    {"index": 0, "name": "Master", "sends": None},
                    {"index": 1, "name": "Vocal", "sends": [0]},
                    {"index": 2, "name": "Lead", "sends": [0]},
                    {"index": 3, "name": "Insert 3", "sends": [0], "customized": False, "slots": []},
                ]}
            if action == "channels.all":
                return {"channels": [{"index": 0, "fx_track": 1}, {"index": 1, "fx_track": 2}]}
            if action == "mixer.loadEffect":
                return {"ok": True, "loaded": [{"slot": 0, "name": "Fruity Reeverb 2"}]}
            if action == "plugins.findParam":
                return {"matches": [
                    {"idx": i, "name": n} for i, n in enumerate(
                        ("Room size", "Predelay", "Decay time", "Dry level", "Wet level")
                    )
                ]}
            if action in ("plugins.setParamValue", "plugins.getParam"):
                return {"verified": True, "value_string": p.get("target")}
            return {"ok": True}

        def call_batch(self, edits):
            self.batches.append(edits)
            return [{"ok": True} for _ in edits]

    client = Client()
    monkeypatch.setattr(mixer_tools, "get_client", lambda: client)
    saved = []
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: saved.append(kw))

    plan = _mixer_tool("mixer_setup_send")(source_tracks=[1, 2], send_level=0.3, dry_run=True)
    assert plan["ok"] and plan["return_track"] == 3 and plan["return_name"] == "Reverb Send"

    applied = _mixer_tool("mixer_setup_send")(source_tracks=[1, 2], send_level=0.3, dry_run=False)
    assert applied["ok"] and applied["return_track"] == 3
    assert saved[0]["track_indices"] == [1, 2, 3]

    with pytest.raises(ValueError, match="feedback"):
        _mixer_tool("mixer_setup_send")(source_tracks=[1, 2], return_track=2)


def test_plan_auto_fix_filters_severities_dedups_and_guards_organize():
    diagnosis = {
        "findings": [
            {"severity": "high", "problem": "Insert 2 goes nowhere", "tool": "mixer_route", "args": {"src_track": 2, "dst_track": 0, "enabled": True}},
            {"severity": "medium", "problem": "Insert 3 is soloed", "tool": "mixer_solo", "args": {"track": 3, "solo": False}},
            {"severity": "medium", "problem": "Duplicate solo", "tool": "mixer_solo", "args": {"track": 3, "solo": False}},
            {"severity": "low", "problem": "Low-end cleanup", "tool": "mixer_apply_intent", "args": {"track": 4, "intent": "high_pass"}},
            {"severity": "low", "problem": "Ungrouped drums", "tool": "mixer_organize", "args": {"create_buses": True, "dry_run": True}},
            {"severity": "medium", "problem": "Manual note only"},
        ],
    }
    plan = mix_macros.plan_auto_fix(diagnosis, severities=("high", "medium"))
    assert [p["tool"] for p in plan["planned"]] == ["mixer_route", "mixer_solo"]
    assert plan["affected_tracks"] == [0, 2, 3]

    with_low = mix_macros.plan_auto_fix(diagnosis, severities=("high", "medium", "low"), allow_organize=False)
    assert [p["tool"] for p in with_low["planned"]] == ["mixer_route", "mixer_solo", "mixer_apply_intent"]
    assert with_low["planned"][2]["args"]["dry_run"] is False

    with_org = mix_macros.plan_auto_fix(diagnosis, severities=("low",), allow_organize=True)
    assert [p["tool"] for p in with_org["planned"]] == ["mixer_apply_intent", "mixer_organize"]
    assert with_org["planned"][1]["args"]["dry_run"] is False


def test_mixer_auto_fix_executes_safe_fixes_with_checkpoint(monkeypatch):
    calls = []
    saved = []

    class Client:
        def call(self, action, **p):
            calls.append((action, p))
            if action == "mixer.snapshot":
                return {
                    "playing": False,
                    "channels": [{"index": 0, "name": "Kick", "fx_track": 1}],
                    "tracks": [
                        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": None, "slots": [], "eq": []},
                        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False, "sends": [], "slots": [{"slot": 0, "name": "EQ", "enabled": True}], "slots_enabled": False, "eq": []},
                    ],
                }
            return {"ok": True}

    monkeypatch.setattr(mixer_tools, "get_client", lambda: Client())
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: saved.append((name, kw)))

    preview = _mixer_tool("mixer_auto_fix")(dry_run=True)
    assert preview["ok"] and preview["dry_run"] and len(preview["planned"]) == 2
    assert not saved

    done = _mixer_tool("mixer_auto_fix")(dry_run=False)
    assert done["ok"] and not done["dry_run"] and len(done["applied"]) == 2
    assert saved[0][0].startswith("pre-autofix-")
    assert saved[0][1]["include_plugin_params"] is False
    assert saved[0][1]["track_indices"] == [0, 1]
    assert ("project.saveUndo", {"name": "fLMCP mixer auto-fix"}) in calls
    assert ("mixer.route", {"src_track": 1, "dst_track": 0, "enabled": True}) in calls
    assert ("mixer.setSlotsEnabled", {"track": 1, "enabled": True}) in calls
