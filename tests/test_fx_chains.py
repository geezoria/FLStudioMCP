from types import SimpleNamespace

import pytest

from fl_studio_mcp import fx_chains, paths
from fl_studio_mcp.tools import mixer
from test_fl_windows import Registrar


def tool(name):
    reg = Registrar()
    mixer.register(reg)
    return reg.tools[name]


def test_dry_run_resolves_each_effect_without_a_bridge(monkeypatch, tmp_path):
    monkeypatch.setattr(fx_chains, "resolve", lambda name, kind: SimpleNamespace(path=tmp_path/(name+".fst")))
    listing = tool("mixer_list_chains")()["chains"]
    assert set(listing) == {"vocal_clean", "drum_bus", "bass_control", "master_gentle", "parallel_reverb",
                            "kick_punch", "snare_crack", "sub_mono_tight", "synth_wide", "vocal_air_delay", "master_club"}
    for name in listing:
        r = tool("mixer_apply_chain")(3, name)
        assert r["ok"] and all(s["preset"].endswith(".fst") and s["params"] for s in r["plan"])
    with pytest.raises(ValueError):
        fx_chains.plan("unknown")


def test_all_stock_presets_resolve_on_installed_fl():
    if not paths.fl_install_dir() or not paths.plugin_database_dir().is_dir():
        pytest.skip("FL Studio's local Plugin database is unavailable")
    plans = {name: fx_chains.plan(name) for name in fx_chains.CHAINS}
    assert len(plans) == 11
    for steps in plans.values():
        assert all("error" not in step and step["preset"].endswith(".fst") for step in steps), steps


def test_missing_preset_is_reported(monkeypatch):
    def missing(*args):
        raise ValueError("Missing")
    monkeypatch.setattr(fx_chains, "resolve", missing)
    r = tool("mixer_apply_chain")(3, "vocal_clean")
    assert not r["ok"] and all(s["error"] == "Missing" for s in r["plan"])


def test_applies_to_returned_slot_and_continues_after_missing_param():
    calls = []
    class Client:
        def call(self, action, **p):
            calls.append((action, p))
            if action == "plugins.findParam":
                return {"matches": [] if p["name_contains"] == "missing" else [{"name": "gain", "idx": 8}]}
            if action in ("plugins.setParamValue", "plugins.getParam"):
                return {"verified": True}
            if action == "mixer.fxSlots":
                return {"slots": [{"slot": 4, "mix": .3, "name": "EQ"}]}
    step = {"plugin": "EQ", "preset": "/eq.fst", "params": {"missing": "4", "gain": "-3 dB"}, "mix": .3}
    r = fx_chains.apply_step(Client(), 2, step, lambda *_: {"ok": True, "loaded": [{"slot": 4, "name": "EQ"}]},
                             lambda track, slot, mix: calls.append(("slot", (track, slot, mix))))
    assert r["ok"] is False and r["slot_verified"] and "error" in r["parameters"][0]
    assert ("plugins.setParamValue", {"index": 2, "slot": 4, "location": "mixer", "param": 8,
                                     "target": "-3 dB"}) in calls
    assert ("slot", (2, 4, .3)) in calls


def test_checkpoint_failure_prevents_loading(monkeypatch):
    monkeypatch.setattr(fx_chains, "plan", lambda _: [{}])
    monkeypatch.setattr(mixer, "get_client", lambda: SimpleNamespace(call=lambda *a, **k: {}))
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(mixer.mix_session, "save", fail)
    monkeypatch.setattr(fx_chains, "apply_step", lambda *_: pytest.fail("applied without checkpoint"))
    with pytest.raises(OSError, match="disk full"):
        tool("mixer_apply_chain")(1, "vocal_clean", dry_run=False)
