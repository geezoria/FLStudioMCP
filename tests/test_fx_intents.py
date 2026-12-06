from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from fl_studio_mcp import fx_intents
from fl_studio_mcp.tools import mixer
from test_fl_windows import Registrar


def _tool(name):
    registrar = Registrar()
    mixer.register(registrar)
    return registrar.tools[name]


def _inventory(names):
    return [{"name": name, "idx": idx} for idx, name in enumerate(names)]


class Client:
    def __init__(self, plugin=None, params=()):
        self.plugin = plugin
        self.params = _inventory(params)
        self.slots_enabled = True
        self.slot_enabled = False
        self.mix = .5
        self.calls = []
        self.readback_ok = True
        self.eq = [{"band": i, "gain_db": 0.0, "freq_hz": hz} for i, hz in enumerate((90, 1500, 8000))]

    def call(self, action, **p):
        self.calls.append((action, p))
        if action == "mixer.fxSlots":
            return {"slots_enabled": self.slots_enabled, "slots": [
                {"slot": 0, "name": self.plugin, "valid": bool(self.plugin),
                 "enabled": self.slot_enabled, "mix": self.mix},
                *[{"slot": i, "valid": False} for i in range(1, 10)]]}
        if action == "plugins.findParam":
            return {"matches": self.params}
        if action == "mixer.getEQ":
            return {"bands": self.eq}
        if action == "mixer.setEQBand":
            self.eq[p["band"]] = {key: p[key] for key in ("band", "freq_hz", "gain_db")}
            return {"bands": self.eq}
        if action == "transport.status":
            return {"is_playing": False, "is_recording": False, "position_ticks": 192, "bpm": 150}
        if action == "mixer.loadEffect":
            self.plugin = fx_intents.COMP
            self.params = _inventory(["Threshold", "Ratio", "Attack", "Release"])
            return {"ok": True, "loaded": [{"name": self.plugin, "slot": 0}]}
        if action == "plugins.getParam":
            return {"verified": self.readback_ok, "value_string": p.get("target")}
        if action == "mixer.setSlot":
            self.slot_enabled, self.mix = p["enabled"], p["mix"]
        return {}


def _setup(monkeypatch, client):
    monkeypatch.setattr(mixer, "get_client", lambda: client)
    monkeypatch.setattr(mixer.mix_session, "save", lambda name, *a, **kw: client.calls.append(("save", name)))


@pytest.mark.parametrize("intent", tuple(fx_intents.INTENTS))
def test_stock_intent_has_a_read_only_plan(monkeypatch, intent):
    values, _, _ = fx_intents.settings(intent, 1, None, None)
    recipe = fx_intents.INTENTS[intent]
    client = Client(recipe.stock.lower(), fx_intents._stock_targets(intent, recipe.stock, values))
    _setup(monkeypatch, client)
    listing = _tool("mixer_list_intents")()["intents"]
    assert len(listing) == 19
    assert listing[intent]["level_aware"] == (recipe.category == "dynamics")
    result = _tool("mixer_apply_intent")(4, intent)
    assert result["ok"] and result["dry_run"] and result["measured_peak_db"] is None
    assert result["plan"]["slot"] == 0 and result["plan"]["writes"]
    assert set(a for a, _ in client.calls) == {"mixer.fxSlots", "plugins.findParam"}


def test_stock_dynamics_aliases_select_the_correct_subprocess():
    v, _, _ = fx_intents.settings("compress_gentle", 1, None, -8)
    params = _inventory(["Noise threshold", "Comp threshold", "Comp ratio", "Comp attack time", "Comp release time"])
    matched = fx_intents.bind("compress_gentle", fx_intents.LIMITER, params, v)
    assert [(p["name"], p["param"]) for p in matched] == [(p["name"], p["idx"]) for p in params[1:]]
    limit, _, _ = fx_intents.settings("master_limit", 1, None, -5)
    matched = fx_intents.bind("master_limit", fx_intents.CLIP, _inventory(["Threshold", "Post gain"]), limit)
    assert matched[0]["target"] == "-8 dB" and matched[1]["target"] == "89%"
    matches = fx_intents.bind("master_limit", "Third-party limiter", _inventory(["Input Gain", "Out Ceiling"]), limit)
    assert [m["target"] for m in matches] == ["7 dB", "-1 dB"]


@pytest.mark.parametrize("intent,names,expected", [
    ("compress_vocal", ["noise threshold", "tHReSh (dB)", "Compression Ratio", "Attack-Time", "RELEASE"], [1, 2, 3, 4]),
    ("air", ["Center", "Boost"], [0, 1]),
    ("presence", ["Band6Gain", "Band 6 Freq", "Band 3 Frequency"], [1, 0]),
    ("high_pass", ["HPF cutoff"], [0]),
    ("high_pass", ["HPF cutoff (kHz)"], [0]),
    ("reverb_room", ["decay", "Dry/Wet", "Pre-Delay"], [1, 0, 2]),
    ("delay_slap", ["Wet Mix", "Delay Time", "Regen"], [0, 1, 2]),
])
def test_case_insensitive_third_party_parameter_resolution(intent, names, expected):
    values, _, _ = fx_intents.settings(intent, 1, None, None)
    matched = fx_intents.bind(intent, "Third Party Effect", _inventory(names), values)
    assert [w["param"] for w in matched] == expected


def test_third_party_delay_sync_uses_eighth_note_at_current_tempo(monkeypatch):
    client = Client("External delay", ["Wet", "Delay Time", "Feedback", "BPM sync"])
    _setup(monkeypatch, client)
    result = _tool("mixer_apply_intent")(1, "delay_sync")
    assert result["ok"] and "150 BPM" in result["plan"]["note"]
    assert any(p["target"] == "200.00 ms" for p in result["plan"]["writes"])


def test_duplicate_controls_do_not_match_wrong_parameter():
    values, _, _ = fx_intents.settings("compress_gentle", 1, None, None)
    assert not fx_intents.bind("compress_gentle", "External compressor",
                              _inventory(["Threshold", "THRESHOLD", "Ratio", "Attack", "Release"]), values)


@pytest.mark.parametrize("peak,amount,expected", [(0.5, 1, -13), (0.01, 2, -36), (1.8, .25, -1)])
def test_level_aware_threshold_is_based_on_held_track_peak(monkeypatch, peak, amount, expected):
    client = Client("Vocal Compressor", ["Thresh", "Ratio", "Attack Time", "Release Time"])
    _setup(monkeypatch, client)
    watch = []
    monkeypatch.setattr(mixer, "_watch_peaks", lambda *args: (watch.append(args) or {0: 1.0, 3: peak}, {}, 10, True))
    result = _tool("mixer_apply_intent")(3, "compress_vocal", measure_seconds=2, amount=amount)
    assert result["ok"] and result["measured_peak_db"] == mixer.mix_doctor.to_db(peak)
    assert result["threshold"]["target_db"] == expected
    assert result["threshold"]["source"] == "track-output peak estimate minus target margin"
    assert result["measurement"] == "track-output peak estimate from the FL mixer meter"
    assert result["plan"]["writes"][0]["target"] == f"{expected:g} dB"
    assert watch == [(2, True)]
    assert client.calls.count(("transport.setPosition", {"unit": "ticks", "position": 192})) == 1
    assert "save" not in [call for call, _ in client.calls]


def test_section_defaults_to_eight_seconds_and_silence_prevents_editing(monkeypatch):
    client = Client(fx_intents.COMP, ["Threshold", "Ratio", "Attack", "Release"])
    _setup(monkeypatch, client)
    events = []

    @contextmanager
    def section(start, end):
        events.append((start, end))
        yield {"start_bar": start, "end_bar": end}, False

    monkeypatch.setattr(mixer, "_section", section)
    monkeypatch.setattr(mixer, "_watch_peaks", lambda *args: (events.append(args) or {0: .6}, {}, 10, True))
    result = _tool("mixer_apply_intent")(3, "compress_gentle", start_bar=2, end_bar=3, dry_run=False)
    assert not result["ok"] and result["measured_peak_db"] is None and result["threshold"] is None
    assert result["error"] == "No signal measured on this track"
    assert events == [(2, 3), (8.0, True)]
    assert "save" not in [a for a, _ in client.calls]


def test_builtin_eq_fallback_is_previewed_and_verified(monkeypatch):
    client = Client()
    _setup(monkeypatch, client)
    fn = _tool("mixer_apply_intent")
    preview = fn(1, "high_pass", freq_hz=110, amount=10)
    assert preview["ok"] and preview["plan"]["target"] == "track_eq" and preview["amount"] == 2
    assert preview["plan"]["writes"][0]["params"] == {"track": 1, "band": 0, "freq_hz": 110, "gain_db": -18}
    assert all(a not in {"mixer.setEQBand", "save"} for a, _ in client.calls)
    done = fn(1, "high_pass", freq_hz=110, dry_run=False)
    assert done["ok"] and done["checkpoint"].startswith("pre-intent-")
    assert all(v["verified"] for v in done["verification"])
    calls = [a for a, _ in client.calls]
    assert calls.index("save") < calls.index("mixer.setEQBand") < len(calls) - 1
    assert calls[-1] == "mixer.getEQ"


@pytest.mark.parametrize("verified", (True, False))
def test_auto_load_preview_checkpoint_and_plugin_readback(monkeypatch, tmp_path, verified):
    client = Client()
    client.readback_ok = verified
    _setup(monkeypatch, client)
    path = tmp_path / "Fruity Compressor.fst"
    monkeypatch.setattr(fx_intents.plugin_database, "resolve", lambda *_: SimpleNamespace(path=path, name=fx_intents.COMP))
    fn = _tool("mixer_apply_intent")
    preview = fn(2, "compress_gentle", auto_load=True)
    assert preview["ok"] and preview["plan"]["target"] == "auto_load"
    assert preview["plan"]["slot"] == 0 and preview["plan"]["preset"] == str(path)
    assert not any(a in ("save", "mixer.loadEffect") for a, _ in client.calls)
    done = fn(2, "compress_gentle", auto_load=True, dry_run=False)
    assert done["ok"] is verified and done["checkpoint"].startswith("pre-intent-")
    calls = [a for a, _ in client.calls]
    assert calls.index("save") < calls.index("mixer.loadEffect") < calls.index("plugins.getParam")
    assert len(done["verification"]) == (4 if verified else 1)


def test_checkpoint_failure_and_explicit_incompatible_slot_leave_fx_untouched(monkeypatch):
    client = Client(fx_intents.COMP, ["Threshold", "Ratio", "Attack", "Release"])
    _setup(monkeypatch, client)

    def deny(*_, **__):
        raise OSError("checkpoint failed")

    monkeypatch.setattr(mixer.mix_session, "save", deny)
    fn = _tool("mixer_apply_intent")
    assert fn(1, "high_pass", slot=0)["ok"] is False
    with pytest.raises(OSError, match="checkpoint failed"):
        fn(1, "compress_gentle", dry_run=False)
    assert not any(a.startswith("plugins.set") for a, _ in client.calls)


class RackClient:
    """Multi-track client with independent per-track FX slot capacities."""

    def __init__(self, tracks):
        # tracks: {track_idx: {"capacity": int, "slots": {slot_idx: dict}, "slots_enabled": bool}}
        self.tracks = tracks
        self.calls = []
        self.readback_ok = True
        self.eq = [{"band": i, "gain_db": 0.0, "freq_hz": hz} for i, hz in enumerate((90, 1500, 8000))]

    def call(self, action, **p):
        self.calls.append((action, p))
        if action == "mixer.fxSlots":
            tr = self.tracks[p["track"]]
            slots = []
            for s in range(tr["capacity"]):
                item = tr["slots"].get(s)
                if item:
                    slots.append({
                        "slot": s, "valid": True, "name": item["name"],
                        "enabled": item.get("enabled", True), "mix": item.get("mix", 1.0),
                    })
                else:
                    slots.append({"slot": s, "valid": False, "name": None})
            return {"slots_enabled": tr.get("slots_enabled", True), "slots": slots}
        if action == "plugins.findParam":
            item = self.tracks[p["track"] if "track" in p else p["index"]]["slots"].get(p["slot"])
            return {"matches": _inventory(item["params"]) if item else []}
        if action == "mixer.getEQ":
            return {"bands": self.eq}
        if action == "mixer.loadEffect":
            tr = self.tracks[p["track"]]
            free = next(s for s in range(tr["capacity"]) if s not in tr["slots"])
            tr["slots"][free] = {
                "name": fx_intents.COMP,
                "params": ["Threshold", "Ratio", "Attack", "Release"],
                "enabled": False,
                "mix": 0.5,
            }
            return {"ok": True, "loaded": [{"slot": free, "name": fx_intents.COMP}]}
        if action == "plugins.getParam":
            item = self.tracks[p["index"]]["slots"].get(p["slot"], {})
            display = item.get("displays", {}).get(p["param"])
            return {"verified": self.readback_ok, "value_string": p.get("target", display)}
        if action == "mixer.setSlot":
            item = self.tracks[p["track"]]["slots"][p["slot"]]
            if p.get("enabled") is not None:
                item["enabled"] = p["enabled"]
            if p.get("mix") is not None:
                item["mix"] = p["mix"]
            return {"track": p["track"], "slot": p["slot"], **item}
        return {}


_EQ_PARAMS = ("Band 1 type", "Band 1 freq", "Band 1 order")
_COMP_PARAMS = ("Threshold", "Ratio", "Attack", "Release")
_WRITE_ACTIONS = {"save", "project.saveUndo", "mixer.loadEffect", "mixer.setSlot",
                  "mixer.setEQBand", "plugins.setParam", "plugins.setParamValue"}


def test_intent_extended_rack_slot_ten_explicit_and_by_name_dry_run(monkeypatch):
    client = RackClient({
        1: {"capacity": 10, "slots": {9: {"name": fx_intents.EQ, "params": _EQ_PARAMS}}},
        2: {"capacity": 12, "slots": {
            **{i: {"name": f"Utility {i}", "params": ("Gain",)} for i in range(10)},
            10: {"name": fx_intents.EQ, "params": _EQ_PARAMS, "enabled": False, "mix": 0.4,
                 "displays": {0: "High pass", 2: "2"}},
        }},
    })
    _setup(monkeypatch, client)
    fn = _tool("mixer_apply_intent")

    # Control track (10 slots): slot 9 (last valid index) works; slot 10 and -1 are rejected.
    t1_ok = fn(1, "high_pass", slot=9, dry_run=True)
    assert t1_ok["ok"] and t1_ok["plan"]["slot"] == 9
    with pytest.raises(ValueError, match="slot must be 0–9"):
        fn(1, "high_pass", slot=10, dry_run=True)
    with pytest.raises(ValueError, match="slot must be 0–9"):
        fn(1, "high_pass", slot=-1, dry_run=True)

    # Extended track (12 slots): explicit slot 10 dry-run succeeds without any mutation.
    client.calls.clear()
    before_slot_10 = dict(client.tracks[2]["slots"][10])
    preview = fn(2, "high_pass", slot=10, dry_run=True)
    assert preview["ok"] and preview["dry_run"] is True
    assert preview["plan"]["target"] == "plugin"
    assert preview["plan"]["slot"] == 10
    assert preview["plan"]["plugin"] == fx_intents.EQ
    assert preview["plan"]["writes"]
    assert not ({a for a, _ in client.calls} & _WRITE_ACTIONS)
    assert client.tracks[2]["slots"][10] == before_slot_10

    # Automatic selection (slot=None) finds the compatible effect by name at index 10.
    client.calls.clear()
    auto = fn(2, "high_pass", dry_run=True)
    assert auto["ok"] and auto["plan"]["slot"] == 10 and auto["plan"]["plugin"] == fx_intents.EQ
    assert not ({a for a, _ in client.calls} & _WRITE_ACTIONS)

    # Exact capacity boundaries on track 2: slot 11 (empty) is in range, slot 12 raises.
    client.calls.clear()
    empty_hi = fn(2, "high_pass", slot=11, dry_run=True)
    assert empty_hi["ok"] is False and "No compatible loaded FX slot" in empty_hi["error"]
    assert [a for a, _ in client.calls] == ["mixer.fxSlots"]

    with pytest.raises(ValueError, match="slot must be 0–11"):
        fn(2, "high_pass", slot=12, dry_run=True)
    with pytest.raises(ValueError, match="slot must be an integer"):
        fn(2, "high_pass", slot=True, dry_run=True)

    # Applying with dry_run=False updates and verifies slot 10.
    client.calls.clear()
    applied = fn(2, "high_pass", slot=10, dry_run=False)
    assert applied["ok"] and applied["slot"] == 10 and applied["slot_verified"] is True
    assert client.tracks[2]["slots"][10]["enabled"] is True
    assert client.tracks[2]["slots"][10]["mix"] == 1.0


def test_intent_prefers_enabled_slot_ten_over_bypassed_slot_zero(monkeypatch):
    client = RackClient({
        2: {"capacity": 11, "slots": {
            0: {"name": fx_intents.COMP, "params": _COMP_PARAMS, "enabled": False},
            10: {"name": fx_intents.COMP, "params": _COMP_PARAMS, "enabled": True},
        }},
    })
    _setup(monkeypatch, client)
    result = _tool("mixer_apply_intent")(2, "compress_gentle", dry_run=True)
    assert result["ok"] and result["plan"]["slot"] == 10
    assert not ({a for a, _ in client.calls} & _WRITE_ACTIONS)


def test_intent_auto_load_higher_slot_when_first_ten_occupied_and_full_rack(monkeypatch, tmp_path):
    path = tmp_path / "Fruity Compressor.fst"
    monkeypatch.setattr(
        fx_intents.plugin_database, "resolve",
        lambda *_: SimpleNamespace(path=path, name=fx_intents.COMP),
    )
    client = RackClient({
        0: {"capacity": 0, "slots": {}},
        1: {"capacity": 12, "slots": {i: {"name": f"Utility {i}", "params": ("Gain",)} for i in range(10)}},
        2: {"capacity": 12, "slots": {i: {"name": f"Utility {i}", "params": ("Gain",)} for i in range(12)}},
    })
    _setup(monkeypatch, client)
    fn = _tool("mixer_apply_intent")

    # First 10 occupied, slots 10..11 free: auto_load plans index 10 (implicit and explicit) without mutating.
    p_auto = fn(1, "compress_gentle", auto_load=True, dry_run=True)
    assert p_auto["ok"] and p_auto["plan"]["target"] == "auto_load" and p_auto["plan"]["slot"] == 10
    p_explicit = fn(1, "compress_gentle", slot=10, auto_load=True, dry_run=True)
    assert p_explicit["ok"] and p_explicit["plan"]["target"] == "auto_load" and p_explicit["plan"]["slot"] == 10
    p_wrong = fn(1, "compress_gentle", slot=11, auto_load=True, dry_run=True)
    assert p_wrong["ok"] is False and "first free FX slot" in p_wrong["error"]
    assert not ({a for a, _ in client.calls} & _WRITE_ACTIONS)
    assert 10 not in client.tracks[1]["slots"]

    # Entire 12-slot rack full: rejects auto_load clearly without mutating.
    client.calls.clear()
    full = fn(2, "compress_gentle", auto_load=True, dry_run=True)
    assert full["ok"] is False and "All 12 FX slots" in full["error"]
    full_explicit = fn(2, "compress_gentle", slot=10, auto_load=True, dry_run=True)
    assert full_explicit["ok"] is False and "All 12 FX slots" in full_explicit["error"]
    assert not ({a for a, _ in client.calls} & _WRITE_ACTIONS)

    # Zero-slot track: rejects explicit slot and auto_load cleanly.
    with pytest.raises(ValueError, match="no FX slots"):
        fn(0, "compress_gentle", slot=0, dry_run=True)
    no_slots = fn(0, "compress_gentle", auto_load=True, dry_run=True)
    assert no_slots["ok"] is False and "no FX slots" in no_slots["error"]

    # Applying auto_load on track 1 actually lands in slot 10 and verifies readback.
    client.calls.clear()
    done = fn(1, "compress_gentle", auto_load=True, dry_run=False)
    assert done["ok"] and done["slot"] == 10 and done["slot_verified"] is True
    assert client.tracks[1]["slots"][10]["name"] == fx_intents.COMP
