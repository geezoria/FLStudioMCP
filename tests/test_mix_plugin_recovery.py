"""Mixer workflows with real checkpoint files and FL plugin handlers."""
from __future__ import annotations

import pytest

from fl_studio_mcp import closed_loop_mix, loudness, mix_session
from fl_studio_mcp.tools import mixer
from test_bridge_handlers import bridge
from test_fl_windows import Registrar


@pytest.fixture
def rack(tmp_path, monkeypatch):
    class Rack:
        name, labels, values = "Fruity Limiter", ["Limiter ceiling"], [.850000123]
        fault = None
        display = True
        writes = []
        enabled = []
        reads = 0

        def read(self, pid, *args):
            self.reads += 1
            if self.reads == 1 and self.fault in ("negative", "missing", "boolean"):
                return {"negative": -1, "missing": None, "boolean": True}[self.fault]
            return self.values[pid]

        def show(self, pid, *args):
            if not self.display:
                raise RuntimeError("display failed")
            return f"{self.values[pid] * 10 - 8:.3f} dB"

        def write(self, value, pid, *args):
            self.writes.append((self.name, pid, value))
            if self.fault != "ignored" or pid != 0:
                self.values[pid] = value

        def call(self, action, **p):
            if action == "project.metadata":
                return {"mixer_tracks": 3}
            if action == "mixer.allTracks":
                return {"tracks": [{"index": 0, "name": "Master"}, {"index": 1, "name": "Kick"}]}
            if action == "mixer.fxSlots":
                return {"slots": [{"slot": 0, "valid": True, "name": self.name, "enabled": True}]}
            if action == "mixer.checkpointTrack":
                slot = {"name": self.name, "enabled": True, "mix": 1.}
                return {"index": p["track"], "name": "Track", "routes": {}, "eq": {},
                        "slots": {"0": slot} if p["track"] == self.track else {}}
            if action == "mixer.setVolumeDb":
                return {"ok": True, "track": p["track"], "expected_db": p["db"], "volume_db": p["db"]}
            if action == "mixer.setSlot":
                self.enabled.append(self.name)
            if action.startswith("plugins."):
                if action == "plugins.setParamValue" and self.fault == "swap-on-write":
                    self.name = "Other Limiter"
                return bridge._execute(action, p)
            return {"ok": True}

        def call_batch(self, actions):
            return [{"ok": True, "result": self.call(a, **p)} for a, p in actions]

    rack = Rack()
    monkeypatch.setenv("FLMCP_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setattr(bridge.plugins, "isValid", lambda *_: True)
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda *_: rack.name)
    monkeypatch.setattr(bridge.plugins, "getParamCount", lambda *_: len(rack.labels))
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda pid, *_: rack.labels[pid])
    monkeypatch.setattr(bridge.plugins, "getParamValue", rack.read)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", rack.show, raising=False)
    monkeypatch.setattr(bridge.plugins, "setParamValue", rack.write)
    monkeypatch.setattr(mix_session, "get_client", lambda: rack)
    monkeypatch.setattr(mixer, "get_client", lambda: rack)
    monkeypatch.setattr(mixer, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer, "_load_live_memory_roles", lambda _: None)
    monkeypatch.setattr(mixer, "_capture_live_section", lambda *a, **k: ({"path": "stub.wav"}, {}, False))
    monkeypatch.setattr(mixer.session_console, "record_meters", lambda *_: None)
    registrar = Registrar()
    mixer.register(registrar)
    rack.tools = registrar.tools
    return rack


@pytest.mark.parametrize("route", ["engine", "exception", "safety"])
@pytest.mark.parametrize("fault", ["replace", "relabel", "expanded", "negative", "missing", "boolean", "unchanged",
                                   "changed", "swap-on-write"])
def test_full_mix_restore(monkeypatch, rack, route, fault):
    rack.track = 0
    rack.fault = fault
    rack.display = fault in ("changed", "swap-on-write")
    measurements = []
    probes = []
    send = rack.call

    def call(action, **p):
        if fault == "changed" and action == "plugins.setParamValue":
            # The changed ceiling belongs to this run only after an actual dispatch.
            probes.append(p["param"])
            rack.values[0] = .44
            return {"value": .44, "verified": True}
        return send(action, **p)

    monkeypatch.setattr(rack, "call", call)

    def perturb():
        if fault in ("replace", "relabel"):
            if fault == "replace":
                rack.name = "Other FX"
            rack.labels[0] = "Gain"
            rack.values[0] = .63
        if fault == "expanded":
            rack.labels.append("Extra")
            rack.values[:] = [.63, .18]

    def report(*args):
        measurements.append(True)
        if len(measurements) == 2:
            perturb()
        return {"integrated_lufs": -8., "true_peak_dbtp": .5 if fault == "changed" else -2.,
                "low_end_correlation": .9}

    def driver(**callbacks):
        if fault in ("swap-on-write", "changed"):
            result = callbacks["apply_fn"]([{"kind": "limiter_ceiling_db", "after_db": -1.}])
            if result.get("ok") is False:
                raise RuntimeError(result["error"])
        perturb()
        if route == "exception":
            raise RuntimeError("measurement failed")
        return {"ok": True, "final_score": 40., "baseline_score": 80.}

    monkeypatch.setattr(loudness, "report", report)
    if route != "engine":
        monkeypatch.setattr(closed_loop_mix, "converge_multitrack_mix", driver)
    elif fault == "swap-on-write":
        monkeypatch.setattr(loudness, "report", lambda *_: {"integrated_lufs": -9., "true_peak_dbtp": .5})
    result = rack.tools["mixer_converge_mix"](mode="full", max_iterations=1, dry_run=False)
    if route == "engine" and fault != "swap-on-write":
        assert len(measurements) == 2, result
    if fault in ("replace", "relabel", "expanded", "swap-on-write"):
        assert not rack.writes
        assert not result["ok"] and not result["rolled_back_to_best"] and result.get("error")
        assert rack.values == {"swap-on-write": [.850000123], "expanded": [.63, .18]}.get(fault, [.63])
    else:
        assert result["rolled_back_to_best"] and result["ok"] == (route != "exception"), result
        assert rack.values == [.850000123]
        assert len(rack.writes) == int(fault == "changed")
        assert probes == ([0] if fault == "changed" else [])


@pytest.mark.parametrize("display", [True, False])
@pytest.mark.parametrize("fault", ["exact", "quantized", "ignored", "negative", "missing", "boolean", "nonfinite",
                                   "rejected", "empty", "wrong-step", "replaced", "renamed", "expanded", "swapped"])
def test_vocal_readback(rack, display, fault):
    rack.track = 1
    rack.name, rack.labels, rack.values = "Pitcher", ["Speed"], [.92]
    if fault == "ignored":  # another successful match must not hide a failed write
        rack.labels.append("Mix")
        rack.values.append(.7)
    rack.display = display
    rack.fault = fault if fault == "ignored" else None
    send = rack.call
    target = .55
    nearest = round(target * 65536) / 65536

    def call(action, **p):
        if action == "plugins.setParam":
            if fault == "rejected":
                return {"ok": False, "error": "locked"}
            if fault == "empty":
                return {}
            if fault == "replaced":
                rack.name = "Other FX"
            if fault == "renamed":
                rack.labels[0] = "Volume"
            if fault == "expanded":
                rack.labels.append("Extra")
                rack.values.append(.42)
        if action == "plugins.getParam":
            if fault == "swapped":
                rack.name = "Other FX"
            injected = {"quantized": nearest, "negative": -1, "boolean": True, "missing": None,
                        "wrong-step": nearest + 1 / 65536, "nonfinite": float("nan")}
            if fault in injected:
                rack.values[0] = injected[fault]
        return send(action, **p)

    rack.call = call
    result = rack.tools["mixer_vocal_chain"](track=1, dry_run=False, auto_load=False)
    pitch = next(s for s in result["applied_stages"] if s["role"] == "pitch_correction")
    row = next(r for r in pitch["parameters"] if r["logical_name"] == "speed")
    assert row["matched"]
    if fault in ("exact", "quantized"):
        assert row["verified"] and pitch["ok"] and rack.enabled == ["Pitcher"]
        assert row["value"] == target
        if not display:
            assert row["warning"] and row["value_string"] is None
    else:
        assert not row["verified"] and not pitch["ok"] and row["error"]
        assert not rack.enabled
    if fault in ("replaced", "renamed", "expanded", "empty", "rejected"):
        assert not rack.writes
    else:
        assert [p for _, p, _ in rack.writes].count(0) == 1
    if fault in ("ignored", "quantized", "wrong-step"):
        assert row["readback"] == rack.values[0]


@pytest.mark.parametrize(("preset", "observed"), [
    ("subtle", .77734375), ("natural", .546875), ("tight", .296875),
    ("fast", .1171875), ("hard", .02734375),
])
@pytest.mark.parametrize("delta", [0., -1 / 256, 1 / 256, 1 / 65536])
def test_pitcher_speed_grid(rack, preset, observed, delta):
    """Fixed live FL 26.2.3 readings, plus adjacent steps that must fail."""
    rack.track = 1
    rack.name, rack.labels, rack.values = "Pitcher", ["Correction Speed"], [1.]
    send = rack.call

    def call(action, **p):
        if action == "plugins.getParam":
            rack.values[0] = observed + delta
        return send(action, **p)

    rack.call = call
    result = rack.tools["mixer_vocal_chain"](track=1, pitch_speed=preset, dry_run=False, auto_load=False)
    pitch = next(s for s in result["applied_stages"] if s["role"] == "pitch_correction")
    row = next(r for r in pitch["parameters"] if r["logical_name"] == "speed")
    assert len(rack.writes) == 1 and row["matched"]
    assert row["verified"] == pitch["ok"] == (delta == 0.)


@pytest.mark.parametrize("kind", ["subtle", "hard", "unnamed", "late", "mapped"])
@pytest.mark.parametrize("action", ["restore", "variation", "morph", "start", "end"])
def test_exact_patch_replay(rack, monkeypatch, tmp_path, kind, action):
    """Replay through the bridge, including FL's truncating Pitcher grid."""
    from fl_studio_mcp import sound_design, variations
    from fl_studio_mcp.tools import plugins

    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "map.json"))
    monkeypatch.setattr(plugins, "get_client", lambda: rack)
    registrar = Registrar()
    plugins.register(registrar)
    tool = registrar.tools["plugin_patch_morph"]
    loc = dict(location="mixer", index=1, slot=0)
    pitcher = kind in ("subtle", "hard")
    rack.name = "Pitcher" if pitcher else "Synth"
    param = 1024 if kind == "late" else 0
    count = 150 if pitcher else max(param + 1, 2)
    rack.labels = [f"Knob {i}" for i in range(count)]
    rack.labels[param] = "Correction Speed" if pitcher else ("" if kind == "unnamed" else "Filter 1 Cutoff")
    value = {"subtle": 199 / 256, "hard": 7 / 256}.get(kind, 32769 / 65536)
    rack.values = [.25] * count
    rack.values[param] = value
    rack.display = not pitcher
    write = rack.write

    def stepped(v, i, *args):
        write(v, i, *args)
        if pitcher and i == param:
            rack.values[i] = int(v * 256) / 256

    monkeypatch.setattr(bridge.plugins, "setParamValue", stepped)
    for tag in ("first", "second"):
        if tag == "second":
            rack.display = True
            rack.values[1] = .75
            if action in ("start", "end"):
                rack.values[param] = value + 1 / 256
        assert sound_design.save_patch_snapshot(rack, tag, mapped_only=kind == "mapped", **loc)["ok"]

    if action in ("restore", "variation"):
        rack.values[param] = 0.
        if action == "variation":
            result = variations.restore_snapshot(rack, "first", **loc)
        else:
            result = tool(action="restore", name="first", dry_run=False, **loc)
    else:
        t = {"start": 0., "end": 1., "morph": .5}[action]
        result = tool(action="morph", snapshot_a="first", snapshot_b="second", t=t, dry_run=False, **loc)
        assert rack.values[1] == (.75 if kind == "mapped" else .25 + t * .5)
    assert result["ok"]
    expected = value + 1 / 256 if action == "end" else value
    assert rack.values[param] == expected
    assert [v for _, i, v in rack.writes if i == param] == [expected]


def run_design(monkeypatch, tmp_path, rack, write, audition, iterations):
    from anyio import run
    from mcp.client import Client

    from fl_studio_mcp import sound_design
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import plugins

    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "map.json"))
    monkeypatch.setattr(plugins, "get_client", lambda: rack)
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setattr(bridge.plugins, "setParamValue", write)
    monkeypatch.setattr(sound_design, "audition_channel_sound", audition)

    async def design():
        async with Client(build_app(toolsets="compact")) as client:
            return await client.call_tool("fl_plugins", {
                "action": "design_to_target", "args": {
                    "channel": 0, "intent": "bright_lead", "max_iterations": iterations, "dry_run": False,
                },
            })

    return run(design).structured_content


@pytest.mark.parametrize("display", [True, False])
@pytest.mark.parametrize("case", [
    "stepped", "continuous", "better", "interrupted", "ignored", "invalid", "replaced", "crash", "crash-ignored",
])
def test_design_rollback(monkeypatch, tmp_path, rack, display, case):
    """Compare the live control before cleanup, including FL's truncating 1/256 grid."""
    rack.name, rack.display = "Serum", display
    rack.labels = ["Filter 1 Cutoff", "Macro X"]
    rack.values = [.300781257 if case == "continuous" else 77 / 256, .41]
    heard = []
    iterations = 2 if case == "better" else 1

    def write(v, i, *args):
        rack.writes.append((i, v))
        if len(rack.writes) > iterations:
            if case in ("ignored", "crash-ignored"):
                return
            if case == "invalid":
                rack.values[i] = -1
                return
            if case == "replaced":
                rack.labels[i] = "Master volume"
        rack.values[i] = v if case == "continuous" else int(v * 256) / 256

    def audition(*args, **kwargs):
        heard.append(rack.values[0])
        if case == "interrupted" and len(heard) == 2:
            raise RuntimeError("interrupted audition")
        better = case == "better" and len(heard) == 2
        return dict(ok=True, silent=False, centroid_hz=1500. if better else 500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

    if case.startswith("crash"):
        from fl_studio_mcp import closed_loop_sound

        def crash(**kwargs):
            kwargs["apply_fn"]([{"param": 0, "after": .75}])
            raise RuntimeError("interrupted optimizer")

        monkeypatch.setattr(closed_loop_sound, "converge_sound_design", crash)

    result = run_design(monkeypatch, tmp_path, rack, write, audition, iterations)
    if case.startswith("crash"):
        assert not result["ok"] and "interrupted optimizer" in result["error"]
        assert result["rolled_back_to_best"] == (case == "crash")
        assert rack.values == [heard[0] if case == "crash" else .75, .41]
        assert rack.writes == [(0, .75), (0, heard[0])]
        return
    assert len(heard) == iterations + 1 and heard[0] != heard[1], result
    assert rack.values[1] == .41 and [i for i, _ in rack.writes] == [0] * (iterations + 1)
    if case in ("ignored", "invalid", "replaced"):
        assert not result["ok"] and not result["rolled_back_to_best"], result
        assert result["rollback_error"] and result["backup_snapshot"]
        return
    best = int(case == "better")
    assert result["best_iteration"] == best and result["rolled_back_to_best"], result
    assert result["ok"] == (case != "interrupted")
    assert rack.values[0] == rack.writes[-1][1] == heard[best]
    assert heard[best] in result["final_params"].values()


@pytest.mark.parametrize("display", [True, False])
@pytest.mark.parametrize("case", ["coupled", "ignored", "reverse", "outside", "intermediate"])
def test_coupled_design(monkeypatch, tmp_path, rack, display, case):
    rack.name, rack.display = "Serum", display
    rack.labels = ["Filter 1 Cutoff", "Filter 1 Resonance", "Macro X"]
    rack.values = [.25, .5, .41]
    heard = []
    iterations = 2 if case == "intermediate" else 1

    def write(v, i, *args):
        rack.writes.append((i, v))
        restoring = len(heard) > iterations
        if i == 0:
            rack.values[0] = v
            rack.values[1] = round((1 - v) * 4) / 4
            if restoring and case == "outside":
                rack.values[2] = .42
        elif i == 1 and not (restoring and case == "ignored"):
            rack.values[1] = round(v * 4) / 4
            if restoring and case == "reverse":
                rack.values[0] = .125

    def audition(*args, **kwargs):
        heard.append(rack.values.copy())
        better = case == "intermediate" and len(heard) == 2
        return dict(ok=True, silent=False, centroid_hz=1500. if better else 500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

    result = run_design(monkeypatch, tmp_path, rack, write, audition, iterations)
    assert len(heard) == iterations + 1 and heard[0] != heard[1], result
    assert [i for i, _ in rack.writes[:2]] == [0, 1]
    assert all(i != 2 for i, _ in rack.writes)
    best = int(case == "intermediate")
    if case in ("coupled", "intermediate"):
        assert rack.values == heard[best], (rack.writes, heard, result)
        assert result["ok"] and result["rolled_back_to_best"] and result["best_iteration"] == best
    else:
        assert rack.values != heard[best]
        assert not result["ok"] and not result["rolled_back_to_best"], (rack.values, result)
        assert result["rollback_error"] and result["backup_snapshot"] in result["error"]
        assert len(rack.writes) == 4  # one attempt per control, no speculative second reset


@pytest.mark.parametrize("route", ["engine", "safety", "exception"])
@pytest.mark.parametrize("case", ["near", "miss", "exact", "precision"])
def test_exact_ceiling(monkeypatch, rack, case, route):
    rack.track = 0
    initial = .500000123 if case == "precision" else .5
    rack.values = [initial]
    monkeypatch.setattr(bridge.plugins, "getParamValueString", lambda *_: f"{rack.values[0]*10-5:.3f} dB")
    resets = []
    measured = []
    original = rack.call

    def call(action, **p):
        if action == "plugins.setParam":
            resets.append(p["value"])
            if case == "miss" and len(resets) == 1:
                # The acknowledged setter lands less than 1e-6 from its target.
                p["value"] = initial - 2**-21
        return original(action, **p)

    def before_restore():
        assert rack.values[0] < .45
        if case == "near":
            rack.values[0] = initial + 2**-21

    def report(*args):
        measured.append(True)
        if len(measured) == 2:
            before_restore()
        return {"integrated_lufs": -9., "true_peak_dbtp": .5 if len(measured) == 1 else .9}

    def drive(**callbacks):
        assert callbacks["apply_fn"]([{"kind": "limiter_ceiling_db", "after_db": -1.}])["ok"]
        before_restore()
        if route == "exception":
            raise RuntimeError("interrupted")
        return {"ok": True, "final_score": 40., "baseline_score": 80.}

    monkeypatch.setattr(rack, "call", call)
    monkeypatch.setattr(loudness, "report", report)
    if route != "engine":
        monkeypatch.setattr(closed_loop_mix, "converge_multitrack_mix", drive)
    result = rack.tools["mixer_converge_mix"](mode="full", max_iterations=1, dry_run=False)
    if route == "engine":
        assert len(measured) == 2, result
    if case == "miss":
        assert not result["ok"] and not result["rolled_back_to_best"], (rack.values, resets, result)
        assert result["checkpoint"] in result["rollback_error"]
        assert rack.values == [initial - 2**-21]
    else:
        assert rack.values == [initial], (resets, result)
        assert result["rolled_back_to_best"] and result["ok"] == (route != "exception"), result
    assert resets == [initial]


@pytest.mark.parametrize("display", [True, False])
@pytest.mark.parametrize("case", [
    "invalid", "timeout", "manual", "sibling", "after-best", "lost-ack", "missing-ack",
    "invalid-after", "persistent", "changed-after",
])
def test_design_dispatch(monkeypatch, tmp_path, rack, display, case):
    """Only setters sent to the bridge can require a compensating write."""
    rack.name, rack.display = "Serum", display
    rack.labels = ["Filter 1 Cutoff", "Unmapped Widget"]
    rack.values = [.25, .41]
    original, batch = rack.call, rack.call_batch
    armed = False
    heard_reads = 0
    faults, heard = [], []

    def call(action, **p):
        nonlocal armed, heard_reads
        if action == "project.saveUndo":
            armed = True
        reply = original(action, **p)
        if action != "plugins.params" or not armed:
            return reply
        if len(heard) == 2:
            heard_reads += 1  # first readback, then preflight of the next edit
        if case in ("invalid-after", "persistent", "changed-after") and rack.writes:
            if case == "persistent" or rack.values[0] != .25:
                reply["params"][1]["value"] = -1
                if case == "changed-after":
                    reply["params"][1]["name"] = "Different"
                faults.append(case)
        elif not faults and (case in ("timeout", "manual", "invalid", "sibling")
                             or case == "after-best" and heard_reads == 2):
            faults.append(case)
            if case in ("manual", "after-best"):
                rack.values[0] = .33
            if case == "timeout":
                raise TimeoutError("no response to preflight")
            if case == "sibling":
                reply["params"][1]["name"] = "Different"
            else:
                reply["params"][1]["value"] = -1
        return reply

    def send(actions):
        response = batch(actions)
        if not faults and actions[0][0] == "plugins.setParam" and case in ("lost-ack", "missing-ack"):
            faults.append(case)
            if case == "lost-ack":
                raise TimeoutError("no response to dispatched write")
            return []
        return response

    def write(v, i, *args):
        rack.writes.append((i, v))
        rack.values[i] = v
        if case in ("invalid", "timeout", "sibling"):
            rack.values[1] = 1 - v

    def audition(*args, **kwargs):
        heard.append(rack.values.copy())
        better = case == "after-best" and len(heard) == 2
        return dict(ok=True, silent=False, centroid_hz=1500. if better else 500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

    monkeypatch.setattr(rack, "call", call)
    monkeypatch.setattr(rack, "call_batch", send)
    result = run_design(monkeypatch, tmp_path, rack, write, audition, 2 if case == "after-best" else 1)
    assert faults, (case, result)
    if case in ("lost-ack", "missing-ack", "invalid-after", "persistent", "changed-after"):
        assert not result["ok"] and result["backup_snapshot"]
        if case == "changed-after":
            assert len(rack.writes) == 1 and not result["rolled_back_to_best"]
            return
        assert len(rack.writes) == 2 and rack.writes[-1] == (0, .25)
        assert rack.values == heard[0]
        assert result["rolled_back_to_best"] == (case != "persistent")
        if case == "persistent":
            assert result["rollback_error"]
    else:
        assert len(rack.writes) == int(case == "after-best"), (rack.writes, rack.values, result)
        assert rack.values == ([.33, .41] if case in ("manual", "after-best") else heard[0])
        assert not result["ok"] and result["apply_error"] and not result["rolled_back_to_best"]
        assert not result["history"][-1]["applied_changes"]


@pytest.mark.parametrize("peak", [.9, -1.5])
@pytest.mark.parametrize("case", [
    "first", "preflight", "renamed-back", "tail", "invalid", "invalid-tail", "stable", "stable-tail",
])
def test_master_layout(monkeypatch, rack, peak, case):
    """A full mix must not probe a slot its own checkpoint would refuse to restore."""
    rack.track = 0
    rack.labels = ["Limiter ceiling"] + [""] * (511 if case.endswith("tail") else 0) + ["Drive"]
    rack.values = [.5] + [.4] * (len(rack.labels) - 1)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", lambda *_: f"{rack.values[0]*10-5:.3f} dB")
    measured, probes = [], []
    original = rack.call

    def call(action, **p):
        if action == "plugins.setParamValue":
            probes.append(p)
        if case == "preflight" and action == "plugins.params" and len(measured) == 1:
            if measured[0]:
                rack.labels[-1] = "Gain"
            measured[0] = True
        if case == "renamed-back" and action == "mixer.checkpointTrack" and not measured:
            rack.labels[-1] = "Gain"
        return original(action, **p)

    def report(*args):
        measured.append(False)
        if case in ("first", "tail"):
            rack.labels[-1] = "Gain"
        if case.startswith("invalid"):
            rack.values[-1] = -1
        if case == "renamed-back":
            rack.labels[-1] = "Drive"
        return {"integrated_lufs": -9., "true_peak_dbtp": .5 if len(measured) == 1 else peak}

    monkeypatch.setattr(rack, "call", call)
    monkeypatch.setattr(loudness, "report", report)
    result = rack.tools["mixer_converge_mix"](mode="full", max_iterations=1, dry_run=False)
    if case.startswith("stable"):
        assert probes and rack.writes and len(measured) == 2
        assert rack.values[0] == .5 if peak > 0 else rack.values[0] < .45
    else:
        assert not probes and not rack.writes, (case, rack.values[0], len(rack.writes), result)
        assert rack.values[0] == .5 and not result["ok"] and result["error"]


@pytest.mark.parametrize("initial_db", [-20., 0.])
@pytest.mark.parametrize("fault", [
    "throw", "negative", "persistent", "bypass", "manual-ceiling", "lost", "cancelled",
    "guard", "getter", "readback", "stale-name", "lost-sibling", "lost-layout", "lost-target",
])
def test_full_mix_preflight(monkeypatch, rack, initial_db, fault):
    """Run the planner. A rejected ceiling probe must never undo a producer's edit."""
    from fl_studio_mcp import protocol

    rack.track = 0
    rack.labels = ["Limiter ceiling", "Drive"]
    rack.values = [.85, .41]
    send = rack.call
    gain = initial_db
    bypass = False
    setters = []
    reads = 0
    triggered = []
    lost = fault.startswith("lost")

    def call(action, **p):
        nonlocal reads, gain, bypass
        if action.startswith(("mixer.set", "plugins.set")):
            setters.append((action, p.get("param")))
        if action == "mixer.setVolumeDb":
            gain = p["db"]
        if action == "mixer.setVolume":
            gain = round(p["volume"] * 25 - 20, 2)
        if action == "mixer.setSlot":
            bypass = not p["enabled"]
        if action == "mixer.trackInfo" and fault == "readback" and gain != initial_db:
            triggered.append(True)
            rack.values[1] = .33
            raise getattr(protocol, "CommandNotRun", protocol.RPCError)(action, "read cancelled")
        if action == "plugins.params":
            reads += 1
            if reads == 4 and not lost and fault not in ("cancelled", "guard", "getter", "readback"):
                triggered.append(True)
                rack.values[1] = .33
                if fault == "bypass":
                    bypass = True
                if fault == "manual-ceiling":
                    rack.values[0] = .73
                if fault == "stale-name":
                    rack.labels[1] = "Changed Drive"
                if fault == "throw":
                    raise OSError("transient read")
        if action == "plugins.setParamValue" and (lost or fault in ("cancelled", "guard", "getter")):
            triggered.append(True)
            rack.values[:] = [.73, .33]
            if fault == "cancelled":
                raise getattr(protocol, "CommandNotRun", protocol.RPCError)(action, "cancelled")
            if lost:
                if fault == "lost-layout":
                    rack.labels[1] = "Other"
                if fault == "lost-target":
                    rack.values[0] = -1
                if fault == "lost-sibling":
                    def broken(i, *_):
                        if i == 1:
                            raise ValueError("unreadable sibling")
                        return rack.values[i]
                    monkeypatch.setattr(bridge.plugins, "getParamValue", broken)
                raise TimeoutError("probe reply lost")
            with monkeypatch.context() as m:
                if fault == "guard":
                    m.setattr(bridge.plugins, "getPluginName", lambda *_: "Other FX")
                else:
                    m.setattr(bridge.plugins, "getParamValue", lambda *_: -1)
                return send(action, **p)
        result = send(action, **p)
        if action in ("mixer.trackInfo", "mixer.checkpointTrack") and p["track"] == 0:
            result.update(volume_db=gain, volume=(gain + 20) / 25)
            if action == "mixer.checkpointTrack" and p["track"] == 0:
                result["slots"]["0"]["enabled"] = not bypass
        if action == "plugins.params" and (reads == 4 and fault in ("negative", "bypass", "manual-ceiling")
                                            or reads >= 4 and fault == "persistent"):
            result["params"][1]["value"] = -1
        return result

    monkeypatch.setattr(rack, "call", call)
    monkeypatch.setattr(loudness, "report", lambda *_: {"integrated_lufs": -9., "true_peak_dbtp": .5})
    result = rack.tools["mixer_converge_mix"](mode="full", max_iterations=1, dry_run=False)
    if fault == "readback" and initial_db == -20.:
        # At the floor the plan has no fader edit. The valid ceiling remains reversible.
        assert not triggered and rack.values == [.85, .41] and result["rolled_back_to_best"]
        return
    assert triggered and not result["ok"] and result.get("error"), result
    expected = .73 if fault in ("manual-ceiling", "cancelled", "guard", "getter", "lost-layout") else .85
    assert rack.values == ([-1, .33] if fault == "lost-target" else [expected, .33]), (setters, result)
    assert bypass == (fault == "bypass") and not rack.enabled
    assert gain == initial_db
    assert [a for a, _ in setters if a.startswith("mixer.")] == (
        [] if initial_db == -20. else ["mixer.setVolumeDb", "mixer.setVolume"])
    assert [(i, v) for _, i, v in rack.writes] == ([(0, .85)] if fault in ("lost", "lost-sibling") else [])
    assert not result["rolled_back_to_best"] and result.get("rollback_error"), result


@pytest.mark.parametrize("display", [True, False])
@pytest.mark.parametrize("case", ["clean", "manual", "interrupted", "getter", "lost", "refused", "cancelled", "both"])
def test_design_best_scope(monkeypatch, tmp_path, rack, display, case):
    """A previous proposal must not authorize resetting a new manual edit."""
    from fl_studio_mcp import protocol

    rack.name, rack.display = "Serum", display
    rack.labels = ["Filter 1 Cutoff", "Filter 1 Resonance", "Macro X"]
    rack.values = [.25, .5, .41]
    heard = []
    send = rack.call_batch
    injected = []

    def batch(actions):
        if not injected and len(heard) == 2 and any(a == "plugins.setParam" for a, _ in actions):
            injected.append(True)
            if case == "lost":
                send(actions)
                rack.values[1] = .91
                raise TimeoutError("lost setter reply")
            if case == "cancelled":
                rack.values[1] = .91
                raise getattr(protocol, "CommandNotRun", protocol.RPCError)("batch", "cancelled")
            if case == "refused":
                rack.values[1] = .91
                for action, p in actions:
                    if action == "plugins.setParam" and p["param"] == 1:
                        p["expected_label"] = "Other"
        return send(actions)

    def read(i, *args):
        if case == "getter" and i == 1 and len(heard) == 3:
            raise RuntimeError("unreadable resonance")
        return rack.read(i, *args)

    def audition(*args, **kwargs):
        heard.append(rack.values.copy())
        if len(heard) == 3 and case in ("manual", "interrupted", "getter"):
            rack.values[1] = .91
            if case == "interrupted":
                raise RuntimeError("interrupted audition")
        improved = 1500. if case in ("refused", "both") else 510.
        return dict(ok=True, silent=False, centroid_hz=improved if len(heard) == 2 else 500.,
                    attack_ms=90., sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

    monkeypatch.setattr(bridge.plugins, "getParamValue", read)
    monkeypatch.setattr(rack, "call_batch", batch)
    result = run_design(monkeypatch, tmp_path, rack, rack.write, audition, 2)
    assert injected and result["best_iteration"] == 1, result
    expected = {"both": [0, 1, 0, 1, 0, 1], "cancelled": [0, 1]}.get(case, [0, 1, 0, 0])
    assert [i for _, i, _ in rack.writes] == expected, (rack.writes, result)
    if case in ("both", "clean"):
        assert rack.values == heard[1] and result["ok"] and result["rolled_back_to_best"]
    else:
        assert rack.values == [heard[1][0], .91, .41]
        assert not result["ok"] and not result.get("rolled_back_to_best")
        assert result.get("apply_error" if case == "cancelled" else "rollback_error"), result


@pytest.mark.parametrize("field", ["pan", "stereo_separation", "eq", "volume"])
@pytest.mark.parametrize("failure", ["cancelled", "rejected", "lost", "failed", "after-best", "after-reset"])
def test_full_mix_scope(monkeypatch, rack, field, failure):
    """Scope belongs to a checkpoint. Include uncertain writes, exclude later rejected ones."""
    from fl_studio_mcp import protocol

    rack.track = 0
    controls = {"pan": .1, "stereo_separation": .1, "volume": .8}
    bands = {str(b): dict(gain=.5, frequency=.4, bandwidth=.3) for b in range(3)}
    fields = {
        "pan": (dict(kind="pan", track=1, after=.3), "mixer.setPan", "pan"),
        "stereo_separation": (dict(kind="stereo_separation", track=1, after=.3), "mixer.setStereoSep", "separation"),
        "eq": (dict(kind="eq_band", track=1, band=2, freq_hz=4000, after_db=1.), "mixer.setEQBand", "gain"),
        "volume": (dict(kind="gain_db", track=1, after_db=-2.), "mixer.setVolumeDb", "db"),
    }
    act, setter, arg = fields[field]
    old = .5 if field == "eq" else controls[field]
    send = rack.call
    attempts = []
    initial = []

    def call(action, **p):
        if action == "mixer.checkpointTrack" and p["track"] == 1:
            return dict(send(action, **p), **controls, eq=bands)
        if action == "mixer.setVolume":
            attempts.append(action)
            controls["volume"] = p["volume"]
        if action == setter:
            attempts.append(action)
            cancel = len(attempts) == {"cancelled": 1, "rejected": 1, "after-best": 2, "after-reset": 3}.get(failure)
            if field == "eq":
                assert p["band"] == 2, "wrong EQ band"
                bands["2"]["gain"] = .9 if cancel else (.6 if p.get("gain_db") else p[arg])
            else:
                controls[field] = .9 if cancel else (.6 if field == "volume" else p[arg])
            if cancel:
                if failure == "rejected":
                    return {"ok": False, "not_run": True, "error": "setter rejected"}
                raise getattr(protocol, "CommandNotRun", protocol.RPCError)(action, "unpublished")
            if len(attempts) == 1 and failure == "lost":
                raise TimeoutError("unknown setter outcome")
        return send(action, **p)

    def drive(**cb):
        initial.append(cb["measure_fn"]()["snapshot"])
        try:
            applied = cb["apply_fn"]([act])
            if failure == "rejected":
                assert applied == {"ok": False, "error": "setter rejected"}
            if failure == "after-best":
                initial.append(cb["measure_fn"]()["snapshot"])
            if failure == "after-reset":
                assert cb["restore_fn"](initial[-1])["ok"]
            if failure.startswith("after-"):
                cb["apply_fn"]([act])
        except (protocol.RPCError, TimeoutError):
            pass
        rack.values[0] = .66
        bands["0"]["gain"] = .7
        restore = cb["restore_fn"](initial[-1])
        return dict(ok=False, rollback_error=restore.get("error"))

    monkeypatch.setattr(rack, "call", call)
    monkeypatch.setattr(loudness, "report", lambda *_: {"integrated_lufs": -9., "true_peak_dbtp": .5})
    monkeypatch.setattr(closed_loop_mix, "converge_multitrack_mix", drive)
    result = rack.tools["mixer_converge_mix"](mode="full", dry_run=False, kick_track=1)
    assert initial and attempts and result.get("rollback_error"), result
    expected = old if failure in ("lost", "failed") else .9
    assert (bands["2"]["gain"] if field == "eq" else controls[field]) == expected
    assert bands["0"]["gain"] == .7 and rack.values == [.66] and not rack.writes
    assert len(attempts) == {"cancelled": 1, "rejected": 1, "lost": 2, "failed": 2,
                             "after-best": 2, "after-reset": 3}[failure]


@pytest.fixture
def mix_wire(monkeypatch, tmp_path, rack):
    """Run mixer and plugin calls through command files and the real handlers."""
    import json
    import time
    from fl_studio_mcp.bridge_client import BridgeClient

    client = BridgeClient(bridge_dir=tmp_path)
    client._wake_sender = None
    client.heartbeat_file.write_text(json.dumps({"protocol": 2, "ts": time.time()}))
    rack.track = 0
    rack.labels = ["Limiter ceiling", "Drive"]
    rack.values = [.85, .41]
    rack.controls = {i: {"volume": .8, "pan": .1, "stereo_separation": .1} for i in range(17)}
    rack.moves = []
    rack.commands = []
    original = rack.call

    def respond(action, request_id, deadline, **kwargs):
        cmd = json.loads(client.command_file.read_bytes())
        assert cmd["id"] == request_id
        items = cmd.get("batch", [cmd])
        rack.commands.extend(items)
        rows = [bridge._action_response(item, include_traceback=False) for item in items]
        return {"ok": True, "results": rows} if "batch" in cmd else rows[0]

    def single(action, **p):
        if action == "project.metadata":
            return {"mixer_tracks": 18, "title": "Session"}
        if action == "mixer.allTracks" or not action.startswith(("mixer.", "plugins.")):
            return original(action, **p)
        return client.call(action, **p)

    def set_knob(t, field, value):
        rack.moves.append((t, field, value))
        rack.controls[t][field] = value

    monkeypatch.setattr(bridge, "_log", lambda *_: None)
    monkeypatch.setattr(client, "_wait_for_response", respond)
    monkeypatch.setattr(rack, "call", single)
    monkeypatch.setattr(rack, "call_batch", client.call_batch)
    m = bridge.mixer
    monkeypatch.setattr(m, "trackCount", lambda: 18)
    monkeypatch.setattr(m, "getTrackName", lambda i: "Master" if not i else f"Track {i}")
    monkeypatch.setattr(m, "getTrackVolume", lambda i, mode=0: (
        bridge._fader_db(rack.controls[i]["volume"]) if mode else rack.controls[i]["volume"]))
    monkeypatch.setattr(m, "getTrackPan", lambda i: rack.controls[i]["pan"])
    monkeypatch.setattr(m, "getTrackStereoSep", lambda i: rack.controls[i]["stereo_separation"])
    for suffix, key in (("Volume", "volume"), ("Pan", "pan"), ("StereoSep", "stereo_separation")):
        monkeypatch.setattr(m, "setTrack" + suffix, lambda t, v, k=key: set_knob(t, k, v))
    for fn in ("isTrackMuted", "isTrackSolo", "isTrackArmed", "getTrackColor", "getRouteSendActive"):
        monkeypatch.setattr(m, fn, lambda *_: 0, raising=False)
    monkeypatch.setattr(m, "getEqBandCount", lambda: 3)
    monkeypatch.setattr(m, "getSlotCount", lambda *_: 2, raising=False)
    monkeypatch.setattr(m, "getTrackPluginId", lambda t, s: t * 10 + s)
    monkeypatch.setattr(m, "getPluginMixLevel", lambda t, s: .7, raising=False)
    monkeypatch.setattr(m, "isTrackSlotsEnabled", lambda t: 1, raising=False)
    monkeypatch.setattr(bridge.midi, "REC_Plug_Mute", 100, raising=False)
    monkeypatch.setattr(bridge.device, "getLinkedValue", lambda ev: 1, raising=False)
    monkeypatch.setattr(bridge.plugins, "isValid", lambda t, s, ug: t == 0)
    monkeypatch.setattr(bridge.plugins, "getPluginName", lambda t, s, *_: "Other FX" if s else rack.name)
    monkeypatch.setattr(bridge.plugins, "getParamName", lambda pid, t, s, *_: (
        f"Independent {pid}" if s else rack.labels[pid]))
    return rack


@pytest.mark.parametrize("phase", ["initial", "rollback"])
@pytest.mark.parametrize("fault", ["occupancy", "name", "mix", "sentinel", "enabled", "rack", "healthy"])
def test_full_mix_unrelated_fx(monkeypatch, mix_wire, phase, fault):
    rack = mix_wire
    broken = []
    triggered = []
    sample = []

    def inject(module, method, predicate):
        get = getattr(module, method)

        def faulty(*args):
            if broken and predicate(*args):
                triggered.append(method)
                if fault == "sentinel":
                    return -1
                raise RuntimeError("unreadable unrelated FX slot")
            return get(*args)

        monkeypatch.setattr(module, method, faulty)

    if fault == "enabled":
        inject(bridge.device, "getLinkedValue", lambda ev: ev == 101)
    elif fault == "rack":
        inject(bridge.mixer, "isTrackSlotsEnabled", lambda t: t == 0)
    elif fault != "healthy":
        module, fn = {"occupancy": (bridge.plugins, "isValid"), "name": (bridge.plugins, "getPluginName")
                      }.get(fault, (bridge.mixer, "getPluginMixLevel"))
        inject(module, fn, lambda t, s, *_: t == 0 and s == 1)

    if phase == "initial":
        broken.append(True)
    original = rack.call

    def call(action, **p):
        result = original(action, **p)
        if action == "plugins.setParamValue":
            sample.append((rack.controls[0]["volume"], rack.values[0]))
            broken.append(True)
        return result

    monkeypatch.setattr(rack, "call", call)
    monkeypatch.setattr(loudness, "report", lambda *_: {"integrated_lufs": -9., "true_peak_dbtp": .5})
    result = rack.tools["mixer_converge_mix"](mode="full", max_iterations=1, dry_run=False)
    if fault != "healthy":
        assert triggered and not result["ok"] and not result.get("rolled_back_to_best"), result
        if phase == "initial":
            assert not rack.moves and not rack.writes and not result.get("checkpoint")
            return
        assert result.get("rollback_error"), result
    else:
        assert result["rolled_back_to_best"], result
    assert len(sample) == 1 and sample[0][0] < .8 and sample[0][1] < .8, (sample, result)
    assert rack.controls[0]["volume"] == .8 and rack.values == [.85, .41], (rack.moves, rack.values, result)
    assert all(c["params"].get("slot") == 0 for c in rack.commands if c["action"].startswith("plugins.set"))
    assert not any(c["action"] == "mixer.setSlot" for c in rack.commands)


@pytest.mark.parametrize("fault", ["empty", "unreadable", "replacement"])
def test_unverified_limiter_does_not_block_independent_fader(monkeypatch, mix_wire, fault):
    rack = mix_wire
    send = rack.call
    applied = []

    def call(action, **p):
        reply = send(action, **p)
        if action == "plugins.setParamValue":
            applied.append(rack.values[0])
            if fault == "empty":
                monkeypatch.setattr(bridge.plugins, "isValid", lambda t, s, ug: t == 0 and s == 1)
            else:
                rack.name = "" if fault == "unreadable" else "Other Limiter"
        return reply

    monkeypatch.setattr(rack, "call", call)
    monkeypatch.setattr(loudness, "report", lambda *_: {"integrated_lufs": -9., "true_peak_dbtp": .5})
    result = rack.tools["mixer_converge_mix"](mode="full", max_iterations=1, dry_run=False)
    assert result.get("rollback_error") and not result.get("rolled_back_to_best"), result
    assert applied == [rack.values[0]] and rack.values[0] < .8
    assert len(rack.moves) == 2 and rack.controls[0]["volume"] == .8
    assert not any(c["action"] == "plugins.setParam" for c in rack.commands)


@pytest.mark.parametrize("field", ["volume", "pan", "stereo_separation"])
@pytest.mark.parametrize("case", ["range", "partial", "readback", "accepted", "earlier"])
def test_mix_track_refusal(monkeypatch, mix_wire, field, case):
    rack = mix_wire
    old = rack.controls[16][field]
    proposal = {"pan": dict(kind="pan", track=16, after=.35),
                "stereo_separation": dict(kind="stereo_separation", track=16, after=.35),
                "volume": dict(kind="gain_db", track=16, after_db=-3.)}[field]
    errors = []
    reject = []
    method = {"volume": "setTrackVolume", "pan": "setTrackPan", "stereo_separation": "setTrackStereoSep"}[field]
    setter = getattr(bridge.mixer, method)

    def count():
        if reject:
            reject.pop()
            return 17
        return 18

    def set_knob(track, value):
        setter(track, value)
        if len(rack.moves) == 1:
            if case == "partial":
                raise RuntimeError("setter moved before error")
            if case == "readback":
                reject.append(True)

    def drive(**cb):
        if case == "earlier":
            assert cb["apply_fn"]([proposal])["ok"]
        if case in ("range", "earlier"):
            rack.controls[16][field] = .9
            reject.append(True)
        try:
            applied = cb["apply_fn"]([proposal])
            if applied.get("ok") is False:
                errors.append(applied["error"])
        except Exception as exc:
            errors.append(str(exc))
        restored = cb["restore_fn"](None)
        return dict(ok=False, rolled_back_to_best=restored["ok"], rollback_error=restored.get("error"))

    monkeypatch.setattr(bridge.mixer, "trackCount", count)
    monkeypatch.setattr(bridge.mixer, method, set_knob)
    monkeypatch.setattr(closed_loop_mix, "converge_multitrack_mix", drive)
    result = rack.tools["mixer_converge_mix"](mode="full", dry_run=False, kick_track=16)
    assert bool(errors) == (case != "accepted") and not reject, (result, errors)
    if case == "range":
        assert "out of range" in errors[0]
        assert rack.controls[16][field] == .9 and not rack.moves, (rack.moves, result)
        assert result.get("rollback_error") and not result["rolled_back_to_best"]
    else:
        assert len(rack.moves) == 2 and rack.controls[16][field] == old, (rack.moves, result)
        assert result["rolled_back_to_best"], (errors, result)


@pytest.mark.parametrize("case", ["none", "type", "throw", "count", "fewer", "setter", "lost"])
def test_full_mix_eq_refusal(monkeypatch, rack, case):
    """Run actual EQ handlers, including the first setter of a partial application."""
    rack.track = 0
    before = dict(frequency=.4, gain=.5, bandwidth=.3)
    state = before.copy()
    writes, failures = [], []
    send = rack.call
    uncertain = case in ("setter", "lost")

    def count():
        if failures:  # Transient error. A compensating write would now succeed.
            return 3
        if case == "count":
            raise RuntimeError("band count unavailable")
        return 2 if case == "fewer" else 3

    def frequency(t, b, mode=0):
        if not mode:
            return state["frequency"]
        if case == "throw":
            raise RuntimeError("unavailable Hz")
        if case == "type":
            raise TypeError("no mode")
        return None if case == "none" else 4000.

    def write(t, b, v, key):
        writes.append((t, b, key))
        state[key] = v
        if case == "setter" and len(writes) == 1:
            raise RuntimeError("setter changed FL before failing")

    def call(action, **p):
        if action == "mixer.checkpointTrack" and p["track"] == 1:
            return dict(send(action, **p), eq={"2": state.copy()})
        if action in ("mixer.setEQBand", "mixer.getEQ"):
            result = bridge._execute(action, p)
            if case == "lost" and not failures and writes:
                raise TimeoutError("lost confirmation")
            return result
        return send(action, **p)

    def drive(**cb):
        if not uncertain:
            state["gain"] = .89
        try:
            applied = cb["apply_fn"]([dict(kind="eq_band", track=1, band=2, freq_hz=4000, after_db=1.)])
            if applied.get("ok") is False:
                failures.append(applied["error"])
        except Exception as exc:
            failures.append(str(exc))
        restored = cb["restore_fn"](None)
        return dict(ok=False, rollback_error=restored.get("error"), rolled_back_to_best=restored["ok"])

    monkeypatch.setattr(bridge.general, "getVersion", lambda: 45)
    monkeypatch.setattr(bridge.ui, "getVersion", lambda: "26.2.3")
    monkeypatch.setattr(bridge.mixer, "getEqBandCount", count)
    monkeypatch.setattr(bridge.mixer, "getEqFrequency", frequency)
    for suffix in ("Gain", "Frequency", "Bandwidth"):
        if suffix != "Frequency":
            monkeypatch.setattr(bridge.mixer, "getEq" + suffix, lambda *_, k=suffix.lower(): state[k])
        monkeypatch.setattr(bridge.mixer, "setEq" + suffix,
                            lambda t, b, v, k=suffix.lower(): write(t, b, v, k), raising=False)
    monkeypatch.setattr(rack, "call", call)
    monkeypatch.setattr(closed_loop_mix, "converge_multitrack_mix", drive)
    result = rack.tools["mixer_converge_mix"](mode="full", dry_run=False, kick_track=1)
    assert failures and failures[0] and result["rolled_back_to_best"] == uncertain, (writes, result)
    if uncertain:
        assert writes and state == before and not result.get("rollback_error")
    else:
        assert not writes and state == dict(before, gain=.89) and result.get("rollback_error")


@pytest.mark.parametrize("key", ["idx", "index", "separate"])
@pytest.mark.parametrize("case", ["512", "513", "641", "relabel", "duplicate", "missing", "value", "alias"])
def test_limiter_page_addresses(monkeypatch, rack, key, case):
    """Keep the semantic window at 512, but check every address in a full restore."""
    rack.track = 0
    size = int(case) if case.isdigit() else 513
    rack.labels = ["Limiter ceiling"] + [""] * (size - 2) + ["Drive"]
    rack.values = [.5] + [.4] * (size - 1)
    monkeypatch.setattr(bridge.plugins, "getParamValueString", lambda *_: f"{rack.values[0]*10-5:.3f} dB")
    send = rack.call
    measured = []

    def call(action, **p):
        if action.startswith("plugins.") and "param" in p:
            p["param"] -= 1000
            assert 0 <= p["param"] < size
        result = send(action, **p)
        if action == "plugins.params":
            if key == "separate":
                result.pop("total")
            rows = result["params"]
            for row in rows:
                row["index" if key == "index" else "idx"] = row.pop("idx") + 1000
            if measured and p.get("offset") == 512:
                if case == "relabel":
                    rows[0]["name"] = "New"
                elif case == "duplicate":
                    rows[0]["index" if key == "index" else "idx"] = 1000
                elif case == "missing":
                    rows.clear()
                elif case == "value":
                    rows[0]["value"] = -1
                elif case == "alias":
                    rows[0].update(idx=1512, index=0)
        return result

    def report(*args):
        measured.append(True)
        return {"integrated_lufs": -9., "true_peak_dbtp": .5 if len(measured) == 1 else -1.5}

    monkeypatch.setattr(rack, "call", call)
    monkeypatch.setattr(loudness, "report", report)
    result = rack.tools["mixer_converge_mix"](mode="full", max_iterations=1, dry_run=False)
    if case.isdigit():
        assert result["ok"] and rack.writes and len(measured) == 2
        assert rack.values[0] == pytest.approx(.4, abs=.001) and rack.values[1:] == [.4] * (size - 1)
    else:
        assert not result["ok"] and not rack.writes and rack.values[0] == .5


def test_limiter_slot_name(monkeypatch, rack):
    rack.name = "Fruity Limiter "
    test_limiter_page_addresses(monkeypatch, rack, "idx", "513")


@pytest.mark.parametrize("route", ["design", "no-display", "variations", "callable"])
@pytest.mark.parametrize("fault", ["lock", "heartbeat", "encode", "replace", "manual", "cancel", "lost", "malformed"])
def test_setter_publication(monkeypatch, tmp_path, rack, route, fault):
    """Run the actual file transport for setters. Only a published, uncancelled edit can need a reset."""
    _exercise_publication(monkeypatch, tmp_path, rack, route, fault)


@pytest.mark.parametrize("route", ["design", "no-display", "variations", "callable"])
@pytest.mark.parametrize("fault", ["label", "count", "name", "empty", "getter", "setter"])
def test_callback_rejection(monkeypatch, tmp_path, rack, route, fault):
    """A refused guard never ran the setter. A throwing setter may already have edited FL."""
    _exercise_publication(monkeypatch, tmp_path, rack, route, fault)


def _exercise_publication(monkeypatch, tmp_path, rack, route, fault):
    import json
    import time
    from unittest.mock import Mock

    from fl_studio_mcp import bridge_client as transport, variations

    rack.name, rack.display = "Serum", route != "no-display"
    rack.labels = ["Filter 1 Cutoff", "Unmapped Widget"]
    rack.values = [.25, .41]
    target = bridge._plugin_target
    callback = fault in ("label", "count", "name", "empty", "getter", "setter")
    uncertain = fault in ("lost", "malformed", "setter")
    manual = fault == "manual" or callback and fault not in ("getter", "setter")
    monkeypatch.setattr(bridge, "_log", lambda *_: None)
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "map.json"))
    client = transport.BridgeClient(bridge_dir=tmp_path)
    client._wake_sender = None
    original = rack.call
    attempted, published = [], []

    def write(value, pid, *args):
        rack.writes.append(value)
        rack.values[pid] = value
        if fault == "setter" and len(attempted) == 1:
            raise RuntimeError("failed after writing")
        if not uncertain:
            rack.values[1] = 1 - value

    def respond(action, request_id, deadline, **kwargs):
        cmd = json.loads(client.command_file.read_bytes())
        assert cmd["id"] == request_id
        published.append(cmd)
        if fault == "cancel" and len(attempted) == 1:
            client.heartbeat_file.write_text(json.dumps({"protocol": 2, "waiting_id": request_id}))
            client._wake_sender = lambda: client.response_file.write_text(
                json.dumps({"id": request_id, "ok": True, "results": []}))
            return transport.BridgeClient._wait_for_response(client, action, request_id, 0, **kwargs)
        with monkeypatch.context() as m:
            if callback and len(attempted) == 1:
                m.setattr(bridge, "_plugin_target", target)
                if manual:
                    rack.values[0] = .33
                if fault == "empty":
                    m.setattr(bridge.plugins, "isValid", lambda *_: False)
                if fault == "count":
                    m.setattr(bridge.plugins, "getParamCount", lambda *_: 3)
                if fault == "name":
                    m.setattr(bridge.plugins, "getPluginName", lambda *_: "Different")
                if fault == "label":
                    m.setattr(bridge.plugins, "getParamName", lambda *_: "Master Gain")
                if fault == "getter":
                    m.setattr(bridge.plugins, "getParamName", Mock(side_effect=RuntimeError("busy")))
            rows = [bridge._action_response(item, include_traceback=False) for item in cmd.get("batch", [cmd])]
        if len(attempted) == 1:
            if fault == "lost":
                raise transport.RPCError(action, "lost reply")
            if fault == "malformed":
                return {"ok": True}
        return {"ok": True, "results": rows} if "batch" in cmd else rows[0]

    def submit(send, value):
        attempted.append(value)
        client.heartbeat_file.write_text(json.dumps({"protocol": 2, "ts": time.time()}))
        with monkeypatch.context() as m:
            if len(attempted) == 1:
                if fault == "lock":
                    m.setattr(transport, "_request_lock", Mock(acquire=Mock(return_value=False)))
                if fault == "heartbeat":
                    client.heartbeat_file.unlink()
                if fault == "encode":
                    m.setattr(transport, "encode_command", Mock(side_effect=ValueError("invalid payload")))
                if fault in ("replace", "manual"):
                    if fault == "manual":
                        rack.values[0] = .33
                    m.setattr(transport.os, "replace", Mock(side_effect=PermissionError("blocked")))
            return send()

    def single(action, **p):
        if action == "plugins.setParam":
            return submit(lambda: client.call(action, **p), p["value"])
        return original(action, **p)

    def batch(actions):
        if actions[0][0] == "plugins.setParam":
            return submit(lambda: client.call_batch(actions), actions[0][1]["value"])
        return [{"ok": True, "result": original(a, **p)} for a, p in actions]

    monkeypatch.setattr(client, "_wait_for_response", respond)
    monkeypatch.setattr(rack, "call_batch", batch)
    monkeypatch.setattr(bridge.plugins, "setParamValue", write)
    if route in ("design", "no-display"):
        features = dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                        sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)
        result = run_design(monkeypatch, tmp_path, rack, write, Mock(return_value=features), 1)
        assert result and not result["ok"] and result["apply_error"], result
        assert result["rolled_back_to_best"] == uncertain, (attempted, rack.writes, result)
        assert bool(result["history"][-1]["applied_changes"]) == uncertain
    else:
        with pytest.raises((RuntimeError, ValueError, TimeoutError)):
            variations.generate_plugin_variations(call_bridge=single if route == "callable" else rack,
                                                  index=0, count=2, store=variations.TakesStore())
    assert attempted and attempted[0] != .25
    assert len(attempted) == 1 + int(uncertain), (attempted, rack.writes, rack.values)
    assert len(published) == (2 if uncertain else int(fault == "cancel" or callback))
    assert rack.writes == ([attempted[0], .25] if uncertain else [])
    assert rack.values == ([.33, .41] if manual else [.25, .41])


@pytest.mark.parametrize("reject", [0, 1, 2])
@pytest.mark.parametrize("prior", [False, True])
def test_partial_callback_rejection(monkeypatch, rack, reject, prior):
    """Preserve edits on either side of a rejected address and any earlier write to that address."""
    from fl_studio_mcp import sound_design

    rack.labels = ["Cutoff", "Resonance", "Drive"]
    rack.values = [.25, .41, .5]
    monkeypatch.setattr(bridge, "_log", lambda *_: None)
    target = sound_design.PluginTarget(rack.name, 3, dict(enumerate(rack.labels)))
    rack.labels[reject] = "Different"
    sent = {reject} if prior else set()
    monkeypatch.setattr(rack, "call_batch", lambda actions: [
        bridge._action_response(dict(action=a, params=p), include_traceback=False) for a, p in actions
    ])
    changes = [dict(param=i, after=.7) for i in range(3)]
    rows = sound_design.apply_param_changes(rack, index=0, slot=-1, location="channel",
                                            changes=changes, target=target, dispatched=sent)
    assert [i for _, i, _ in rack.writes] == [i for i in range(3) if i != reject]
    assert sent == ({0, 1, 2} if prior else {0, 1, 2} - {reject})
    assert [row["ok"] for row in rows] == [i != reject for i in range(3)]
    assert "changed" in rows[reject]["error"]


@pytest.mark.parametrize("failure", ["reply", "storage"])
@pytest.mark.parametrize("fault", [
    "healthy", "sentinel", "persistent", "renamed", "unreadable-target", "linked", "missed", "near", "changed",
])
def test_variation_reset(monkeypatch, tmp_path, rack, failure, fault):
    """Automatic recovery may skip an unrelated value only until the final full verification."""
    from fl_studio_mcp import sound_design, variations

    rack.name = "Serum"
    rack.labels, rack.values = ["Filter 1 Cutoff", "Unmapped Widget"], [.25, .41]
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "map.json"))
    save, send = sound_design.save_patch_snapshot, rack.call_batch
    injected = []

    def snapshot(client, name, **kwargs):
        if failure == "storage" and name.endswith("_v1"):
            injected.append(failure)
            raise RuntimeError("storage failure")
        return save(client, name, **kwargs)

    def batch(actions):
        results = send(actions)
        if not injected and failure == "reply" and rack.writes:
            injected.append(failure)
            raise TimeoutError("reply failure")
        return results

    def read(pid, *args):
        if rack.writes:
            if pid == 1 and (fault == "persistent" or (fault == "sentinel" and rack.values[0] != .25)):
                return -1
            if pid == 0 and fault == "unreadable-target":
                return -1
        return rack.values[pid]

    def write(value, pid, *args):
        rack.writes.append((pid, value))
        if len(rack.writes) == 2:
            if fault == "missed":
                return
            if fault == "near":
                value += 2**-21
            if fault == "linked":
                rack.values[1] = .75
        rack.values[pid] = value
        if fault == "renamed":
            rack.labels[1] = "Other"
        if fault == "changed":
            rack.name = "Different plugin"

    monkeypatch.setattr(bridge.plugins, "getParamValue", read)
    monkeypatch.setattr(bridge.plugins, "setParamValue", write)
    monkeypatch.setattr(sound_design, "save_patch_snapshot", snapshot)
    monkeypatch.setattr(rack, "call_batch", batch)
    store = variations.TakesStore()
    with pytest.raises((RuntimeError, ValueError, TimeoutError), match=failure + " failure") as error:
        variations.generate_plugin_variations(call_bridge=rack, index=0, count=2, store=store)
    assert injected == [failure] and not store.list_takes()
    assert rack.writes[0][0] == 0 and rack.writes[0][1] != .25
    blocked = fault in ("changed", "renamed", "unreadable-target")
    assert rack.writes[1:] == ([] if blocked else [(0, .25)]), (rack.writes, error.value)
    if not blocked and fault not in ("missed", "near", "linked"):
        assert rack.values == [.25, .41]
    if fault not in ("healthy", "sentinel"):
        assert "Could not restore baseline" in str(error.value), (rack.values, error.value)
    else:
        assert "Could not restore baseline" not in str(error.value)


@pytest.mark.parametrize("route", ["design", "variation", "storage"])
@pytest.mark.parametrize("fault", ["value", "persistent", "label", "target", "rename", "final-read"])
def test_recovery_getter(monkeypatch, tmp_path, rack, route, fault):
    """Throw from real handler getters after a write. Keep label, reset and final checks independent."""
    from unittest.mock import Mock

    from fl_studio_mcp import sound_design, variations

    rack.name = "Serum"
    rack.labels, rack.values = ["Filter 1 Cutoff", "Unmapped Widget"], [.25, .41]
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "map.json"))
    save, send = sound_design.save_patch_snapshot, rack.call_batch
    reads, failures = [], []

    def snapshot(client, name, **kwargs):
        if route == "storage" and name.endswith("_v1"):
            failures.append("storage")
            raise RuntimeError("interrupted")
        return save(client, name, **kwargs)

    def batch(actions):
        results = send(actions)
        if route != "storage" and not failures and rack.writes:
            failures.append("reply")
            raise TimeoutError("interrupted")
        return results

    def read_label(i, *_):
        if failures and i == 1:
            if fault == "label":
                raise RuntimeError("missing name")
            if fault == "rename":
                return "Changed"
        return rack.labels[i]

    def read(i, *_):
        phase = len(rack.writes)
        reads.append((phase, i))
        if failures and i == 1 and (fault == "persistent" or fault == "value" and phase == 1
                                    or fault == "final-read" and phase == 2):
            raise RuntimeError("transient value error")
        if failures and i == 0 and fault == "target":
            raise RuntimeError("target error")
        return rack.values[i]

    monkeypatch.setattr(bridge.plugins, "getParamName", read_label)
    monkeypatch.setattr(bridge.plugins, "getParamValue", read)
    monkeypatch.setattr(sound_design, "save_patch_snapshot", snapshot)
    monkeypatch.setattr(rack, "call_batch", batch)
    if route == "design":
        features = dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                        sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)
        result = run_design(monkeypatch, tmp_path, rack, rack.write, Mock(return_value=features), 1)
        assert not result["ok"] and "interrupted" in result["apply_error"]
        verified = result["rolled_back_to_best"]
        assert verified or result["rollback_error"]
    else:
        with pytest.raises((RuntimeError, ValueError, TimeoutError), match="interrupted") as error:
            variations.generate_plugin_variations(call_bridge=rack, index=0, count=2,
                                                  store=variations.TakesStore())
        verified = "Could not restore baseline" not in str(error.value)
    assert failures == ["storage" if route == "storage" else "reply"]
    assert rack.writes[0][1] == 0 and rack.writes[0][2] != .25
    blocked = fault in ("target", "rename", "label")
    assert rack.writes[1:] == ([] if blocked else [(rack.name, 0, .25)]), rack.writes
    if not blocked:
        assert rack.values == [.25, .41] and (2, 1) in reads
    assert verified == (fault == "value")


@pytest.mark.parametrize("fault", ["gap", "relabel", "write-target"])
def test_reset_second_batch(monkeypatch, tmp_path, rack, fault):
    _reset_second_batch(monkeypatch, tmp_path, rack, fault)


@pytest.mark.parametrize("fault", ["throw-gap", "throw-label", "throw-target"])
def test_reset_getter_second_batch(monkeypatch, tmp_path, rack, fault):
    _reset_second_batch(monkeypatch, tmp_path, rack, fault)


def _reset_second_batch(monkeypatch, tmp_path, rack, fault):
    """A later sparse write batch rechecks addresses in the intervening range."""
    from fl_studio_mcp import sound_design, variations

    rack.name = "Serum"
    rack.labels = [f"Mapped {i}" for i in range(35)]
    rack.values = [.25] * 35
    monkeypatch.setattr(bridge, "_plugin_target", lambda p: ((0, -1, True), None))
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "map.json"))
    mapped = [i for i in range(35) if i != 33]
    monkeypatch.setattr(sound_design, "classify_parameters", lambda rows: {
        str(i): {"idx": i, "name": rows[i]["name"], "group": "filter"} for i in mapped
    })
    changes = [dict(param=i, after=.5) for i in mapped]
    monkeypatch.setattr(sound_design, "plan_mutate_patch", lambda *a, **k: {"changes": changes})
    send = rack.call_batch

    def read(i, *_):
        if len(rack.writes) == len(mapped) + 32:
            if (i == 33 and fault == "throw-gap") or (i == 34 and fault == "throw-target"):
                raise RuntimeError("unreadable")
        return rack.values[i]

    def label(i, *_):
        if len(rack.writes) == len(mapped) + 32 and i == 33 and fault == "throw-label":
            raise RuntimeError("no label")
        return rack.labels[i]

    monkeypatch.setattr(bridge.plugins, "getParamValue", read)
    monkeypatch.setattr(bridge.plugins, "getParamName", label)

    def batch(actions):
        results = send(actions)
        if actions[0][0] == "plugins.setParam" and len(rack.writes) == len(mapped):
            raise TimeoutError("lost second reply")
        if len(rack.writes) == len(mapped) + 32:
            for (method, _), row in zip(actions, results):
                if method == "plugins.params":
                    gap, target = row["result"]["params"][-2:]
                    assert (gap["idx"], target["idx"]) == (33, 34)
                    gap["value"] = -1
                    if fault == "relabel":
                        gap["name"] = "Other"
                    if fault == "write-target":
                        target["value"] = -1
        return results

    monkeypatch.setattr(rack, "call_batch", batch)
    with pytest.raises((RuntimeError, TimeoutError), match="lost second reply") as error:
        variations.generate_plugin_variations(call_bridge=rack, index=0, count=2, store=variations.TakesStore())
    recovered = fault in ("gap", "throw-gap")
    assert [i for _, i, _ in rack.writes] == mapped + (mapped if recovered else mapped[:32])
    assert ("Could not restore baseline" in str(error.value)) == (not recovered)
    if recovered:
        assert rack.values == [.25] * 35
