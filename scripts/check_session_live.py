"""Write checks for a disposable PassTwoBench.flp with the FX from docs/second-pass.md."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch as replace


def scratch(pid):
    from fl_studio_mcp import cli, fl_windows

    user32 = fl_windows._user32()
    if not user32 or cli.fl_instance_count(fresh=True) != 1:
        raise RuntimeError("Requires one disposable Windows FL instance")
    titles = [title for _, cls, title, process in fl_windows._windows(user32)
              if cls == fl_windows.MAIN_FORM_CLASS and process == pid]
    if len(titles) != 1 or not titles[0].startswith("PassTwoBench.flp - FL Studio"):
        raise RuntimeError("Expected the supplied scratch PID with PassTwoBench.flp open")


async def check_tx(pid, source):
    """Exercise interrupted history on a private copy while checking real FL for unsaved edits."""
    from mcp.client import Client
    from fl_studio_mcp import bridge_client, flp_parser, flp_transaction
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import project

    scratch(pid)
    assert source.name == "PassTwoBench.flp" and source.is_file()
    bridge = bridge_client.get_client()
    assert bridge.call("project.changedFlag")["changed"] is False
    path = Path(tempfile.gettempdir()) / "Saved.flp"
    path.write_bytes(source.read_bytes())
    allowed = path.parent / "other"
    allowed.mkdir()
    mgr = project.get_tx_manager()
    save = mgr._save_manifest

    def interrupted(root, manifest):
        if manifest["head"] == "v0002":
            raise PermissionError("test final manifest failure")
        save(root, manifest)

    tx = mgr.begin(path)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=131)
    with replace.object(mgr, "_save_manifest", interrupted):
        assert mgr.commit(tx, check_changed_fn=project._changed_flag_check())["ok"]
    manifest = flp_transaction.store_dir(path) / "manifest.json"
    before = path.read_bytes(), manifest.read_bytes()
    assert json.loads(before[1])["versions"][-1]["pending"]
    tx = mgr.begin(path)["tx_id"]
    mgr.queue(tx, "set_tempo", tempo=142)
    async with Client(build_app(toolsets="all")) as client:
        async def submit():
            scratch(pid)
            return await client.call_tool("project_tx_commit", {"tx_id": tx})

        with replace.dict(os.environ, {"FLMCP_ALLOWED_DIRS": str(allowed)}):
            refused = await submit()
            assert refused.is_error and "FLMCP_ALLOWED_DIRS" in str(refused.content), refused
        assert before == (path.read_bytes(), manifest.read_bytes())
        with replace.object(project, "_confirm", return_value={"approved": False}):
            declined = await submit()
            assert declined.structured_content["error"] == "not_confirmed", declined
        assert before == (path.read_bytes(), manifest.read_bytes())
        with replace.object(project, "_confirm", return_value={"approved": True}) as confirm:
            result = await submit()
            assert confirm.call_args.kwargs["summary"]["current_head"] == "v0002"
            assert result.structured_content["parent_version_id"] == "v0002", result
    assert flp_parser.inspect_flp(path)["tempo"] == 142
    scratch(pid)
    assert mgr.rollback(path, "v0002", check_changed_fn=project._changed_flag_check())["ok"]
    assert path.read_bytes() == before[0] and bridge.call("project.changedFlag")["changed"] is False
    print("PASS denied and declined commits preserved project and history, accepted commit recovered and rolled back")


def check_builtin_eq(pid):
    """Distinguish late readback from a persistent write to the wrong frequency."""
    from fl_studio_mcp.bridge_client import get_client

    scratch(pid)
    client = get_client()
    before = client.call("mixer.getEQ", track=1)["bands"][0]
    failures = []
    errors = []
    try:
        for i, hz in enumerate((880, 50, 350, 10, 13400, 16000, 75, 1200, 3200, 620) * 12):
            scratch(pid)
            client.call("mixer.setEQBand", track=1, band=0, gain_db=-2.5, freq_hz=hz, bandwidth=.62)
            band = client.call("mixer.getEQ", track=1)["bands"][0]
            errors.append(abs(band["freq_hz"] - hz))
            if errors[-1] >= 1 or abs(band["gain_db"] + 2.5) >= .01 or abs(band["bandwidth"] - .62) >= .01:
                again = client.call("mixer.getEQ", track=1)["bands"][0]
                failures.append((i, hz, band["freq_hz"], again["freq_hz"]))
    finally:
        scratch(pid)
        client.call("mixer.setEQBand", track=1, band=0, gain=before["gain"],
                    frequency=before["frequency"], bandwidth=before["bandwidth"])
        assert client.call("mixer.getEQ", track=1)["bands"][0] == before
    print("built-in EQ", len(errors), "writes, max Hz error", max(errors), "failures", failures)
    assert not failures


async def check_fit_and_shape(pid, client, bridge, call):
    """Run stock setters and readbacks, injecting faults in otherwise real replies."""
    import numpy as np
    import soundfile as sf
    from fl_studio_mcp import ears_pro, mix_session

    loc = dict(location="mixer", index=1, slot=0)
    tone = Path(tempfile.gettempdir()) / "fit.wav"
    sf.write(tone, .2 * np.sin(2 * np.pi * 12500 * np.arange(44100) / 44100), 44100)
    scratch(pid)
    mix_session.save("BeforeFit", track_indices=[1])
    match, = bridge.call("plugins.findParam", **loc, name_contains="Band 7 level")["matches"]
    send, batch = bridge.call, bridge.call_batch
    for slot, terms in ((0, ["level"]), (1, ["Gain", "Limiter ceiling"])):
        controls = send("plugins.params", **dict(loc, slot=slot))["params"]
        flat = [p for p in controls if (slot == 0 and p["name"].startswith("Band ") and p["name"].endswith(" level"))
                or (slot == 1 and p["name"] in terms)]
        assert len(flat) == (7 if slot == 0 else 2) and all(
            p["value"] == .5 and ears_pro._profiles._parse_plugin_display(p["value_string"], "db") == 0
            for p in flat), flat

    def restore():
        scratch(pid)
        assert mix_session.restore("BeforeFit")["ok"]
        assert not mix_session.diff("BeforeFit")["changes"]

    for width in (False, True):
        scans = []

        def display_failure(actions):
            scratch(pid)
            results = batch(actions)
            for (method, p), reply in zip(actions, results, strict=True):
                if method == "plugins.params" and p["slot"] == 0 and p.get("limit") == 64:
                    level = reply["result"]["params"][match["idx"]]
                    scans.append(level["value_string"])
                    if len(scans) == 1 or persistent:
                        level.update(value_string=None, warning="simulated EQ display failure")
            return results

        try:
            await call("plugin_set_param_value", **loc, param=match["idx"], target="6 dB")
            args = dict(audio_path=str(tone), target="house_club", apply=True, master_track=1,
                        max_step_db=2.5, apply_width=width)
            for missing_slot in (0, 1):
                reads = []

                def hide_slot(action, **p):
                    scratch(pid)
                    assert not action.startswith("plugins.set") and action != "project.saveUndo"
                    reply = send(action, **p)
                    if action == "mixer.fxSlots":
                        assert p["strict"] is True
                        reads.append(action)
                        if len(reads) == 1:
                            reply["slots"][missing_slot].update(valid=False, name=None, plugin_id=-1)
                    return reply

                with replace.object(bridge, "call", hide_slot):
                    rejected = await client.call_tool("mixer_fit_eq2_master", args)
                assert rejected.is_error and "slot changed" in rejected.content[0].text and len(reads) == 2
                reads.clear()
                restored = []
                with replace.object(bridge, "call", hide_slot):
                    result = ears_pro.converge_eq2_master(
                        bridge, lambda: tone, "house_club", max_iterations=2, master_track=1,
                        max_step_db=2.5, apply_width=width,
                        save_checkpoint_fn=lambda name: mix_session.save(name, track_indices=[1]),
                        restore_checkpoint_fn=restored.append,
                    )
                assert not result["ok"] and "slot changed" in result["error"] and len(reads) == 2, result
                assert not restored and not result["rolled_back"]
                assert ears_pro.read_eq2_limiter_state_live(bridge, 1)["current_bands"][6]["gain_db"] == 6.
                print("PASS single and iterative EQ width", width, "hidden slot", missing_slot, "unchanged +6 dB", flush=True)
            for fault in ("missing", "empty", "garbled"):
                def incomplete_page(actions):
                    assert all(a == "plugins.params" and p["limit"] == 64 for a, p in actions)
                    results = batch(actions)
                    level = results[0]["result"]["params"][match["idx"]]
                    assert level["name"] == "Band 7 level" and level["value"] != .5
                    if fault == "missing":
                        level["error"] = "simulated getter failure"
                    else:
                        level["value_string"] = "" if fault == "empty" else "unavailable"
                    return results

                def omit_failed_getter(action, **p):
                    assert action in ("mixer.fxSlots", "plugins.findParam", "plugins.getParam"), action
                    reply = send(action, **p)
                    if action == "plugins.findParam" and p["name_contains"] == "Band":
                        reply["matches"] = [r for r in reply["matches"] if r["idx"] != match["idx"]]
                    return reply

                scratch(pid)
                with replace.object(bridge, "call_batch", incomplete_page), replace.object(bridge, "call", omit_failed_getter):
                    rejected = await client.call_tool("mixer_fit_eq2_master", args)
                assert rejected.is_error and "band 7" in rejected.content[0].text.lower(), str(rejected.content)[:200]
                assert ears_pro.read_eq2_limiter_state_live(bridge, 1)["current_bands"][6]["gain_db"] == 6.
                print("PASS EQ width", width, fault, "unchanged +6 dB", flush=True)
            for persistent in (True, False):
                scans.clear()
                with replace.object(bridge, "call_batch", display_failure):
                    scratch(pid)
                    result = await client.call_tool("mixer_fit_eq2_master", args)
                assert len(scans) == 2 and scans[0] == scans[1], (scans, str(result.content)[:180])
                actual = ears_pro.read_eq2_limiter_state_live(bridge, 1)["current_bands"][6]["gain_db"]
                if persistent:
                    assert result.is_error and "simulated EQ display failure" in result.content[0].text
                    assert actual == 6.
                else:
                    data = result.structured_content
                    assert not result.is_error and data["ok"], str(result.content)[:300]
                    assert data["eq"]["bands"][6]["before"]["gain_db"] == 6.
                    assert actual == 3.5, actual
                print("PASS EQ width", width, "persistent", persistent, "readback dB", actual, flush=True)
        finally:
            restore()

    try:
        for value in (.134755, .277778, .511125, .713816, .947521):
            output = await call("plugin_shape_sound", track=1, slot=0, controls={"cutoff": value})
            change, = output["applied"]
            actual = (await call("plugin_get_param", **loc, param=change["index"]))["value"]
            assert actual == round(value * 65536) / 65536 and change["after"] == round(actual, 6)
        print("PASS five EQ 2 frequency readbacks on the nearest 1/65536 step", flush=True)
    finally:
        restore()
    try:
        shape = dict(track=1, slot=0, controls={"cutoff": "880 Hz"})
        change, = (await call("plugin_shape_sound", dry_run=True, **shape))["changes"]
        param = change["index"]
        initial = await call("plugin_get_param", **loc, param=param)
        for field in ("expected_name", "expected_label", "expected_count"):
            def stale(action, **p):
                if action == "plugins.setParamValue":
                    assert field in p
                    p[field] = 10000 if field == "expected_count" else "replacement"
                return send(action, **p)

            with replace.object(bridge, "call", stale):
                refused = await call("plugin_shape_sound", **shape, failure=True)
            assert "changed" in str(refused["errors"])
            assert initial == await call("plugin_get_param", **loc, param=param)
        # A frequency cannot be expressed as a duration. Both endpoints
        # display Hz in EQ 2. Verify recovery after the incompatible search.
        bad = await call("plugin_set_param_value", **loc, param=param, target="80 ms", failure=True)
        assert "at its ends" in bad["error"], bad
        assert initial == await call("plugin_get_param", **loc, param=param)
        verified = await call("plugin_shape_sound", **shape)
        final = await call("plugin_get_param", **loc, param=param)
        assert verified["all_verified"] and verified["applied"][0]["after_display"] == final["value_string"]
        assert abs(float(final["value_string"].lower().replace("hz", "")) - 880) <= 1
        print("PASS stale real-unit targets refused, restored", initial["value_string"],
              "and verified", final["value_string"], flush=True)
    finally:
        restore()
    shape = dict(track=1, slot=0, controls={"cutoff": .8})
    change, = (await call("plugin_shape_sound", dry_run=True, **shape))["changes"]
    control = change["index"]

    def unreadable(action, **p):
        scratch(pid)
        assert action not in ("project.saveUndo", "plugins.setParam", "plugins.setParamValue")
        result = send(action, **p)
        if action == "plugins.params":
            result["params"][control].update(value=None, value_string=None, warning="simulated invalid reading")
        return result

    with replace.object(bridge, "call", unreadable):
        reply = await client.call_tool("plugin_shape_sound", shape)
    assert reply.is_error and f"parameter {control}" in reply.content[0].text
    assert not mix_session.diff("BeforeFit")["changes"]

    def changed_count(actions):
        scratch(pid)
        replies = batch(actions)
        for (method, p), reply in zip(actions, replies, strict=True):
            if method == "plugins.params" and p["limit"] == 1:
                reply["result"]["total"] += 1
        return replies

    try:
        with replace.object(bridge, "call_batch", changed_count):
            result = await call("plugin_shape_sound", **shape, failure=True)
        row, = result["applied"]
        assert row["acknowledged"] and not row["verified"] and not result["all_verified"]
        assert "count changed" in row["error"] and row["after"] is None
        read = await call("plugin_get_param", **loc, param=control)
        assert read["value"] == round(.8 * 65536) / 65536
        print("PASS invalid EQ reading refused before undo, changed count not verified", read["value"], flush=True)
    finally:
        restore()
    for stepped in (False, True):
        writes = []

        def adjust(action, **p):
            scratch(pid)
            if action != "plugins.setParam":
                return send(action, **p)
            writes.append(p["param"])
            reply = send(action, **{**p, "value": .75 if stepped else p["value"]})
            reply.update(value=p["value"], value_string=None, warning="simulated semantic display failure")
            return reply

        try:
            with replace.object(bridge, "call", adjust):
                result = await call("plugin_shape_sound", track=1, slot=0, controls={"cutoff": .8}, failure=stepped)
            pid_written, = writes
            actual = (await call("plugin_get_param", **loc, param=pid_written))["value"]
            row, = result["applied"]
            assert row["acknowledged"] and row["verified"] == result["all_verified"] == (not stepped)
            assert actual == (.75 if stepped else round(.8 * 65536) / 65536)
            assert row["after"] == round(actual, 6)
            assert "simulated semantic display failure" in result["warnings"]
            print("PASS semantic cutoff, requested .8, actual", row["after"], "verified", row["verified"], flush=True)
        finally:
            restore()


async def check_design_change(pid, synth, client, bridge, baseline):
    """Make a small real edit while FL would be playing the first audition."""
    from fl_studio_mcp import sound_design

    # 3x Osc quantizes a 1/65536 move on the filter cutoff back to
    # its initial value. The resonance envelope hold supports a finer step.
    param = baseline["controls"]["filter_resonance"]["idx"]
    loc = dict(index=synth, location="channel", slot=-1, param=param)
    scratch(pid)
    start = bridge.call("plugins.getParam", **loc)["value"]
    manual = []
    batch = bridge.call_batch

    def audition(*args, **kwargs):
        scratch(pid)
        bridge.call("plugins.setParam", value=start - 1/65536, **loc)
        manual.append(bridge.call("plugins.getParam", **loc)["value"])
        assert manual[0] != start and round(manual[0], 4) == round(start, 4), manual
        return dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

    def require_read(actions):
        assert all(action != "plugins.setParam" for action, _ in actions)
        return batch(actions)

    try:
        with replace.object(sound_design, "audition_channel_sound", audition), \
                replace.object(bridge, "call_batch", require_read):
            reply = await client.call_tool("plugin_design_to_target", dict(
                channel=synth, intent="bright_lead", dry_run=False, max_iterations=2))
        assert reply.is_error and "changed during audition" in reply.content[0].text, reply.content
        assert len(manual) == 1
        assert bridge.call("plugins.getParam", **loc)["value"] == manual[0]
        print("PASS design stopped after manual envelope change", start, "to", manual[0], flush=True)
    finally:
        scratch(pid)
        bridge.call("plugins.setParam", value=start, **loc)
        assert bridge.call("plugins.getParam", **loc)["value"] == start


async def check_design_layout(pid, synth, client, bridge, baseline):
    """Change one previously unmapped label or append one after the first real scan."""
    from fl_studio_mcp import sound_design

    batch, direct = bridge.call_batch, bridge.call
    mapped = {p["idx"] for p in baseline["controls"].values()}
    unassigned = next(i for i in range(len(baseline["params"])) if i not in mapped)
    for mode in ("rename", "append"):
        scratch(pid)
        scans, heard = [], []
        prior = set(sound_design._patch_store_dir().glob("*.json"))

        def audition(*args, **kwargs):
            heard.append(True)
            return dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                        sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

        def read(action, **params):
            assert action not in ("plugins.setParam", "project.saveUndo", "plugins.params"), action
            return direct(action, **params)

        def pages(actions):
            assert all(a in ("plugins.params", "plugins.name") for a, _ in actions)
            result = batch(actions)
            for (action, _), reply in zip(actions, result, strict=True):
                if action != "plugins.params":
                    continue
                page = reply["result"]
                scans.append(len(heard))
                assert page["total"] == len(baseline["params"]) == len(page["params"])
                if heard:
                    if mode == "rename":
                        page["params"][unassigned]["name"] = "Filter 1 Cutoff"
                    else:
                        page["params"].append(dict(idx=page["total"], name="Filter 1 Cutoff", value=.3))
                        page["total"] += 1
            return result

        with replace.object(sound_design, "audition_channel_sound", audition), \
                replace.object(bridge, "call", read), replace.object(bridge, "call_batch", pages):
            reply = await client.call_tool("plugin_design_to_target", dict(
                channel=synth, intent="bright_lead", dry_run=False, max_iterations=1))
        assert reply.is_error and "layout changed during audition" in reply.content[0].text, reply.content
        assert scans == [0, 1] and prior == set(sound_design._patch_store_dir().glob("*.json"))
        print("PASS 3x Osc design rejected simulated", mode, "before backup, undo or writes", flush=True)


async def check_design_rollback(pid, synth, bridge, call, baseline):
    """Force an unimproved audition and inspect the actual synth before any explicit restore."""
    from fl_studio_mcp import sound_design

    send = bridge.call_batch
    features = dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)
    for fault in ("none", "lost", "linked", "preflight", "unreadable"):
        batches, writes = [], []
        linked = []

        def intercept(actions):
            scratch(pid)
            batches.append([a for a, _ in actions])
            if actions[0][0] == "plugins.setParam":
                assert all(a == "plugins.setParam" for a, _ in actions)
                writes.append({p["param"]: p["value"] for _, p in actions})
                if fault == "lost" and len(writes) == 2:
                    return [{"ok": True, "result": {}} for _ in actions]
            replies = send(actions)
            if (fault == "preflight" and len(batches) == 3) or (fault == "unreadable" and len(writes) == 1):
                for (action, _), reply in zip(actions, replies, strict=True):
                    if action == "plugins.params":
                        other = next(p for p in reply["result"]["params"] if not writes or p["idx"] not in writes[0])
                        linked.append(other["idx"])
                        other["value"] = -1
            if fault == "linked" and len(writes) == 2:
                for (action, _), reply in zip(actions, replies, strict=True):
                    if action == "plugins.params":
                        # Simulate the reset moving an unrequested knob in the final FL read.
                        other = next(p for p in reply["result"]["params"] if p["idx"] not in writes[0])
                        assert other["idx"] not in writes[1]
                        linked.append(other["idx"])
                        other["value"] = .25 if other["value"] != .25 else .5
            return replies

        try:
            with replace.object(sound_design, "audition_channel_sound", return_value=features), \
                    replace.object(bridge, "call_batch", intercept):
                result = await call("plugin_design_to_target", channel=synth, intent="bright_lead",
                                    max_iterations=1, dry_run=False, failure=fault != "none")
            await call("plugin_patch_morph", action="snapshot", name="AfterAuto", index=synth)
            current = sound_design.load_patch_snapshot("AfterAuto")["params"]
            if fault == "preflight":
                assert linked and not writes and current == baseline["params"]
                assert result["apply_error"] and not result["rolled_back_to_best"]
                print("PASS failed design preflight, zero setter batches before cleanup", flush=True)
                continue
            assert len(writes) == 2 and writes[1], writes
            assert all(v == baseline["params"][str(i)] for i, v in writes[1].items())
            assert result["rolled_back_to_best"] == (fault in ("none", "unreadable")) and result["backup_snapshot"]
            assert (current == baseline["params"]) == (fault != "lost")
            assert "plugins.params" in batches[-1], batches
            if fault == "unreadable":
                assert len(linked) == 2 and result["audition_error"] and not result["ok"]
            elif fault != "none":
                assert result["rollback_error"]
            if fault == "linked":
                assert linked and f"Parameter {linked[0]} " in result["rollback_error"]
            print("PASS automatic rollback before cleanup, simulated fault", fault,
                  "controls", len(writes[1]), "batches", len(batches), flush=True)
        finally:
            await call("plugin_patch_morph", action="restore", name="Osc", index=synth, dry_run=False)
        await call("plugin_patch_morph", action="snapshot", name="AfterManual", index=synth)
        assert sound_design.load_patch_snapshot("AfterManual")["params"] == baseline["params"]


async def check_design_best(pid, synth, bridge, call, baseline):
    """Make an independent edit after the optimizer has accepted a new best patch."""
    from fl_studio_mcp import sound_design

    send = bridge.call_batch
    heard, writes, manual = [], [], {}

    def audition(*args, **kwargs):
        heard.append(True)
        return dict(ok=True, silent=False, centroid_hz=510. if len(heard) == 2 else 500.,
                    attack_ms=90., sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)

    def intercept(actions):
        scratch(pid)
        if actions[0][0] != "plugins.setParam":
            return send(actions)
        controls = {p["param"]: p for _, p in actions}
        if len(writes) == 1:
            untouched = writes[0].keys() - controls.keys()
            i = min(untouched or writes[0].keys())
            edit = dict(writes[0][i], value=0. if writes[0][i]["value"] > .5 else 1.)
            assert send([("plugins.setParam", edit)])[0]["result"]["value"] == edit["value"]
            manual[i] = edit["value"]
            if not untouched:
                # FL must decline this knob, so only its peers can be reset.
                actions = [(a, dict(p, expected_label="Deliberately stale") if p["param"] == i else p)
                           for a, p in actions]
        writes.append(controls)
        return send(actions)

    try:
        with replace.object(sound_design, "audition_channel_sound", side_effect=audition), \
                replace.object(bridge, "call_batch", intercept):
            result = await call("plugin_design_to_target", channel=synth, intent="bright_lead",
                                max_iterations=2, dry_run=False, failure=True)
        assert result["best_iteration"] == 1 and result["rollback_error"], result
        assert len(writes) == 3 and writes[2].keys() == writes[1].keys() - manual.keys(), writes
        await call("plugin_patch_morph", action="snapshot", name="AfterBest", index=synth)
        current = sound_design.load_patch_snapshot("AfterBest")["params"]
        assert all(current[str(i)] == value for i, value in manual.items()), (manual, current)
        print("PASS accepted audition, preserved independent edit", manual, "setters", list(map(len, writes)), flush=True)
    finally:
        await call("plugin_patch_morph", action="restore", name="Osc", index=synth, dry_run=False)
        await call("plugin_patch_morph", action="snapshot", name="AfterBestRestore", index=synth)
        assert sound_design.load_patch_snapshot("AfterBestRestore")["params"] == baseline["params"]


async def check_callback_rejections(pid, synth, bridge, call, baseline):
    """Make FL itself reject a stale expectation in all or part of the first batch."""
    from fl_studio_mcp import sound_design, variations

    send = bridge.call_batch
    features = dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)
    for mode in ("design", "variations"):
        for partial in (False, True):
            writes, refused, pages = [], set(), []

            def intercept(actions):
                scratch(pid)
                setters = actions[0][0] == "plugins.setParam"
                if setters and not writes:
                    assert len(actions) > 1 and all(a == "plugins.setParam" for a, _ in actions)
                    refused.update(p["param"] for _, p in (actions[1:2] if partial else actions))
                    actions = [(a, dict(p, expected_label="Deliberately stale") if p["param"] in refused else p)
                               for a, p in actions]
                replies = send(actions)
                if setters:
                    writes.append({p["param"] for _, p in actions})
                    for (_, p), row in zip(actions, replies, strict=True):
                        assert row["ok"]
                        if p["param"] in refused:
                            assert row["result"]["ok"] is False and row["result"]["not_run"] is True
                        else:
                            assert row["result"]["value"] == p["value"]
                for (a, p), reply in zip(actions, replies, strict=True):
                    if a == "plugins.params" and "value_indices" in p:
                        rows = reply["result"]["params"]
                        assert len(rows) == len(baseline["params"]) and all("name" in r for r in rows)
                        pages.append({r["idx"] for r in rows if "value" in r})
                return replies

            try:
                with replace.object(bridge, "call_batch", intercept):
                    if mode == "design":
                        with replace.object(sound_design, "audition_channel_sound", return_value=features):
                            result = await call("plugin_design_to_target", channel=synth, intent="bright_lead",
                                                max_iterations=1, dry_run=False, failure=True)
                        assert "changed" in result["apply_error"] and result["rolled_back_to_best"] == partial
                    else:
                        try:
                            variations.generate_plugin_variations(call_bridge=bridge, index=synth, count=2,
                                                                  store=variations.TakesStore())
                        except ValueError as exc:
                            assert "changed" in str(exc) and ("all saved values verified" in str(exc)) == partial
                        else:
                            raise AssertionError("Rejected variation accepted")
                accepted = writes[0] - refused
                assert writes[1:] == pages == ([accepted] if partial else [])
                await call("plugin_patch_morph", action="snapshot", name="AfterCallback", index=synth)
                assert sound_design.load_patch_snapshot("AfterCallback")["params"] == baseline["params"]
                print("PASS FL callback", mode, "rejected", len(refused), "reset", len(accepted),
                      "matching parameters", len(baseline["params"]), flush=True)
            finally:
                await call("plugin_patch_morph", action="restore", name="Osc", index=synth, dry_run=False)


async def check_delivery_and_variations(pid, synth, bridge, call, baseline):
    """Distinguish a blocked command from a hidden FL acknowledgement before manual cleanup."""
    from fl_studio_mcp import sound_design, variations
    from fl_studio_mcp.protocol import RPCError

    publish, receive = bridge._write_command, bridge._wait_for_response
    features = dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                    sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)
    for fault in ("denied", "lost-reply", "unreadable", "persistent"):
        proposed, sent, injected = [], [], []

        def write(body, deadline):
            scratch(pid)
            command = json.loads(body)
            edits = [item["params"] for item in command.get("batch", []) if item["action"] == "plugins.setParam"]
            if edits:
                proposed.append(command["id"])
                if fault == "denied" and len(proposed) == 1:
                    raise PermissionError("simulated command rejection")
            publish(body, deadline)
            if edits:
                sent.append({p["param"]: p["value"] for p in edits})

        def read(action, request_id, *args, **kwargs):
            response = receive(action, request_id, *args, **kwargs)
            if fault == "lost-reply" and proposed == [request_id]:
                assert sent and all(r["ok"] for r in response["results"])
                raise RPCError(action, "simulated lost setter reply")
            if sent and (fault == "persistent" or (fault == "unreadable" and len(sent) == 1)):
                for row in response.get("results", []):
                    params = (row.get("result") or {}).get("params")
                    if params:
                        other = next(p for p in params if p["idx"] not in sent[0])
                        injected.append(other["idx"])
                        other["value"] = -1
            return response

        try:
            with replace.object(bridge, "_write_command", write), replace.object(bridge, "_wait_for_response", read):
                if fault in ("denied", "lost-reply"):
                    with replace.object(sound_design, "audition_channel_sound", return_value=features):
                        result = await call("plugin_design_to_target", channel=synth, intent="bright_lead",
                                            max_iterations=1, dry_run=False, failure=True)
                    assert "simulated" in result["apply_error"]
                    assert result["rolled_back_to_best"] == (fault == "lost-reply")
                else:
                    try:
                        variations.generate_plugin_variations(call_bridge=bridge, index=synth, count=2,
                                                              store=variations.TakesStore())
                    except ValueError as exc:
                        assert "Invalid value" in str(exc) and "_base" in str(exc)
                        assert ("Could not restore baseline" in str(exc)) == (fault == "persistent")
                        assert len(injected) == (3 if fault == "persistent" else 2)
                    else:
                        raise AssertionError("Invalid snapshot accepted")
            if fault == "denied":
                assert len(proposed) == 1 and not sent
            else:
                assert len(sent) == 2 and sent[0].keys() == sent[1].keys()
                assert all(v == baseline["params"][str(i)] for i, v in sent[1].items())
            await call("plugin_patch_morph", action="snapshot", name="AfterDelivery", index=synth)
            assert sound_design.load_patch_snapshot("AfterDelivery")["params"] == baseline["params"]
            print("PASS before cleanup", fault, "published setters", [len(s) for s in sent],
                  "matching parameters", len(baseline["params"]), flush=True)
        finally:
            await call("plugin_patch_morph", action="restore", name="Osc", index=synth, dry_run=False)


async def check_locked_capture(pid, synth, client, call):
    from fl_studio_mcp import live_audio, sound_design

    capture = live_audio.capture_live
    locked = []
    paths = []

    def interrupt(*args, **kwargs):
        scratch(pid)
        result = capture(*args, **kwargs)
        paths.append(kwargs["output_path"])
        if len(paths) == 2:
            locked.append(paths[-1].open("rb"))
            raise RuntimeError("interrupted during second recording")
        return result

    try:
        with replace.object(live_audio, "capture_live", interrupt):
            scratch(pid)
            reply = await client.call_tool("plugin_shape_sound", dict(
                index=synth, intent="brighter", audition=True, dry_run=False,
            ))
        text = reply.content[0].text
        assert reply.is_error and "interrupted during second recording" in text, text
        assert "pre-shape-brighter-" in text and "2 acknowledged" in text
        assert locked and not paths[0].exists() and paths[1].is_file()
    finally:
        for handle in locked:
            handle.close()
        for path in paths:
            path.unlink(missing_ok=True)
        await call("plugin_patch_morph", action="restore", name="Osc", index=synth, dry_run=False)
    await call("plugin_patch_morph", action="snapshot", name="AfterLock", index=synth)
    assert sound_design.load_patch_snapshot("AfterLock")["params"] == sound_design.load_patch_snapshot("Osc")["params"]
    print("PASS recovery from interrupted recording under a real Windows file lock", flush=True)

    def disappear(*args, **kwargs):
        scratch(pid)
        result = capture(*args, **kwargs)
        path = kwargs["output_path"]
        assert path.is_file() and path.stat().st_size
        path.unlink()
        return result

    try:
        with replace.object(live_audio, "capture_live", disappear):
            output = await call("plugin_shape_sound", index=synth, intent="brighter", audition=True, dry_run=False)
        assert output["applied_count"] == 2 and len(output["warnings"]) == 2
        assert not output["audition_before"]["ok"] and not output["audition_after"]["ok"]
    finally:
        await call("plugin_patch_morph", action="restore", name="Osc", index=synth, dry_run=False)
    print("PASS both missing recordings reported after real FL captures", flush=True)


async def check_shape_recovery(pid, synth, client, bridge, call, baseline):
    """Keep actual FL reads, edits and undo. Inject faults only in returned metadata."""
    from fl_studio_mcp import sound_design

    send = bridge.call_batch
    control = baseline["controls"]["filter_resonance"]["idx"]
    for late_change in (False, True):
        scans = []
        written = []

        def inject(actions):
            scratch(pid)
            replies = send(actions)
            for (action, params), reply in zip(actions, replies, strict=True):
                if action == "plugins.setParam":
                    assert reply["ok"]
                    written.append(params["param"])
                if action == "plugins.params":
                    row = next(p for p in reply["result"]["params"] if p["idx"] == control)
                    scans.append(row["value"])
                    if len(scans) == 2:
                        row.update(value_string=None, warning="simulated backup display failure")
                    if late_change and written:
                        row["name"] += " (simulated reassignment)"
            return replies

        try:
            with replace.object(bridge, "call_batch", inject):
                scratch(pid)
                reply = await client.call_tool("plugin_shape_sound", dict(
                    index=synth, intent="brighter", audition=True, dry_run=False,
                ))
            assert scans[0] == scans[1] and scans[-1] != scans[0] and control in written
            if late_change:
                text = reply.content[0].text
                assert reply.is_error and "layout" in text and "No edits applied" not in text, text
                assert "pre-shape-brighter-" in text and f"{len(written)} acknowledged" in text
            else:
                assert not reply.is_error and reply.structured_content["ok"]
                assert "simulated backup display failure" in reply.structured_content["warnings"]
                assert reply.structured_content["applied_count"] == len(written)
        finally:
            await call("plugin_patch_morph", action="restore", name="Osc", index=synth, dry_run=False)
        await call("plugin_patch_morph", action="snapshot", name="Check-shape", index=synth)
        assert sound_design.load_patch_snapshot("Check-shape")["params"] == baseline["params"]
        print("PASS backup display failure, late label change", late_change, "writes", len(written), flush=True)


async def check_mix(pid, bridge, call):
    """Exercise the actual controls, with a forced rollback and a lost Pitcher edit."""
    from fl_studio_mcp import closed_loop_mix, mix_session, vocal_engine
    from fl_studio_mcp.tools.mixer import _ai_mix, _parse_display

    def slots(track):
        scratch(pid)
        return [s for s in bridge.call("mixer.fxSlots", track=track)["slots"] if s["valid"]]

    if not slots(0):
        await call("mixer_load_effect", track=0, plugin="Fruity Limiter")
    limiter = _ai_mix._find_master_limiter_ceiling(bridge, _parse_display)
    assert limiter and limiter["plugin"] == "Fruity Limiter" and limiter["ceiling_db"] == 0., limiter
    mix_session.save("BeforeCeiling", track_indices=[0, 1])
    direct, batch = bridge.call, bridge.call_batch
    restores = []

    def extended(action, **p):
        # Preserve every native control and append virtual addresses beyond the search window.
        scratch(pid)
        if action == "plugins.paramCount":
            assert direct(action, **p)["count"] == len(limiter["layout"])
            return {"count": 513}
        result = direct(action, **p)
        if action == "plugins.params":
            assert p["slot"] == limiter["slot"] and result.pop("total") == len(limiter["layout"])
            rows = result["params"]
            for row in rows:
                row["index"] = row.pop("idx") + 1000
            for i in range(p["offset"] + len(rows), min(p["offset"] + p["limit"], 513)):
                rows.append(dict(index=i+1000, name=f"Extra {i}", value=.5))
        return result

    with replace.object(bridge, "call", extended):
        found = _ai_mix._find_master_limiter_ceiling(bridge, _parse_display, verify_values=True)
    assert found["param"] == limiter["param"] + 1000 and found["value"] == limiter["value"]
    assert len(found["layout"]) == 513 and found["layout"][-1] == (1512, "Extra 512")
    print("PASS real Master ceiling with translated IDs, count RPC and simulated tail", flush=True)

    def record(action, **p):
        if action == "plugins.setParam":
            restores.append(p)
        return direct(action, **p)

    def record_batch(actions):
        restores.extend(p for a, p in actions if a == "plugins.setParam")
        replies = batch(actions)
        if miss and restores:
            for (action, p), reply in zip(actions, replies, strict=True):
                if action == "plugins.params" and p["index"] == 0 and p["slot"] == limiter["slot"]:
                    row = next(r for r in reply["result"]["params"] if r["idx"] == limiter["param"])
                    assert row["value"] == limiter["value"]
                    row["value"] -= 2**-21
                    injected.append(row["value"])
        return replies

    def drive(**callbacks):
        scratch(pid)
        assert callbacks["apply_fn"]([{"kind": "limiter_ceiling_db", "after_db": -1.}])["ok"]
        current = _ai_mix._find_master_limiter_ceiling(bridge, _parse_display)
        assert abs(current["ceiling_db"] + 1.) < .1, current
        outcome = callbacks["restore_fn"](None)
        assert outcome["ok"] == (not miss), outcome
        if miss:
            assert injected and str(injected[0]) in outcome["error"], outcome
            return {"ok": False, "rollback_error": outcome["error"], "error": outcome["error"]}
        return {"ok": True, "rolled_back_to_best": True}

    def reject_changed_layout(**callbacks):
        scratch(pid)
        injected = []

        def intercept(action, **p):
            if action.startswith("plugins.set"):
                probes.append(action)
                raise AssertionError("Unexpected write to a changed Master slot")
            result = direct(action, **p)
            if action == "plugins.params" and p["index"] == 0 and p["slot"] == limiter["slot"]:
                sibling = next(row for row in result["params"] if row["idx"] != limiter["param"])
                sibling["name"] += " (changed)"
                injected.append(sibling["idx"])
            return result

        with replace.object(bridge, "call", intercept):
            try:
                callbacks["apply_fn"]([{"kind": "limiter_ceiling_db", "after_db": -1.}])
            except ValueError as exc:
                assert "limiter changed" in str(exc) and injected
                return {"ok": False, "error": str(exc)}
        raise AssertionError("Accepted a changed Master layout")

    def interrupt_preflight(**callbacks):
        scratch(pid)
        loc = dict(index=0, slot=limiter["slot"], location="mixer")
        gain = next(i for i, label in limiter["layout"] if label == "Gain")
        if trim:
            assert callbacks["apply_fn"]([dict(kind="master_volume_db", track=0, after_db=-4.)])["ok"]
            assert abs(direct("mixer.trackInfo", track=0)["volume_db"] + 4.) < .1
        # A separate edit outside the convergence call, on the real scratch
        # limiter. Only the single bad reading below is synthetic.
        direct("plugins.setParam", **loc, param=gain, value=.375, expected_label="Gain",
               expected_count=len(limiter["layout"]), expected_name="Fruity Limiter")
        rejected = direct("plugins.setParamValue", **loc, param=limiter["param"], target="-1 dB",
                          **dict(limiter["guard"], expected_name="Other FX"), report_rejection=True)
        assert rejected.get("not_run") is True and rejected["ok"] is False, rejected
        injected = []

        def intercept(action, **p):
            scratch(pid)
            if action.startswith("plugins.set"):
                probes.append(action)
                raise AssertionError("Unexpected plugin write")
            reply = direct(action, **p)
            if action == "plugins.params" and p["index"] == 0 and p["slot"] == limiter["slot"]:
                row = next(r for r in reply["params"] if r["idx"] == gain)
                assert row["value"] == .375
                injected.append(gain)
                row["value"] = -1
            return reply

        with replace.object(bridge, "call", intercept):
            try:
                callbacks["apply_fn"]([dict(kind="limiter_ceiling_db", after_db=-1.)])
            except ValueError as exc:
                assert injected == [gain] and "Invalid value" in str(exc)
            else:
                raise AssertionError("Accepted a missing limiter reading")
        result = callbacks["restore_fn"](None)
        assert not result["ok"] and "Gain" in result["error"], result
        return {"ok": False, "error": "interrupted preflight", "rollback_error": result["error"]}

    def scoped_recovery(**callbacks):
        scratch(pid)
        applied = callbacks["apply_fn"]([
            dict(kind="master_volume_db", track=0, after_db=-4.),
            dict(kind="pan", track=1, after=.2),
            dict(kind="stereo_separation", track=1, after=.25),
            dict(kind="eq_band", track=1, band=0, freq_hz=220., after_db=-2., bandwidth=.55),
            dict(kind="limiter_ceiling_db", after_db=-1.),
        ])
        assert applied["ok"], applied
        assert abs(direct("mixer.trackInfo", track=0)["volume_db"] + 4.) < .1
        track = direct("mixer.trackInfo", track=1)
        assert abs(track["pan"] - .2) < .01 and abs(track["stereo_separation"] - .25) < .01, track
        assert abs(direct("mixer.getEQ", track=1)["bands"][0]["gain_db"] + 2.) < .1
        assert abs(_ai_mix._find_master_limiter_ceiling(bridge, _parse_display)["ceiling_db"] + 1.) < .1

        def intercept(actions):
            scratch(pid)
            rows = batch(actions)
            for (action, p), row in zip(actions, rows, strict=True):
                if action == "mixer.checkpointTrack" and "recovery_fields" not in p:
                    row.update(ok=False, error="simulated unrelated FX read failure")
            return rows

        with replace.object(bridge, "call_batch", intercept):
            result = callbacks["restore_fn"](None)
        assert not result["ok"] and "simulated unrelated FX" in result["verification_error"], result
        return {"ok": False, "error": result["error"], "rollback_error": result["error"]}

    try:
        for action, args in (("mixer.setVolumeDb", {"db": -3.}), ("mixer.setPan", {"pan": .3}),
                             ("mixer.setStereoSep", {"separation": .4})):
            scratch(pid)
            refusal = direct(action, track=999, report_rejection=True, **args)
            assert refusal["ok"] is False and refusal["not_run"] and "out of range" in refusal["error"]
        with replace.object(closed_loop_mix, "converge_multitrack_mix", scoped_recovery):
            result = await call("mixer_converge_mix", mode="full", kick_track=1, dry_run=False, failure=True)
        assert "simulated unrelated FX" in result["rollback_error"] and not result["rolled_back_to_best"], result
        assert not mix_session.diff("BeforeCeiling")["changes"]
        assert _ai_mix._find_master_limiter_ceiling(bridge, _parse_display)["value"] == limiter["value"]
        print("PASS three range refusals and five real controls restored despite simulated FX failure", flush=True)
        probes = []
        with replace.object(closed_loop_mix, "converge_multitrack_mix", reject_changed_layout):
            failed = await call("mixer_converge_mix", mode="full", dry_run=False, failure=True)
        assert not probes and "limiter changed" in failed["error"] and not mix_session.diff("BeforeCeiling")["changes"]
        print("PASS simulated Master sibling rename, no real-unit probes or changes", flush=True)
        for trim in (False, True):
            miss = False
            restores.clear()
            with (replace.object(closed_loop_mix, "converge_multitrack_mix", interrupt_preflight),
                  replace.object(bridge, "call_batch", record_batch)):
                outcome = await call("mixer_converge_mix", mode="full", dry_run=False, failure=True)
            assert not probes and not restores and outcome["rollback_error"] and not outcome["rolled_back_to_best"]
            changes = mix_session.diff("BeforeCeiling")["changes"]
            assert len(changes) == 1 and changes[0]["field"].endswith(".Gain") and changes[0]["after"] == .375, changes
            assert mix_session.restore("BeforeCeiling")["ok"]
            print("PASS real Gain preserved, refused probe, reported residual, fader trim", trim, flush=True)
        for miss in (False, True):
            restores.clear()
            injected = []
            with (replace.object(closed_loop_mix, "converge_multitrack_mix", drive),
                  replace.object(bridge, "call", record), replace.object(bridge, "call_batch", record_batch)):
                outcome = await call("mixer_converge_mix", mode="full", dry_run=False, failure=miss)
            assert outcome["rolled_back_to_best"] == (not miss)
            assert len(restores) == 1 and restores[0]["expected_label"] == limiter["guard"]["expected_label"], restores
            assert not mix_session.diff("BeforeCeiling")["changes"]
            assert _ai_mix._find_master_limiter_ceiling(bridge, _parse_display)["value"] == limiter["value"]
            print("PASS real Master ceiling 0 to -1 dB and one guarded restore, simulated residual", miss, flush=True)
    finally:
        scratch(pid)
        assert mix_session.restore("BeforeCeiling")["ok"]

    if not slots(5):
        await call("mixer_load_effect", track=5, plugin="Pitcher")
    assert [s["name"] for s in slots(5)] == ["Pitcher"]
    mix_session.save("BeforeSpeed", track_indices=[5])
    loc = dict(index=5, slot=0, location="mixer", param=0, expected_name="Pitcher",
               expected_label="Correction Speed", expected_count=150)
    targets = [s["normalized"] for s in vocal_engine.PITCH_SPEEDS.values()] + [0., 1.]
    targets += [(n + off) / 256 for n in (1, 33, 96, 164, 215, 255) for off in (-.01, 0, .49, .99)]
    try:
        for value in targets:
            scratch(pid)
            direct("plugins.setParam", **loc, value=value)
            actual = direct("plugins.getParam", **loc)["value"]
            print("Speed grid", value, actual, flush=True)
            assert actual == int(value * 256) / 256
    finally:
        scratch(pid)
        assert mix_session.restore("BeforeSpeed")["ok"]

    for preset in [*vocal_engine.PITCH_SPEEDS, None]:
        ignore = preset is None
        plan = vocal_engine.plan_vocal_chain(style="modern_pop", pitch_speed=preset or "natural", pitch_correction=True)
        pitch, = [s for s in plan["chain"] if s["role"] == "pitch_correction"]
        speed, = [t for t in pitch["param_targets"] if t["logical_name"] == "speed"]
        isolated = {**plan, "chain": [{**pitch, "param_targets": [speed]}]}

        def intercept(action, **p):
            scratch(pid)
            if ignore and action == "plugins.setParam":
                return {"value": p["value"]}
            return direct(action, **p)

        try:
            with (replace.object(vocal_engine, "plan_vocal_chain", return_value=isolated),
                  replace.object(bridge, "call", intercept)):
                outcome = await call("mixer_vocal_chain", track=5, pitch_speed=preset or "natural",
                                     auto_load=False, dry_run=False, failure=ignore)
            stage, = outcome["applied_stages"]
            row, = stage["parameters"]
            print("Pitcher", "ignored" if ignore else "actual", row, flush=True)
            assert row["matched"] and stage["ok"] == row["verified"] == (not ignore)
            assert row["readback"] == (1. if ignore else int(speed["value_normalized"] * 256) / 256)
        finally:
            scratch(pid)
            assert mix_session.restore("BeforeSpeed")["ok"]
            assert not mix_session.diff("BeforeSpeed")["changes"]
    print("PASS Pitcher Speed and simulated ignored setter with live readback and restore", flush=True)

    patch_loc = dict(index=5, slot=0, location="mixer")
    try:
        for value in (199 / 256, 7 / 256):
            scratch(pid)
            direct("plugins.setParam", **loc, value=value)
            assert direct("plugins.getParam", **loc)["value"] == value
            for tag in ("PitchA", "PitchB"):
                await call("plugin_patch_morph", action="snapshot", name=tag, **patch_loc)
            await call("plugin_patch_morph", action="morph", snapshot_a="PitchA", snapshot_b="PitchB",
                       t=.5, dry_run=False, **patch_loc)
            assert direct("plugins.getParam", **loc)["value"] == value
            scratch(pid)
            direct("plugins.setParam", **loc, value=.5)
            assert direct("plugins.getParam", **loc)["value"] == .5
            await call("plugin_patch_morph", action="restore", name="PitchA", dry_run=False, **patch_loc)
            assert direct("plugins.getParam", **loc)["value"] == value
            print("PASS Pitcher exact morph and restore", value, flush=True)
    finally:
        scratch(pid)
        assert mix_session.restore("BeforeSpeed")["ok"]
        assert not mix_session.diff("BeforeSpeed")["changes"]


async def check_sparse_adapter(pid, synth, bridge, call, baseline):
    """Translate a real 3x Osc to nonordinal IDs on the client side only."""
    from types import SimpleNamespace
    from fl_studio_mcp import mix_session, sound_design, variations

    send, batch = bridge.call, bridge.call_batch
    ids = {int(i) * 2 + 10: int(i) for i in baseline["params"]}
    expected = {str(i): baseline["params"][str(j)] for i, j in ids.items()}
    format_ = "native"
    inline = False

    def decline_count(*args, **kwargs):
        # Consume the successful native read first. Simulate an older
        # dispatcher only in the response delivered to BridgeClient.
        reply = wait(*args, **kwargs)
        assert reply["ok"] and "count" in reply["result"]
        return {"ok": False, "error": "ValueError: unknown action: plugins.paramCount"}

    wait = bridge._wait_for_response

    def translate(action, reply):
        if action == "plugins.params":
            if inline:
                reply["count"] = reply.pop("total")
            elif format_ == "split":
                reply.pop("total")
            for row in reply["params"]:
                row["idx" if format_ == "native" else "index"] = row.pop("idx") * 2 + 10
                if inline and "value_string" in row:
                    row["display"] = row.pop("value_string")
        if inline:
            if action == "plugins.name":
                reply["name"] += " "
            if action == "mixer.checkpointTrack":
                for fx in reply["slots"].values():
                    fx["name"] += " "
            if action == "plugins.setParam":
                reply.pop("value_string", None)
                reply["display"] = "stale echo"
        return reply

    def read(action, **p):
        scratch(pid)
        if inline and action == "plugins.paramCount":
            if format_ == "inline":
                raise NotImplementedError(action)
            with replace.object(bridge, "_wait_for_response", decline_count):
                return send(action, **p)
        if action in ("plugins.setParam", "plugins.getParam"):
            p["param"] = ids[p["param"]]
        if "value_indices" in p:
            p["value_indices"] = [ids[i] for i in p["value_indices"]]
        reply = send(action, **p)
        if "value_indices" in p:
            values = {r["idx"] for r in reply["params"] if "value" in r}
            assert values == set(p["value_indices"]) and all("name" in r for r in reply["params"])
            filtered.append(values)
        return translate(action, reply)

    def exchange(actions):
        scratch(pid)
        native = [(a, dict(p, param=ids[p["param"]]) if a == "plugins.setParam" else p) for a, p in actions]
        replies = batch(native)
        for (a, _), reply in zip(actions, replies, strict=True):
            if a == "plugins.params" and not forward:
                reply["result"] = {"params": [], "total": 0}
            elif reply.get("ok"):
                translate(a, reply["result"])
        if interrupt and actions[0][0] == "plugins.setParam":
            writes.append({p["param"] for _, p in native})
            if len(writes) == 1:
                raise TimeoutError("simulated lost adapter reply")
        return replies

    direct = SimpleNamespace(call=read)
    assert sound_design.map_plugin_controls(direct, index=synth, refresh=True)["controls"]
    sound_design.save_patch_snapshot(direct, "Direct", index=synth)
    assert sound_design.load_patch_snapshot("Direct")["params"] == expected
    for forward, format_ in ((False, "native"), (True, "native"), (False, "split"), (True, "split"),
                             (True, "inline"), (True, "rpc")):
        inline = format_ in ("inline", "rpc")
        interrupt = False
        filtered, writes = [], []
        with replace.object(bridge, "call", read), replace.object(bridge, "call_batch", exchange):
            name = f"Sparse{int(forward)}{format_}"
            await call("plugin_patch_morph", action="snapshot", name=name, index=synth)
            assert sound_design.load_patch_snapshot(name)["params"] == expected
            out = await call("plugin_patch_morph", action="restore", name=name, index=synth, dry_run=False)
            assert out["applied_count"] == len(ids)
            mix_session.save(name, track_indices=[1])
            try:
                shape = await call("plugin_shape_sound", track=1, slot=0, controls={"cutoff": .75})
                assert shape["all_verified"] and shape["applied"][0]["after"] == .75
                if inline:
                    scratch(pid)
                    row, = shape["applied"]
                    actual = send("plugins.getParam", index=1, slot=0, location="mixer", param=ids[row["index"]])
                    assert row["after_display"] == actual["value_string"] and actual["value_string"]
                    print("PASS inline count, padded slot and native display", row["after_display"], flush=True)
                assert len(mix_session.diff(name)["changes"]) == 1
            finally:
                assert mix_session.restore(name)["ok"]
            assert not mix_session.diff(name)["changes"]
        assert not mix_session.diff("Scratch")["changes"]
        try:
            interrupt = True
            with replace.object(bridge, "call", read), replace.object(bridge, "call_batch", exchange):
                try:
                    variations.generate_plugin_variations(call_bridge=bridge, index=synth, count=2,
                                                          store=variations.TakesStore())
                except RuntimeError as err:
                    assert "simulated lost adapter reply" in str(err) and "all saved values verified" in str(err), err
                else:
                    raise AssertionError("An interrupted variation was accepted")
            assert writes[1:] == filtered == [writes[0]]
            await call("plugin_patch_morph", action="snapshot", name="AfterReset", index=synth)
            assert sound_design.load_patch_snapshot("AfterReset")["params"] == baseline["params"]
            print("PASS sparse checkpoint, direct reads and recovery", forward, len(writes[0]), flush=True)
        finally:
            await call("plugin_patch_morph", action="restore", name="Osc", index=synth, dry_run=False)
        await call("plugin_patch_morph", action="snapshot", name="AfterSparse", index=synth)
        assert sound_design.load_patch_snapshot("AfterSparse")["params"] == baseline["params"]
        print("PASS sparse ID adapter forward", forward, format_, "real controls", len(ids), flush=True)


async def check(pid, synth=None, mix=False):
    from mcp.client import Client
    from fl_studio_mcp import bridge_client, mix_session, sound_design, variations
    from fl_studio_mcp.server import build_app

    scratch(pid)
    async with Client(build_app(toolsets="all")) as client:
        async def call(name, /, *, failure=False, allow_silent=False, **args):
            scratch(pid)
            result = await client.call_tool(name, args)
            data = result.structured_content or {}
            if (allow_silent and data.get("ok") is False and data.get("iterations_used") == 0
                    and "Baseline audition captured silence" in str(data.get("error"))):
                return data
            failed = bool(result.is_error or data.get("ok") is False or data.get("error"))
            if failed != failure:
                raise RuntimeError(f"{name}: {str(result.content)[:350]}")
            return data

        if mix:
            bridge = bridge_client.get_client()
            band = bridge.call("mixer.getEQ", track=1)["bands"][0]
            scratch(pid)
            rejected = bridge.call("mixer.setEQBand", track=1, band=0, gain_db=-6., freq_hz=-1.,
                                   report_rejection=True)
            assert rejected["ok"] is False and rejected["not_run"] and "positive" in rejected["error"]
            assert bridge.call("mixer.getEQ", track=1)["bands"][0] == band
            print("PASS EQ preflight refusal, no change to gain, frequency or width", flush=True)
            return await check_mix(pid, bridge, call)
        plan = await call("fl_setup", action="install_bridge", dry_run=True)
        assert plan["controller"]["skipped"] == "fl_running" and all(f["action"] == "keep" for f in plan["files"])
        print("PASS matching scripts, controller skipped while FL runs", flush=True)
        before = await call("mixer_track_info", track=1)
        await call("mixer_mute", track=1, mute=not before["is_muted"], failure=True)
        assert before == await call("mixer_track_info", track=1)
        bridge = bridge_client.get_client()
        loc = dict(index=1, slot=0, location="mixer")
        mix_session.save("Scratch", track_indices=[1, 2, 3, 4])
        try:
            scratch(pid)
            rejected = bridge.call_batch([
                ("plugins.setParam", dict(**loc, param=0, value=.345, expected_name="wrong plugin")),
                ("mixer.setSlot", dict(track=1, slot=1, enabled=False, expected_name="wrong FX")),
            ])
            assert len(rejected) == 2 and all(not row["ok"] and "changed" in row["error"] for row in rejected)
            assert not mix_session.diff("Scratch")["changes"]
            await call("mixer_set_slot", track=1, slot=1, enabled=False)
            changed = await call("plugin_set_param", **loc, param=0, value=.345)
            assert changed["value"] == .345 and "value_string" in changed
            await call("mixer_mute", track=1, muted=not before["is_muted"])
            fields = [r["field"] for r in mix_session.diff("Scratch")["changes"]]
            assert "slots.1.enabled" in fields and any(f.startswith("slots.0.params.0.") for f in fields), fields
        finally:
            scratch(pid)
            restored = mix_session.restore("Scratch")
            assert restored["ok"], restored
        assert before == await call("mixer_track_info", track=1)
        print("PASS unknown arguments, checkpoint, diff and verified restore", flush=True)
        await check_fit_and_shape(pid, client, bridge, call)

        sound_design.save_patch_snapshot(bridge, "EQ2", **loc)
        patch = sound_design.load_patch_snapshot("EQ2")
        mapped = sound_design.map_plugin_controls(bridge, **loc)
        assert mapped["controls"] == patch["controls"] and patch["params"]
        assert mapped["from_cache"]
        sound_design.save_patch_snapshot(bridge, "EQ2-checked", mapped_only=True, expected_map=mapped, **loc)
        try:
            sound_design.save_patch_snapshot(bridge, "EQ2-wrong", mapped_only=True,
                                             expected_map={**mapped, "controls": {}}, **loc)
        except ValueError as exc:
            assert "changed after planning" in str(exc)
        else:
            raise AssertionError("A mismatched plan passed the backup guard")
        print("PASS live patch and mapping", patch["param_count"], mapped["mapped_count"], flush=True)

        patch_tool = "plugin_patch_morph"
        receipt = await call(patch_tool, action="snapshot", name="EQ2-copy", **loc)
        path = Path(receipt["path"])
        other = json.loads(path.read_text(encoding="utf-8"))
        assert other["layout_sha256"] == patch["layout_sha256"]
        args = dict(action="morph", snapshot_a="EQ2", snapshot_b="EQ2-copy", **loc)
        assert (await call(patch_tool, **args))["dry_run"]
        morphed = await call(patch_tool, dry_run=False, **args)
        assert morphed["applied_count"] == patch["param_count"]
        await call(patch_tool, action="snapshot", name="EQ2-morph", **loc)
        actual = sound_design.load_patch_snapshot("EQ2-morph")["params"]
        assert actual == patch["params"]
        assert all(actual[str(c["param"])] == c["after"] for c in morphed["changes"])
        await call(patch_tool, action="restore", name="EQ2", dry_run=False, **loc)
        other["layout_sha256"] = "0" * 64
        path.write_text(json.dumps(other), encoding="utf-8")
        await call(patch_tool, dry_run=False, failure=True, **args)
        await call(patch_tool, action="restore", name="EQ2-copy", dry_run=False, failure=True, **loc)
        other["layout_sha256"] = patch["layout_sha256"]
        other["plugin"] = ""
        path.write_text(json.dumps(other), encoding="utf-8")
        await call(patch_tool, dry_run=False, failure=True, **args)
        await call(patch_tool, action="restore", name="EQ2-copy", dry_run=False, failure=True, **loc)
        await call(patch_tool, action="snapshot", name="EQ2-before", **loc)
        assert sound_design.load_patch_snapshot("EQ2-before")["params"] == patch["params"]
        restore = dict(action="restore", name="EQ2", **loc)
        assert (await call(patch_tool, **restore))["dry_run"]
        # A stale name after undo is difficult to induce safely on demand.
        # Inject only the expectation, leaving FL to reject each real setter.
        send = bridge.call_batch

        def capture_sentinel(actions):
            replies = send(actions)
            for (method, p), reply in zip(actions, replies, strict=True):
                if method == "plugins.params" and p["slot"] == 0:
                    reply["result"]["params"][0].update(value=-1, value_string=None)
            return replies

        with replace.object(bridge, "call_batch", capture_sentinel):
            scratch(pid)
            reply = await client.call_tool(patch_tool, dict(action="snapshot", name="BadLive", **loc))
            assert reply.is_error and "parameter 0" in reply.content[0].text
            try:
                mix_session.save("BadLive", track_indices=[1])
            except ValueError as exc:
                assert "parameter 0" in str(exc)
            else:
                raise AssertionError("Invalid live value entered a checkpoint")
        assert not mix_session._path("BadLive").exists() and not (path.parent / "BadLive.json").exists()

        def stale(actions):
            return send([(a, dict(p, expected_name="wrong plugin") if a == "plugins.setParam" else p)
                         for a, p in actions])

        with replace.object(bridge, "call_batch", stale):
            rejected = await call(patch_tool, dry_run=False, failure=True, **restore)
        assert rejected["applied_count"] == 0 and rejected["failed_count"] == 32
        assert rejected["unattempted_count"] == patch["param_count"] - 32
        assert rejected["unconfirmed_count"] == 0
        await call(patch_tool, action="snapshot", name="Rejected", **loc)
        assert sound_design.load_patch_snapshot("Rejected")["params"] == patch["params"]
        print("PASS live rejected writes", rejected["failed_count"], "unsent", rejected["unattempted_count"], flush=True)
        # A formerly unreadable control can still be invalid in a saved file.
        # Keep a guard in the harness, too, so no sentinel is sent to FL.
        other["plugin"] = patch["plugin"]
        other["params"]["0"] = -1
        path.write_text(json.dumps(other), encoding="utf-8")

        def reads_only(actions):
            assert all(a in ("plugins.params", "plugins.name") for a, _ in actions)
            return send(actions)

        prior = mix_session.capture(track_indices=[1])
        with replace.object(bridge, "call_batch", reads_only):
            for operation in (args, dict(action="restore", name="EQ2-copy", **loc)):
                scratch(pid)
                reply = await client.call_tool(patch_tool, dict(operation, dry_run=False))
                assert reply.is_error and "parameter 0" in reply.content[0].text, reply.content
        assert prior == mix_session.capture(track_indices=[1])
        print("PASS simulated -1 rejected on capture, restore and morph before writes", flush=True)
        assert (await call(patch_tool, dry_run=False, **restore))["applied_count"] == patch["param_count"]
        # FL has no switch for breaking a stock plugin's display getter. Simulate
        # the missing display only after a real acknowledgement from the setter.
        written = []

        def display_warning(actions):
            replies = send(actions)
            for (action, params), reply in zip(actions, replies, strict=True):
                if action == "plugins.setParam":
                    assert reply["ok"] and reply["result"]["value"] == params["value"]
                    written.append(params["param"])
                    if params["param"] == 7:
                        reply["result"].update(value_string=None, warning="simulated display failure")
            return replies

        with replace.object(bridge, "call_batch", display_warning):
            completed = await call(patch_tool, dry_run=False, **restore)
        assert completed["warnings"] == ["simulated display failure"]
        assert completed["applied_count"] == len(written) == patch["param_count"]
        assert sorted(written) == list(range(patch["param_count"]))
        print("PASS real writes after simulated display warning", len(written), flush=True)

        def missing_text(actions):
            replies = send(actions)
            for (action, _), reply in zip(actions, replies, strict=True):
                if action == "plugins.params":
                    for row in reply["result"]["params"]:
                        if row["idx"] == 0:
                            row.update(value_string=None, warning="simulated read warning")
            return replies

        read = await call("plugin_get_param", **loc, param=0)
        assert read["value"] == patch["params"]["0"]
        await call("plugin_set_param", **loc, param=0, value=.345)
        try:
            with replace.object(bridge, "call_batch", missing_text):
                changed = await call(patch_tool, action="snapshot", name="EQ2-missing", **loc)
                assert changed["warnings"] == ["simulated read warning"]
                assert sound_design.load_patch_snapshot("EQ2-missing")["params"]["0"] != patch["params"]["0"]
        finally:
            with replace.object(bridge, "call_batch", missing_text):
                assert (await call(patch_tool, dry_run=False, **restore))["applied_count"] == patch["param_count"]
        await call(patch_tool, action="snapshot", name="EQ2-after", **loc)
        assert sound_design.load_patch_snapshot("EQ2-after")["params"] == patch["params"]
        print("PASS snapshot and restore after simulated display read failure", flush=True)
        print("PASS live layout and identity rejection, restore and parameter readback", flush=True)

        if synth is not None:
            target = dict(index=synth)
            saved = await call(patch_tool, action="snapshot", name="Osc", **target)
            assert saved["plugin"].lower() == "3x osc"
            baseline = sound_design.load_patch_snapshot("Osc")
            await check_sparse_adapter(pid, synth, bridge, call, baseline)
            await check_design_change(pid, synth, client, bridge, baseline)
            await check_design_layout(pid, synth, client, bridge, baseline)
            await check_design_rollback(pid, synth, bridge, call, baseline)
            await check_design_best(pid, synth, bridge, call, baseline)
            await check_delivery_and_variations(pid, synth, bridge, call, baseline)
            await check_callback_rejections(pid, synth, bridge, call, baseline)
            await check_locked_capture(pid, synth, client, call)
            await check_shape_recovery(pid, synth, client, bridge, call, baseline)
            # Fail the second save after real writes. Ask FL to reject rollback
            # by passing a stale expectation, then restore the verified original.
            snapshot = sound_design.save_patch_snapshot
            interrupted = False

            def fail_second(client, name, **kwargs):
                nonlocal interrupted
                if name.endswith("_v2"):
                    interrupted = True
                    raise RuntimeError("simulated storage error")
                return snapshot(client, name, **kwargs)

            def reject_reset(actions):
                scratch(pid)
                return stale(actions) if interrupted else send(actions)

            try:
                with replace.object(sound_design, "save_patch_snapshot", fail_second), \
                        replace.object(bridge, "call_batch", reject_reset):
                    variations.generate_plugin_variations(call_bridge=bridge, index=synth, count=2,
                                                          store=variations.TakesStore())
            except RuntimeError as err:
                assert interrupted and all(s in str(err) for s in ("simulated storage error", "_base", "changed")), err
            else:
                raise AssertionError("Double failure was not reported")
            finally:
                await call(patch_tool, action="restore", name="Osc", dry_run=False, **target)
            await call(patch_tool, action="snapshot", name="Osc-recovered", **target)
            assert sound_design.load_patch_snapshot("Osc-recovered")["params"] == baseline["params"]
            print("PASS variation error, rejected reset and verified manual recovery", flush=True)
            for operation, kwargs in (
                ("plugin_shape_sound", dict(index=synth, intent="brighter", audition=True)),
                ("plugin_variations", dict(index=synth, count=2, audition=True)),
                ("plugin_design_to_target", dict(channel=synth, intent="bright_lead",
                                                 backend="wasapi_process", device=str(pid), max_iterations=2)),
            ):
                try:
                    result = await call(operation, dry_run=False, allow_silent=operation == "plugin_design_to_target",
                                        **kwargs)
                    if operation == "plugin_variations":
                        files = {Path(t["audio_path"]) for t in result["takes"] if t.get("audio_path")}
                        assert set((Path(tempfile.gettempdir()) / "fLMCP_takes").glob("*.wav")) == files
                        assert len(files) == 2 or result["warnings"]
                        print("Live registered recordings", len(files), result["warnings"], flush=True)
                        if len(files) == 2:
                            await call(patch_tool, action="restore", name="Osc", dry_run=False, **target)
                            store = variations.get_takes_store()
                            with replace.object(store, "console_takes_payload", side_effect=RuntimeError("test reply")):
                                await call(operation, dry_run=False, failure=True, **kwargs)
                            retained = {Path(t["audio_path"]) for t in store.list_takes() if t.get("audio_path")}
                            assert files <= retained and len(retained - files) == 2
                            assert all(path.stat().st_size > 0 for path in retained)
                            print("PASS both new files retained after a simulated console failure", flush=True)
                            from fl_studio_mcp import mcp_ux

                            await call(patch_tool, action="restore", name="Osc", dry_run=False, **target)
                            with replace.object(mcp_ux, "make_media_entry", side_effect=FileNotFoundError("missing WAV")):
                                missing = await call(operation, dry_run=False, **kwargs)
                            assert sum("missing WAV" in w for w in missing["warnings"]) == 2
                            assert all(Path(t["audio_path"]).is_file() for t in missing["takes"])
                            print("PASS two attachment warnings and recordings retained", flush=True)
                    if result.get("ok") is False:
                        print("BLOCKED actual design audition", result["error"], flush=True)
                        await call(patch_tool, action="snapshot", name="Silent", **target)
                        assert sound_design.load_patch_snapshot("Silent")["params"] == baseline["params"]
                        # Exercise the live read, write and rollback even on ASIO systems
                        # with no process loopback. Keep this separate from capture proof.
                        features = dict(ok=True, silent=False, centroid_hz=500., attack_ms=90.,
                                        sub_ratio=.35, high_ratio=.12, crest_db=7., stereo_width=.2)
                        with replace.object(sound_design, "audition_channel_sound", return_value=features):
                            result = await call(operation, dry_run=False, **kwargs)
                        assert result["iterations_used"] and result["rolled_back_to_best"]
                        operation += " (synthetic features, real controls)"
                    if result.get("rolled_back_to_best") and result.get("best_iteration") == 0:
                        await call(patch_tool, action="snapshot", name="AutoBaseline", **target)
                        assert sound_design.load_patch_snapshot("AutoBaseline")["params"] == baseline["params"]
                    assert result.get("backup_snapshot") or result.get("baseline_snapshot")
                    print("PASS", operation, result.get("iterations_used", result.get("count", "")), flush=True)
                finally:
                    await call(patch_tool, action="restore", name="Osc", dry_run=False, **target)
                await call(patch_tool, action="snapshot", name="Osc-after", **target)
                assert sound_design.load_patch_snapshot("Osc-after")["params"] == baseline["params"]
            print("PASS 3x Osc readbacks", baseline["param_count"], flush=True)

        original = (await call("pattern_current"))["index"]
        index = (await call("pattern_create", name="PassTwo restore"))["index"]
        target = dict(channel=0, pattern=index)
        try:
            notes = [{"midi": 60, "duration_bars": .25, "color": 3},
                     {"midi": 64, "time_bars": .5, "duration_bars": .125}]
            result = await call("piano_roll_add_notes", notes=notes, clear_first=True, **target)
            saved = (await call("piano_roll_read", **target))["state"]["notes"]
            # FL quantizes velocity after the callback (0.8 becomes 0.796875).
            # Compare the committed score before and after the failed operation.
            assert [n["midi"] for n in result["state"]["notes"]] == [60, 64]
            assert [n["midi"] for n in saved] == [60, 64]
            await call("piano_roll_edit_notes", updates={"transpose": 2}, filter={"midi": 64}, failure=True, **target)
            await call("piano_roll_add_notes", notes=[notes[0], {"midi": 68, "duration_bars": 1e308}],
                       clear_first=True, failure=True, **target)
            actual = (await call("piano_roll_read", **target))["state"]["notes"]
            assert actual == saved, (actual, saved)
            edited = await call("piano_roll_edit_notes", updates={"transpose": 2}, filters={"midi": 64}, **target)
            assert [n["midi"] for n in edited["state"]["notes"]] == [60, 66]
            print("PASS failed replacement preserved notes, corrected filter edited one", flush=True)
        finally:
            await call("piano_roll_clear", **target)
            await call("pattern_select", index=original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-pid", type=int, required=True)
    parser.add_argument("--tx", type=Path, help="Check project history using a private copy of PassTwoBench.flp")
    parser.add_argument("--synth", type=int, help="3x Osc index to exercise with FL-only capture")
    parser.add_argument("--builtin-eq", action="store_true", help="Only repeat 120 built-in EQ writes and restore")
    parser.add_argument("--mix", action="store_true", help="Use Fruity Limiter on Master and Pitcher on insert 5")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use normal Python mode to keep all assertions")
    with tempfile.TemporaryDirectory() as folder:
        tempfile.tempdir = folder
        for key in ("STATE_DIR", "CHECKPOINT_DIR", "PATCH_STORE_DIR", "PLUGIN_MAP_CACHE"):
            os.environ["FLMCP_" + key] = str(Path(folder) / key)
        os.environ["FLMCP_JOURNAL_PERSIST"] = "0"
        if args.builtin_eq:
            check_builtin_eq(args.scratch_pid)
        elif args.tx:
            asyncio.run(check_tx(args.scratch_pid, args.tx))
        else:
            asyncio.run(check(args.scratch_pid, args.synth, args.mix))
