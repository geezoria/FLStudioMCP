"""Second-pass cases for measure_workflows. Run against a full revision, never the default historical base."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

SESSION_CASES = ("edit", "sketch", "sketch-fallback", "checkpoint", "patch", "map", "requests", "guard",
                 "revisions", "idle", "catalog", "trace", "roundtrip")


def count_tokens(metrics):
    """Count individual response texts outside measured CPU, memory and elapsed intervals."""
    texts = metrics.pop("_texts", {})
    if not texts or not os.environ.get("FLMCP_BENCH_TOKENIZER"):
        return
    sys.path.insert(0, os.environ["FLMCP_BENCH_TOKENIZER"])
    import tiktoken

    tokenizer = tiktoken.get_encoding("o200k_base")
    for label, blocks in texts.items():
        metrics[label + "_tokens"] = sum(len(tokenizer.encode_ordinary(block)) for block in blocks)


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _ms(start):
    return round((time.perf_counter() - start) * 1000, 3)


def _file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical(obj, folder):
    return json.dumps(obj, sort_keys=True, allow_nan=False).replace(json.dumps(str(folder))[1:-1], "<run>")


def _sketch_fallback(folder):
    """Dry run then compile with the headless kit used on machines without factory presets."""
    from fl_studio_mcp import flp_builder, flp_parser

    style = "dnb"
    path = folder / f"{style}.flp"
    dry_path = folder / f"{style}_dry.flp"
    kwargs = dict(style=style, key="F", scale="minor", bars=8)
    with patch.dict(os.environ, FLMCP_FL_PRESET_DIR=""):
        start = time.perf_counter()
        dry = flp_builder.sketch_beat_flp(dry_path, dry_run=True, **kwargs)
        assert dry["ok"] and dry["preview"] is None and not dry_path.exists()
        made = flp_builder.sketch_beat_flp(path, include_preview=True, overwrite=True, dry_run=False, **kwargs)
        metrics = {"session_ms": _ms(start), "create_ms": made["elapsed_ms"],
                   "render_ms": made["preview"]["render_ms"]}
    report = made["preview"]
    assert made["ok"] and report["ok"] and not report["audit"]["silent"]
    report.pop("render_ms")
    report["audit"].pop("render_ms")
    kit = {k: _file(v) for k, v in made["kit_files"].items()}
    assert {"pad", "lead"} <= kit.keys()
    parsed = flp_parser.inspect_flp(path)
    assert parsed["ok"] and parsed["patterns"]
    return metrics, _digest(_canonical([kit, _file(report["output_path"]), report, parsed], folder))


def _project(case, held, folder):
    from fl_studio_mcp import flp_builder, flp_parser, flp_preview, flp_transaction

    path = folder / "Session.flp"
    start = time.perf_counter()
    made = flp_builder.sketch_beat_flp(path, bars=8, style="house" if held else "dark_trap",
                                       auto_graft_factory=False, dry_run=False, include_preview=case == "sketch")
    assert made["ok"], made
    if case == "sketch":
        metrics = {"create_ms": _ms(start)}
        reports = [made["preview"]]
        for rate in [22050, 44100]:
            now = time.perf_counter()
            reports.append(flp_preview.render_flp_preview(path, sample_rate=rate))
            metrics[f"warm_{rate}_ms"] = _ms(now)
        metrics["session_ms"] = _ms(start)
        for report in reports:
            assert report["ok"] and not report["audit"]["silent"] and report["audit"]["integrated_lufs"] is not None
            assert Path(report["output_path"]).resolve().is_relative_to(folder.resolve())
            report["sha"] = _file(report.pop("output_path"))
            report.pop("render_ms")
            report["audit"].pop("render_ms")
        assert reports[0]["sha"] == reports[2]["sha"]
        return metrics, _digest(_canonical(reports, folder))
    original = path.read_bytes()
    start = time.perf_counter()
    before = flp_parser.inspect_flp(path)
    assert before["ok"]
    manager = flp_transaction.FlpTransactionManager()
    tx = manager.begin(path)["tx_id"]
    manager.queue(tx, "set_tempo", tempo=142)
    manager.queue(tx, "set_metadata", title="Later")
    manager.queue(tx, "transpose_pattern", pattern=4, semitones=2)
    manager.queue(tx, "set_track_names", track_names={"1": "My Kick"})
    preview = manager.preview(tx)
    assert preview["ok"] and original == path.read_bytes()
    result = manager.commit(tx, check_changed_fn=lambda: False)
    assert result["ok"] and Path(result["archive_path"]).read_bytes() == path.read_bytes()
    after = flp_parser.inspect_flp(path)
    assert after["tempo"] == 142 and after["title"] == "Later"
    rolled = manager.rollback(path, result["parent_version_id"], check_changed_fn=lambda: False)
    assert rolled["ok"] and path.read_bytes() == original
    metrics = {"edit_ms": _ms(start)}
    import tracemalloc

    tracemalloc.start()
    assert flp_parser._read(path) == original
    metrics["read_peak_B"] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return metrics, _digest(_canonical([before, after], folder))


def _roundtrip(held, pid):
    """Reapply the current patch on a disposable FL instance and verify the actual values."""
    from fl_studio_mcp import bridge_client, sound_design, variations
    if __package__:
        from .check_session_live import scratch
    else:
        from check_session_live import scratch

    scratch(pid)
    loc = dict(index=4, location="channel", slot=-1) if held else dict(index=1, location="mixer", slot=0)
    client = bridge_client.get_client()
    try:
        client.ping()
        if held:
            # Untimed fixture control. Older writers can change an unnamed
            # knob even when simply recalling the patch that was just saved.
            initial = client.call("plugins.params", **loc, offset=0, limit=128)
        with patch.object(client, "_exchange", wraps=client._exchange) as rpc:
            start = time.perf_counter()
            receipt = sound_design.save_patch_snapshot(client, "Dry", **loc)
            saved = time.perf_counter()
            calls = rpc.call_count
            assert receipt["ok"] and receipt["plugin"].lower() == ("3x osc" if held else "fruity parametric eq 2")
            scratch(pid)
            writing = time.perf_counter()
            result = variations.restore_snapshot(client, "Dry", **loc)
            restored = time.perf_counter()
            writes = rpc.call_count - calls
            live = client.call("plugins.params", **loc, offset=0, limit=128)
            values = {str(p["idx"]): p["value"] for p in live["params"]}
            patch_values = sound_design.load_patch_snapshot("Dry")["params"]
            exact = sum(values[i] == v for i, v in patch_values.items())
            assert all(round(values[i], 5) == round(v, 5) for i, v in patch_values.items())
            if held:
                # Older versions skipped unnamed controls on 3x Osc. Keep
                # that failure visible. Do not compare speed for different work.
                assert result["ok"] and result["applied_count"] == len(patch_values)
                assert len(values) == live["total"] == 114
                missing = values.keys() - patch_values.keys()
                assert all(not p["name"].strip() for p in live["params"] if str(p["idx"]) in missing)
                metrics = {"complete": int(not missing), "applied": len(patch_values),
                           "exact": exact, "missing": len(missing),
                           "exchanges": rpc.call_count, "restore_exchanges": writes}
                changed = [p for p, q in zip(initial["params"], live["params"], strict=True) if p != q]
                metrics["changed"] = len(changed)
                if changed:
                    # Preserve the failed comparison, then put the original
                    # values back outside the measured workflow for the next run.
                    scratch(pid)
                    client.call("project.saveUndo", name="Reset 3x Osc benchmark fixture")
                    for p in changed:
                        scratch(pid)
                        client.call("plugins.setParam", **loc, param=p["idx"], value=p["value"],
                                    expected_name=receipt["plugin"], expected_count=114, expected_label=p["name"])
                    assert initial == client.call("plugins.params", **loc, offset=0, limit=128)
                return metrics, {"before": _digest(initial), "after": _digest(live)}
            assert result["ok"] and result["applied_count"] == live["total"] == len(values)
            assert values.keys() == patch_values.keys()
            return {"session_ms": _ms(writing) + (saved - start) * 1000,
                    "applied": len(patch_values), "exact": exact,
                    "restore_ms": (restored - writing) * 1000,
                    "exchanges": rpc.call_count, "restore_exchanges": writes}, _digest([live, result])
    finally:
        client.close()


def _live(case, held):
    from fl_studio_mcp import bridge_client, mix_session, sound_design

    client = bridge_client.get_client()
    try:
        client.ping()
        with patch.object(client, "_exchange", wraps=client._exchange) as rpc:
            now = time.perf_counter()
            if case == "map":
                target = dict(index=4) if held else dict(index=1, slot=0, location="mixer")
                first = sound_design.map_plugin_controls(client, **target)
                ready = time.perf_counter()
                cold_calls = rpc.call_count
                again = sound_design.map_plugin_controls(client, **target)
                end = time.perf_counter()
                assert first["controls"] and not first["from_cache"]
                assert again == dict(first, from_cache=True)
                assert first["plugin"].lower() == ("3x osc" if held else "fruity parametric eq 2")
                return {"session_ms": (end - now) * 1000, "cold_ms": (ready - now) * 1000,
                        "warm_ms": (end - ready) * 1000, "exchanges": rpc.call_count,
                        "warm_exchanges": rpc.call_count - cold_calls}, _digest([first, again])
            if case == "checkpoint":
                tracks = [1, 2] if held else [1, 2, 3, 4]
                data = mix_session.capture(track_indices=tracks)
                assert all(len(t["slots"]) == 2 and all(f["params"] for f in t["slots"].values())
                           for t in data["tracks"].values())
            else:
                result = sound_design.save_patch_snapshot(client, "Dry", index=1, slot=int(held), location="mixer")
                data = sound_design.load_patch_snapshot("Dry")
                data.pop("saved_at")
                assert result["ok"] and data["params"]
            metrics = {"read_ms": _ms(now), "exchanges": rpc.call_count}
        if case == "patch":
            # Compare at the older file precision and count exact matches
            # independently against the raw, separately read FL vector.
            live = client.call("plugins.params", index=1, slot=int(held), location="mixer",
                               offset=0, limit=128)
            labels = [p["name"].strip() for p in live["params"]]
            assert len(labels) == live["total"] == len(data["params"])
            metrics["file_B"] = Path(result["path"]).stat().st_size
            metrics["saved"] = len(labels)
            metrics["exact"] = sum(data["params"][str(p["idx"])] == p["value"] for p in live["params"])
            data["params"] = {k: round(v, 5) for k, v in data["params"].items()}
            assert data["params"] == {str(p["idx"]): round(p["value"], 5) for p in live["params"]}
            if "layout_sha256" in data:
                assert data.pop("layout_sha256") == hashlib.sha256(json.dumps(labels).encode()).hexdigest()
        return metrics, _digest(data)
    finally:
        client.close()


async def _idle():
    from mcp.client import Client
    from fl_studio_mcp import bridge_client
    from fl_studio_mcp.server import build_app

    async with Client(build_app()) as client:
        bridge = bridge_client.get_client()
        assert bridge.call("channels.info", index=0)["name"] == "808 Kick"
        assert bridge.call("mixer.trackInfo", track=1)["name"] == "Insert 1"
        await asyncio.sleep(bridge_client.HEARTBEAT_MAX_AGE + 0.5)
        assert not bridge.is_connected(), "Requires a wake-only FL session"
        async def found(router, action, field, target, idx):
            result = await client.call_tool(router, {"action": action, "args": {field: target}})
            return not result.is_error and result.structured_content["index"] == idx

        resumed = await found("fl_channels", "info", "index", "808 Kick", 0)
        numeric = await found("fl_channels", "info", "index", 0, 0)
        insert = await found("fl_mixer", "track_info", "track", "Insert 1", 1)
        return {"idle": int(resumed), "numeric": int(numeric), "insert": int(insert)}, {
            "idle": resumed, "numeric": numeric, "insert": insert,
        }


async def _catalog(held):
    from mcp.client import Client
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import mixer

    start = time.perf_counter()
    async with Client(build_app()) as client:
        await client.list_tools()
        ready = _ms(start)
        now = time.perf_counter()
        response = await client.call_tool("fl_search_tools", {"group": "mixer", "limit": 25})
        assert not response.is_error
        listing = _ms(now)
        check = [response.structured_content]
        if held:
            response = await client.call_tool("fl_search_tools", {"query": "mute mixer insert 2"})
            assert response.structured_content["tools"][0]["name"] == "mixer_mute"
            check.append(response.structured_content)
        with patch.object(mixer, "get_client") as get:
            get.return_value.call.return_value = {"ok": True, "muted": True}
            response = await client.call_tool("fl_mixer", {"action": "mute", "args": {"track": 2, "muted": True}})
            assert not response.is_error
            get.return_value.call.assert_called_once_with("mixer.mute", track=2, muted=True)
            check.append(response.structured_content)
        return {"ready_ms": ready, "listing_ms": listing, "after_ready_ms": _ms(now),
                "through_edit_ms": _ms(start)}, _digest(check)


async def _requests(held):
    from mcp.client import Client
    from fl_studio_mcp.server import build_app

    name = "producer-blind" if held else "producer-requests"
    cases = json.loads((Path(__file__).resolve().parents[1] / "benchmarks" / f"{name}.json").read_text("utf-8-sig"))
    chosen = {}
    texts = []
    total = top = three = wire = text = 0
    async with Client(build_app()) as client:
        schemas = {t.name: t.input_schema for t in (await client.list_tools()).tools}
        start = time.perf_counter()
        for case in cases:
            query = case["prompt"]
            response = await client.call_tool("fl_search_tools", {"query": query})
            assert not response.is_error
            payload = response.structured_content
            assert json.loads(response.content[0].text) == payload
            texts.append(response.content[0].text)
            wire += len(response.model_dump_json(by_alias=True, exclude_none=True).encode())
            text += len(response.content[0].text.encode())
            picks = []
            for t in payload["tools"][:3]:
                ready = t["name"] in schemas and t["flat_enabled"] or t.get("router_action") in (
                    schemas.get(t.get("router"), {}).get("properties", {}).get("action", {}).get("enum", [])
                )
                picks.append(t["name"] if ready else None)
            chosen[query] = picks
            if case["acceptable"]:
                total += 1
                top += int(bool(set(picks[:1]).intersection(case["acceptable"])))
                three += int(bool(set(picks).intersection(case["acceptable"])))
        assert len(chosen) == len(cases)
        return {"search_ms": _ms(start), "eligible": total, "first": top, "top3": three,
                "wire_B": wire, "text_B": text, "_texts": {"search": texts}}, chosen


async def _guard():
    from mcp.client import Client
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import mixer, piano_roll

    cases = [
        ("mixer_mute", {"track": 1, "mute": False}),
        ("mixer_mute", {"track": 1, "muted": True, "dry_run": True}),
        ("mixer_solo", {"track": 2, "soloed": False}),
        ("piano_roll_edit_notes", {"channel": 2, "pattern": 1, "updates": {"transpose": 1}, "filter": {"midi": 64}}),
        ("piano_roll_clear", {"channel_index": 2, "pattern_index": 4}),
    ]
    with (patch.object(mixer, "get_client") as get, patch.object(piano_roll, "stage_and_run", return_value={"ok": True}) as stage):
        get.return_value.call.return_value = {"ok": True}
        async with Client(build_app(toolsets="compact,piano_roll,mixer")) as client:
            rejected = {}
            for name, args in cases:
                before = stage.call_count + get.return_value.call.call_count
                result = await client.call_tool(name, args)
                rejected[str((name, args))] = bool(result.is_error and stage.call_count + get.return_value.call.call_count == before)
            stage.reset_mock()
            result = await client.call_tool("piano_roll_edit_notes", {
                "channel": 2, "pattern": 1, "updates": {"transpose": 1}, "filters": {"midi": 64}})
            assert not result.is_error and stage.call_count == 1 and stage.call_args.args[0][0]["filters"]["midi"] == 64
            return {"safe_rejections": sum(rejected.values()), "corrected": 1}, rejected


def _session_digest(checks, spec, parsed, folder):
    return _digest(_canonical([checks, spec, parsed], folder))


def _revisions(held, folder):
    from fl_studio_mcp.dnb import compose, jam, project, spec
    from fl_studio_mcp.tools.dnb_jam import _heard
    from fl_studio_mcp import flp_parser

    start = time.perf_counter()
    idea = compose.idea("roller" if held else "jump_up", seed=83 if held else 33, form="drop", sounds="synth")
    session = jam.Jam.begin(idea, folder)
    section = [idea["sections"][0]["name"]]
    checks = []

    def listen():
        report = _heard(session, section)
        loop = session.loop(section)
        checks.append((report, _file(session.sound("loop:" + loop["id"]))))

    listen()
    first = _ms(start)
    now = time.perf_counter()
    for layer, db in [("drums", 1), ("sub", -2), ("growl", 1), ("drums", -2), ("sub", 1)]:
        session.louder(layer, db)
        listen()
    changes = _ms(now)
    assert len({sha for _, sha in checks}) == 6
    current = session.spec()
    build = project.build(spec.load(current), folder, spec=current)
    parsed = flp_parser.inspect_flp(build["flp_path"])
    assert parsed["ok"] and parsed["patterns"]
    metrics = {"first_ms": first, "changes_ms": changes, "session_ms": _ms(start)}
    return metrics, _session_digest(checks, current, parsed, folder)


async def _trace(folder):
    """Cost of replaying the frozen choices through the SDK, including failures."""
    if __package__:
        from . import check_blind_trials as trials
    else:
        import check_blind_trials as trials

    cases = trials.sealed_cases()
    trials.fixtures()
    inputs = {path: _file(path) for path in folder.iterdir() if path.is_file()}
    texts, checks, sizes = [], [], []

    def observe(number, result):
        sizes.append(len(result.model_dump_json(by_alias=True, exclude_none=True).encode()))
        assert len(result.content) == 1
        text = result.content[0].text
        texts.append(text)
        if result.structured_content is not None:
            assert json.loads(text) == result.structured_content
        checks.append([number, result.is_error, result.structured_content, text if result.is_error else None])

    start = time.perf_counter()
    await trials.replay(cases, observe=observe, log=lambda *args: None)
    elapsed = _ms(start)
    assert len(texts) == 18 and all(_file(path) == digest for path, digest in inputs.items())
    return {"elapsed_ms": elapsed, "calls": len(texts), "wire_B": sum(sizes),
            "text_B": sum(len(t.encode()) for t in texts), "_texts": {"response": texts}}, _digest(_canonical(checks, folder))


def session_case(case, held, folder, scratch_pid=None):
    if case == "roundtrip":
        return _roundtrip(held, scratch_pid)
    if case == "trace":
        return asyncio.run(_trace(folder))
    if case == "sketch-fallback":
        return _sketch_fallback(folder)
    if case in {"edit", "sketch"}:
        return _project(case, held, folder)
    if case in {"checkpoint", "patch", "map"}:
        return _live(case, held)
    if case == "idle":
        return asyncio.run(_idle())
    if case == "catalog":
        return asyncio.run(_catalog(held))
    if case == "revisions":
        return _revisions(held, folder)
    return asyncio.run(_requests(held) if case == "requests" else _guard())
