"""v1.1 project tools: MIDI-to-FLP, song arranger, Style DNA, linked automation,
queued render, commit/rollback elicitation and project-memory auto-population."""

from __future__ import annotations

import struct
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from fl_studio_mcp import (
    fl_render,
    flp_automation,
    flp_builder,
    flp_parser,
    job_manager,
    mcp_ux,
    midi_io,
    project_memory,
    session_console,
)
from fl_studio_mcp.tools import project
from fl_studio_mcp.tools.project import get_tx_manager


class Registrar:
    """Collects tool functions the way ToolRegistrar would, without an MCP app."""

    def __init__(self):
        self.tools = {}

    def _decorator(self, *_args, **_kwargs):
        def wrap(fn):
            self.tools[fn.__name__] = fn
            return fn
        return wrap

    read = write = _decorator


class FakeClient:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def call(self, action, **params):
        self.calls.append((action, params))
        return dict(self.result)


@pytest.fixture
def tools():
    reg = Registrar()
    project.register(reg)
    return reg.tools


@pytest.fixture(autouse=True)
def _cleanup_pending_txs():
    mgr = get_tx_manager()
    before = {t["tx_id"] for t in mgr.pending()}
    yield
    for t in mgr.pending():
        if t["tx_id"] not in before:
            try:
                mgr.abort(t["tx_id"])
            except ValueError:
                pass


@pytest.fixture
def offline_fl(monkeypatch):
    """No FL running: commits need no changed-flag check and never reopen."""
    monkeypatch.setattr(fl_render, "fl_instance_count", lambda: 0)
    monkeypatch.setattr(project, "_changed_flag_check", lambda: None)


def _make_sketch(path: Path) -> Path:
    kick = [{"channel": 0, "midi": 60, "start_bar": b + o, "length_bars": 0.125} for b in range(4) for o in (0, 0.5)]
    bass = [{"channel": 1, "midi": p, "start_bar": float(b), "length_bars": 0.5} for b, p in enumerate((33, 29, 36, 31))]
    lead = [{"channel": 2, "midi": 69 + b, "start_bar": float(b), "length_bars": 0.25} for b in range(4)]
    flp_builder.build_flp(
        path,
        tempo=124.0,
        title="Sketch",
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "808 Bass", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2},
            {"name": "Lead Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
        ],
        patterns=[
            {"index": 1, "name": "Drums", "notes": kick},
            {"index": 2, "name": "Music", "notes": bass + lead},
        ],
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 4.0},
            {"pattern": 2, "track": 2, "start_bar": 1.0, "length_bars": 4.0},
        ],
        mixer_tracks={"1": "Kick", "2": "Bass", "3": "Lead"},
        dry_run=False,
    )
    return path


def _smf(path: Path) -> Path:
    def chunk(name: bytes, data: bytes) -> bytes:
        return struct.pack(">4sI", name, len(data)) + data

    def ev(delta: int, data: bytes) -> bytes:
        return midi_io._vlq(delta) + data

    eot = b"\x00\xff\x2f\x00"
    conductor = ev(0, b"\xff\x51\x03" + round(60_000_000 / 128).to_bytes(3, "big")) + eot
    bass = (ev(0, b"\xff\x03\x04Bass") + ev(0, bytes((0x91, 36, 100)))
            + ev(1920, bytes((0x81, 36, 0))) + eot)
    keys = (ev(0, b"\xff\x03\x04Keys") + ev(0, bytes((0x92, 60, 96))) + ev(0, bytes((0x92, 64, 96)))
            + ev(960, bytes((0x82, 60, 0))) + ev(0, bytes((0x82, 64, 0))) + eot)
    data = chunk(b"MThd", struct.pack(">HHH", 1, 3, 480)) + b"".join(chunk(b"MTrk", t) for t in (conductor, bass, keys))
    path.write_bytes(data)
    return path


def _fake_elicitation(monkeypatch, approved: bool):
    calls = []

    async def fake(ctx, *, message, summary=None, fields=None, dry_run=False, fallback_approve=False):
        calls.append({"message": message, "summary": summary, "fallback_approve": fallback_approve})
        return {"approved": approved, "mode": "elicited", "action": "accept" if approved else "decline"}

    monkeypatch.setattr(mcp_ux, "confirm_or_elicit", fake)
    return calls


# --------------------------------------------------------------------------- MIDI → FLP


def test_midi_to_flp_compiles_and_writes(tools, tmp_path):
    midi = _smf(tmp_path / "song.mid")
    out = tmp_path / "song.flp"
    res = tools["project_midi_to_flp"](midi_path=str(midi), output_path=str(out))
    assert res["ok"] is True
    assert out.is_file()
    names = [c.get("name") for c in flp_parser.inspect_flp(out)["channels"]]
    assert {"Bass", "Keys"} <= set(names)


def test_midi_to_flp_forwards_every_option(tools, tmp_path, monkeypatch):
    from fl_studio_mcp import midi_to_flp

    seen = {}

    def fake(midi_path, output_path, **kwargs):
        seen.update(kwargs, midi_path=midi_path, output_path=output_path)
        return {"ok": True}

    monkeypatch.setattr(midi_to_flp, "compile_midi_to_flp", fake)
    tools["project_midi_to_flp"](
        midi_path="a.mid", output_path="b.flp", source_path="c.flp", patch_mine_match=True,
        split_by_channel=False, assign_mixer_tracks=False, overwrite=True, dry_run=True,
    )
    assert seen == {
        "midi_path": "a.mid", "output_path": "b.flp", "source_path": "c.flp", "patch_mine_match": True,
        "split_by_channel": False, "assign_mixer_tracks": False, "overwrite": True, "dry_run": True,
    }


# --------------------------------------------------------------------------- song arranger


@pytest.fixture
def restore_telemetry():
    with session_console._TELEMETRY_LOCK:
        saved = dict(session_console._TELEMETRY)
    yield
    with session_console._TELEMETRY_LOCK:
        session_console._TELEMETRY.clear()
        session_console._TELEMETRY.update(saved)


def test_arrange_song_preview_records_energy_and_keeps_tx_open(tools, tmp_path, restore_telemetry, offline_fl):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    before = sketch.read_bytes()
    res = tools["project_arrange_song"](
        project_path=str(sketch), template="house_club", include_transitions=False,
    )
    assert res["ok"] is True and res["committed"] is False
    assert res["energy_recorded"] is True
    assert "project_tx_commit" in res["hint"]
    assert sketch.read_bytes() == before
    assert any(t["tx_id"] == res["tx_id"] for t in get_tx_manager().pending())
    energy = session_console._TELEMETRY["energy"]
    assert energy["axis_unit"] == "bar"
    assert [s["name"] for s in energy["sections"]] == [s["name"] for s in res["planned_energy_curve"]["sections"]]


def test_arrange_song_commit_goes_through_shared_manager_with_changed_check(
    tools, tmp_path, monkeypatch, restore_telemetry,
):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    checks = []
    monkeypatch.setattr(project, "_changed_flag_check", lambda: (lambda: checks.append(1) or False))
    res = tools["project_arrange_song"](
        project_path=str(sketch),
        blueprint={"sections": [{"name": "Intro", "bars": 4, "density": 0.3}, {"name": "Drop", "bars": 8}]},
        include_transitions=False,
        commit=True,
    )
    assert res["committed"] is True, res.get("warnings")
    assert res["commit"]["ok"] is True
    assert checks, "the changed-flag check must run for every commit"
    arrangements = flp_parser.inspect_flp(sketch)["arrangements"]
    markers = [m.get("name") for a in arrangements for m in a.get("markers") or []]
    assert "Intro" in markers and "Drop" in markers
    assert not any(t["tx_id"] == res["tx_id"] for t in get_tx_manager().pending())


def test_arrange_song_failed_commit_discards_tx_with_error(tools, tmp_path, monkeypatch, restore_telemetry):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    monkeypatch.setattr(project, "_changed_flag_check", lambda: (lambda: True))  # FL has unsaved edits
    res = tools["project_arrange_song"](project_path=str(sketch), include_transitions=False, commit=True)
    assert res["ok"] is False and res["committed"] is False and res["tx_open"] is True
    assert res["commit"]["error"] == "concurrent_edit"
    assert any("still open" in w for w in res["warnings"])
    tools["project_tx_abort"](tx_id=res["tx_id"])


def test_record_planned_energy_ignores_bad_curves(restore_telemetry):
    assert project._record_planned_energy(None) is False
    assert project._record_planned_energy({"sections": []}) is False


# --------------------------------------------------------------------------- Style DNA


@pytest.fixture
def profile_path(tmp_path, monkeypatch):
    path = tmp_path / "profile.json"
    monkeypatch.setenv("FLMCP_PROFILE_PATH", str(path))
    return path


def test_style_dna_profile_get_and_update(tools, profile_path):
    res = tools["project_style_dna"]()
    assert res["ok"] is True and res["action"] == "profile_get"
    assert not profile_path.exists()

    res = tools["project_style_dna"](action="profile_update", updates={"defaults": {"target_lufs": -9, "genre": "house"}})
    assert res["profile"]["defaults"]["target_lufs"] == -9.0
    assert profile_path.is_file()
    assert tools["project_style_dna"]()["profile"]["defaults"]["genre"] == "house"

    with pytest.raises(ValueError):
        tools["project_style_dna"](action="profile_update")


def test_style_dna_mine_reports_and_optionally_saves(tools, tmp_path, profile_path):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    tools["project_style_dna"](action="profile_update", updates={"genre": "techno"})

    res = tools["project_style_dna"](action="mine", flp_paths=[str(sketch)])
    assert res["ok"] is True and res["saved"] is False
    assert res["style_dna"]["files_parsed"] == 1

    res = tools["project_style_dna"](action="mine", flp_paths=[str(sketch)], save_to_profile=True)
    assert res["saved"] is True
    profile = project_memory.load_producer_profile()
    assert profile["style_dna"]["files_parsed"] == 1
    assert "3x Osc" in profile["preferred_plugins"]["generators"]
    assert profile["defaults"]["genre"] == "techno", "an unknown mined genre must not erase the user's"

    with pytest.raises(ValueError):
        tools["project_style_dna"](action="mine", flp_paths=[str(sketch)], max_files=0)


def test_style_dna_mine_without_parsed_projects_does_not_save(tools, tmp_path, profile_path):
    res = tools["project_style_dna"](action="mine", roots=[str(tmp_path / "empty")], save_to_profile=True)
    assert res["saved"] is False
    assert not profile_path.exists()


def test_style_dna_learn_journal(tools, profile_path, monkeypatch):
    entries = [
        {"tool": "mixer_apply_chain", "args": {"chain": "Punchy Drums"}, "ok": True, "rolled_back": False},
        {"tool": "mixer_apply_chain", "args": {"chain": "Punchy Drums"}, "ok": True, "rolled_back": False},
        {"tool": "mixer_apply_chain", "args": {"chain": "Muddy"}, "ok": True, "rolled_back": True},
    ]
    monkeypatch.setattr(project, "_journal_entries", lambda limit=500: list(entries))
    res = tools["project_style_dna"](action="learn_journal")
    assert res["entries_considered"] == 3
    assert "Punchy Drums" in res["profile"]["preferred_fx_chains"]
    assert "Muddy" in res["profile"]["avoided_fx_chains"]
    assert profile_path.is_file()


def test_journal_entries_falls_back_to_persisted_journal(monkeypatch, tmp_path):
    from fl_studio_mcp import action_journal

    monkeypatch.setenv("FLMCP_STATE_DIR", str(tmp_path / "_flmcp_state"))
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")

    class Empty:
        def history(self, limit=50):
            return {"entries": []}

    persisted = tmp_path / "action_journal.json"
    journal = action_journal.ActionJournal(persist_path=persisted)
    journal.record("mixer_apply_chain", {"chain": "Air"}, result={"ok": True})
    monkeypatch.setattr(action_journal, "get_journal", lambda: Empty())
    monkeypatch.setattr(action_journal, "default_journal_path", lambda: persisted)
    entries = project._journal_entries()
    assert [e["tool"] for e in entries] == ["mixer_apply_chain"]


# --------------------------------------------------------------------------- flp_build / automation / tx ops


def test_flp_build_forwards_new_options(tools, monkeypatch):
    seen = {}

    def fake(output_path, **kwargs):
        seen.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(flp_builder, "build_flp", fake)
    routes = [{"src": 1, "dst": 2, "sidechain": True}]
    replace = [{"index": 1, "notes": []}]
    tools["project_flp_build"](
        output_path="x.flp", mixer_routes=routes, time_sig_num=7, time_sig_den=8, replace_patterns=replace,
    )
    assert seen["mixer_routes"] == routes
    assert (seen["time_sig_num"], seen["time_sig_den"]) == (7, 8)
    assert seen["replace_patterns"] == replace


def test_flp_build_odd_meter_and_routes_real(tools, tmp_path):
    out = tmp_path / "seven.flp"
    res = tools["project_flp_build"](
        output_path=str(out),
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        mixer_tracks={"1": "Kick", "2": "Drum Bus"},
        mixer_routes=[{"src": 1, "dst": 2}],
        time_sig_num=7,
        time_sig_den=8,
        dry_run=False,
    )
    assert res["ok"] is True
    assert out.is_file()


def test_add_automation_links_clip_to_target(tools, tmp_path):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    out = tmp_path / "auto.flp"
    res = tools["project_flp_add_automation"](
        source_path=str(sketch), output_path=str(out), name="Bass Fader",
        points=[{"bar": 0, "value": 0.2}, {"bar": 4, "value": 0.9}],
        target={"kind": "mixer_volume", "track": 2}, formula="Input*0.5", dry_run=False,
    )
    assert res["ok"] is True, res
    assert res["linked"] is True and res["target"] == {"kind": "mixer_volume", "track": 2}
    assert res["verification"]["link_round_trip"] is True
    links = [link for link in flp_automation.decode_automation_links(out.read_bytes())
             if link["channel_index"] == res["channel_index"]]
    assert len(links) == 1 and links[0]["formula"] == "Input*0.5"


def test_add_automation_unlinked_and_formula_needs_target(tools, tmp_path):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    res = tools["project_flp_add_automation"](
        source_path=str(sketch), output_path=str(tmp_path / "a.flp"), name="Sweep",
        points=[{"bar": 0, "value": 0.0}, {"bar": 2, "value": 1.0}],
    )
    assert res["ok"] is True and res["linked"] is False and "target" not in res
    assert "link_round_trip" not in res["verification"]
    with pytest.raises(ValueError, match="formula needs a target"):
        tools["project_flp_add_automation"](
            source_path=str(sketch), output_path=str(tmp_path / "b.flp"), name="Sweep",
            points=[{"bar": 0, "value": 0.0}], formula="Input",
        )


def test_tx_queue_accepts_surgical_and_routing_ops(tools, tmp_path, offline_fl):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    tx = tools["project_tx_begin"](project_path=str(sketch), label="v1.1 ops")
    tx_id = tx["tx_id"]
    tools["project_tx_queue"](tx_id=tx_id, op="transpose_pattern", payload={"pattern": 2, "semitones": 2})
    tools["project_tx_queue"](tx_id=tx_id, op="move_clips", payload={"pattern": 1, "delta_bars": 4})
    res = tools["project_tx_queue"](
        tx_id=tx_id, op="set_mixer_routing", payload={"mixer_track": 1, "routes": [{"to": 3}]},
    )
    assert res["queued"] == 3
    commit = tools["project_tx_commit"](tx_id=tx_id)
    assert commit["ok"] is True, commit


# --------------------------------------------------------------------------- elicitation


def test_tx_commit_asks_and_honours_a_decline(tools, tmp_path, monkeypatch, offline_fl):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    before = sketch.read_bytes()
    tx_id = tools["project_tx_begin"](project_path=str(sketch), label="tempo")["tx_id"]
    tools["project_tx_queue"](tx_id=tx_id, op="set_tempo", payload={"tempo": 140})

    calls = _fake_elicitation(monkeypatch, approved=False)
    res = tools["project_tx_commit"](tx_id=tx_id, ctx=object())
    assert res["ok"] is False and res["error"] == "not_confirmed"
    assert sketch.read_bytes() == before
    assert calls[0]["fallback_approve"] is True
    assert calls[0]["summary"]["op_count"] == 1 and calls[0]["summary"]["ops"] == {"set_tempo": 1}
    assert any(t["tx_id"] == tx_id for t in get_tx_manager().pending()), "a decline keeps the tx open"

    _fake_elicitation(monkeypatch, approved=True)
    res = tools["project_tx_commit"](tx_id=tx_id, ctx=object())
    assert res["ok"] is True
    assert flp_parser.inspect_flp(sketch)["tempo"] == pytest.approx(140.0)


@pytest.mark.parametrize("when", ["confirm", "changed_flag"])
def test_peer_cannot_append_unapproved_edits(tools, tmp_path, monkeypatch, offline_fl, when):
    from fl_studio_mcp.flp_transaction import FlpTransactionManager

    monkeypatch.setenv("FLMCP_PERSIST_STATE", "1")
    state = tmp_path / "state"
    first = FlpTransactionManager(state_dir=state, persist_pending=True)
    monkeypatch.setattr(project, "_TX_MANAGER", first)
    path = _make_sketch(tmp_path / "Shared.flp")
    original = path.read_bytes()
    tx = first.begin(path)["tx_id"]
    first.queue(tx, "set_tempo", tempo=137)
    peer = FlpTransactionManager(state_dir=state, persist_pending=True)

    def append():
        peer.queue(tx, "set_metadata", title="Unexpected")

    def confirm(ctx, *, message, summary):
        assert summary["ops"] == {"set_tempo": 1}
        if when == "confirm":
            append()
        return {"approved": True}

    def changed():
        if when == "changed_flag" and peer.summary(tx)["op_count"] == 1:
            append()
        return False

    monkeypatch.setattr(project, "_confirm", confirm)
    monkeypatch.setattr(project, "_changed_flag_check", lambda: changed)
    res = tools["project_tx_commit"](tx_id=tx, ctx=object())
    assert not res["ok"] and res["reason"] == "transaction_modified" and res["tx_open"]
    assert path.read_bytes() == original and first.summary(tx)["op_count"] == 2
    assert first.preview(tx)["ok"]


@pytest.mark.parametrize("rehydrate", [False, True])
@pytest.mark.parametrize("refusal", ["project", "sample", "patch", "direct", "declined", "after_prompt", "allowed"])
def test_tx_confirmation_preserves_pending_history(tools, tmp_path, monkeypatch, offline_fl, rehydrate, refusal):
    """A rejected request cannot finish a previous interrupted manifest update."""
    import json
    from fl_studio_mcp import flp_transaction, path_guard

    monkeypatch.setenv("FLMCP_PERSIST_STATE", "1")
    state = tmp_path / "state"
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    mgr = flp_transaction.FlpTransactionManager(state_dir=state, persist_pending=True)
    path = _make_sketch((tmp_path if refusal in ("project", "direct") else allowed) / "Shared.flp")
    for tempo in (128, 132):
        tx = mgr.begin(path)["tx_id"]
        mgr.queue(tx, "set_tempo", tempo=tempo)
        with monkeypatch.context() as mp:
            save = mgr._save_manifest

            def interrupted(root, manifest):
                if manifest["head"] == "v0003":
                    raise PermissionError("interrupted final manifest write")
                save(root, manifest)

            mp.setattr(mgr, "_save_manifest", interrupted)
            assert mgr.commit(tx, check_changed_fn=lambda: False)["ok"]

    manifest = flp_transaction.store_dir(path) / "manifest.json"
    before = manifest.read_bytes()
    saved = json.loads(before)
    assert saved["head"] == "v0002" and saved["versions"][-1]["pending"]
    original = path.read_bytes()
    tx = mgr.begin(path)["tx_id"]
    if refusal == "sample":
        sample = tmp_path / "outside.wav"
        sample.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
        mgr.queue(tx, "add_channels", channels=[{"name": "Kick", "kind": "sampler", "sample_path": str(sample)}])
    elif refusal == "patch":
        patch = tmp_path / "outside.fst"
        patch.write_bytes(b"fst")
        mgr.queue(tx, "graft_channel", patch_path=str(patch))
    else:
        mgr.queue(tx, "set_tempo", tempo=140)
    if rehydrate:
        mgr = flp_transaction.FlpTransactionManager(state_dir=state, persist_pending=True)
    assert tx in {t["tx_id"] for t in mgr.pending()}
    monkeypatch.setattr(project, "_TX_MANAGER", mgr)
    seen = []

    def confirm(ctx, *, message, summary):
        seen.append(summary["current_head"])
        if refusal == "after_prompt":
            mp.setenv(path_guard.ALLOWED_DIRS_ENV, str(state))
        return {"approved": refusal != "declined"}

    monkeypatch.setattr(project, "_confirm", confirm)
    with monkeypatch.context() as mp:
        mp.setenv(path_guard.ALLOWED_DIRS_ENV, str(allowed))
        if refusal in ("declined", "allowed"):
            result = tools["project_tx_commit"](tx_id=tx, ctx=object())
            if refusal == "allowed":
                assert result["ok"] and result["parent_version_id"] == "v0003"
                assert flp_parser.inspect_flp(path)["tempo"] == pytest.approx(140.)
                assert seen == ["v0003"]
                return
            assert result["error"] == "not_confirmed"
        else:
            with pytest.raises(ValueError, match=path_guard.ALLOWED_DIRS_ENV):
                tools["project_tx_commit"](tx_id=tx, ctx=None if refusal == "direct" else object())
    assert seen == (["v0003"] if refusal in ("declined", "after_prompt") else [])
    assert path.read_bytes() == original
    assert manifest.read_bytes() == before
    assert tx in {t["tx_id"] for t in mgr.pending()}
    recovered = mgr.list_versions(path)
    assert recovered["head"] == "v0003"
    assert [r["type"] for r in recovered["recovered_pending"]] == ["commit_recovered"]


def test_tx_commit_without_ctx_never_elicits(tools, tmp_path, monkeypatch, offline_fl):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    tx_id = tools["project_tx_begin"](project_path=str(sketch))["tx_id"]
    tools["project_tx_queue"](tx_id=tx_id, op="set_tempo", payload={"tempo": 100})
    calls = _fake_elicitation(monkeypatch, approved=False)
    assert tools["project_tx_commit"](tx_id=tx_id)["ok"] is True
    assert calls == []


def test_tx_commit_unknown_tx_still_raises_with_ctx(tools, monkeypatch, offline_fl):
    calls = _fake_elicitation(monkeypatch, approved=True)
    with pytest.raises(ValueError):
        tools["project_tx_commit"](tx_id="nope", ctx=object())
    assert calls == []


def test_version_rollback_asks_first(tools, tmp_path, monkeypatch, offline_fl):
    sketch = _make_sketch(tmp_path / "sketch.flp")
    tx_id = tools["project_tx_begin"](project_path=str(sketch))["tx_id"]
    tools["project_tx_queue"](tx_id=tx_id, op="set_tempo", payload={"tempo": 150})
    assert tools["project_tx_commit"](tx_id=tx_id)["ok"] is True
    versions = tools["project_versions"](project_path=str(sketch))["versions"]
    first = versions[0]["id"]
    after_commit = sketch.read_bytes()

    calls = _fake_elicitation(monkeypatch, approved=False)
    res = tools["project_version_rollback"](project_path=str(sketch), version_id=first, ctx=object())
    assert res["error"] == "not_confirmed" and res["version_id"] == first
    assert sketch.read_bytes() == after_commit
    assert calls[0]["summary"]["version_id"] == first

    _fake_elicitation(monkeypatch, approved=True)
    res = tools["project_version_rollback"](project_path=str(sketch), version_id=first, ctx=object())
    assert res["ok"] is True
    assert flp_parser.inspect_flp(sketch)["tempo"] == pytest.approx(124.0)


def test_confirm_reaches_the_event_loop_from_a_worker_thread(monkeypatch):
    import anyio

    calls = _fake_elicitation(monkeypatch, approved=False)

    async def main():
        return await anyio.to_thread.run_sync(
            lambda: project._confirm(object(), message="ok?", summary={"x": 1}),
        )

    answer = anyio.run(main)
    assert answer["approved"] is False and calls[0]["summary"] == {"x": 1}
    assert project._confirm(None, message="m", summary={}) is None


def test_confirm_approves_when_elicitation_breaks(monkeypatch):
    async def broken(ctx, **kwargs):
        raise RuntimeError("transport closed")

    monkeypatch.setattr(mcp_ux, "confirm_or_elicit", broken)
    answer = project._confirm(object(), message="m", summary={})
    assert answer["approved"] is True and answer["mode"] == "fallback_preview"


# --------------------------------------------------------------------------- render


@pytest.fixture
def saved_flp(tmp_path):
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"FLhd")
    return flp


def test_render_foreground_forwards_new_options(tools, saved_flp, monkeypatch):
    seen = {}

    def fake_render(flp_path, output_path=None, format="wav", mode="song", split=False, timeout=180.0, **kw):
        seen.update(kw, flp_path=flp_path, output_path=output_path, format=format)
        return {"ok": True}

    monkeypatch.setattr(fl_render, "render", fake_render)
    res = tools["project_render"](
        flp_path=str(saved_flp), formats=["wav", "mp3"], export_zip=True, analyze_loudness=True,
        wait_for_fl_close_sec=30.0,
    )
    assert res == {"ok": True}
    assert seen["formats"] == ["wav", "mp3"]
    assert seen["export_zip"] is True and seen["analyze_loudness"] is True
    assert seen["wait_for_fl_close_sec"] == 30.0
    assert seen["progress_cb"] is None  # no ctx → no forwarder


def test_render_background_runs_as_a_job_with_progress(tools, saved_flp, monkeypatch):
    seen = {}

    def fake_render(flp_path, output_path=None, format="wav", mode="song", split=False, timeout=180.0, **kw):
        kw["progress_cb"](0.5, "rendering")
        seen.update(kw, flp_path=flp_path)
        return {"ok": True, "outputs": {"flac": "x.flac"}}

    monkeypatch.setattr(fl_render, "render", fake_render)
    res = tools["project_render"](flp_path=str(saved_flp), format="flac", background=True)
    assert res["ok"] is True and res["background"] is True and res["job_id"]
    done = job_manager.get_job_manager().result(res["job_id"], wait_sec=10)
    assert done["status"] == "completed", done
    assert done["result"]["outputs"] == {"flac": "x.flac"}
    assert isinstance(seen["cancel_event"], threading.Event)
    assert Path(seen["flp_path"]) == saved_flp.resolve()


def test_render_background_cancel_stops_render(tools, saved_flp, monkeypatch):
    started = threading.Event()

    def fake_render(flp_path, output_path=None, format="wav", mode="song", split=False, timeout=180.0, **kw):
        started.set()
        assert kw["cancel_event"].wait(10), "cancel hook must set the render's cancel_event"
        return {"ok": False, "cancelled": True}

    monkeypatch.setattr(fl_render, "render", fake_render)
    res = tools["project_render"](flp_path=str(saved_flp), background=True)
    manager = job_manager.get_job_manager()
    assert started.wait(10)
    manager.cancel(res["job_id"])
    done = manager.result(res["job_id"], wait_sec=10)
    assert done["done"] is True and done["cancel_requested"] is True


def test_render_background_missing_project(tools, tmp_path):
    res = tools["project_render"](flp_path=str(tmp_path / "missing.flp"), background=True)
    assert res["ok"] is False and "not found" in res["error"]


def test_render_legacy_positional_call_still_works(tools, saved_flp, monkeypatch):
    monkeypatch.setattr(fl_render, "render", lambda *a, **kw: {"ok": True, "args": a})
    res = tools["project_render"](path=str(saved_flp))
    assert res["args"][0] == str(saved_flp)


# --------------------------------------------------------------------------- memory auto-populate


_SNAPSHOT = {
    "metadata": {"tempo": 138.0},
    "channels": [
        {"index": 0, "name": "Kick", "plugin": "Sampler", "fx_track": 1},
        {"index": 1, "name": "808 Bass", "plugin": "3x Osc", "fx_track": 2},
    ],
    "mixer_tracks": [{"index": 1, "name": "Kick"}, {"index": 2, "name": "Bass"}],
}


def test_memory_get_auto_populates_from_live_project_without_saving(tools, tmp_path, monkeypatch):
    flp = tmp_path / "live.flp"
    flp.write_bytes(b"FLhd")
    client = FakeClient(_SNAPSHOT)
    monkeypatch.setattr(project, "_fl_closed", lambda: False)
    monkeypatch.setattr(project, "_resolve_project_path", lambda p: (str(flp), None))
    monkeypatch.setattr(project, "get_client", lambda: client)

    res = tools["project_memory_get"](flp_path=str(flp))
    assert res["auto_populated"] is True
    assert client.calls == [("project.snapshot", {})]
    roles = {entry.get("role") for entry in res["memory"]["channel_roles"].values()}
    assert "kick" in roles
    assert res["exists"] is False and not Path(res["path"]).exists(), "memory_get must not write"


def test_memory_get_offline_is_a_quiet_no_op(tools, tmp_path, monkeypatch):
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"FLhd")
    monkeypatch.setattr(project, "_fl_closed", lambda: True)
    monkeypatch.setattr(project, "get_client", lambda: pytest.fail("no bridge call offline"))
    res = tools["project_memory_get"](flp_path=str(flp))
    assert res["ok"] is True and res["auto_populated"] is False
    assert "auto_populate_note" not in res


def test_memory_get_skips_another_open_project_and_bridge_errors(tools, tmp_path, monkeypatch):
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"FLhd")
    monkeypatch.setattr(project, "_fl_closed", lambda: False)
    monkeypatch.setattr(project, "_resolve_project_path", lambda p: (str(tmp_path / "other.flp"), None))
    res = tools["project_memory_get"](flp_path=str(flp))
    assert res["auto_populated"] is False and "different project" in res["auto_populate_note"]

    def boom():
        raise RuntimeError("bridge unavailable")

    monkeypatch.setattr(project, "get_client", lambda: SimpleNamespace(call=lambda *a, **k: boom()))
    res = tools["project_memory_get"](project_name="scratch")
    assert res["ok"] is True and res["auto_populated"] is False


def test_memory_get_keeps_existing_roles_and_honours_opt_out(tools, tmp_path, monkeypatch):
    flp = tmp_path / "song.flp"
    flp.write_bytes(b"FLhd")
    monkeypatch.setattr(project, "_fl_closed", lambda: pytest.fail("must not look for FL"))
    res = tools["project_memory_get"](flp_path=str(flp), auto_populate=False)
    assert "auto_populated" not in res

    memory = project_memory.load_memory(str(flp))
    project_memory.update_roles(memory, {"0": "kick"}, kind="channel")
    project_memory.save_memory(memory, flp_path=str(flp))
    res = tools["project_memory_get"](flp_path=str(flp))
    assert "auto_populated" not in res
