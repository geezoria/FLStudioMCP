"""Regression tests for the R2 review findings in the audio, mixer and memory tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import anyio
import numpy as np
import pytest
import soundfile as sf

from fl_studio_mcp import (
    ears_pro as ep,
    job_manager,
    live_audio,
    mix_balance,
    project_memory as pm,
    session_console,
    win_process_loopback as wpl,
)
from fl_studio_mcp.tools import audio as audio_tools
from fl_studio_mcp.tools import generators as generator_tools
from fl_studio_mcp.tools import mixer as mixer_tools
from fl_studio_mcp.tools import plugins as plugin_tools
from test_ears_pro import _EQ, _LIM, _LiveEQChain
from test_fl_windows import Registrar
from test_tools_mixer_v11 import _FakeMixerBridge, _write_tone


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _TransportBridge:
    """Minimal transport/selection bridge that can fail chosen actions."""

    def __init__(self, *, playing: bool, fail: dict[str, Exception] | None = None) -> None:
        self.playing = playing
        self.position_ticks = 960
        self.loop_mode = "pattern"
        self.fail = dict(fail or {})
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, action: str, **p: Any) -> dict[str, Any]:
        self.calls.append((action, dict(p)))
        if action in self.fail:
            raise self.fail[action]
        if action == "transport.status":
            return {"is_playing": self.playing, "is_recording": False,
                    "position_ticks": self.position_ticks, "loop_mode": self.loop_mode}
        if action == "transport.start":
            self.playing = not self.playing  # FL's start toggles play/pause
            return {"ok": True}
        if action == "transport.stop":
            self.playing = False
            return {"ok": True}
        if action == "transport.setPosition":
            self.position_ticks = int(p["position"])
            return {"ok": True}
        if action == "transport.setLoopMode":
            self.loop_mode = str(p["mode"])
            return {"ok": True}
        if action == "arrangement.selectionStatus":
            return {"active": False, "can_set": True, "ticks_per_bar": 384}
        return {"ok": True}

    def actions(self) -> list[str]:
        return [a for a, _ in self.calls]


def _write_wav(path: Path, seconds: float = 0.5, amp: float = 0.3, sr: int = 44100) -> Path:
    t = np.arange(int(sr * seconds)) / sr
    sig = (amp * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    sf.write(str(path), np.column_stack([sig, sig]), sr, subtype="PCM_16")
    return path


class _FakeJobs:
    """Captures `submit` calls instead of running a thread pool."""

    def __init__(self) -> None:
        self.submitted: list[dict[str, Any]] = []

    def submit(self, kind, fn, *, label="", conflict_paths=None, progress_callback=None):
        self.submitted.append({"kind": kind, "fn": fn, "label": label,
                               "conflict_paths": conflict_paths, "progress_callback": progress_callback})
        return {"job_id": "job-1", "status": "queued", "kind": kind, "label": label}


class _FakeJob:
    def __init__(self, *, cancelled: bool = False) -> None:
        self.cancelled = cancelled
        self.progress: list[tuple[float, str]] = []

    def check_cancelled(self) -> None:
        if self.cancelled:
            raise job_manager.JobCancelledError("cancelled")

    def report_progress(self, fraction: float, message: str = "") -> None:
        self.progress.append((fraction, message))


class _ProgressCtx:
    """A ctx whose progress reports are recorded (never a live MCP request)."""

    def __init__(self) -> None:
        self.reports: list[Any] = []

    async def report_progress(self, *args: Any, **kwargs: Any) -> None:  # pragma: no cover - not awaited here
        self.reports.append((args, kwargs))


# ---------------------------------------------------------------------------
# 1. mix_balance: transport snapshot/restore, provenance, restore warnings, PCM_24
# ---------------------------------------------------------------------------


def test_snapshot_without_range_never_stops_or_toggles_a_playing_transport():
    bridge = _TransportBridge(playing=True)
    state: dict[str, Any] = {}
    mix_balance._snapshot_transport_and_section(bridge, None, None, state)
    assert state["stopped_transport"] is False and bridge.playing is True
    warnings = mix_balance._restore_transport_and_section(bridge, state)
    assert warnings == []
    # A song we never stopped is neither paused (start toggles) nor moved.
    assert "transport.start" not in bridge.actions()
    assert "transport.stop" not in bridge.actions()
    assert "transport.setPosition" not in bridge.actions()
    assert bridge.playing is True


def test_restore_rereads_status_and_skips_start_when_already_playing():
    bridge = _TransportBridge(playing=True)
    state: dict[str, Any] = {}
    mix_balance._snapshot_transport_and_section(bridge, 2.0, 4.0, state)
    assert state["stopped_transport"] is True and bridge.playing is False
    bridge.playing = True  # e.g. a capture left the song playing
    warnings = mix_balance._restore_transport_and_section(bridge, state)
    assert warnings == []
    assert bridge.playing is True  # not toggled to paused
    assert bridge.actions().count("transport.start") == 0
    assert bridge.position_ticks == 960 and bridge.loop_mode == "pattern"

    bridge2 = _TransportBridge(playing=True)
    state2: dict[str, Any] = {}
    mix_balance._snapshot_transport_and_section(bridge2, 2.0, None, state2)
    mix_balance._restore_transport_and_section(bridge2, state2)
    assert bridge2.playing is True and bridge2.actions().count("transport.start") == 1


def test_partial_snapshot_failure_is_still_restored_from_the_caller_state():
    bridge = _TransportBridge(playing=True, fail={"arrangement.setSelection": RuntimeError("busy")})
    state: dict[str, Any] = {}
    with pytest.raises(RuntimeError, match="busy"):
        mix_balance._snapshot_transport_and_section(bridge, 2.0, 4.0, state)
    # The caller-owned dict already records everything changed before the failure.
    assert state["stopped_transport"] is True and state["modified_loop_mode"] is True
    assert state["modified_selection"] is True
    bridge.fail.clear()
    mix_balance._restore_transport_and_section(bridge, state)
    assert bridge.loop_mode == "pattern" and bridge.playing is True and bridge.position_ticks == 960
    assert "arrangement.clearSelection" in bridge.actions()


def test_restore_steps_run_independently_and_report_warnings():
    bridge = _TransportBridge(playing=True)
    state: dict[str, Any] = {}
    mix_balance._snapshot_transport_and_section(bridge, 2.0, 4.0, state)
    bridge.fail = {"arrangement.clearSelection": RuntimeError("locked"),
                   "transport.setLoopMode": RuntimeError("nope")}
    warnings = mix_balance._restore_transport_and_section(bridge, state)
    assert any("clearSelection" in w for w in warnings)
    assert any("setLoopMode" in w for w in warnings)
    # Later steps still ran.
    assert bridge.position_ticks == 960 and bridge.playing is True


def test_strict_capture_requires_provenance_isolated_to_fl():
    def no_prov(seconds, output_path=None, strict_fl_only=False):
        return {"ok": True, "path": "x.wav"}

    def not_isolated(seconds, output_path=None, strict_fl_only=False):
        return {"ok": True, "path": "x.wav", "capture_provenance": {"isolated_to_fl": False}}

    def isolated(seconds, output_path=None, strict_fl_only=False):
        return {"ok": True, "path": "x.wav", "capture_provenance": {"isolated_to_fl": True}}

    with pytest.raises(RuntimeError, match="not isolated to FL Studio"):
        mix_balance._invoke_capture(no_prov, 1.0, strict_fl_only=True)
    with pytest.raises(RuntimeError, match="not isolated to FL Studio"):
        mix_balance._invoke_capture(not_isolated, 1.0, strict_fl_only=True)
    assert mix_balance._invoke_capture(isolated, 1.0, strict_fl_only=True)["path"] == "x.wav"
    assert mix_balance._invoke_capture(no_prov, 1.0, strict_fl_only=False)["path"] == "x.wav"


def test_solo_mute_restore_checks_batch_items_and_always_reapplies_states():
    class Bridge:
        def __init__(self):
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def call(self, action, **p):
            self.calls.append((action, p))
            return {"ok": True}

        def call_batch(self, edits):
            self.calls.extend(edits)
            return [{"ok": a != "mixer.mute" or p["track"] != 2, "error": "track locked"} for a, p in edits]

    bridge = Bridge()
    orig = {1: (False, True), 2: (True, False), 3: (False, False)}
    warnings = mix_balance._restore_mixer_solo_mute(bridge, orig, None)
    assert ("mixer.solo", {"track": 1, "solo": True}) in bridge.calls
    assert ("mixer.mute", {"track": 3, "muted": False}) in bridge.calls
    assert len(warnings) == 1 and "track locked" in warnings[0]


def test_balance_mix_live_sets_last_soloed_before_solo_and_reports_restore_warnings(tmp_path):
    tracks = [
        {"index": 0, "name": "Master", "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False},
        {"index": 2, "name": "Pad", "is_muted": True, "is_solo": False},
    ]

    class FailingSolo(_FakeMixerBridge):
        def call(self, action, **p):
            if action == "mixer.solo" and p.get("solo"):
                super().call(action, **p)  # FL applied it ...
                raise RuntimeError("solo raised after applying")  # ... then the call failed
            return super().call(action, **p)

    bridge = FailingSolo(tracks)

    def capture(seconds, output_path=None, strict_fl_only=True):
        return {"ok": True, "path": str(_write_wav(tmp_path / "c.wav")),
                "capture_provenance": {"isolated_to_fl": True}}

    with pytest.raises(RuntimeError, match="solo raised"):
        mix_balance.balance_mix_live(bridge, capture, tracks=[1], seconds=0.5)
    # The temporary solo was undone and the original mute came back.
    assert bridge.tracks[1]["is_solo"] is False
    assert bridge.tracks[2]["is_muted"] is True


def test_bounced_stems_are_normalized_as_pcm_24(tmp_path):
    wav = tmp_path / "stem.wav"
    sf.write(str(wav), np.full((4410, 2), 0.1, dtype=np.float32), 44100, subtype="FLOAT")
    mix_balance._normalize_wav_peak(wav, -1.0)
    assert sf.info(str(wav)).subtype == "PCM_24"


# ---------------------------------------------------------------------------
# 2. live_audio: an explicit wasapi_process PID must really be FL Studio
# ---------------------------------------------------------------------------


def _fake_process_loopback(monkeypatch, image: str | None):
    monkeypatch.setattr(live_audio.sys, "platform", "win32")
    monkeypatch.setattr(wpl, "process_loopback_available", lambda: True)
    monkeypatch.setattr(wpl, "_toolhelp_processes",
                        lambda: [(1, 0, "System"), *([(777, 1, image)] if image else [])])
    monkeypatch.setattr(wpl, "_tasklist_processes", lambda: [])
    calls: list[int | None] = []

    def capture(seconds, output_path, *, pid=None, sample_rate=48000):
        calls.append(pid)
        Path(output_path).write_bytes(b"process")
        return {"ok": True, "backend": "wasapi_process_loopback", "path": str(output_path),
                "isolated_pid": pid, "silent_capture": False}

    monkeypatch.setattr(wpl, "capture_windows_process_loopback", capture)
    return calls


def test_explicit_non_fl_pid_is_not_isolated_to_fl(tmp_path, monkeypatch):
    calls = _fake_process_loopback(monkeypatch, "chrome.exe")
    out = live_audio.capture_live(1.0, output_path=tmp_path / "a.wav", backend="wasapi_process", device=777)
    prov = out["capture_provenance"]
    assert calls == [777]
    assert prov["isolated_to_fl"] is False and prov["fl_pid"] is None
    assert out["isolated_process_image"] == "chrome.exe"


def test_explicit_non_fl_pid_is_refused_under_strict(tmp_path, monkeypatch):
    calls = _fake_process_loopback(monkeypatch, "chrome.exe")
    with pytest.raises(RuntimeError, match="not FL Studio"):
        live_audio.capture_live(1.0, output_path=tmp_path / "b.wav", backend="wasapi_process",
                                device=777, strict_fl_only=True)
    assert calls == []  # refused before capturing anything

    calls_unknown = _fake_process_loopback(monkeypatch, None)
    with pytest.raises(RuntimeError, match="unknown"):
        live_audio.capture_live(1.0, output_path=tmp_path / "c.wav", backend="wasapi_process",
                                device=777, strict_fl_only=True)
    assert calls_unknown == []


def test_explicit_fl_pid_is_isolated_to_fl(tmp_path, monkeypatch):
    _fake_process_loopback(monkeypatch, "FL64.exe")
    out = live_audio.capture_live(1.0, output_path=tmp_path / "d.wav", backend="wasapi_process",
                                  device=777, strict_fl_only=True)
    assert out["capture_provenance"]["isolated_to_fl"] is True
    assert out["capture_provenance"]["fl_pid"] == 777


# ---------------------------------------------------------------------------
# 3. ears_pro: a failed rollback is surfaced
# ---------------------------------------------------------------------------


def _converge_fixture(tmp_path):
    from scipy import signal

    sr = 48000
    rng = np.random.default_rng(11)
    ref = rng.standard_normal((sr * 2, 2)).astype(np.float32) * 0.12
    b_hi, a_hi = signal.butter(2, 2500.0, "high", fs=sr)
    hi_part = signal.lfilter(b_hi, a_hi, ref, axis=0).astype(np.float32)

    def write_mix(name: str, boost_db: float) -> Path:
        p = tmp_path / name
        sf.write(str(p), ref + hi_part * (10 ** (boost_db / 20.0) - 1.0), sr, subtype="FLOAT")
        return p

    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), ref, sr, subtype="FLOAT")
    return ref_wav, [write_mix("s0.wav", 6.0), write_mix("s1.wav", 2.0), write_mix("s2.wav", 9.0)]


@pytest.mark.parametrize("restore", ["not_ok", "raises"])
def test_converge_eq2_master_surfaces_rollback_error(tmp_path, restore):
    ref_wav, caps = _converge_fixture(tmp_path)
    it = iter(caps)
    saved: list[str] = []
    safe_rep = {"true_peak_dbtp": -1.5, "sample_peak_dbfs": -1.7, "integrated_lufs": -12.0, "flags": []}

    def restore_fn(cp: str):
        if restore == "raises":
            raise OSError("checkpoint file locked")
        return {"ok": False, "error": "checkpoint file locked"}

    res = ep.converge_eq2_master(
        _LiveEQChain([_EQ, _LIM]),
        lambda: next(it),
        str(ref_wav),
        max_iterations=3,
        save_checkpoint_fn=saved.append,
        restore_checkpoint_fn=restore_fn,
        report_fn=lambda p, t: safe_rep,
    )
    assert res["ok"] is False
    assert res["rolled_back"] is False
    assert "checkpoint file locked" in res["rollback_error"]


# ---------------------------------------------------------------------------
# 4. project_memory: idempotent journal learning, exclusive lists, retries
# ---------------------------------------------------------------------------


def test_learn_from_journal_is_idempotent_and_relearns_later_rollbacks(tmp_path):
    profile_file = tmp_path / "profile.json"
    entries = [
        {"id": "a1", "timestamp": "t1", "tool": "mixer_apply_chain", "args": {"chain": "vocal_clean"},
         "ok": True, "rolled_back": False, "strategy": "checkpoint"},
        {"id": "a2", "timestamp": "t2", "tool": "mixer_apply_intent", "args": {"intent": "de_ess"},
         "ok": True, "rolled_back": False, "strategy": "inverse"},
        {"tool": "mixer_apply_intent", "args": {"intent": "high_pass"}, "ok": True, "rolled_back": False},
    ]
    first = pm.learn_from_journal(entries, path=profile_file)
    assert first["journal_stats"]["kept_count"] == 3
    assert "processed_entries" not in first["journal_stats"]
    assert first["journal_stats"]["processed_entries_count"] == 3

    again = pm.learn_from_journal(entries, path=profile_file)
    assert again["journal_stats"]["kept_count"] == 3
    assert again["learned"]["already_learned_entries"] == 3 and again["learned"]["kept_entries"] == 0

    # The same entry, rolled back since: counted once as a rollback, no longer as kept.
    entries[1] = {**entries[1], "rolled_back": True}
    later = pm.learn_from_journal(entries, path=profile_file)
    assert later["journal_stats"]["kept_count"] == 2
    assert later["journal_stats"]["rolled_back_count"] == 1
    assert "de_ess" in later["avoided_intents"] and "de_ess" not in later["preferred_intents"]


def test_learn_from_journal_counts_only_mutating_entries(tmp_path):
    entries = [
        {"id": "n1", "tool": "mixer_apply_intent", "args": {"intent": "x"}, "ok": True, "strategy": "noop"},
        {"id": "n2", "tool": "mixer_apply_intent", "args": {"intent": "y"}, "ok": True, "strategy": "read_only"},
        {"id": "n3", "tool": "mixer_apply_intent", "args": {"intent": "z"}, "ok": False},
        {"id": "m1", "tool": "mixer_apply_intent", "args": {"intent": "w"}, "ok": True, "strategy": "manual"},
    ]
    res = pm.learn_from_journal(entries, path=tmp_path / "p.json")
    assert res["journal_stats"]["kept_count"] == 1
    assert res["preferred_intents"] == ["w"]


def test_learn_from_journal_matches_vocal_chain_style_or_preset(tmp_path):
    entries = [
        {"id": "v1", "tool": "mixer_vocal_chain", "args": {"track": 4, "style": "modern_pop"}, "ok": True},
        {"id": "v2", "tool": "mixer_vocal_chain", "args": {"track": 4, "preset": "rap_dry"}, "ok": True,
         "rolled_back": True},
    ]
    res = pm.learn_from_journal(entries, path=tmp_path / "p.json")
    assert "vocal:modern_pop" in res["preferred_fx_chains"]
    assert "vocal:rap_dry" in res["avoided_fx_chains"]


def test_preferred_and_avoided_lists_stay_exclusive(tmp_path):
    path = tmp_path / "p.json"
    pm.learn_from_journal(
        [{"id": "k1", "tool": "mixer_apply_chain", "args": {"chain": "master_club"}, "ok": True}], path=path,
    )
    res = pm.learn_from_journal(
        [{"id": "r1", "tool": "mixer_apply_chain", "args": {"chain": "master_club"}, "ok": True,
          "rolled_back": True},
         {"id": "r2", "tool": "mixer_apply_chain", "args": {"chain": "master_club"}, "ok": True,
          "rolled_back": True}],
        path=path,
    )
    assert "master_club" in res["avoided_fx_chains"]
    assert "master_club" not in res["preferred_fx_chains"]
    assert not set(res["preferred_fx_chains"]) & set(res["avoided_fx_chains"])


def test_atomic_write_retries_permission_errors(tmp_path, monkeypatch):
    real_replace = os.replace
    attempts = {"n": 0}
    sleeps: list[float] = []

    def flaky_replace(src, dst):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise PermissionError("sharing violation")
        return real_replace(src, dst)

    monkeypatch.setattr(pm.os, "replace", flaky_replace)
    monkeypatch.setattr(pm.time, "sleep", sleeps.append)
    target = tmp_path / "profile.json"
    pm._atomic_write_text(target, "{}")
    assert target.read_text(encoding="utf-8") == "{}"
    assert attempts["n"] == 3 and len(sleeps) == 2
    assert all(0.02 <= s <= 0.1 for s in sleeps)

    monkeypatch.setattr(pm.os, "replace", lambda s, d: (_ for _ in ()).throw(PermissionError("held")))
    with pytest.raises(PermissionError):
        pm._atomic_write_text(tmp_path / "other.json", "{}")
    assert not list(tmp_path.glob(".other.json.*.tmp"))


def test_profile_updates_are_serialized_by_a_module_lock():
    assert hasattr(pm._PROFILE_LOCK, "acquire") and hasattr(pm._PROFILE_LOCK, "release")


# ---------------------------------------------------------------------------
# 5. tools/mixer.py
# ---------------------------------------------------------------------------


def test_restore_solo_mute_reports_failed_steps_and_keeps_going():
    class Client:
        def __init__(self):
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def call(self, action, **p):
            self.calls.append((action, p))
            raise RuntimeError("unsolo failed")

        def call_batch(self, edits):
            self.calls.extend(edits)
            return [{"ok": p.get("track") != 3, "error": "locked"} for _a, p in edits]

    client = Client()
    warnings = mixer_tools._restore_solo_mute(client, {2: (False, True), 3: (True, False)}, 5)
    assert any("unsolo failed" in w for w in warnings)
    assert any("locked" in w for w in warnings)
    assert ("mixer.solo", {"track": 2, "solo": True}) in client.calls  # still reapplied


def test_confirm_destructive_action_refuses_on_the_event_loop_thread():
    async def on_loop():
        return mixer_tools._confirm_destructive_action(None, message="Delete?", summary={"n": 1})

    res = anyio.run(on_loop)
    assert res["approved"] is False and res["mode"] == "unavailable_on_event_loop"


def test_vocal_balance_pass_two_restores_original_solos(tmp_path, monkeypatch):
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)
    beat_wav = _write_tone(tmp_path / "beat.wav", 120.0, amp=0.25, seconds=1.2, extra_freq_hz=2400.0, extra_amp=0.22)
    vox_wav = _write_tone(tmp_path / "vox.wav", 300.0, amp=0.05, seconds=1.2, extra_freq_hz=2400.0, extra_amp=0.06)
    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 1, "name": "Kick", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 2, "name": "Synth", "volume_db": 0.0, "is_muted": False, "is_solo": True},
        {"index": 3, "name": "Lead Vox", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 4, "name": "Muted Reference", "volume_db": 0.0, "is_muted": True, "is_solo": False},
    ]
    bridge = _FakeMixerBridge(tracks)
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
    beat_pass_state: dict[str, Any] = {}

    def fake_capture(seconds, output_path=None, strict_fl_only=False, **_kw):
        if bridge.active_solo == 3:
            src = vox_wav
        else:
            src = beat_wav
            beat_pass_state.update({
                "synth_solo": bridge.tracks[2]["is_solo"],
                "vox_muted": bridge.tracks[3]["is_muted"],
            })
        dest = tmp_path / f"cap_{bridge.active_solo}.wav"
        dest.write_bytes(src.read_bytes())
        return {"ok": True, "path": str(dest), "silent_capture": False, "temporary": True,
                "capture_provenance": {"isolated_to_fl": True, "fl_pid": 1}}

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)
    reg = Registrar()
    mixer_tools.register(reg)
    out = reg.tools["mixer_vocal_balance"](vocal_track=3, seconds=1.0)
    assert out["mode"] == "live_capture"
    assert beat_pass_state == {"synth_solo": True, "vox_muted": True}
    # Original state is back afterwards: Synth soloed, Muted Reference muted, vocal audible.
    assert bridge.tracks[2]["is_solo"] is True
    assert bridge.tracks[4]["is_muted"] is True and bridge.tracks[3]["is_muted"] is False
    assert "restore_warnings" not in out


def test_vocal_chain_fuzzy_params_prefer_exact_and_skip_ambiguous(tmp_path, monkeypatch):
    from fl_studio_mcp import plugin_database

    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)

    def fake_resolve(name: str, kind: str = "effect"):
        p = tmp_path / f"{name}.fst"
        p.write_bytes(b"fst")
        return type("R", (), {"name": name, "path": p})()

    monkeypatch.setattr(plugin_database, "resolve", fake_resolve)
    monkeypatch.setattr(mixer_tools.mix_session, "save", lambda name, **kw: {"ok": True})

    class AmbiguousPitcher(_FakeMixerBridge):
        # Every needle hits two parameters, none named exactly like the needle.
        PLUGIN_PARAMS = {**_FakeMixerBridge.PLUGIN_PARAMS,
                         _FakeMixerBridge.PITCHER: ["Speed A", "Speed B", "Key A", "Key B", "Scale A",
                                                    "Scale B", "Mix A", "Mix B", "Formant A", "Formant B"]}

        def call(self, action, **p):
            if action == "plugins.findParam":
                tr, sl = int(p["index"]), int(p["slot"])
                if self.fx_slots[tr][sl]["name"] == self.PITCHER:
                    names = self.PLUGIN_PARAMS[self.PITCHER]
                    return {"matches": [{"idx": i, "name": n, "value": 0.5} for i, n in enumerate(names)][:2]}
            return super().call(action, **p)

    tracks = [
        {"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False},
        {"index": 4, "name": "Lead Vox", "volume_db": 0.0, "is_muted": False, "is_solo": False},
    ]
    bridge = AmbiguousPitcher(tracks)
    monkeypatch.setattr(mixer_tools, "get_client", lambda: bridge)
    vox = _write_tone(tmp_path / "vox.wav", 300.0, amp=0.2, seconds=1.0, extra_freq_hz=7200.0, extra_amp=0.1)

    reg = Registrar()
    mixer_tools.register(reg)
    out = reg.tools["mixer_vocal_chain"](track=4, style="modern_pop", key="F#", scale="minor",
                                         audio_path=str(vox), auto_load=True, dry_run=False)
    stages = {s["role"]: s for s in out["applied_stages"]}
    pitch = stages["pitch_correction"]
    assert pitch["ok"] is False  # nothing matched unambiguously, so the stage did not apply
    assert not any(p.get("matched") for p in pitch["parameters"])
    ambiguous = [p["ambiguous_matches"] for p in pitch["parameters"] if p.get("ambiguous_matches")]
    assert ambiguous and all(len(a) == len(set(a)) for a in ambiguous)
    # EQ2's exact names still resolve.
    assert stages["cleanup_eq"]["ok"] is True


# ---------------------------------------------------------------------------
# 6. tools/audio.py
# ---------------------------------------------------------------------------


def test_background_audio_jobs_get_no_request_progress_forwarder(monkeypatch):
    jobs = _FakeJobs()
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: jobs)
    ran: list[str] = []
    out = audio_tools._run_maybe_background(
        background=True, ctx=_ProgressCtx(), kind="k", label="L", start_msg="s", done_msg="d",
        work_fn=lambda check: ran.append("ran") or {"ok": True},
    )
    assert out["background"] is True and out["job_id"] == "job-1"
    assert jobs.submitted[0]["progress_callback"] is None
    assert ran == []  # queued, not run inline


def test_background_index_and_stems_honour_job_cancel(monkeypatch, tmp_path):
    from fl_studio_mcp import paths, sample_library, stem_separation

    jobs = _FakeJobs()
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: jobs)
    monkeypatch.setattr(paths, "sample_index_db_path", lambda: tmp_path / "idx.db")
    calls: list[str] = []
    monkeypatch.setattr(sample_library, "index_samples", lambda **kw: calls.append("index") or {"ok": True})
    monkeypatch.setattr(stem_separation, "separate_stems", lambda *a, **kw: calls.append("stems") or {"ok": True})

    reg = Registrar()
    audio_tools.register(reg)
    reg.tools["audio_index_samples"](folders=[str(tmp_path)], background=True)
    reg.tools["audio_separate_stems"](path=str(tmp_path / "song.wav"), background=True)
    assert [s["progress_callback"] for s in jobs.submitted] == [None, None]

    for sub in jobs.submitted:
        with pytest.raises(job_manager.JobCancelledError):
            sub["fn"](_FakeJob(cancelled=True))
    assert calls == []  # a cancelled job never starts the heavy work

    assert jobs.submitted[0]["fn"](_FakeJob())["ok"] is True
    assert jobs.submitted[1]["fn"](_FakeJob())["ok"] is True
    assert calls == ["index", "stems"]


def test_call_cancellable_passes_cancel_check_when_supported():
    seen: list[Any] = []

    def supports(x, *, cancel_check=None):
        seen.append(cancel_check)
        return {"ok": True}

    def check():
        return None

    assert audio_tools._call_cancellable(supports, check, 1)["ok"] is True
    assert seen == [check]

    state = {"n": 0}

    def cancel_after_work():
        state["n"] += 1
        if state["n"] > 1:
            raise job_manager.JobCancelledError("cancelled")

    with pytest.raises(job_manager.JobCancelledError):
        audio_tools._call_cancellable(lambda: {"ok": True}, cancel_after_work)


def test_extract_structure_records_the_session_console_energy_curve(monkeypatch):
    from fl_studio_mcp import song_arranger

    session_console.clear_telemetry()
    result = {
        "ok": True, "bpm": 120.0, "beats_per_bar": 4.0, "total_bars": 8,
        "sections": [
            {"name": "Intro", "start_bar": 1, "end_bar": 5, "bars": 4},
            {"name": "Drop", "start_bar": 5, "end_bar": 9, "bars": 4},
        ],
        "energy_curve": {
            "sections": [], "current": [], "axis_unit": "bar",
            "reference": [{"bar": float(b), "lufs": -20.0 + b} for b in range(8)] + [{"bar": 8.0, "lufs": -13.0}],
        },
    }
    monkeypatch.setattr(song_arranger, "extract_audio_structure", lambda *a, **kw: dict(result))
    reg = Registrar()
    audio_tools.register(reg)
    try:
        out = reg.tools["audio_extract_structure"](audio_path="song.wav")
        assert out["ok"] is True
        energy = session_console.latest_telemetry()["energy"]
        assert energy["axis_unit"] == "bar"
        assert [(s["name"], s["start_bar"], s["end_bar"]) for s in energy["sections"]] == [
            ("Intro", 0.0, 4.0), ("Drop", 4.0, 8.0),
        ]
        assert energy["reference"][0] == {"bar": 0.0, "lufs": -20.0}
        assert "meters" not in session_console.latest_telemetry()
    finally:
        session_console.clear_telemetry()


def test_extract_structure_ignores_console_failures(monkeypatch):
    from fl_studio_mcp import song_arranger

    monkeypatch.setattr(song_arranger, "extract_audio_structure",
                        lambda *a, **kw: {"ok": True, "bpm": 120.0, "beats_per_bar": 4.0, "sections": []})

    def boom(*a, **kw):
        raise RuntimeError("console down")

    monkeypatch.setattr(session_console, "record_sections", boom)
    reg = Registrar()
    audio_tools.register(reg)
    assert reg.tools["audio_extract_structure"](audio_path="song.wav")["ok"] is True


# ---------------------------------------------------------------------------
# 7. tools/generators.py: gen_compose_variations audition
# ---------------------------------------------------------------------------


def test_compose_variations_audition_reads_bpm_strict_capture_and_restores_state(tmp_path, monkeypatch):
    from fl_studio_mcp import variations

    class Bridge:
        def __init__(self):
            self.calls: list[tuple[str, dict[str, Any]]] = []
            self.playing = True

        def call(self, action, **p):
            self.calls.append((action, dict(p)))
            if action == "transport.status":
                return {"is_playing": self.playing, "position_ticks": 500, "loop_mode": "song", "bpm": 60.0}
            if action == "patterns.current":
                return {"index": 7, "name": "Main"}
            if action == "transport.start":
                self.playing = not self.playing
            if action == "transport.stop":
                self.playing = False
            return {"ok": True}

    bridge = Bridge()
    monkeypatch.setattr(generator_tools, "get_client", lambda: bridge)
    monkeypatch.setattr(generator_tools.time, "sleep", lambda _: None)
    captures: list[dict[str, Any]] = []

    def fake_capture(seconds, output_path=None, strict_fl_only=False, **kw):
        captures.append({"seconds": seconds, "strict": strict_fl_only})
        _write_wav(Path(output_path))
        return {"ok": True, "path": str(output_path),
                "capture_provenance": {"isolated_to_fl": True, "fl_pid": 42}}

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)

    def fake_generate(**kw):
        take = {"label": "bass_locked_v1", "seed": 100, "pattern_index": 12}
        kw["capture_fn"](take, output_dir=tmp_path)
        assert take["capture_provenance"]["fl_pid"] == 42
        stored = {k: take[k] for k in ("label", "seed", "pattern_index")}  # the store drops unknown keys
        return {"ok": True, "takes": [stored], "warnings": []}

    monkeypatch.setattr(variations, "generate_compose_variations", fake_generate)
    reg = Registrar()
    generator_tools.register(reg)
    out = reg.tools["gen_compose_variations"](
        role="bass_locked", count=2, target_channel=0, bars=1, audition=True,
        source_notes=[{"midi": 40, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 100}],
    )
    # 1 bar at 60 BPM ("bpm", not the old "tempo" key) is 4 s, not the 120 BPM fallback's 2 s.
    assert captures == [{"seconds": 4.0, "strict": True}]
    assert out["takes"][0]["capture_provenance"] == {"isolated_to_fl": True, "fl_pid": 42}
    actions = bridge.calls
    assert ("patterns.select", {"index": 12}) in actions
    assert actions.index(("patterns.select", {"index": 7})) > actions.index(("patterns.select", {"index": 12}))
    assert ("transport.setPosition", {"unit": "ticks", "position": 500}) in actions
    assert ("transport.setLoopMode", {"mode": "song"}) in actions
    assert bridge.playing is True  # was playing before, playing again after


# ---------------------------------------------------------------------------
# 8. tools/plugins.py
# ---------------------------------------------------------------------------


class _NoteClient:
    def __init__(self):
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def call(self, action, **p):
        self.calls.append((action, dict(p)))
        return {"ok": True}


def test_audition_channel_with_wav_is_strict_and_keeps_provenance(tmp_path, monkeypatch):
    seen: list[bool] = []

    def fake_capture(seconds, output_path=None, strict_fl_only=False, **kw):
        seen.append(strict_fl_only)
        _write_wav(Path(output_path))
        return {"ok": True, "path": str(output_path), "silent_capture": False,
                "capture_provenance": {"isolated_to_fl": True, "fl_pid": 9}}

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)
    client = _NoteClient()
    out = plugin_tools._audition_channel_with_wav(client, channel=0, note=60, output_path=tmp_path / "a.wav")
    assert seen == [True]
    assert out["ok"] is True and out["capture_provenance"]["fl_pid"] == 9
    assert ("channels.triggerNote", {"index": 0, "note": 60, "velocity": 0}) in client.calls


def test_audition_channel_with_wav_reports_a_strict_refusal(tmp_path, monkeypatch):
    def refuse(seconds, output_path=None, strict_fl_only=False, **kw):
        raise RuntimeError("strict_fl_only=True refused fallback to system endpoint loopback.")

    monkeypatch.setattr(live_audio, "capture_live", refuse)
    client = _NoteClient()
    out = plugin_tools._audition_channel_with_wav(client, channel=0, note=60, output_path=tmp_path / "b.wav")
    assert out["ok"] is False and out["refused"] is True and out["path"] is None
    assert ("channels.triggerNote", {"index": 0, "note": 60, "velocity": 0}) in client.calls

    def other_error(seconds, output_path=None, strict_fl_only=False, **kw):
        raise RuntimeError("device lost")

    monkeypatch.setattr(live_audio, "capture_live", other_error)
    with pytest.raises(RuntimeError, match="device lost"):
        plugin_tools._audition_channel_with_wav(client, channel=0, note=60, output_path=tmp_path / "c.wav")


def test_plugin_variations_capture_is_strict_and_keeps_provenance(tmp_path, monkeypatch):
    from fl_studio_mcp import variations

    seen: list[bool] = []

    def fake_capture(seconds, output_path=None, strict_fl_only=False, **kw):
        seen.append(strict_fl_only)
        _write_wav(Path(output_path))
        return {"ok": True, "path": str(output_path), "capture_provenance": {"isolated_to_fl": True}}

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)
    monkeypatch.setattr(plugin_tools, "get_client", lambda: _NoteClient())

    def fake_generate(**kw):
        take = {"label": "Take 1", "seed": 5, "snapshot_name": "snap_1"}
        res = kw["capture_fn"](take, output_dir=tmp_path)
        assert res["capture_provenance"] == {"isolated_to_fl": True}
        return {"ok": True, "takes": [{"label": "Take 1", "seed": 5, "snapshot_name": "snap_1"}]}

    monkeypatch.setattr(variations, "generate_plugin_variations", fake_generate)
    reg = Registrar()
    plugin_tools.register(reg)
    out = reg.tools["plugin_variations"](index=0, audition=True)
    assert seen == [True]
    assert out["takes"][0]["capture_provenance"] == {"isolated_to_fl": True}


def test_patch_mine_background_index_gets_no_request_progress_forwarder(monkeypatch, tmp_path):
    from fl_studio_mcp import patch_mine

    jobs = _FakeJobs()
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: jobs)
    monkeypatch.setattr(patch_mine, "default_db_path", lambda: tmp_path / "pm.db")
    reg = Registrar()
    plugin_tools.register(reg)
    out = reg.tools["plugin_patch_mine_index"](background=True, ctx=_ProgressCtx())
    assert out["background"] is True
    assert jobs.submitted[0]["progress_callback"] is None
