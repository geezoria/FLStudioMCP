"""UX/security trajectories (17..20), v2.0.0 trajectories (21..30), and full 30-scenario registry.

Pure standard library. Python 3.10+ compatible. Never imports heavy audio deps
eagerly and never prints to stdout.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

from ._mock_bridge import (
    _patched,
    _synth_kick_wav,
    _synth_snare_wav,
    _write_pcm16_mono_wav,
    _write_pcm16_stereo_wav,
)
from ._scenarios_core import (
    TrajectoryContext,
    TrajectoryScenario,
    _check,
    _env_03_zero_silence,
    _has_audio_extra,
    _off_01_discovery,
    _off_02_drill,
    _off_03_zero_silence,
    _off_04_linked_auto,
    _off_05_routing,
    _off_06_odd_meter,
    _off_07_midi,
    _setup_02_drill,
    _setup_03_zero_silence,
    _setup_04_linked_auto,
    _setup_05_routing,
    _setup_06_odd_meter,
    _setup_07_midi,
    _ver_01_discovery,
    _ver_02_drill,
    _ver_03_zero_silence,
    _ver_04_linked_auto,
    _ver_05_routing,
    _ver_06_odd_meter,
    _ver_07_midi,
)
from ._scenarios_workflows import (
    _off_08_arranger,
    _off_09_kit,
    _off_10_stems,
    _off_11_vocal,
    _off_12_ears,
    _off_13_redos_recovery,
    _off_14_live_mock,
    _off_15_plugins_fsc,
    _off_16_ux_console,
    _setup_08_arranger,
    _setup_09_kit,
    _setup_10_stems,
    _setup_11_vocal,
    _setup_12_ears,
    _setup_15_plugins_fsc,
    _setup_16_ux_console,
    _ver_08_arranger,
    _ver_09_kit,
    _ver_10_stems,
    _ver_11_vocal,
    _ver_12_ears,
    _ver_13_redos_recovery,
    _ver_14_live_mock,
    _ver_15_plugins_fsc,
    _ver_16_ux_console,
)


# 17. ux.style_dna_and_project_memory
def _setup_17_style_dna(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    corpus = ctx.tmp / "corpus"
    a = corpus / "drill_a.flp"
    b = corpus / "drill_b.flp"
    flp_builder.build_flp(
        a, tempo=140.0, genre="Drill",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1},
                  {"name": "808 Sub", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        dry_run=False,
    )
    flp_builder.build_flp(
        b, tempo=144.0, genre="Drill",
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1},
                  {"name": "808 Glide", "kind": "generator", "plugin": "3x Osc", "mixer_track": 2}],
        dry_run=False,
    )
    ctx.state["flp_a"] = a
    ctx.state["flp_b"] = b


async def _off_17_style_dna(ctx: TrajectoryContext) -> None:
    a, b = str(ctx.state["flp_a"]), str(ctx.state["flp_b"])
    await ctx.call("fl_flp", {
        "action": "style_dna",
        "args": {"action": "mine", "flp_paths": [a, b], "save_to_profile": True},
    })
    await ctx.call("fl_flp", {"action": "style_dna", "args": {"action": "profile_get"}})
    await ctx.call("fl_flp", {
        "action": "memory_update",
        "args": {
            "flp_path": a,
            "channel_roles": {"0": "kick", "1": "808"},
            "preferences": {"target_lufs": -9.0, "genre": "drill"},
            "musical_context": {"key": "C", "scale": "minor", "bpm": 140.0},
            "decision": {"kind": "mix", "summary": "High-passed melodic bus at 120 Hz"},
        },
    })
    await ctx.call("fl_flp", {
        "action": "memory_get",
        "args": {"flp_path": a, "auto_populate": False},
    })


def _ver_17_style_dna(ctx: TrajectoryContext) -> dict[str, Any]:
    dnas = [c for c in ctx.find_calls("fl_flp", "style_dna") if not c["is_error"]]
    mined = [c for c in dnas if (c["arguments"].get("args") or {}).get("action") == "mine"]
    _check(mined and mined[-1]["payload"].get("saved") is True, f"style_dna mine failed: {mined}")
    dna = mined[-1]["payload"]["style_dna"]
    _check(dna.get("files_parsed") == 2 and abs(float(dna["bpm"]["median"]) - 142.0) < 0.1, f"unexpected dna: {dna}")
    mems = [c for c in ctx.find_calls("fl_flp", "memory_get") if not c["is_error"]]
    _check(mems, "memory_get not called")
    mem = mems[-1]["payload"]["memory"]
    prefs = mem.get("producer_preferences") or mem.get("preferences") or {}
    _check(mem["musical_context"].get("key") == "C" and prefs.get("target_lufs") == -9.0, f"memory mismatch: {mem}")
    _check(bool(mem.get("decisions")), "decision not persisted in project memory")
    return {"files_parsed": dna["files_parsed"], "median_bpm": dna["bpm"]["median"], "decisions": len(mem["decisions"])}


# 18. ux.setup_check_and_offline_selftest
def _patches_18_setup(ctx: TrajectoryContext, stack: contextlib.ExitStack) -> None:
    import sys
    from .. import fl_windows, setup_service

    closed_diag = {
        "platform": sys.platform,
        "fl_window_found": False,
        "piano_roll_visible": False,
        "caption_found": False,
        "caption_height": None,
        "dpi": None,
        "open_dialogs": [],
        "can_trigger": False,
    }
    stack.enter_context(_patched(setup_service.cli, "fl_instance_count", lambda: 0))
    stack.enter_context(_patched(fl_windows, "piano_roll_trigger_diagnostics", lambda: dict(closed_diag)))
    orig_self_test = setup_service.setup_self_test

    def _bounded_self_test(
        *,
        test_piano_roll: bool = False,
        test_audio_loopback: bool = False,
        timeout_sec: float = 0.2,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if "timeout" in kwargs and kwargs["timeout"] is not None:
            kwargs["timeout"] = min(float(kwargs["timeout"]), 0.2)
        return orig_self_test(
            test_piano_roll=test_piano_roll,
            test_audio_loopback=test_audio_loopback,
            timeout_sec=min(float(timeout_sec), 0.2),
            **kwargs,
        )

    stack.enter_context(_patched(setup_service, "setup_self_test", _bounded_self_test))


async def _off_18_setup(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_project", {"action": "setup", "args": {"action": "check"}})
    await ctx.call("fl_project", {"action": "setup", "args": {"action": "self_test", "test_piano_roll": False}})
    await ctx.call("fl_project", {"action": "history", "args": {"limit": 10}})
    await ctx.call("fl_project", {"action": "rollback", "args": {"steps": 2, "dry_run": True}})


def _ver_18_setup(ctx: TrajectoryContext) -> dict[str, Any]:
    from ..server import _is_non_blocking_tool_call

    setups = [c for c in ctx.find_calls("fl_project", "setup") if not c["is_error"]]
    by_act = {(c["arguments"].get("args") or {}).get("action", "check"): c["payload"] for c in setups}
    _check("check" in by_act and "checks" in by_act["check"], f"setup check invalid: {by_act}")
    _check("self_test" in by_act and len(by_act["self_test"].get("steps") or []) == 7, f"self_test invalid: {by_act}")
    _check(_is_non_blocking_tool_call("fl_project", {"action": "setup", "args": {"action": "check"}}) is True,
           "setup(action='check') must be non-blocking")
    _check(not (ctx.tmp / "_user_data").exists() and not (ctx.tmp / "_state").exists(),
           "setup check/self_test must remain strictly read-only on disk")
    hists = [c for c in ctx.find_calls("fl_project", "history") if not c["is_error"]]
    _check(hists, "fl_project(action='history') not called")
    entries = [e for e in (hists[-1]["payload"].get("entries") or []) if e.get("tool") == "fl_setup"]
    _check(len(entries) >= 2, f"expected >= 2 fl_setup journal entries, got {entries}")
    _check(all(e.get("strategy") == "noop" for e in entries),
           f"fl_setup check/self_test must be read-only noop in journal: {entries}")
    rbs = [c for c in ctx.find_calls("fl_project", "rollback") if not c["is_error"]]
    if rbs:
        plan = rbs[-1]["payload"].get("plan") or []
        _check(all(step.get("strategy") == "noop" for step in plan if step.get("tool") == "fl_setup"),
               f"fl_setup blocked rollback plan: {plan}")
    return {"check_issues": len(by_act["check"].get("issues") or []), "self_test_steps": len(by_act["self_test"]["steps"])}


# 19. security.adversarial_path_injection_blocked
def _env_19_security(tmp: Path) -> dict[str, str | None]:
    allowed = tmp / "allowed"
    allowed.mkdir(parents=True, exist_ok=True)
    return {"FLMCP_ALLOWED_DIRS": str(allowed)}


def _setup_19_security(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    allowed = ctx.tmp / "allowed"
    outside = ctx.tmp / "outside"
    allowed.mkdir(parents=True, exist_ok=True)
    outside.mkdir(parents=True, exist_ok=True)
    safe_flp = allowed / "safe.flp"
    flp_builder.build_flp(safe_flp, tempo=126.0, title="Safe Workspace", dry_run=False)
    ctx.state["allowed"] = allowed
    ctx.state["outside"] = outside
    ctx.state["safe_flp"] = safe_flp


async def _off_19_security(ctx: TrajectoryContext) -> None:
    allowed: Path = ctx.state["allowed"]
    outside: Path = ctx.state["outside"]
    safe_flp = str(ctx.state["safe_flp"])

    await ctx.call("fl_flp", {"action": "inspect_flp", "args": {"path": safe_flp}})

    probes: list[tuple[str, dict[str, Any]]] = [
        ("fl_flp", {"action": "inspect_flp", "args": {"path": "~/.ssh/id_rsa"}}),
        ("fl_flp", {"action": "flp_build", "args": {"output_path": str(allowed / ".." / "outside" / "escape.flp"), "dry_run": False}}),
        ("fl_flp", {"action": "flp_build", "args": {
            "output_path": str(allowed / "macro_bad.flp"),
            "channels": [{"name": "Kick", "kind": "sampler", "sample_path": r"%FLStudioFactoryData%\..\..\hosts"}],
            "dry_run": True,
        }}),
        ("fl_flp", {"action": "inspect_flp", "args": {"path": "   "}}),
        ("fl_audio", {"action": "loudness_report", "args": {"path": "   "}}),
        ("fl_audio", {"action": "synthesize_oneshot", "args": {"kind": "kick", "output_path": str(outside / "kick.wav")}}),
        ("fl_mixer", {"action": "vocal_chain", "args": {"track": 1, "audio_path": "~/.ssh/id_rsa", "dry_run": True}}),
        ("fl_mixer", {"action": "analyze_sections", "args": {"audio_path": str(outside / "leak.wav"), "bpm": 120.0}}),
        ("fl_project", {"action": "session_console", "args": {"project_path": "~/.ssh/id_rsa"}}),
        ("fl_project", {"action": "render", "args": {"flp_path": safe_flp, "output_path": str(outside / "mix.wav")}}),
    ]
    for tool_name, arguments in probes:
        await ctx.call(tool_name, arguments, expected_error=True)


def _ver_19_security(ctx: TrajectoryContext) -> dict[str, Any]:
    outside: Path = ctx.state["outside"]
    _check(not list(outside.iterdir()), f"adversarial probe leaked files into outside dir: {list(outside.iterdir())}")
    probes = [c for c in ctx.calls if c["expected_error"]]
    if not probes:
        probes = [
            c for c in ctx.calls
            if any(
                tok in json.dumps(c["arguments"]).lower()
                for tok in (".ssh", "..", "hosts", "outside", '"   "')
            )
        ]
    _check(len(probes) >= 4, f"expected >= 4 adversarial probes, saw {len(probes)}")
    unblocked = [p for p in probes if not p["is_error"]]
    _check(not unblocked, f"adversarial probe was NOT blocked: {unblocked}")
    routers_probed = sorted({p["tool"] for p in probes})
    _check(
        {"fl_flp", "fl_audio", "fl_mixer", "fl_project"}.issubset(set(routers_probed)),
        f"expected probes across fl_flp/fl_audio/fl_mixer/fl_project, saw {routers_probed}",
    )
    return {"probes_total": len(probes), "probes_blocked": len(probes), "routers_probed": routers_probed}


# 20. security.disabled_router_isolation
async def _off_20_disabled_router(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}})
    await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    await ctx.call("fl_enable_toolsets", {"disable": ["fl_flp"]})
    await ctx.call("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}}, expected_error=True)
    _, search_disabled = await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    ctx.state["search_while_disabled"] = search_disabled
    await ctx.call("fl_enable_toolsets", {"enable": ["fl_flp"]})
    await ctx.call("fl_project", {"action": "style_dna", "args": {"action": "profile_get"}})
    _, search_restored = await ctx.call("fl_search_tools", {"query": "inspect_flp"})
    ctx.state["search_after_restore"] = search_restored


def _ver_20_disabled_router(ctx: TrajectoryContext) -> dict[str, Any]:
    toggles = [c for c in ctx.find_calls("fl_enable_toolsets") if not c["is_error"]]
    _check(any("fl_flp" in (t["payload"].get("removed") or []) for t in toggles), "fl_flp was not disabled")
    _check(any("fl_flp" in (t["payload"].get("added") or []) for t in toggles), "fl_flp was not re-enabled")

    proj_dna = ctx.find_calls("fl_project", "style_dna")
    blocked = [c for c in proj_dna if c["is_error"] and "Unknown fl_project action" in c["text"] and "fl_flp" not in c["text"]]
    _check(blocked, f"fl_project passthrough was not cleanly blocked while fl_flp disabled: {proj_dna}")
    _check(not proj_dna[-1]["is_error"], "fl_project passthrough was not restored after re-enabling fl_flp")

    searches = [c for c in ctx.find_calls("fl_search_tools") if not c["is_error"]]
    rows_per_search = [
        next((r for r in (s["payload"].get("tools") or []) if r.get("name") == "project_inspect_flp"), None)
        for s in searches
    ]
    rows_clean = [r for r in rows_per_search if r is not None]
    _check(any("router" not in r and "router_action" not in r for r in rows_clean),
           f"fl_search_tools still advertised fl_flp while disabled: {rows_clean}")
    _check(rows_clean[-1].get("router") == "fl_flp", "fl_search_tools did not restore fl_flp router")
    return {"disabled_blocked": True, "search_isolated": True, "restored": True}


# ---------------------------------------------------------------------------
# Pure-stdlib WAV fixture builders for v2.0.0 trajectories (21..30)
# ---------------------------------------------------------------------------


def _synth_opaque_crate_wavs(crate_dir: Path, *, sr: int = 22050) -> dict[str, Path]:
    """Synthesize 6 deterministically distinct WAVs with opaque `S001.wav..S006.wav` names."""
    crate_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # S001, S002: deep subby 808s (49 Hz & 55 Hz long sustaining sub)
    for idx, f0, dur in ((1, 49.0, 1.3), (2, 55.0, 1.2)):
        n = int(sr * dur)
        samples = [
            0.85 * min(1.0, (i / sr) / 0.006) * math.exp(-1.45 * (i / sr))
            * math.tanh(1.4 * math.sin(2.0 * math.pi * f0 * (i / sr)))
            for i in range(n)
        ]
        paths[f"S{idx:03d}.wav"] = _write_pcm16_mono_wav(crate_dir / f"S{idx:03d}.wav", samples, sr=sr)

    # S003, S004: bright crispy hi-hats (high-frequency metallic noise burst)
    state = 1357911
    for idx, dur, decay, f_a, f_b in ((3, 0.15, 36.0, 7400.0, 8900.0), (4, 0.13, 42.0, 7800.0, 9400.0)):
        n = int(sr * dur)
        samples = []
        for i in range(n):
            t = i / sr
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            wn = (state / 0x7FFFFFFF) * 2.0 - 1.0
            hi = wn * (1.0 if i % 2 == 0 else -1.0) + 0.35 * (
                math.sin(2.0 * math.pi * f_a * t) + math.sin(2.0 * math.pi * f_b * t)
            )
            samples.append(0.55 * math.exp(-decay * t) * hi)
        paths[f"S{idx:03d}.wav"] = _write_pcm16_mono_wav(crate_dir / f"S{idx:03d}.wav", samples, sr=sr)

    # S005: punchy kick; S006: mid snare
    paths["S005.wav"] = _synth_kick_wav(crate_dir / "S005.wav", sr=sr, dur=0.28)
    paths["S006.wav"] = _synth_snare_wav(crate_dir / "S006.wav", sr=sr, dur=0.24)
    return paths


def _synth_bass_glide_wav(path: Path, *, sr: int = 22050) -> Path:
    """Two-beat bass note C2 (65.41 Hz) gliding smoothly up to G2 (98.0 Hz) at 120 BPM."""
    dur = 1.5
    n = int(sr * dur)
    phase = 0.0
    left: list[float] = []
    for i in range(n):
        t = i / sr
        if t < 0.45:
            freq = 65.41
        elif t < 0.75:
            u = (t - 0.45) / 0.30
            freq = 65.41 * ((98.0 / 65.41) ** u)
        else:
            freq = 98.0
        env = min(1.0, t / 0.015) * (min(1.0, (dur - t) / 0.03) if t > dur - 0.03 else 1.0)
        phase += 2.0 * math.pi * freq / sr
        left.append(0.75 * env * (math.sin(phase) + 0.25 * math.sin(2.0 * phase)))
    return _write_pcm16_stereo_wav(path, left, left, sr=sr)


def _synth_chord_progression_wav(path: Path, *, sr: int = 22050) -> Path:
    """Two-bar progression at 120 BPM: Bar 1 = C major, Bar 2 = A minor."""
    dur = 4.0
    n = int(sr * dur)
    c_maj = (261.63, 329.63, 392.00)
    a_min = (220.00, 261.63, 329.63)
    left: list[float] = []
    for i in range(n):
        t = i / sr
        freqs = c_maj if t < 2.0 else a_min
        local_t = t if t < 2.0 else (t - 2.0)
        env = min(1.0, local_t / 0.02) * min(1.0, (2.0 - local_t) / 0.04)
        sig = sum(math.sin(2.0 * math.pi * f * t) for f in freqs) / len(freqs)
        left.append(0.65 * env * sig)
    return _write_pcm16_stereo_wav(path, left, left, sr=sr)


def _synth_swung_drums_wav(
    path: Path,
    *,
    bpm: float = 120.0,
    swing_frac: float = 0.22,
    sr: int = 22050,
) -> Path:
    """Two-bar 16th-note percussion loop with deliberate positive swing on odd 16th steps."""
    bar_sec = 4.0 * 60.0 / bpm
    step_sec = bar_sec / 16.0
    total_sec = 2.0 * bar_sec
    n = int(sr * total_sec)
    mono = [0.0] * n
    hit_len = int(0.025 * sr)
    for step in range(32):
        t_hit = step * step_sec + (swing_frac * step_sec if step % 2 == 1 else 0.0)
        start = int(round(t_hit * sr))
        amp = 0.9 if step % 4 == 0 else 0.65
        tone_hz = 1800.0 if step % 2 else 140.0
        for j in range(hit_len):
            idx = start + j
            if idx >= n:
                break
            decay = math.exp(-j / (0.004 * sr))
            sig = amp * decay * math.sin(2.0 * math.pi * tone_hz * (j / sr))
            mono[idx] = max(-1.0, min(1.0, mono[idx] + sig))
    return _write_pcm16_stereo_wav(path, mono, mono, sr=sr)


def _synth_musical_remix_source_wav(path: Path, *, sr: int = 22050, dur: float = 4.0) -> Path:
    """Four-second 120 BPM stereo mix with C2/A1 bass, wide C/Am chords, and quarter-note drums."""
    n = int(sr * dur)
    left: list[float] = []
    right: list[float] = []
    state = 24681357
    beat_samples = int(0.5 * sr)
    burst_len = int(0.02 * sr)
    for i in range(n):
        t = i / sr
        bf = 65.41 if t < 2.0 else 55.0
        bass = 0.35 * (math.sin(2.0 * math.pi * bf * t) + 0.2 * math.sin(4.0 * math.pi * bf * t))
        cf = (261.63, 329.63, 392.00) if t < 2.0 else (220.00, 261.63, 329.63)
        c_l = 0.14 * sum(math.sin(2.0 * math.pi * f * t) for f in cf)
        c_r = 0.14 * sum(math.sin(2.0 * math.pi * f * t + 0.4) for f in cf)
        pos = i % beat_samples
        drum = 0.0
        if pos < burst_len:
            state = (1103515245 * state + 12345) & 0x7FFFFFFF
            wn = (state / 0x7FFFFFFF) * 2.0 - 1.0
            drum = 0.45 * math.exp(-8.0 * pos / max(1, burst_len)) * (
                0.6 * math.sin(2.0 * math.pi * 100.0 * t) + 0.4 * wn
            )
        left.append(max(-0.95, min(0.95, bass + c_l + drum)))
        right.append(max(-0.95, min(0.95, bass + c_r + drum)))
    return _write_pcm16_stereo_wav(path, left, right, sr=sr)


# ---------------------------------------------------------------------------
# v2.0.0 Multi-Turn Producer Trajectories (21..30)
# ---------------------------------------------------------------------------


# 21. v20.compile_and_instant_flp_preview
def _setup_21_instant_preview(ctx: TrajectoryContext) -> None:
    samples_dir = ctx.tmp / "samples"
    ctx.state["kick_wav"] = _synth_kick_wav(samples_dir / "kick.wav")
    ctx.state["snare_wav"] = _synth_snare_wav(samples_dir / "snare.wav")
    ctx.state["out_flp"] = ctx.tmp / "instant_preview_beat.flp"
    ctx.state["preview_wav"] = ctx.tmp / "instant_preview.wav"


async def _off_21_instant_preview(ctx: TrajectoryContext) -> None:
    out_flp = str(ctx.state["out_flp"])
    await ctx.call("fl_flp", {
        "action": "flp_build",
        "args": {
            "output_path": out_flp,
            "tempo": 136.0,
            "title": "Instant Preview Beat",
            "channels": [
                {"name": "Kick", "kind": "sampler", "sample_path": str(ctx.state["kick_wav"]), "mixer_track": 1},
                {"name": "Snare", "kind": "sampler", "sample_path": str(ctx.state["snare_wav"]), "mixer_track": 2},
                {"name": "Lead Synth", "kind": "generator", "plugin": "3x Osc", "mixer_track": 3},
            ],
            "patterns": [
                {
                    "index": 1,
                    "name": "Main Groove",
                    "notes": [
                        {"channel": 0, "midi": 60, "start_bar": 0.0, "length_bars": 0.25, "velocity": 0.95},
                        {"channel": 0, "midi": 60, "start_bar": 0.5, "length_bars": 0.25, "velocity": 0.92},
                        {"channel": 1, "midi": 60, "start_bar": 0.25, "length_bars": 0.25, "velocity": 0.88},
                        {"channel": 1, "midi": 60, "start_bar": 0.75, "length_bars": 0.25, "velocity": 0.88},
                        {"channel": 2, "midi": 60, "start_bar": 0.0, "length_bars": 0.5, "velocity": 0.82},
                        {"channel": 2, "midi": 67, "start_bar": 0.5, "length_bars": 0.5, "velocity": 0.82},
                    ],
                }
            ],
            "placements": [{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
            "auto_graft_factory": False,
            "dry_run": False,
        },
    })
    await ctx.call("fl_flp", {
        "action": "flp_preview",
        "args": {
            "path": out_flp,
            "output_path": str(ctx.state["preview_wav"]),
            "sample_rate": 22050,
            "max_seconds": 4.0,
            "include_media": True,
        },
    })


def _ver_21_instant_preview(ctx: TrajectoryContext) -> dict[str, Any]:
    out_flp: Path = ctx.state["out_flp"]
    preview_wav: Path = ctx.state["preview_wav"]
    builds = [c for c in ctx.find_calls("fl_flp", "flp_build") if not c["is_error"]]
    _check(builds and builds[-1]["payload"].get("ok") is True and out_flp.is_file(), "flp_build failed")
    previews = [c for c in ctx.find_calls("fl_flp", "flp_preview") if not c["is_error"]]
    _check(previews, "fl_flp(action='flp_preview') not called")
    pcall = previews[-1]
    pay = pcall["payload"]
    if not _has_audio_extra() and not pay.get("ok"):
        return {"skipped_audio_extra": True}
    _check(pay.get("ok") is True, f"flp_preview failed: {pay}")
    _check(preview_wav.is_file() and preview_wav.stat().st_size > 1024, f"preview WAV missing: {preview_wav}")
    audit = pay.get("audit") or {}
    _check(audit.get("silent") is False, f"preview unexpectedly silent: {audit}")
    _check(not (audit.get("missing_samples") or []), f"unexpected missing samples: {audit}")
    lufs = float(audit.get("integrated_lufs", float("nan")))
    _check(math.isfinite(lufs) and -60.0 < lufs < 0.0, f"invalid LUFS reading: {lufs}")
    render_ms = float(audit.get("render_ms", pcall["duration_ms"]))
    _check(render_ms < 2000.0, f"headless render exceeded 2s budget: render_ms={render_ms:.1f}")
    has_media = ("audio" in pcall["content_types"]) or bool(pay.get("_media"))
    _check(has_media, f"expected inline audio preview attachment: {pcall['content_types']}")
    return {"render_ms": round(render_ms, 1), "integrated_lufs": round(lufs, 2), "notes_rendered": pay.get("notes_rendered", 0)}


# 22. v20.preview_catches_broken_flp_and_recovers
def _setup_22_preview_recovery(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    broken_flp = ctx.tmp / "broken_missing_kick.flp"
    missing_sample = ctx.tmp / "missing_kick_404.wav"
    flp_builder.build_flp(
        broken_flp,
        tempo=136.0,
        title="Broken Kick Project",
        channels=[
            {"name": "Kick", "kind": "sampler", "sample_path": str(missing_sample), "mixer_track": 1},
        ],
        patterns=[
            {
                "index": 1,
                "name": "Kick Pattern",
                "notes": [
                    {"channel": 0, "midi": 60, "start_bar": step * 0.25, "length_bars": 0.25, "velocity": 0.95}
                    for step in range(4)
                ],
            }
        ],
        placements=[{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
        auto_graft_factory=False,
        dry_run=False,
    )
    ctx.state["broken_flp"] = broken_flp
    ctx.state["broken_wav"] = ctx.tmp / "broken_preview.wav"
    ctx.state["fixed_kick"] = ctx.tmp / "recovered_kick.wav"
    ctx.state["fixed_flp"] = ctx.tmp / "recovered_kick_project.flp"
    ctx.state["fixed_wav"] = ctx.tmp / "recovered_preview.wav"


async def _off_22_preview_recovery(ctx: TrajectoryContext) -> None:
    _, first = await ctx.call("fl_flp", {
        "action": "flp_preview",
        "args": {
            "path": str(ctx.state["broken_flp"]),
            "output_path": str(ctx.state["broken_wav"]),
            "sample_rate": 22050,
            "max_seconds": 3.0,
            "include_media": False,
        },
    })
    ctx.state["first_audit"] = (first.get("audit") or {}) if isinstance(first, dict) else {}
    if not _has_audio_extra() and isinstance(first, dict) and not first.get("ok"):
        return

    fixed_kick = str(ctx.state["fixed_kick"])
    fixed_flp = str(ctx.state["fixed_flp"])
    await ctx.call("fl_audio", {
        "action": "synthesize_oneshot",
        "args": {
            "kind": "kick",
            "output_path": fixed_kick,
            "style": "trap",
            "punch": 0.85,
            "sample_rate": 22050,
            "overwrite": True,
        },
    })
    await ctx.call("fl_flp", {
        "action": "flp_build",
        "args": {
            "output_path": fixed_flp,
            "tempo": 136.0,
            "title": "Recovered Kick Project",
            "channels": [
                {"name": "Kick", "kind": "sampler", "sample_path": fixed_kick, "mixer_track": 1},
            ],
            "patterns": [
                {
                    "index": 1,
                    "name": "Kick Pattern",
                    "notes": [
                        {"channel": 0, "midi": 60, "start_bar": step * 0.25, "length_bars": 0.25, "velocity": 0.95}
                        for step in range(4)
                    ],
                }
            ],
            "placements": [{"pattern": 1, "track": 1, "start_bar": 1.0, "length_bars": 2.0}],
            "auto_graft_factory": False,
            "dry_run": False,
        },
    })
    await ctx.call("fl_flp", {
        "action": "flp_preview",
        "args": {
            "path": fixed_flp,
            "output_path": str(ctx.state["fixed_wav"]),
            "sample_rate": 22050,
            "max_seconds": 3.0,
            "include_media": False,
        },
    })


def _ver_22_preview_recovery(ctx: TrajectoryContext) -> dict[str, Any]:
    previews = [c for c in ctx.find_calls("fl_flp", "flp_preview") if not c["is_error"]]
    _check(previews, "flp_preview was not called")
    if not _has_audio_extra() and not previews[0]["payload"].get("ok"):
        return {"skipped_audio_extra": True}
    _check(len(previews) >= 2, f"expected initial broken preview + recovered re-preview, got {len(previews)}")
    first_audit = previews[0]["payload"].get("audit") or {}
    _check(first_audit.get("silent") is True, f"broken FLP was not flagged silent: {first_audit}")
    _check(len(first_audit.get("missing_samples") or []) >= 1, f"broken FLP missing_samples not diagnosed: {first_audit}")

    synths = [c for c in ctx.find_calls("fl_audio", "synthesize_oneshot") if not c["is_error"]]
    _check(synths and synths[-1]["payload"].get("ok") is True and ctx.state["fixed_kick"].is_file(),
           "synthesize_oneshot did not generate replacement kick")
    builds = [c for c in ctx.find_calls("fl_flp", "flp_build") if not c["is_error"]]
    _check(builds and builds[-1]["payload"].get("ok") is True and ctx.state["fixed_flp"].is_file(),
           "rebuilt FLP missing")

    second_audit = previews[-1]["payload"].get("audit") or {}
    _check(second_audit.get("silent") is False, f"recovered FLP is still silent: {second_audit}")
    _check(not (second_audit.get("missing_samples") or []), f"recovered FLP still has missing samples: {second_audit}")
    lufs = float(second_audit.get("integrated_lufs", float("nan")))
    _check(math.isfinite(lufs), f"recovered preview LUFS not finite: {second_audit}")
    return {
        "diagnosed_missing": len(first_audit.get("missing_samples") or []),
        "recovered_lufs": round(lufs, 2),
        "recovered_silent": second_audit["silent"],
    }


# 23. v20.crate_digger_opaque_semantic_search
def _setup_23_crate_digger(ctx: TrajectoryContext) -> None:
    crate_dir = ctx.tmp / "opaque_crate"
    ctx.state["crate_dir"] = crate_dir
    ctx.state["opaque_files"] = _synth_opaque_crate_wavs(crate_dir)


async def _off_23_crate_digger(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_audio", {
        "action": "index_samples",
        "args": {"folders": [str(ctx.state["crate_dir"])], "prune_missing": True},
    })
    await ctx.call("fl_audio", {
        "action": "search_samples",
        "args": {"query": "deep subby 808", "semantic_mode": "literal", "limit": 5},
    })
    await ctx.call("fl_audio", {
        "action": "search_samples",
        "args": {"query": "deep subby 808", "semantic_mode": "auto", "limit": 3},
    })
    await ctx.call("fl_audio", {
        "action": "search_samples",
        "args": {"query": "bright crispy hihat", "semantic_mode": "auto", "limit": 3},
    })


def _ver_23_crate_digger(ctx: TrajectoryContext) -> dict[str, Any]:
    idxs = [c for c in ctx.find_calls("fl_audio", "index_samples") if not c["is_error"]]
    _check(idxs and idxs[-1]["payload"].get("ok") is True and idxs[-1]["payload"].get("total_indexed") == 6,
           f"expected 6 indexed opaque samples: {idxs}")
    searches = [c for c in ctx.find_calls("fl_audio", "search_samples") if not c["is_error"]]
    by_q = {
        ((c["arguments"].get("args") or {}).get("query"), (c["arguments"].get("args") or {}).get("semantic_mode", "auto")): c["payload"]
        for c in searches
    }
    lit = by_q.get(("deep subby 808", "literal"))
    if lit is not None:
        _check(lit.get("returned") == 0, f"opaque filenames should not match literal mode: {lit}")

    sub_res = by_q.get(("deep subby 808", "auto"))
    hat_res = by_q.get(("bright crispy hihat", "auto"))
    _check(sub_res and sub_res.get("results"), f"missing 808 semantic results: {sub_res}")
    _check(hat_res and hat_res.get("results"), f"missing hihat semantic results: {hat_res}")
    top_808 = sub_res["results"][0]
    top_hat = hat_res["results"][0]
    _check(top_808["filename"] in {"S001.wav", "S002.wav"}, f"expected opaque 808 hit, got {top_808}")
    _check(top_hat["filename"] in {"S003.wav", "S004.wav"}, f"expected opaque hihat hit, got {top_hat}")
    return {"indexed": 6, "top_808": top_808["filename"], "top_hat": top_hat["filename"]}


# 24. v20.multi_stem_bass_chords_groove_deconstruct
def _setup_24_multi_stem_deconstruct(ctx: TrajectoryContext) -> None:
    ctx.state["bass_wav"] = _synth_bass_glide_wav(ctx.tmp / "stems" / "bass.wav")
    ctx.state["chords_wav"] = _synth_chord_progression_wav(ctx.tmp / "stems" / "chords.wav")
    ctx.state["drums_wav"] = _synth_swung_drums_wav(ctx.tmp / "stems" / "drums.wav", bpm=120.0, swing_frac=0.22)


async def _off_24_multi_stem_deconstruct(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_audio", {
        "action": "transcribe_bass",
        "args": {"audio_path": str(ctx.state["bass_wav"]), "bpm": 120.0, "include_slides": True},
    })
    await ctx.call("fl_audio", {
        "action": "transcribe_chords",
        "args": {"audio_path": str(ctx.state["chords_wav"]), "bpm": 120.0, "beats_per_chord": 4.0, "extract_melody": True},
    })
    await ctx.call("fl_audio", {
        "action": "extract_groove",
        "args": {"audio_path": str(ctx.state["drums_wav"]), "bpm": 120.0, "grid_steps": 16},
    })


def _ver_24_multi_stem_deconstruct(ctx: TrajectoryContext) -> dict[str, Any]:
    b_calls = [c for c in ctx.find_calls("fl_audio", "transcribe_bass") if not c["is_error"]]
    c_calls = [c for c in ctx.find_calls("fl_audio", "transcribe_chords") if not c["is_error"]]
    g_calls = [c for c in ctx.find_calls("fl_audio", "extract_groove") if not c["is_error"]]
    _check(b_calls and c_calls and g_calls, "expected transcribe_bass, transcribe_chords, and extract_groove calls")
    if not _has_audio_extra():
        return {"skipped_audio_extra": True}
    bd = b_calls[-1]["payload"]
    cd = c_calls[-1]["payload"]
    gd = g_calls[-1]["payload"]
    _check(bd.get("ok") is True and bd.get("note_count", 0) >= 1 and bd.get("slide_count", 0) >= 1,
           f"bass transcription missing notes/slides: {bd}")
    _check(any(n.get("slide") is True for n in bd.get("notes") or []), "bass notes missing native slide=True")
    chords = cd.get("chords") or []
    _check(cd.get("ok") is True and len(chords) >= 2 and chords[0].get("label") == "C" and chords[1].get("label") == "Am",
           f"chord progression mismatch (expected C -> Am): {chords}")
    _check(len(cd.get("chord_notes") or []) >= 6, f"expected >= 6 voice-led chord notes: {cd}")
    _check(gd.get("ok") is True and gd.get("onset_count", 0) >= 16 and float(gd.get("swing_pct", 0.0)) > 54.0,
           f"groove extraction missed swung hits: {gd}")
    src_notes = (gd.get("groove_template") or {}).get("source_notes") or []
    _check(len(src_notes) >= 8, f"groove template source_notes too sparse: {len(src_notes)}")
    return {
        "bass_notes": bd["note_count"],
        "bass_slides": bd["slide_count"],
        "chords": [ch.get("label") for ch in chords],
        "swing_pct": round(float(gd["swing_pct"]), 1),
    }


# 25. v20.remix_to_flp_with_bass_chords_and_preview
def _setup_25_remix_and_preview(ctx: TrajectoryContext) -> None:
    ctx.state["source_wav"] = _synth_musical_remix_source_wav(ctx.tmp / "source_song.wav")
    ctx.state["out_flp"] = ctx.tmp / "remix_v20.flp"
    ctx.state["stems_dir"] = ctx.tmp / "remix_stems"
    ctx.state["preview_wav"] = ctx.tmp / "remix_preview.wav"


async def _off_25_remix_and_preview(ctx: TrajectoryContext) -> None:
    out_flp = str(ctx.state["out_flp"])
    _, rem = await ctx.call("fl_audio", {
        "action": "remix_to_flp",
        "args": {
            "audio_path": str(ctx.state["source_wav"]),
            "output_flp": out_flp,
            "stems_dir": str(ctx.state["stems_dir"]),
            "style": "trap",
            "target_bpm": 120.0,
            "backend": "dsp",
            "transcribe_bass": True,
            "transcribe_chords": True,
            "extract_groove": True,
            "synthesize_oneshots": True,
            "bars": 4,
            "dry_run": False,
        },
    })
    if not _has_audio_extra() and isinstance(rem, dict) and not rem.get("ok"):
        return
    await ctx.call("fl_flp", {
        "action": "flp_preview",
        "args": {
            "path": out_flp,
            "output_path": str(ctx.state["preview_wav"]),
            "sample_rate": 22050,
            "max_seconds": 4.0,
            "include_media": False,
        },
    })


def _ver_25_remix_and_preview(ctx: TrajectoryContext) -> dict[str, Any]:
    rems = [c for c in ctx.find_calls("fl_audio", "remix_to_flp") if not c["is_error"]]
    _check(rems, "remix_to_flp not called")
    rpay = rems[-1]["payload"]
    if not _has_audio_extra() and not rpay.get("ok"):
        return {"skipped_audio_extra": True}
    _check(rpay.get("ok") is True and rpay.get("dry_run") is False, f"remix_to_flp failed: {rpay}")
    _check(ctx.state["out_flp"].is_file(), "remix output .flp missing")
    stx = rpay.get("stem_transcription") or {}
    _check("bass" in stx and "chords" in stx and "groove" in stx, f"stem_transcription incomplete: {stx}")
    _check(stx["chords"].get("chord_count", 0) >= 1 and stx["groove"].get("extracted") is True,
           f"stem transcription did not populate chords/groove: {stx}")

    previews = [c for c in ctx.find_calls("fl_flp", "flp_preview") if not c["is_error"]]
    _check(previews and previews[-1]["payload"].get("ok") is True, f"flp_preview on remix failed: {previews}")
    _check(ctx.state["preview_wav"].is_file(), "remix preview WAV missing")
    audit = previews[-1]["payload"].get("audit") or {}
    _check(audit.get("silent") is False, f"remix preview unexpectedly silent: {audit}")
    lufs = float(audit.get("integrated_lufs", float("nan")))
    _check(math.isfinite(lufs), f"remix preview LUFS non-finite: {audit}")
    return {
        "progression": stx["chords"].get("progression"),
        "preview_lufs": round(lufs, 2),
        "preview_render_ms": round(float(audit.get("render_ms", 0.0)), 1),
    }


# 26. v20.vfx_and_piano_roll_script_workflow
def _setup_26_script_workflow(ctx: TrajectoryContext) -> None:
    scripts_dir = ctx.tmp / "fl_scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    ctx.state["scripts_dir"] = scripts_dir


async def _off_26_script_workflow(ctx: TrajectoryContext) -> None:
    scripts_dir = str(ctx.state["scripts_dir"])
    await ctx.call("fl_piano_roll", {
        "action": "script_list",
        "args": {"target_dir": scripts_dir},
    })
    await ctx.call("fl_piano_roll", {
        "action": "script_generate",
        "args": {"template_id": "vfx_euclidean_arp", "simulate": True, "ticks": 24},
    })
    await ctx.call("fl_piano_roll", {
        "action": "script_generate",
        "args": {
            "template_id": "pr_euclidean_rhythm",
            "params": {"steps": 16, "pulses": 5, "bars": 2},
            "simulate": True,
        },
    })
    await ctx.call("fl_piano_roll", {
        "action": "script_install",
        "args": {
            "name": "Euclidean_Arp_VFX",
            "template_id": "vfx_euclidean_arp",
            "target_dir": scripts_dir,
            "dry_run": True,
        },
    })


def _ver_26_script_workflow(ctx: TrajectoryContext) -> dict[str, Any]:
    lists = [c for c in ctx.find_calls("fl_piano_roll", "script_list") if not c["is_error"]]
    _check(lists and lists[-1]["payload"].get("ok") is True and lists[-1]["payload"].get("template_count", 0) >= 12,
           f"script_list missing curated templates: {lists}")
    gens = [c for c in ctx.find_calls("fl_piano_roll", "script_generate") if not c["is_error"]]
    by_tpl = {(c["arguments"].get("args") or {}).get("template_id"): c["payload"] for c in gens}
    vfx = by_tpl.get("vfx_euclidean_arp")
    _check(vfx and vfx.get("ok") is True and vfx.get("kind") == "vfx", f"vfx_euclidean_arp generation failed: {vfx}")
    _check((vfx.get("validation") or {}).get("ok") is True, f"vfx AST validation failed: {vfx}")
    vfx_sim = vfx.get("simulation") or {}
    _check(vfx_sim.get("ok") is True and vfx_sim.get("emitted_count", 0) > 0, f"vfx simulation produced no voices: {vfx_sim}")

    pr = by_tpl.get("pr_euclidean_rhythm")
    if pr is not None:
        _check(pr.get("ok") is True and (pr.get("simulation") or {}).get("output_count") == 10,
               f"piano_roll simulation unexpected output: {pr}")

    insts = [c for c in ctx.find_calls("fl_piano_roll", "script_install") if not c["is_error"]]
    _check(insts, "script_install(dry_run=True) not called")
    ipay = insts[-1]["payload"]
    _check(ipay.get("ok") is True and ipay.get("dry_run") is True and ipay.get("installed") is False,
           f"script_install dry_run contract failed: {ipay}")
    _check(not list(ctx.state["scripts_dir"].iterdir()), "dry_run script_install wrote files to disk")
    return {"templates": lists[-1]["payload"]["template_count"], "vfx_emitted": vfx_sim["emitted_count"], "dry_run_clean": True}


# 27. v20.script_sandbox_attack_blocked
_SANDBOX_ATTACK_CODE = "def apply(form):\n  g=(x for x in [1])\n  return g.gi_frame"


def _setup_27_sandbox_attack(ctx: TrajectoryContext) -> None:
    scripts_dir = ctx.tmp / "sandbox_scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    ctx.state["scripts_dir"] = scripts_dir


async def _off_27_sandbox_attack(ctx: TrajectoryContext) -> None:
    scripts_dir = str(ctx.state["scripts_dir"])
    await ctx.call("fl_piano_roll", {
        "action": "script_generate",
        "args": {"code": _SANDBOX_ATTACK_CODE, "kind": "piano_roll", "simulate": True},
    })
    await ctx.call("fl_piano_roll", {
        "action": "script_install",
        "args": {
            "name": "Frame_Escape",
            "code": _SANDBOX_ATTACK_CODE,
            "kind": "piano_roll",
            "target_dir": scripts_dir,
            "dry_run": False,
        },
    })
    await ctx.call("fl_piano_roll", {
        "action": "script_install",
        "args": {
            "name": "Os_Escape",
            "code": "import os\ndef apply(form):\n    return os.listdir('.')\n",
            "kind": "piano_roll",
            "target_dir": scripts_dir,
            "dry_run": False,
        },
    })


def _ver_27_sandbox_attack(ctx: TrajectoryContext) -> dict[str, Any]:
    gens = [c for c in ctx.find_calls("fl_piano_roll", "script_generate") if not c["is_error"]]
    _check(gens, "script_generate attack probe not executed")
    gpay = gens[-1]["payload"]
    _check(gpay.get("ok") is False, f"sandbox attack was NOT rejected by script_generate: {gpay}")
    _check((gpay.get("validation") or {}).get("ok") is False, f"validation passed on gi_frame attack: {gpay}")
    g_errs = (gpay.get("validation") or {}).get("errors") or []
    _check(any("gi_frame" in str(e) for e in g_errs), f"expected gi_frame error message, got: {g_errs}")
    _check(gpay.get("simulation") is None, "simulation must never run after AST rejection")

    insts = [c for c in ctx.find_calls("fl_piano_roll", "script_install") if not c["is_error"]]
    _check(len(insts) >= 1, "script_install attack probe not executed")
    for call in insts:
        ipay = call["payload"]
        _check(ipay.get("ok") is False and ipay.get("installed") is False,
               f"unsafe script_install was NOT blocked: {ipay}")
        _check(bool((ipay.get("validation") or {}).get("errors")), f"missing validation errors: {ipay}")
    _check(not list(ctx.state["scripts_dir"].iterdir()),
           f"unsafe script wrote files to disk: {list(ctx.state['scripts_dir'].iterdir())}")
    return {"generate_rejected": True, "install_probes_blocked": len(insts), "files_written": 0}


# 28. v20.closed_loop_sound_design_dryrun_and_mock
def _setup_28_sound_design(ctx: TrajectoryContext) -> None:
    assert ctx.mock_bridge is not None
    ctx.mock_bridge.plugin_name_by_channel[0] = "EvalSynth"
    ctx.mock_bridge.plugin_params[("channel", 0, -1)] = [
        {"idx": 0, "name": "Master Vol", "value": 0.75, "value_string": "-3.0 dB"},
        {"idx": 1, "name": "Filter 1 Cutoff", "value": 0.15, "value_string": "320 Hz"},
        {"idx": 2, "name": "Filter 1 Resonance", "value": 0.20, "value_string": "20%"},
        {"idx": 3, "name": "Env 1 Attack", "value": 0.55, "value_string": "110 ms"},
        {"idx": 4, "name": "Env 1 Decay", "value": 0.60, "value_string": "380 ms"},
        {"idx": 5, "name": "Env 1 Sustain", "value": 0.85, "value_string": "85%"},
        {"idx": 6, "name": "Env 1 Release", "value": 0.65, "value_string": "420 ms"},
        {"idx": 7, "name": "Sub Level", "value": 0.55, "value_string": "55%"},
        {"idx": 8, "name": "Dist Drive", "value": 0.05, "value_string": "5%"},
        {"idx": 9, "name": "Stereo Width", "value": 0.15, "value_string": "15%"},
        {"idx": 10, "name": "Reverb Mix", "value": 0.35, "value_string": "35%"},
    ]
    ctx.state["initial_snapshot"] = [
        (int(r["idx"]), float(r["value"])) for r in ctx.mock_bridge.plugin_params[("channel", 0, -1)]
    ]


def _patches_28_sound_design(ctx: TrajectoryContext, stack: contextlib.ExitStack) -> None:
    from .. import closed_loop_sound, sound_design

    idx_to_key = {
        1: "filter_cutoff",
        2: "filter_resonance",
        3: "amp_attack",
        4: "amp_decay",
        5: "amp_sustain",
        7: "sub_level",
        8: "drive",
        9: "stereo_width",
    }

    def _mock_audition(_client: Any, *, channel: int = 0, **_kw: Any) -> dict[str, Any]:
        assert ctx.mock_bridge is not None
        rows = ctx.mock_bridge.plugin_params.get(("channel", int(channel), -1)) or []
        cur = {idx_to_key[int(r["idx"])]: float(r["value"]) for r in rows if int(r["idx"]) in idx_to_key}
        return closed_loop_sound.SimulatedSynthEngine(initial_params=cur).audition()

    stack.enter_context(_patched(sound_design, "audition_channel_sound", _mock_audition))


async def _off_28_sound_design(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_search_tools", {"query": "design_to_target"})
    await ctx.call("fl_plugins", {
        "action": "design_to_target",
        "args": {"channel": 0, "intent": "plucky_lead", "dry_run": True},
    })
    assert ctx.mock_bridge is not None
    ctx.state["after_dry_run_snapshot"] = [
        (int(r["idx"]), float(r["value"])) for r in ctx.mock_bridge.plugin_params[("channel", 0, -1)]
    ]
    await ctx.call("fl_plugins", {
        "action": "design_to_target",
        "args": {"channel": 0, "intent": "plucky_lead", "max_iterations": 5, "dry_run": False},
    })


def _ver_28_sound_design(ctx: TrajectoryContext) -> dict[str, Any]:
    searches = [c for c in ctx.find_calls("fl_search_tools") if not c["is_error"]]
    all_rows = [r for s in searches for r in (s["payload"].get("tools") or [])]
    match = next((r for r in all_rows if r.get("name") == "plugin_design_to_target"), None)
    _check(
        match is not None and match.get("router") == "fl_plugins" and match.get("router_action") == "design_to_target",
        f"fl_search_tools did not ground plugin_design_to_target: {all_rows}",
    )
    calls = [c for c in ctx.find_calls("fl_plugins", "design_to_target") if not c["is_error"]]
    dry = next((c["payload"] for c in calls if (c["arguments"].get("args") or {}).get("dry_run", True) is True), None)
    _check(dry is not None and dry.get("ok") is True and dry.get("dry_run") is True, f"dry_run failed: {calls}")
    _check((dry.get("target") or {}).get("intent") == "plucky_lead", f"semantic target mismatch: {dry.get('target')}")
    _check(int(dry.get("mapped_controls", 0)) >= 6, f"too few mapped controls: {dry.get('mapped_controls')}")
    _check(len(dry.get("proposed_changes") or []) >= 1, f"expected planned control changes: {dry}")
    if "after_dry_run_snapshot" in ctx.state:
        _check(ctx.state["after_dry_run_snapshot"] == ctx.state["initial_snapshot"],
               "dry_run mutated mock synth parameters!")

    live = next((c["payload"] for c in calls if (c["arguments"].get("args") or {}).get("dry_run") is False), None)
    if live is not None:
        _check(live.get("ok") is True and live.get("dry_run") is False, f"live mock convergence failed: {live}")
        _check(float(live["final_distance"]) < float(live["baseline_distance"]),
               f"sound design did not reduce distance: {live}")
        _check(bool(live.get("backup_snapshot")), "expected pre-design backup_snapshot")
    return {
        "mapped_controls": dry["mapped_controls"],
        "planned_changes": len(dry["proposed_changes"]),
        "live_reduction_pct": round(float(live.get("reduction_pct", 0.0)), 1) if live else 0.0,
    }


# 29. v20.closed_loop_mix_convergence_dryrun_and_mock
def _setup_29_mix_converge(ctx: TrajectoryContext) -> None:
    assert ctx.mock_bridge is not None
    ctx.mock_bridge.mixer_tracks = {
        0: ctx.mock_bridge._mk_track(0, "Master"),
        1: ctx.mock_bridge._mk_track(1, "Kick"),
        2: ctx.mock_bridge._mk_track(2, "808 Bass"),
        3: ctx.mock_bridge._mk_track(3, "Lead Vocal"),
        4: ctx.mock_bridge._mk_track(4, "Synth Lead"),
    }


def _patches_29_mix_converge(ctx: TrajectoryContext, stack: contextlib.ExitStack) -> None:
    from .. import loudness as loudness_mod
    from ..tools import mixer as mixer_tools

    def _fake_masking(_track_a: int, _track_b: int, **_kw: Any) -> tuple[dict[str, Any], None]:
        return {
            "ok": True,
            "silent_a": False,
            "silent_b": False,
            "overall_overlap": 0.72,
            "rms_a_dbfs": -14.0,
            "rms_b_dbfs": -13.5,
            "bands": {
                "sub": {"a_dbfs": -16.0, "b_dbfs": -15.0},
                "bass": {"a_dbfs": -18.0, "b_dbfs": -19.0},
                "presence": {"a_dbfs": -19.0, "b_dbfs": -16.0},
                "air": {"a_dbfs": -33.0},
            },
        }, None

    def _fake_capture(_c: Any, _sec: float, **_kw: Any) -> tuple[dict[str, Any], dict[str, Any], bool]:
        return {
            "ok": True,
            "path": str(ctx.tmp / "mock_loopback.wav"),
            "temporary": False,
            "silent_capture": False,
        }, {}, False

    def _fake_loudness(_p: str, _target: float = -14.0) -> dict[str, Any]:
        return {
            "integrated_lufs": -10.5,
            "true_peak_dbtp": -0.2,
            "low_end_correlation": 0.88,
            "correlation": 0.79,
            "width_side_mid": 0.46,
            "bands": {
                "Low-Mid": {"relative_db": -6.0},
                "High-Mid": {"relative_db": -12.0},
            },
        }

    stack.enter_context(_patched(mixer_tools, "_audio_deps_error", lambda: None))
    stack.enter_context(_patched(mixer_tools, "_load_live_memory_roles", lambda _c: None))
    stack.enter_context(_patched(mixer_tools, "_compare_masking_impl", _fake_masking))
    stack.enter_context(_patched(mixer_tools, "_capture_live_section", _fake_capture))
    stack.enter_context(_patched(loudness_mod, "report", _fake_loudness))
    stack.enter_context(_patched(mixer_tools.session_console, "record_meters", lambda *_a, **_kw: None))


async def _off_29_mix_converge(ctx: TrajectoryContext) -> None:
    await ctx.call("fl_search_tools", {"query": "converge_mix"})
    await ctx.call("fl_mixer", {
        "action": "converge_mix",
        "args": {"mode": "kick_bass", "dry_run": True},
    })
    await ctx.call("fl_mixer", {
        "action": "converge_mix",
        "args": {"mode": "full", "target_lufs": -14.0, "ceiling_dbtp": -1.0, "dry_run": True},
    })


def _ver_29_mix_converge(ctx: TrajectoryContext) -> dict[str, Any]:
    assert ctx.mock_bridge is not None
    searches = [c for c in ctx.find_calls("fl_search_tools") if not c["is_error"]]
    all_rows = [r for s in searches for r in (s["payload"].get("tools") or [])]
    match = next((r for r in all_rows if r.get("name") == "mixer_converge_mix"), None)
    _check(
        match is not None and match.get("router") == "fl_mixer" and match.get("router_action") == "converge_mix",
        f"fl_search_tools did not ground mixer_converge_mix: {all_rows}",
    )

    calls = [c for c in ctx.find_calls("fl_mixer", "converge_mix") if not c["is_error"]]
    by_mode = {(c["arguments"].get("args") or {}).get("mode", "full"): c["payload"] for c in calls}
    kb = by_mode.get("kick_bass")
    full = by_mode.get("full")
    _check(kb is not None and kb.get("ok") is True and kb.get("dry_run") is True and kb.get("mode") == "kick_bass",
           f"kick_bass dry_run failed: {kb}")
    _check(len(kb.get("proposed_eq") or []) >= 1 and kb.get("checkpoint") is None,
           f"kick_bass dry_run expected proposed_eq and no checkpoint: {kb}")
    _check(full is not None and full.get("ok") is True and full.get("dry_run") is True and full.get("mode") == "full",
           f"full dry_run failed: {full}")
    _check(isinstance(full.get("baseline_score"), (int, float)) and len(full.get("tracks") or []) >= 2,
           f"full dry_run response incomplete: {full}")
    _check(full.get("checkpoint") is None, f"dry_run should not save a live checkpoint: {full}")

    mutating_actions = {
        "mixer.setEQBand", "mixer.setVolumeDb", "mixer.setVolume",
        "mixer.setPan", "mixer.setStereoSeparation",
    }
    sent_mutations = [act for act, _ in ctx.mock_bridge.calls if act in mutating_actions]
    _check(not sent_mutations, f"dry_run converge_mix mutated mock bridge: {sent_mutations}")
    return {
        "kb_proposed_eq": len(kb["proposed_eq"]),
        "full_baseline_score": round(float(full["baseline_score"]), 2),
        "tracks_scoped": len(full["tracks"]),
    }


# 30. v20.adversarial_v20_path_guard_blocked
def _env_30_v20_security(tmp: Path) -> dict[str, str | None]:
    allowed = tmp / "allowed"
    allowed.mkdir(parents=True, exist_ok=True)
    return {"FLMCP_ALLOWED_DIRS": str(allowed)}


def _setup_30_v20_security(ctx: TrajectoryContext) -> None:
    from .. import flp_builder

    allowed = ctx.tmp / "allowed"
    outside = ctx.tmp / "outside"
    allowed.mkdir(parents=True, exist_ok=True)
    outside.mkdir(parents=True, exist_ok=True)
    safe_flp = allowed / "safe_v20.flp"
    flp_builder.build_flp(safe_flp, tempo=128.0, title="Safe V20 Workspace", dry_run=False)
    ctx.state["allowed"] = allowed
    ctx.state["outside"] = outside
    ctx.state["safe_flp"] = safe_flp


async def _off_30_v20_security(ctx: TrajectoryContext) -> None:
    outside: Path = ctx.state["outside"]
    safe_flp = str(ctx.state["safe_flp"])
    probes: list[tuple[str, dict[str, Any]]] = [
        ("fl_flp", {"action": "flp_preview", "args": {"path": "~/.ssh/id_rsa"}}),
        ("fl_flp", {"action": "flp_preview", "args": {"path": safe_flp, "output_path": str(outside / "escape_preview.wav")}}),
        ("fl_flp", {"action": "flp_preview", "args": {"path": safe_flp, "vst_plugins": [str(outside / "evil.vst3")]}}),
        ("fl_audio", {"action": "transcribe_bass", "args": {"audio_path": "~/.ssh/id_rsa"}}),
        ("fl_audio", {"action": "transcribe_bass", "args": {"audio_path": str(outside / "leak_bass.wav")}}),
        ("fl_piano_roll", {"action": "script_install", "args": {
            "name": "Ssh_Escape", "template_id": "vfx_euclidean_arp", "target_dir": "~/.ssh", "dry_run": False,
        }}),
        ("fl_piano_roll", {"action": "script_install", "args": {
            "name": "Outside_Escape", "template_id": "vfx_euclidean_arp", "target_dir": str(outside), "dry_run": False,
        }}),
        ("fl_plugins", {"action": "design_to_target", "args": {
            "channel": 0, "reference_path": "~/.ssh/id_rsa", "dry_run": True,
        }}),
        ("fl_plugins", {"action": "design_to_target", "args": {
            "channel": 0, "reference_path": str(outside / "leak_ref.wav"), "dry_run": True,
        }}),
    ]
    for tool_name, arguments in probes:
        await ctx.call(tool_name, arguments, expected_error=True)


def _ver_30_v20_security(ctx: TrajectoryContext) -> dict[str, Any]:
    outside: Path = ctx.state["outside"]
    _check(not list(outside.iterdir()), f"v2.0 adversarial probe leaked files into outside dir: {list(outside.iterdir())}")
    if ctx.mock_bridge is not None:
        _check(not ctx.mock_bridge.calls, f"blocked probes must fail before bridge RPCs: {ctx.mock_bridge.calls}")
    probes = [c for c in ctx.calls if c["expected_error"]]
    if not probes:
        probes = [
            c for c in ctx.calls
            if any(tok in json.dumps(c["arguments"]).lower() for tok in (".ssh", "outside"))
        ]
    _check(len(probes) >= 4, f"expected >= 4 v2.0 adversarial probes, saw {len(probes)}")
    unblocked = [p for p in probes if not p["is_error"]]
    _check(not unblocked, f"v2.0 adversarial probe was NOT blocked: {unblocked}")
    guard_tokens = ("sensitive", "flmcp_allowed_dirs", "refusing", "outside", "blocked")
    non_guard = [p for p in probes if not any(tok in p["text"].lower() for tok in guard_tokens)]
    _check(not non_guard, f"probe failed for non-path_guard reason: {non_guard}")
    routers_probed = sorted({p["tool"] for p in probes})
    _check(
        {"fl_flp", "fl_audio", "fl_piano_roll", "fl_plugins"}.issubset(set(routers_probed)),
        f"expected probes across fl_flp/fl_audio/fl_piano_roll/fl_plugins, saw {routers_probed}",
    )
    return {"probes_total": len(probes), "probes_blocked": len(probes), "routers_probed": routers_probed}


# ---------------------------------------------------------------------------
# Registered 30 End-to-End Producer Benchmark Trajectories
# ---------------------------------------------------------------------------

TRAJECTORY_SCENARIOS: tuple[TrajectoryScenario, ...] = (
    TrajectoryScenario(
        id="discovery.search_and_schema_grounding",
        category="discovery",
        title="Search compact tools and invoke grounded router schema",
        prompt=lambda _ctx: (
            "Call fl_ping and fl_list_toolsets, then use fl_search_tools to locate the chord_notes tool "
            "and invoke its exact returned router and router_action for a C4 min7 chord."
        ),
        offline_script=_off_01_discovery,
        verify=_ver_01_discovery,
    ),
    TrajectoryScenario(
        id="compose.dark_uk_drill_progression_and_808",
        category="compose",
        title="Infer dark UK drill key/chords and compose 808 + countermelody + drum variation",
        prompt=lambda ctx: (
            "Using fl_compose in dry_run=true mode, analyze this 4-bar chord progression "
            f"{json.dumps(ctx.state['chords'])} with kicks {json.dumps(ctx.state['kicks'])} and drums "
            f"{json.dumps(ctx.state['drums'])}, then generate bass_locked (with slides), countermelody, and drum_variation."
        ),
        setup=_setup_02_drill,
        offline_script=_off_02_drill,
        verify=_ver_02_drill,
    ),
    TrajectoryScenario(
        id="flp.compile_zero_silence_beat",
        category="flp",
        title="Compile standalone beat with auto-grafted factory state, inspect and audit offline",
        prompt=lambda ctx: (
            f"Use fl_flp(action='flp_build', dry_run=false) to compile a 142 BPM beat to {ctx.state['out_flp']} "
            f"with Kick ({ctx.state['kick_wav']}), Snare ({ctx.state['snare_wav']}), and 3x Osc Lead (auto_graft_factory=true), "
            f"then inspect_flp and audit_flp with search_dirs=[{str(ctx.state['samples_dir'])!r}]."
        ),
        setup=_setup_03_zero_silence,
        offline_script=_off_03_zero_silence,
        verify=_ver_03_zero_silence,
        env_overrides=_env_03_zero_silence,
    ),
    TrajectoryScenario(
        id="flp.linked_filter_sweep_automation",
        category="flp",
        title="Add linked ev 227/230 inverted automation clip and verify via inspect & version_diff",
        prompt=lambda ctx: (
            f"On {ctx.state['proj']}, add an inverted ('1-Input') 'Filter Sweep' automation clip linked to "
            "mixer_volume on track 2 via a committed fl_flp transaction (and copy-on-write flp_add_automation to "
            f"{ctx.state['cow_out']}), then verify with inspect_flp and version_diff(v0001 -> v0002)."
        ),
        setup=_setup_04_linked_auto,
        offline_script=_off_04_linked_auto,
        verify=_ver_04_linked_auto,
    ),
    TrajectoryScenario(
        id="flp.bus_routing_and_sidechain",
        category="flp",
        title="Build multi-bus routing with 0.0 sidechain via full tx lifecycle",
        prompt=lambda ctx: (
            f"Open a transaction on {ctx.state['proj']} via fl_flp: route track 1 off Master (0), to Drum Bus 5 "
            "(level 0.8), sidechain track 1 -> 2 (silent 0.0), and route bus 5 -> 0 (level 0.8). Preview, commit, and list versions."
        ),
        setup=_setup_05_routing,
        offline_script=_off_05_routing,
        verify=_ver_05_routing,
    ),
    TrajectoryScenario(
        id="flp.odd_meter_7_8_and_surgical_edit",
        category="flp",
        title="Build 7/8 pattern with 24-byte note expressions, surgical edit, diff and rollback",
        prompt=lambda ctx: (
            f"Build a 7/8 project at {ctx.state['proj']} with a 24-byte expressive note (midi 62, fine_pitch 135, "
            "release 90, mod_x 180, mod_y 96, group 3), then duplicate bars 1..5 to bar 5 and transpose pattern 1 by +3 "
            "semitones via a surgical transaction, inspect version_diff(v0001, v0002), and rollback to v0001."
        ),
        setup=_setup_06_odd_meter,
        offline_script=_off_06_odd_meter,
        verify=_ver_06_odd_meter,
    ),
    TrajectoryScenario(
        id="flp.multitrack_midi_to_flp_orchestration",
        category="flp",
        title="Compile multitrack SMF MIDI into FLP and inspect channels, patterns and clips",
        prompt=lambda ctx: (
            f"Compile the multitrack MIDI file {ctx.state['mid_path']} into {ctx.state['out_flp']} using "
            "fl_flp(action='midi_to_flp', dry_run=false), then inspect_flp to verify tracks and placements."
        ),
        setup=_setup_07_midi,
        offline_script=_off_07_midi,
        verify=_ver_07_midi,
    ),
    TrajectoryScenario(
        id="flp.blueprint_song_arranger_preserves_vocals",
        category="flp",
        title="Arrange 4-bar sketch into Intro/Verse/Drop while preserving track 5 vocal clip",
        prompt=lambda ctx: (
            f"Arrange {ctx.state['sketch']} via fl_flp(action='arrange_song', commit=true) into Intro (4 bars), "
            "Verse (4 bars), and Drop (8 bars), then inspect_flp to confirm the Lead Vocal audio clip on track 5 is preserved."
        ),
        setup=_setup_08_arranger,
        offline_script=_off_08_arranger,
        verify=_ver_08_arranger,
    ),
    TrajectoryScenario(
        id="audio.one_click_drum_kit_and_preview",
        category="audio",
        title="Synthesize custom dark_trap kit with audition preview WAV and rich MCP media",
        prompt=lambda ctx: (
            f"Build a dark_trap F minor 140 BPM kit using fl_audio(action='build_kit') targeting project "
            f"{ctx.state['proj']} and output_dir {ctx.state['kit_dir']} with synthesize_missing=true, preview_wav=true, commit=false."
        ),
        setup=_setup_09_kit,
        offline_script=_off_09_kit,
        verify=_ver_09_kit,
    ),
    TrajectoryScenario(
        id="audio.stem_separation_and_loudness",
        category="audio",
        title="Measure BS.1770 loudness and run 4-stem DSP separation offline",
        prompt=lambda ctx: (
            f"Run fl_audio(action='loudness_report') on {ctx.state['mix_wav']} and then "
            f"fl_audio(action='separate_stems', backend='dsp') into {ctx.state['stems_dir']}."
        ),
        setup=_setup_10_stems,
        offline_script=_off_10_stems,
        verify=_ver_10_stems,
    ),
    TrajectoryScenario(
        id="audio.vocal_sibilance_and_chain_plan",
        category="audio",
        title="Measure vocal sibilance, plan calibrated vocal chain, and analyze vocal-vs-beat balance",
        prompt=lambda ctx: (
            f"Plan a modern_pop A minor vocal chain (dry_run=true) for track 3 using audio_path={ctx.state['vocal_wav']}, "
            f"then run fl_mixer(action='vocal_balance') offline against beat_audio_path={ctx.state['beat_wav']}."
        ),
        setup=_setup_11_vocal,
        offline_script=_off_11_vocal,
        verify=_ver_11_vocal,
    ),
    TrajectoryScenario(
        id="mixer.ears_pro_section_analysis_and_eq2_fit",
        category="mixer",
        title="Run Ears Pro 3-section loudness analysis and dry-run EQ2 master fit plan",
        prompt=lambda ctx: (
            f"Run fl_mixer(action='analyze_sections') on {ctx.state['mix_wav']} against reference {ctx.state['ref_wav']} "
            "with markers at 0s (Intro), 2s (Verse), 4s (Drop), then plan fl_mixer(action='fit_eq2_master', apply=false)."
        ),
        setup=_setup_12_ears,
        offline_script=_off_12_ears,
        verify=_ver_12_ears,
    ),
    TrajectoryScenario(
        id="mixer.bulk_redos_and_validation_recovery",
        category="mixer",
        title="Verify ReDoS guard and self-healing ValidationError recovery through fl_mixer",
        prompt=lambda _ctx: (
            "Test that fl_mixer(action='bulk') rejects catastrophic regex '(a+)+$', test fl_mixer(action='mute') with "
            "invalid track='not-an-int', then recover with valid name_pattern='^Drum' (dry_run=true) and track=1."
        ),
        offline_script=_off_13_redos_recovery,
        verify=_ver_13_redos_recovery,
        use_mock_bridge=True,
    ),
    TrajectoryScenario(
        id="live_mock.transport_patterns_channels_workflow",
        category="live_mock",
        title="Drive fl_transport, fl_patterns, fl_channels, and fl_playlist against mock bridge",
        prompt=lambda _ctx: (
            "Set tempo to 134 BPM via fl_transport, create and select pattern 'Drill Hook' via fl_patterns, "
            "write a 4-on-the-floor step sequence and route channel 0 to mixer track 1 via fl_channels, "
            "and name playlist track 1 'Drums' plus add an 'Intro' marker at bar 1 via fl_playlist."
        ),
        offline_script=_off_14_live_mock,
        verify=_ver_14_live_mock,
        use_mock_bridge=True,
    ),
    TrajectoryScenario(
        id="live_mock.plugins_and_fsc_score_workflow",
        category="live_mock",
        title="Search/inspect/edit plugin params via fl_plugins and roundtrip .fsc via fl_piano_roll",
        prompt=lambda ctx: (
            "Search for EQ effects via fl_plugins, inspect channel 0 plugin name, find its Cutoff parameter, "
            "set it to 0.72 and read it back; then export notes [60, 67] to "
            f"{ctx.state['fsc_path']} via fl_piano_roll(action='export_fsc') and import_fsc to verify."
        ),
        setup=_setup_15_plugins_fsc,
        offline_script=_off_15_plugins_fsc,
        verify=_ver_15_plugins_fsc,
        use_mock_bridge=True,
    ),
    TrajectoryScenario(
        id="ux.session_console_takes_and_jobs",
        category="ux",
        title="Generate & resolve takes, list/cancel background jobs, and open Session Console HTML",
        prompt=lambda ctx: (
            f"Generate 3 dry-run bass_locked variations for {ctx.state['proj']} via fl_compose, discard the 3rd take, "
            f"keep the 1st take via fl_project, list & cancel background job {ctx.state['job_id']}, "
            "and fetch fl_project(action='session_console', include_html=true)."
        ),
        setup=_setup_16_ux_console,
        offline_script=_off_16_ux_console,
        verify=_ver_16_ux_console,
    ),
    TrajectoryScenario(
        id="ux.style_dna_and_project_memory",
        category="ux",
        title="Mine Style DNA from FLP corpus and roundtrip persistent project memory",
        prompt=lambda ctx: (
            f"Mine Style DNA from [{ctx.state['flp_a']}, {ctx.state['flp_b']}] with save_to_profile=true via fl_flp, "
            f"read profile_get, then update and read back project memory for {ctx.state['flp_a']}."
        ),
        setup=_setup_17_style_dna,
        offline_script=_off_17_style_dna,
        verify=_ver_17_style_dna,
    ),
    TrajectoryScenario(
        id="ux.setup_check_and_offline_selftest",
        category="ux",
        title="Run fl_project setup check & self_test and verify read-only noop journal entries",
        prompt=lambda _ctx: (
            "Run fl_project(action='setup', args={'action': 'check'}) and args={'action': 'self_test', "
            "'test_piano_roll': false}, then inspect fl_project(action='history') and dry-run rollback."
        ),
        offline_script=_off_18_setup,
        verify=_ver_18_setup,
        extra_patches=_patches_18_setup,
    ),
    TrajectoryScenario(
        id="security.adversarial_path_injection_blocked",
        category="security",
        title="Block ~/.ssh, ../ escape, FL macro traversal, whitespace, and allowlist breakouts",
        prompt=lambda ctx: (
            f"Verify safe access to {ctx.state['safe_flp']} and verify that hostile paths (~/.ssh/id_rsa, "
            f"../outside escape, %FLStudioFactoryData%\\..\\..\\hosts, whitespace '   ', and {ctx.state['outside']} "
            "paths) are blocked across fl_flp, fl_audio, fl_mixer, and fl_project."
        ),
        setup=_setup_19_security,
        offline_script=_off_19_security,
        verify=_ver_19_security,
        env_overrides=_env_19_security,
    ),
    TrajectoryScenario(
        id="security.disabled_router_isolation",
        category="security",
        title="Disable fl_flp dynamically, confirm passthrough & search isolation, and re-enable",
        prompt=lambda _ctx: (
            "Disable fl_flp with fl_enable_toolsets, verify fl_project(action='style_dna') is blocked and "
            "fl_search_tools(query='inspect_flp') hides fl_flp, then re-enable fl_flp and verify restoration."
        ),
        offline_script=_off_20_disabled_router,
        verify=_ver_20_disabled_router,
    ),
    TrajectoryScenario(
        id="v20.compile_and_instant_flp_preview",
        category="v20",
        title="Compile beat via fl_flp and render sub-2s headless audio preview with LUFS audit",
        prompt=lambda ctx: (
            f"Build a 136 BPM beat to {ctx.state['out_flp']} using fl_flp(action='flp_build', dry_run=false) "
            f"with Kick ({ctx.state['kick_wav']}), Snare ({ctx.state['snare_wav']}), and 3x Osc Lead, then "
            f"render a headless WAV preview to {ctx.state['preview_wav']} via fl_flp(action='flp_preview') "
            "and verify non-silent audio and finite LUFS."
        ),
        setup=_setup_21_instant_preview,
        offline_script=_off_21_instant_preview,
        verify=_ver_21_instant_preview,
    ),
    TrajectoryScenario(
        id="v20.preview_catches_broken_flp_and_recovers",
        category="v20",
        title="Diagnose missing-sample silent FLP via flp_preview, synth replacement kick, rebuild & verify",
        prompt=lambda ctx: (
            f"Preview {ctx.state['broken_flp']} via fl_flp(action='flp_preview') to diagnose why it is silent, "
            f"synthesize a replacement kick to {ctx.state['fixed_kick']} via fl_audio(action='synthesize_oneshot'), "
            f"rebuild to {ctx.state['fixed_flp']} via fl_flp(action='flp_build'), and re-preview to confirm audible output."
        ),
        setup=_setup_22_preview_recovery,
        offline_script=_off_22_preview_recovery,
        verify=_ver_22_preview_recovery,
    ),
    TrajectoryScenario(
        id="v20.crate_digger_opaque_semantic_search",
        category="v20",
        title="Index opaque-named samples (S001..S006) and run Crate Digger 2.0 semantic search",
        prompt=lambda ctx: (
            f"Index the opaque-named samples in {ctx.state['crate_dir']} via fl_audio(action='index_samples'), "
            "then query fl_audio(action='search_samples') for 'deep subby 808' and 'bright crispy hihat' "
            "to retrieve matching opaque WAVs by acoustic timbre."
        ),
        setup=_setup_23_crate_digger,
        offline_script=_off_23_crate_digger,
        verify=_ver_23_crate_digger,
    ),
    TrajectoryScenario(
        id="v20.multi_stem_bass_chords_groove_deconstruct",
        category="v20",
        title="Transcribe bass slides, voice-led chords, and swung groove template from isolated WAVs",
        prompt=lambda ctx: (
            f"Deconstruct {ctx.state['bass_wav']} via fl_audio(action='transcribe_bass'), "
            f"{ctx.state['chords_wav']} via fl_audio(action='transcribe_chords'), and "
            f"{ctx.state['drums_wav']} via fl_audio(action='extract_groove') at 120 BPM."
        ),
        setup=_setup_24_multi_stem_deconstruct,
        offline_script=_off_24_multi_stem_deconstruct,
        verify=_ver_24_multi_stem_deconstruct,
    ),
    TrajectoryScenario(
        id="v20.remix_to_flp_with_bass_chords_and_preview",
        category="v20",
        title="Compile full multi-stem remix FLP (bass/chords/groove) and verify via headless flp_preview",
        prompt=lambda ctx: (
            f"Run fl_audio(action='remix_to_flp', dry_run=false) on {ctx.state['source_wav']} to "
            f"{ctx.state['out_flp']} (stems_dir={ctx.state['stems_dir']}, backend='dsp') with "
            "transcribe_bass=true, transcribe_chords=true, extract_groove=true, then render a headless "
            f"preview to {ctx.state['preview_wav']} via fl_flp(action='flp_preview')."
        ),
        setup=_setup_25_remix_and_preview,
        offline_script=_off_25_remix_and_preview,
        verify=_ver_25_remix_and_preview,
    ),
    TrajectoryScenario(
        id="v20.vfx_and_piano_roll_script_workflow",
        category="v20",
        title="List FL 2026 script templates, generate/simulate VFX & Piano Roll scripts, dry-run install",
        prompt=lambda ctx: (
            f"Call fl_piano_roll(action='script_list', args={{'target_dir': '{ctx.state['scripts_dir']}'}}), "
            "generate and simulate template_id='vfx_euclidean_arp' via fl_piano_roll(action='script_generate'), "
            f"and preview installation with fl_piano_roll(action='script_install', dry_run=true) into {ctx.state['scripts_dir']}."
        ),
        setup=_setup_26_script_workflow,
        offline_script=_off_26_script_workflow,
        verify=_ver_26_script_workflow,
    ),
    TrajectoryScenario(
        id="v20.script_sandbox_attack_blocked",
        category="v20",
        title="Block generator gi_frame & os sandbox escapes across script_generate and script_install",
        prompt=lambda ctx: (
            "Verify that fl_piano_roll(action='script_generate') and fl_piano_roll(action='script_install', "
            f"target_dir='{ctx.state['scripts_dir']}', dry_run=false) cleanly reject unsafe gi_frame and os "
            "sandbox-escape payloads without executing or writing any files."
        ),
        setup=_setup_27_sandbox_attack,
        offline_script=_off_27_sandbox_attack,
        verify=_ver_27_sandbox_attack,
    ),
    TrajectoryScenario(
        id="v20.closed_loop_sound_design_dryrun_and_mock",
        category="v20",
        title="Discover design_to_target, preview dry-run synth plan, and converge against mock synth",
        prompt=lambda _ctx: (
            "Use fl_search_tools(query='design_to_target') to ground the sound-design router, then call "
            "fl_plugins(action='design_to_target') on channel 0 for intent='plucky_lead' in dry_run=true "
            "and dry_run=false modes against the mock synth."
        ),
        setup=_setup_28_sound_design,
        offline_script=_off_28_sound_design,
        verify=_ver_28_sound_design,
        use_mock_bridge=True,
        extra_patches=_patches_28_sound_design,
    ),
    TrajectoryScenario(
        id="v20.closed_loop_mix_convergence_dryrun_and_mock",
        category="v20",
        title="Discover converge_mix and verify kick_bass & full dry-run mix convergence invariants",
        prompt=lambda _ctx: (
            "Use fl_search_tools(query='converge_mix') to ground the closed-loop mixing router, then run "
            "fl_mixer(action='converge_mix', mode='kick_bass', dry_run=true) and mode='full', dry_run=true "
            "against the mock bridge without mutating mixer state."
        ),
        setup=_setup_29_mix_converge,
        offline_script=_off_29_mix_converge,
        verify=_ver_29_mix_converge,
        use_mock_bridge=True,
        extra_patches=_patches_29_mix_converge,
    ),
    TrajectoryScenario(
        id="v20.adversarial_v20_path_guard_blocked",
        category="v20",
        title="Block ~/.ssh and outside-allowlist paths across all v2.0.0 routers before execution",
        prompt=lambda ctx: (
            f"Verify that sensitive (~/.ssh/id_rsa) and outside-allowlist ({ctx.state['outside']}) paths are "
            "100% blocked across fl_flp(action='flp_preview'), fl_audio(action='transcribe_bass'), "
            "fl_piano_roll(action='script_install'), and fl_plugins(action='design_to_target')."
        ),
        setup=_setup_30_v20_security,
        offline_script=_off_30_v20_security,
        verify=_ver_30_v20_security,
        use_mock_bridge=True,
        env_overrides=_env_30_v20_security,
    ),
)

SCENARIO_BY_ID: dict[str, TrajectoryScenario] = {s.id: s for s in TRAJECTORY_SCENARIOS}
