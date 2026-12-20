"""Backwards-compatibility tests for the modularized `fl_studio_mcp.tools.mixer` package."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fl_studio_mcp.tools import mixer as mixer_tools

EXPECTED_SUBMODULES = ("_helpers", "_core", "_fx_eq", "_diagnostics", "_ai_mix", "_vocal")

EXPECTED_MIXER_TOOLS = (
    "mixer_count",
    "mixer_track_info",
    "mixer_all_tracks",
    "mixer_set_volume",
    "mixer_set_pan",
    "mixer_mute",
    "mixer_solo",
    "mixer_arm",
    "mixer_set_name",
    "mixer_set_color",
    "mixer_bulk",
    "mixer_organize",
    "mixer_set_stereo_separation",
    "mixer_set_send_level",
    "mixer_route",
    "mixer_fx_slots",
    "mixer_set_slot",
    "mixer_set_slots_enabled",
    "mixer_load_effect",
    "mixer_peaks",
    "mixer_set_volume_db",
    "mixer_peak_watch",
    "mixer_diagnose",
    "mixer_select",
    "mixer_get_eq",
    "mixer_set_eq_band",
    "mixer_link_to_channel",
    "mix_checkpoint_save",
    "mix_checkpoint_delete",
    "mix_checkpoint_list",
    "mix_checkpoint_diff",
    "mix_checkpoint_restore",
    "mixer_gain_stage",
    "mixer_list_intents",
    "mixer_apply_intent",
    "mixer_list_chains",
    "mixer_apply_chain",
    "mixer_listen",
    "mixer_compare_masking",
    "mixer_setup_sidechain",
    "mixer_setup_send",
    "mixer_auto_fix",
    "mixer_auto_match_reference",
    "mixer_auto_unmask",
    "mixer_fit_eq2_master",
    "mixer_analyze_sections",
    "mixer_balance",
    "mixer_bounce_stems",
    "mixer_vocal_chain",
    "mixer_vocal_balance",
    "mixer_critique_mix",
    "mixer_converge_mix",
    "mixer_match_reference",
)


class _RecordingRegistrar:
    """Minimal registrar that records exact registration order and functions."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.tools: dict[str, Any] = {}
        self.meta: dict[str, tuple[str, str, dict[str, Any]]] = {}

    def read(self, title: str, **kwargs: Any):
        def _dec(fn: Any) -> Any:
            self.order.append(fn.__name__)
            self.tools[fn.__name__] = fn
            self.meta[fn.__name__] = ("read", title, kwargs)
            return fn

        return _dec

    def write(self, title: str, **kwargs: Any):
        def _dec(fn: Any) -> Any:
            self.order.append(fn.__name__)
            self.tools[fn.__name__] = fn
            self.meta[fn.__name__] = ("write", title, kwargs)
            return fn

        return _dec


def _register_all() -> _RecordingRegistrar:
    reg = _RecordingRegistrar()
    mixer_tools.register(reg)
    return reg


def test_mixer_is_package_with_expected_submodules():
    assert hasattr(mixer_tools, "__path__"), "fl_studio_mcp.tools.mixer must be a package"
    assert Path(mixer_tools.__file__).name == "__init__.py"
    pkg_dir = Path(mixer_tools.__file__).parent
    for sub in EXPECTED_SUBMODULES:
        mod = importlib.import_module(f"fl_studio_mcp.tools.mixer.{sub}")
        assert getattr(mixer_tools, sub) is mod
        assert (pkg_dir / f"{sub}.py").is_file()


def test_mixer_registers_exact_53_tools_in_canonical_order():
    reg = _register_all()
    assert len(reg.order) == 53
    assert tuple(reg.order) == EXPECTED_MIXER_TOOLS
    assert tuple(mixer_tools._TOOL_ORDER) == EXPECTED_MIXER_TOOLS


def test_mixer_package_exports_legacy_helpers_and_dependencies():
    required_attrs = (
        "time",
        "get_client",
        "live_audio",
        "closed_loop_mix",
        "ears_pro",
        "fx_chains",
        "fx_intents",
        "mix_balance",
        "vocal_engine",
        "session_console",
        "mcp_ux",
        "mix_session",
        "mix_doctor",
        "mix_macros",
        "mix_converge",
        "PEAK_SAMPLE_INTERVAL",
        "METER_SETTLE",
        "AUDIO_EXTRA_HINT",
        "EQ2_WIDTH_NOTE",
        "_PREFLIGHT_BULK_PATTERN",
        "_compile_bulk_pattern",
        "_bulk_match",
        "_organize_plan",
        "_watch_peaks",
        "_section",
        "_stage_preset",
        "_confirm_destructive_action",
        "_restore_solo_mute",
        "_capture_live_section",
        "_apply_eq2_limiter_plan",
        "_read_eq2_limiter_state",
        "_audio_deps_error",
        "_parse_display",
        "_compare_masking_impl",
        "register",
    )
    for attr in required_attrs:
        assert hasattr(mixer_tools, attr), f"Missing export on tools.mixer: {attr}"


def test_monkeypatch_get_client_respected_across_submodules(monkeypatch):
    calls: list[tuple[str, dict[str, Any]]] = []

    class StubClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            calls.append((action, params))
            if action == "mixer.count":
                return {"count": 17, "inserts": 16}
            if action == "mixer.fxSlots":
                return {"track": params["track"], "slots": [], "slots_enabled": True}
            if action == "mixer.peaks":
                return {"tracks": [{"track": 0, "left": 0.5, "right": 0.25}]}
            if action == "mixer.snapshot":
                return {"tracks": [{"index": 0, "name": "Master", "volume_db": 0.0}], "routing_known": True}
            return {"ok": True}

    monkeypatch.setattr(mixer_tools, "get_client", lambda: StubClient())
    reg = _register_all()

    assert reg.tools["mixer_count"]()["count"] == 17  # _core
    assert reg.tools["mixer_fx_slots"](track=1)["track"] == 1  # _fx_eq
    peaks = reg.tools["mixer_peaks"]()  # _diagnostics
    assert peaks["tracks"][0]["clipping"] is False
    assert [action for action, _ in calls] == ["mixer.count", "mixer.fxSlots", "mixer.peaks"]


def test_monkeypatch_live_audio_respected_in_helpers_and_submodules(monkeypatch, tmp_path):
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    wav_a.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    wav_b.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    wav_iter = iter([wav_a, wav_b])
    capture_calls: list[dict[str, Any]] = []
    masking_calls: list[tuple[str, str]] = []

    def fake_capture_live(seconds: float, **kwargs: Any) -> dict[str, Any]:
        capture_calls.append({"seconds": seconds, **kwargs})
        return {"ok": True, "path": str(next(wav_iter)), "temporary": False, "silent_capture": False}

    def fake_analyze_masking(path_a: str, path_b: str, **kwargs: Any) -> dict[str, Any]:
        masking_calls.append((path_a, path_b))
        return {"ok": True, "overall_overlap": 0.42, "clashes": []}

    class StubClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master", "is_muted": False, "is_solo": False},
                        {"index": 1, "name": "Kick", "is_muted": False, "is_solo": False},
                        {"index": 2, "name": "Bass", "is_muted": False, "is_solo": False},
                    ]
                }
            if action == "transport.status":
                return {"is_playing": True, "is_recording": False, "loop_mode": "song", "position_ticks": 0}
            return {"ok": True}

        def call_batch(self, items: list[Any]) -> list[dict[str, Any]]:
            return [{"ok": True} for _ in items]

    monkeypatch.setattr(mixer_tools, "get_client", lambda: StubClient())
    monkeypatch.setattr(
        mixer_tools,
        "live_audio",
        SimpleNamespace(capture_live=fake_capture_live, analyze_masking=fake_analyze_masking),
    )
    monkeypatch.setattr(mixer_tools.time, "sleep", lambda _: None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())

    reg = _register_all()
    res = reg.tools["mixer_compare_masking"](track_a=1, track_b=2, seconds=1.0)
    assert res["ok"] is True
    assert res["overall_overlap"] == 0.42
    assert len(capture_calls) == 2
    assert masking_calls == [(str(wav_a), str(wav_b))]


def test_monkeypatch_mix_balance_respected_in_ai_mix(monkeypatch, tmp_path):
    seen: list[dict[str, Any]] = []

    fake_mix_balance = SimpleNamespace(
        _resolve_profile=lambda p: p,
        _validate_bar_range=lambda s, e: None,
        infer_mixer_roles=lambda tracks, channels, memory_roles=None: {},
        balance_mix_live=lambda client, capture_fn, **kw: seen.append({"kind": "balance", **kw}) or {
            "ok": True, "profile": kw["profile"], "dry_run": kw["dry_run"], "adjustments": [],
        },
        bounce_live_stems=lambda client, capture_fn, **kw: seen.append({"kind": "bounce", **kw}) or {
            "ok": True, "stems": [], "output_dir": kw["output_dir"],
        },
    )

    class StubClient:
        def call(self, action: str, **params: Any) -> dict[str, Any]:
            return {}

    monkeypatch.setattr(mixer_tools, "get_client", lambda: StubClient())
    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "_load_live_memory_roles", lambda client: None)
    monkeypatch.setattr(mixer_tools, "mix_balance", fake_mix_balance)

    reg = _register_all()
    bal = reg.tools["mixer_balance"](profile="dnb", dry_run=True)
    assert bal["ok"] is True and bal["profile"] == "dnb"
    bnc = reg.tools["mixer_bounce_stems"](output_dir=str(tmp_path))
    assert bnc["ok"] is True and bnc["output_dir"] == str(tmp_path)
    assert [entry["kind"] for entry in seen] == ["balance", "bounce"]


def test_monkeypatch_vocal_engine_respected_in_vocal(monkeypatch, tmp_path):
    vox = tmp_path / "vox.wav"
    beat = tmp_path / "beat.wav"
    vox.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    beat.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    seen: list[str] = []

    fake_vocal = SimpleNamespace(
        measure_vocal_sibilance=lambda path: seen.append(f"sib:{path}") or {"severity": "low", "peak_hz": 6800.0},
        plan_vocal_chain=lambda **kw: seen.append(f"plan:{kw['style']}") or {"ok": True, "chain": [], "style": kw["style"]},
        measure_vocal_balance=lambda vp, bp, style="modern_pop": seen.append(f"bal:{style}") or {
            "ok": True, "recommended_vocal_shift_db": 1.5,
        },
    )

    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "vocal_engine", fake_vocal)

    reg = _register_all()
    chain_out = reg.tools["mixer_vocal_chain"](track=3, style="airy_rnb", audio_path=str(vox), dry_run=True)
    assert chain_out["ok"] is True
    assert chain_out["sibilance"]["peak_hz"] == 6800.0

    bal_out = reg.tools["mixer_vocal_balance"](vocal_audio_path=str(vox), beat_audio_path=str(beat), style="rap_dry")
    assert bal_out["ok"] is True
    assert bal_out["mode"] == "offline_files"
    assert bal_out["recommended_vocal_shift_db"] == 1.5
    assert seen == [f"sib:{vox}", "plan:airy_rnb", "bal:rap_dry"]


def test_monkeypatch_ears_pro_respected_in_fx_eq_and_diagnostics(monkeypatch, tmp_path):
    wav = tmp_path / "master.wav"
    wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVE")
    seen: list[str] = []

    fake_ears = SimpleNamespace(
        EQ2_PLUGIN="Fruity Parametric EQ 2",
        LIMITER_PLUGIN="Fruity Limiter",
        plan_eq2_limiter_iteration=lambda audio_path, target, **kw: seen.append(f"eq2:{target}") or {
            "ok": True, "eq": {"edits": []}, "limiter": {"ceiling_db": -1.0}, "converged": True,
        },
        analyze_sections=lambda audio_path, **kw: seen.append(f"sec:{kw['bpm']}") or {
            "ok": True, "sections": [], "flags": [],
        },
    )

    monkeypatch.setattr(mixer_tools, "_audio_deps_error", lambda: None)
    monkeypatch.setattr(mixer_tools, "ears_pro", fake_ears)
    monkeypatch.setattr(mixer_tools.session_console, "record_sections", lambda *a, **kw: None)

    reg = _register_all()
    eq_out = reg.tools["mixer_fit_eq2_master"](audio_path=str(wav), target="modern_trap", apply=False)
    assert eq_out["ok"] is True and eq_out["converged"] is True

    sec_out = reg.tools["mixer_analyze_sections"](audio_path=str(wav), bpm=128.0)
    assert sec_out["ok"] is True
    assert seen == ["eq2:modern_trap", "sec:128.0"]


def test_live_audio_none_patch_falls_back_gracefully(monkeypatch):
    from fl_studio_mcp import live_audio as real_live_audio

    monkeypatch.setattr(mixer_tools, "live_audio", None)
    assert mixer_tools._helpers._get_live_audio() is real_live_audio
