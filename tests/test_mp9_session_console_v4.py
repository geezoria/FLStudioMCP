"""Wave MP9-1 tests: Session Console 4.0 Studio Companion UI/UX, cross-process
reference-match & delivery-compliance telemetry, live mixer/health backend,
strict allowlist least-privilege security, XSS/CSP integrity, and <150 B SSE meters.
"""

from __future__ import annotations

import http.client
import json
import math
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from fl_studio_mcp import (
    bridge_client,
    console_server,
    session_console,
    setup_service,
    state_store,
)


def _http_req(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> tuple[int, dict[str, str], bytes]:
    parsed = urllib.request.urlparse(url)
    conn = http.client.HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port or 80, timeout=5.0)
    try:
        target = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        conn.request(method, target, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


def _sample_ref_match_report() -> dict[str, Any]:
    return {
        "ok": True,
        "mix_path": "/studio/NightDrive.flp",
        "reference_path": "/refs/ProRef_Master.wav",
        "platform": "spotify",
        "match_score": 84.76,
        "sub_scores": {
            "tonal": 82.0,
            "stereo": 88.5,
            "dynamics": 90.0,
            "loudness": 79.0,
            "mono_safety": 95.0,
        },
        "deltas": {
            "low_end_mono_safe": True,
            "bands": {
                "sub": {"mix_relative_db": -8.2, "reference_relative_db": -8.5, "tonal_delta_db": 0.3, "mix_stereo_width": 0.08, "reference_stereo_width": 0.07},
                "low_bass": {"mix_relative_db": -6.0, "reference_relative_db": -7.1, "tonal_delta_db": 1.1, "mix_stereo_width": 0.12},
                "upper_bass": {"mix_relative_db": -9.5, "reference_relative_db": -10.0, "tonal_delta_db": 0.5, "mix_stereo_width": 0.24},
                "low_mid": {"mix_relative_db": -10.2, "reference_relative_db": -12.6, "tonal_delta_db": 2.4, "mix_stereo_width": 0.41},
                "mid": {"mix_relative_db": -11.4, "reference_relative_db": -11.0, "tonal_delta_db": -0.4, "mix_stereo_width": 0.52},
                "presence": {"mix_relative_db": -14.8, "reference_relative_db": -13.0, "tonal_delta_db": -1.8, "mix_stereo_width": 0.63},
                "air": {"mix_relative_db": -19.5, "reference_relative_db": -18.0, "tonal_delta_db": -1.5, "mix_stereo_width": 0.72},
            },
        },
        "actions": [
            {"category": "eq", "priority": 1, "band": "low_mid", "delta": 2.4, "summary": f"Action {i}", "recommended_move": f"Move {i}"}
            for i in range(8)
        ],
    }


def _sample_delivery_pack_report() -> dict[str, Any]:
    return {
        "ok": True,
        "flp_path": "/studio/NightDrive.flp",
        "master_wav": "/out/NightDrive_master.wav",
        "platform": "spotify",
        "audio_metrics": {
            "integrated_lufs": -13.8,
            "true_peak_dbtp": -1.1,
            "mono_loss_db": -0.7,
            "low_end_mono_loss_db": -0.4,
            "dc_offset": 0.00012,
        },
        "delivery_compliance": {
            "target_platform": "spotify",
            "issues": ["Club master requires higher loudness."],
            "platforms": {
                "spotify": {"status": "pass", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0, "loudness_penalty_db": -0.2, "true_peak_ok": True, "notes": ["Ready"]},
                "apple_music": {"status": "pass", "target_lufs": -16.0, "max_true_peak_dbtp": -1.0, "loudness_penalty_db": -2.2, "true_peak_ok": True, "notes": []},
                "youtube": {"status": "pass", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0, "loudness_penalty_db": -0.2, "true_peak_ok": True, "notes": []},
                "soundcloud": {"status": "pass", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0, "loudness_penalty_db": -0.2, "true_peak_ok": True, "notes": []},
                "club": {"status": "warn", "target_lufs": -8.0, "max_true_peak_dbtp": -0.5, "lufs_delta_db": -5.8, "true_peak_ok": True, "notes": ["Quieter than club master"]},
            },
        },
    }


# ---------------------------------------------------------------------------
# 1. Cross-Process Telemetry Recorders + NaN / Size Clamping
# ---------------------------------------------------------------------------


def test_record_reference_match_and_delivery_compliance_persist_and_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "mp9_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    session_console.clear_telemetry()

    try:
        # 1a. Record reference match -> stores 7 bands, caps actions at 5, extracts reference_name, persists atomically.
        rm = session_console.record_reference_match(_sample_ref_match_report())
        assert rm is not None
        assert rm["match_score"] == 84.8
        assert rm["platform"] == "spotify"
        assert rm["reference_name"] == "ProRef_Master.wav"
        assert len(rm["bands"]) == 7
        assert [b["key"] for b in rm["bands"]] == list(session_console.STUDIO_BAND_KEYS)
        assert len(rm["actions"]) == 5
        assert isinstance(rm["updated_at"], float)

        # 1b. Record delivery compliance -> unwraps export_delivery_pack shape and derives all 6 studio platforms!
        dc = session_console.record_delivery_compliance(_sample_delivery_pack_report())
        assert dc is not None
        assert dc["source"] == "NightDrive_master.wav"
        assert dc["integrated_lufs"] == -13.8
        assert dc["true_peak_dbtp"] == -1.1
        assert dc["mono_loss_db"] == -0.7
        assert dc["dc_offset"] == pytest.approx(0.00012)
        assert list(dc["platforms"].keys()) == ["spotify", "apple_music", "youtube", "tidal", "soundcloud", "club"]
        assert dc["platforms"]["spotify"]["status"] == "pass"
        assert dc["platforms"]["tidal"]["status"] == "pass"
        assert dc["platforms"]["club"]["status"] == "warn"
        assert isinstance(dc["updated_at"], float)

        # 1c. Simulate peer process: wipe in-memory cache and verify disk reload via latest_telemetry & build_console_state!
        with session_console._TELEMETRY_LOCK:
            session_console._TELEMETRY.clear()
            session_console._TELEMETRY_TS.clear()

        reloaded = session_console.latest_telemetry()
        assert reloaded["reference_match"]["match_score"] == 84.8
        assert len(reloaded["reference_match"]["bands"]) == 7
        assert reloaded["delivery_compliance"]["integrated_lufs"] == -13.8
        assert len(reloaded["delivery_compliance"]["platforms"]) == 6

        built = session_console.build_console_state({"project": {"name": "Merged"}})
        assert built["reference_match"]["reference_name"] == "ProRef_Master.wav"
        assert built["delivery_compliance"]["source"] == "NightDrive_master.wav"

        # 1d. NaN / Inf / out-of-range / oversized string clamping never crashes and keeps JSON strict allow_nan=False!
        wild_rm = session_console.record_reference_match({
            "match_score": 999.0,
            "reference_name": "R" * 400,
            "platform": "spotify",
            "bands": {
                "sub": {
                    "mix_relative_db": math.nan,
                    "reference_relative_db": -math.inf,
                    "tonal_delta_db": math.inf,
                    "mix_stereo_width": 2.5,
                },
            },
            "actions": [{"summary": "A" * 500, "recommended_move": "M" * 500, "delta": math.nan}],
        })
        assert wild_rm is not None
        assert wild_rm["match_score"] == 100.0
        assert len(wild_rm["reference_name"]) <= 120
        assert wild_rm["bands"][0]["mix_relative_db"] is None
        assert wild_rm["bands"][0]["tonal_delta_db"] is None
        assert wild_rm["bands"][0]["mix_stereo_width"] == 1.0
        assert len(wild_rm["actions"][0]["summary"]) <= 220
        assert wild_rm["actions"][0].get("delta") is None
        json.dumps(wild_rm, allow_nan=False)

        wild_dc = session_console.record_delivery_compliance({
            "source": "S" * 400,
            "integrated_lufs": math.nan,
            "true_peak_dbtp": math.inf,
            "mono_loss_db": -999.0,
            "dc_offset": 5.0,
            "platforms": {
                "tidal_amazon": {"status": "PASS", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0, "notes": ["N" * 400]},
                "club_dj": {"status": "BOGUS", "target_lufs": -8.0, "max_true_peak_dbtp": -0.5},
            },
        })
        assert wild_dc is not None
        assert wild_dc["integrated_lufs"] is None
        assert wild_dc["true_peak_dbtp"] is None
        assert wild_dc["mono_loss_db"] == -60.0
        assert wild_dc["dc_offset"] == 1.0
        assert len(wild_dc["source"]) <= 120
        assert wild_dc["platforms"]["tidal"]["status"] == "pass"
        assert len(wild_dc["platforms"]["tidal"]["notes"][0]) <= 180
        assert wild_dc["platforms"]["club"]["status"] == "warn"
        json.dumps(wild_dc, allow_nan=False)

        # 1e. Unusable inputs return None without clobbering existing telemetry.
        assert session_console.record_reference_match({}) is None
        assert session_console.record_reference_match("not-a-dict") is None  # type: ignore[arg-type]
        assert session_console.record_delivery_compliance({}) is None
        assert session_console.record_delivery_compliance(None) is None  # type: ignore[arg-type]
        assert session_console.latest_telemetry()["reference_match"]["match_score"] == 100.0
    finally:
        session_console.clear_telemetry()


# ---------------------------------------------------------------------------
# 2. Strict Allowlist & Least-Privilege Security on POST /api/action
# ---------------------------------------------------------------------------


def test_console_server_allowlist_and_least_privilege_for_v4_controls() -> None:
    # Allowed flat + compact Studio Console 4.0 actions.
    allowed_cases = [
        ("mixer_mute", {"track": 0, "muted": True}),
        ("mixer_mute", {"track": 500, "muted": False}),
        ("mixer_solo", {"track": 1, "solo": True}),
        ("mixer_solo", {"track": 16, "solo": False}),
        ("mixer_set_volume_db", {"track": 0, "db": 0.0}),
        ("mixer_set_volume_db", {"track": 4, "db": -60.0}),
        ("mixer_set_volume_db", {"track": 4, "db": 5.6}),
        ("fl_mixer", {"action": "mute", "args": {"track": 2, "muted": True}}),
        ("fl_mixer", {"action": "solo", "args": {"track": 2, "solo": False}}),
        ("fl_mixer", {"action": "set_volume_db", "args": {"track": 2, "db": -3.5}}),
        ("fl_setup", {"action": "self_test"}),
        ("fl_setup", {"action": "self_test", "test_audio_loopback": False}),
        ("fl_setup", {"action": "self_test", "test_audio_loopback": True}),
        ("fl_project", {"action": "setup", "args": {"action": "self_test"}}),
    ]
    for name, args in allowed_cases:
        assert console_server.is_action_allowed(name, args), f"Expected allowed: {name} {args}"

    # Strictly REJECTED (least-privilege mutations, out-of-range, wrong types, NaN/Inf, unknown keys).
    rejected_cases: list[tuple[str, dict[str, Any]]] = [
        # fl_setup least-privilege: ONLY action=='self_test' allowed!
        ("fl_setup", {"action": "fix"}),
        ("fl_setup", {"action": "install_bridge"}),
        ("fl_setup", {"action": "update_bridge"}),
        ("fl_setup", {"action": "check"}),
        ("fl_setup", {}),
        ("fl_setup", {"action": "self_test", "test_audio_loopback": "yes"}),
        ("fl_setup", {"action": "self_test", "dry_run": False}),
        ("fl_setup", {"action": "self_test", "extra": 1}),
        ("fl_project", {"action": "setup", "args": {}}),
        ("fl_project", {"action": "setup", "args": {"action": "fix"}}),
        # mixer_mute bounds & types
        ("mixer_mute", {"track": -1, "muted": True}),
        ("mixer_mute", {"track": 501, "muted": True}),
        ("mixer_mute", {"track": True, "muted": True}),
        ("mixer_mute", {"track": "1", "muted": True}),
        ("mixer_mute", {"track": 1, "muted": "true"}),
        ("mixer_mute", {"track": 1, "muted": 1}),
        ("mixer_mute", {"track": 1}),
        ("mixer_mute", {"track": 1, "muted": True, "unknown": 1}),
        # mixer_solo bounds & types
        ("mixer_solo", {"track": -1, "solo": True}),
        ("mixer_solo", {"track": 501, "solo": False}),
        ("mixer_solo", {"track": 1, "solo": None}),
        ("mixer_solo", {"track": 1, "solo": True, "mode": 3}),
        # mixer_set_volume_db bounds, NaN/Inf, bool, unknown keys
        ("mixer_set_volume_db", {"track": -1, "db": 0.0}),
        ("mixer_set_volume_db", {"track": 501, "db": 0.0}),
        ("mixer_set_volume_db", {"track": 1, "db": -60.1}),
        ("mixer_set_volume_db", {"track": 1, "db": 5.61}),
        ("mixer_set_volume_db", {"track": 1, "db": math.nan}),
        ("mixer_set_volume_db", {"track": 1, "db": math.inf}),
        ("mixer_set_volume_db", {"track": 1, "db": -math.inf}),
        ("mixer_set_volume_db", {"track": 1, "db": True}),
        ("mixer_set_volume_db", {"track": 1, "db": "-3.0"}),
        ("mixer_set_volume_db", {"track": 1, "db": 0.0, "extra": 1}),
        # Disallowed fl_mixer compact actions
        ("fl_mixer", {"action": "load_effect", "args": {"track": 1, "name": "Limiter"}}),
        ("fl_mixer", {"action": "apply_chain", "args": {"track": 0, "chain": "master_gentle"}}),
    ]
    for name, args in rejected_cases:
        assert not console_server.is_action_allowed(name, args), f"Expected rejected: {name} {args}"

    # Verify real loopback HTTP POST /api/action returns 403 for rejected mutations & 200 for allowed ones!
    dispatched: list[tuple[str, dict[str, Any]]] = []

    def _dispatcher(name: str, args: dict[str, Any]) -> dict[str, Any]:
        dispatched.append((name, args))
        return {"ok": True}

    with console_server.ConsoleServer(
        port=0,
        dispatcher=_dispatcher,
        state_provider=lambda _pp: {"ok": True, "resource_uri": session_console.CONSOLE_RESOURCE_URI},
    ) as srv:
        for bad_payload in (
            {"name": "fl_setup", "arguments": {"action": "fix"}},
            {"name": "mixer_set_volume_db", "arguments": {"track": 1, "db": 99.0}},
            {"name": "mixer_mute", "arguments": {"track": 999, "muted": True}},
            {"name": "mixer_solo", "arguments": {"track": 1, "solo": True, "evil": 1}},
        ):
            st, _, raw = _http_req(
                f"{srv.url}api/action",
                method="POST",
                headers={"Content-Type": "application/json", console_server.TOKEN_HEADER: srv.token},
                body=json.dumps(bad_payload).encode("utf-8"),
            )
            assert st == 403, (bad_payload, st)
            assert json.loads(raw) == {"ok": False, "error": "action_not_allowed"}
        assert dispatched == []

        for ok_payload in (
            {"name": "mixer_mute", "arguments": {"track": 2, "muted": True}},
            {"name": "mixer_solo", "arguments": {"track": 2, "solo": False}},
            {"name": "mixer_set_volume_db", "arguments": {"track": 2, "db": -4.5}},
            {"name": "fl_setup", "arguments": {"action": "self_test", "test_audio_loopback": False}},
        ):
            st, _, raw = _http_req(
                f"{srv.url}api/action",
                method="POST",
                headers={"Content-Type": "application/json", console_server.TOKEN_HEADER: srv.token},
                body=json.dumps(ok_payload).encode("utf-8"),
            )
            assert st == 200, (ok_payload, st, raw)
            assert json.loads(raw)["ok"] is True
        assert len(dispatched) == 4


# ---------------------------------------------------------------------------
# 3. Direct Dispatch, Live Mixer Tracks & Cached Studio Health
# ---------------------------------------------------------------------------


def test_collect_console_state_live_mixer_and_cached_health_and_direct_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_console.clear_telemetry()
    console_server._invalidate_mixer_cache()
    console_server._invalidate_health_cache()

    mixer_calls: list[tuple[str, dict[str, Any]]] = []
    tracks_data = [
        {"index": i, "name": "Master" if i == 0 else f"Track {i}", "volume_db": -float(i), "is_muted": False, "is_solo": False, "color": "#5AB0F0"}
        for i in range(25)
    ]

    class _FakeBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, cmd: str, **kwargs: Any) -> dict[str, Any]:
            mixer_calls.append((cmd, kwargs))
            if cmd == "project.metadata":
                return {"title": "StudioMix", "tempo": 130.0, "is_playing": False, "is_recording": False, "fl_version": "26.2.0"}
            if cmd == "mixer.allTracks":
                return {"tracks": tracks_data}
            if cmd == "mixer.mute":
                tracks_data[kwargs["track"]]["is_muted"] = kwargs["muted"]
                return dict(tracks_data[kwargs["track"]])
            if cmd == "mixer.solo":
                tracks_data[kwargs["track"]]["is_solo"] = kwargs["solo"]
                return dict(tracks_data[kwargs["track"]])
            if cmd == "mixer.setVolumeDb":
                tracks_data[kwargs["track"]]["volume_db"] = kwargs["db"]
                return {"track": kwargs["track"], "expected_db": kwargs["db"], "clamped": False}
            if cmd == "mixer.trackInfo":
                return dict(tracks_data[kwargs["track"]])
            return {"ok": True}

    fake = _FakeBridge()
    monkeypatch.setattr(bridge_client, "get_client", lambda: fake)

    wake_probes = [0]
    monkeypatch.setattr(setup_service, "_wake_port", lambda: (wake_probes.__setitem__(0, wake_probes[0] + 1) or "fLMCP", ["fLMCP"]))
    monkeypatch.setattr(setup_service, "capture_backends", lambda: {"wasapi_process": {"available": True}})
    monkeypatch.setattr(setup_service, "_script_pairs", lambda: ({"state": "up_to_date"}, {"state": "up_to_date"}))
    from fl_studio_mcp import cli, fl_windows

    monkeypatch.setattr(cli, "patch_mine_status", lambda: {"exists": True, "patches": 312})
    monkeypatch.setattr(fl_windows, "open_dialogs", lambda: ["Welcome to FL Studio"])

    # First collect hits mixer + health probes, caps mixer_tracks at 17, flags welcome_modal_open.
    snap1 = console_server.collect_console_state()
    assert len(snap1["mixer_tracks"]) == 17
    assert snap1["mixer_tracks"][0]["index"] == 0
    assert snap1["health"]["bridge_online"] is True
    assert snap1["health"]["welcome_modal_open"] is True
    assert any(c["id"] == "welcome_modal" and c["status"] == "warn" for c in snap1["health"]["checks"])
    assert wake_probes[0] == 1

    # Immediate second collect uses 5s health TTL and 2s mixer TTL (zero extra probe calls!).
    all_tracks_before = sum(1 for c, _ in mixer_calls if c == "mixer.allTracks")
    snap2 = console_server.collect_console_state()
    assert len(snap2["mixer_tracks"]) == 17
    assert wake_probes[0] == 1, "Health probe should hit 5s TTL cache"
    assert sum(1 for c, _ in mixer_calls if c == "mixer.allTracks") == all_tracks_before, "Mixer tracks should hit 2s TTL cache"

    # Direct dispatch of mixer_mute, mixer_solo, mixer_set_volume_db & fl_setup(action='self_test')
    selftest_called: list[bool] = []
    monkeypatch.setattr(
        setup_service,
        "setup_self_test",
        lambda *, test_audio_loopback=False: (
            selftest_called.append(test_audio_loopback)
            or {
                "ok": True,
                "summary": "Self-test passed (5 pass, 0 warn)",
                "steps": [
                    {"step": "bridge_ping", "status": "pass", "summary": "Online 3.2 ms", "details": {"online": True, "fl_version": "26.2.0"}},
                    {"step": "midi_wake", "status": "pass", "summary": "fLMCP ready", "details": {"wake_port": "fLMCP"}},
                ],
            }
        ),
    )

    with console_server.ConsoleServer(port=0) as srv:
        r_mute = srv.dispatch("mixer_mute", {"track": 1, "muted": True})
        assert r_mute["is_muted"] is True
        r_solo = srv.dispatch("mixer_solo", {"track": 2, "solo": True})
        assert r_solo["is_solo"] is True
        r_vol = srv.dispatch("mixer_set_volume_db", {"track": 1, "db": -6.5})
        assert r_vol["volume_db"] == -6.5
        r_st = srv.dispatch("fl_setup", {"action": "self_test", "test_audio_loopback": True})
        assert r_st["ok"] is True
        assert selftest_called == [True]
        assert r_st["health"]["source"] == "self_test"
        # Health cache now reflects fresh self-test result!
        snap3 = console_server.collect_console_state()
        assert snap3["health"]["source"] == "self_test"
        assert snap3["mixer_tracks"][1]["is_muted"] is True
        assert snap3["mixer_tracks"][1]["volume_db"] == -6.5

    console_server._invalidate_mixer_cache()
    console_server._invalidate_health_cache()


# ---------------------------------------------------------------------------
# 4. build_console_html() CSP, XSS Escaping Across All New Fields, & <150 B SSE
# ---------------------------------------------------------------------------


def test_build_console_html_csp_xss_escaping_and_valid_compacted_js(tmp_path: Path) -> None:
    evil = "</script><img src=x onerror=alert(1)><!--\u2028\u2029"
    state = {
        "project": {"name": evil},
        "mixer_tracks": [
            {"index": 0, "name": evil, "volume_db": math.nan, "color": "javascript:alert(1)", "is_muted": False, "is_solo": False},
        ],
        "reference_match": {
            "match_score": 88.5,
            "platform": evil,
            "reference_name": evil,
            "bands": {
                "sub": {"mix_relative_db": -8.0, "reference_relative_db": -9.0, "tonal_delta_db": math.inf},
                "air": {"mix_relative_db": math.nan, "reference_relative_db": -18.0, "tonal_delta_db": math.inf},
            },
            "actions": [{"summary": evil, "recommended_move": evil}],
        },
        "delivery_compliance": {
            "source": evil,
            "integrated_lufs": -14.0,
            "true_peak_dbtp": math.nan,
            "platforms": {"spotify": {"status": "pass", "notes": [evil]}},
        },
        "health": {
            "bridge_online": True,
            "fl_version": evil,
            "open_dialogs": [evil],
            "checks": [{"id": "c1", "label": evil, "status": "warn", "summary": evil, "hint": evil}],
        },
    }

    # Iframe mode: strict CSP (no connect-src), zero raw HTML injection, NaN/Inf sanitized, valid JS.
    iframe_html = session_console.build_console_html(state)
    assert session_console.CONSOLE_CSP_META in iframe_html
    assert "connect-src" not in iframe_html
    assert "<img" not in iframe_html
    assert "<!--" not in iframe_html
    assert "\u2028" not in iframe_html and "\u2029" not in iframe_html
    assert iframe_html.count("</script>") == 2
    assert "innerHTML" not in iframe_html and "insertAdjacentHTML" not in iframe_html and "document.write" not in iframe_html

    embedded = json.loads(
        iframe_html.split('<script type="application/json" id="flmcp-initial-state">', 1)[1].split("</script>", 1)[0]
    )
    assert embedded["mixer_tracks"][0]["color"] == "#636C71"
    assert embedded["mixer_tracks"][0]["volume_db"] is None
    assert embedded["delivery_compliance"]["true_peak_dbtp"] is None
    assert embedded["reference_match"]["bands"][0]["tonal_delta_db"] == 1.0
    assert embedded["reference_match"]["bands"][1]["mix_relative_db"] is None
    assert embedded["reference_match"]["bands"][1]["tonal_delta_db"] is None

    # Standalone mode: adds connect-src 'self' and stays valid JS under node --check.
    standalone_html = session_console.build_console_html(
        state, standalone_api={"baseUrl": "", "token": "tok-mp9", "sseCookieAuth": True},
    )
    assert session_console.CONSOLE_STANDALONE_CSP_META in standalone_html
    assert "connect-src 'self'" in standalone_html
    assert standalone_html.count("</script>") == 2

    if shutil.which("node"):
        script_text = standalone_html.rsplit("<script>", 1)[1].split("</script>", 1)[0]
        js_file = tmp_path / "mp9_console.js"
        js_file.write_text(script_text, encoding="utf-8")
        proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, proc.stderr


def test_delta_sse_event_meters_stays_under_150_bytes_with_v4_telemetry_populated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_dir = tmp_path / "mp9_sse_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "1")
    monkeypatch.setattr(console_server, "SSE_WATCH_POLL_SEC", 0.05)
    monkeypatch.setattr(console_server, "SSE_WATCH_PLAYING_POLL_SEC", 0.05)
    monkeypatch.setattr(console_server, "SSE_WATCH_IDLE_POLL_SEC", 0.05)
    session_console.clear_telemetry()
    console_server._invalidate_mixer_cache()
    console_server._invalidate_health_cache()

    try:
        # Populate rich v4 telemetry (7-band reference match + 6-platform delivery compliance).
        session_console.record_reference_match(_sample_ref_match_report())
        session_console.record_delivery_compliance(_sample_delivery_pack_report())

        live_meta: dict[str, Any] = {
            "title": "FastMeters",
            "tempo": 128.0,
            "is_playing": True,
            "is_recording": False,
            "bar": 4,
            "peak_l": 0.5,
            "peak_r": 0.4,
        }

        class _FastBridge:
            def is_connected(self) -> bool:
                return True

            def call(self, cmd: str, **_kw: Any) -> dict[str, Any]:
                if cmd == "project.metadata":
                    return dict(live_meta)
                if cmd == "mixer.allTracks":
                    return {"tracks": [{"index": 0, "name": "Master", "volume_db": 0.0, "is_muted": False, "is_solo": False}]}
                return {}

        monkeypatch.setattr(bridge_client, "get_client", lambda: _FastBridge())

        # Direct helper check: delta payload < 150 B and contains ONLY transport + meters!
        delta = console_server._build_live_meters_delta((True, live_meta))
        delta_bytes = len(json.dumps(delta, separators=(",", ":")).encode("utf-8"))
        assert set(delta.keys()) == {"transport", "meters"}
        assert delta_bytes < 150, f"Delta meters frame must be < 150 B, got {delta_bytes} B: {delta}"

        # Live loopback SSE stream emits < 150 B `event: meters` frame without v4 payload bloat.
        got_meters = threading.Event()
        meters_frames: list[tuple[dict[str, Any], int]] = []
        with console_server.ConsoleServer(port=0, sse_heartbeat_sec=5.0) as srv:
            def _reader() -> None:
                req = urllib.request.Request(
                    f"{srv.url}api/events",
                    headers={console_server.TOKEN_HEADER: srv.token, "Accept": "text/event-stream"},
                )
                cur_ev = "message"
                try:
                    with urllib.request.urlopen(req, timeout=5.0) as resp:
                        for raw_line in resp:
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if line.startswith("event:"):
                                cur_ev = line.split(":", 1)[1].strip()
                            elif line.startswith("data:"):
                                raw_json = line.split(":", 1)[1].strip()
                                if cur_ev == "meters":
                                    meters_frames.append((json.loads(raw_json), len(raw_json.encode("utf-8"))))
                                    got_meters.set()
                                    break
                except Exception:  # noqa: BLE001
                    got_meters.set()

            th = threading.Thread(target=_reader, daemon=True)
            th.start()
            # Keep the meters moving, as playback does: a change that lands before the first poll goes
            # out with the full state instead of as a delta.
            deadline = time.monotonic() + 10.0
            while not got_meters.wait(timeout=0.12) and time.monotonic() < deadline:
                live_meta.update({"bar": live_meta["bar"] % 9 + 1, "peak_l": 0.75, "peak_r": 0.6})
            assert got_meters.is_set(), "Expected live event: meters delta frame"
            th.join(timeout=2.0)

        assert meters_frames, "Expected at least one event: meters frame"
        payload, size_b = meters_frames[0]
        assert set(payload.keys()) == {"transport", "meters"}
        assert size_b < 150, f"SSE event: meters frame must be < 150 B, got {size_b} B: {payload}"
    finally:
        session_console.clear_telemetry()
        console_server._invalidate_mixer_cache()
        console_server._invalidate_health_cache()


def test_mp91_selftest_name_key_welcome_offline_overflow_and_mixer_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave MP9.1 whole-product regressions: real setup_service._step() `name` key, offline
    Welcome wizard detection, 400-digit int OverflowError -> 403, <150B full meters delta,
    and console mixer edit journaling with exact-inverse rollback."""
    from fl_studio_mcp import action_journal, cli, fl_windows, setup_service
    from fl_studio_mcp.server import build_app
    from anyio import run
    from mcp.client import Client

    state_dir = tmp_path / "mp91_state"
    monkeypatch.setenv(state_store.STATE_DIR_ENV, str(state_dir))
    monkeypatch.setenv(state_store.PERSIST_STATE_ENV, "0")
    console_server._invalidate_health_cache()
    console_server._invalidate_mixer_cache()

    # 1. Real setup_service._step() emits "name" (not "step"): _health_from_self_test must preserve labels & metadata!
    real_steps = [
        setup_service._step("bridge_files", "pass", "Bridge up to date"),
        setup_service._step("midi_wake", "pass", "Wake port ready", details={"wake_port": "fLMCP"}),
        setup_service._step(
            "bridge_ping",
            "pass",
            "Online",
            details={"online": True, "fl_version": "26.2.0 [5858]", "api_version": 45},
        ),
        setup_service._step(
            "capture_backend",
            "pass",
            "WASAPI available",
            details={"wasapi_process": {"available": True}},
        ),
        setup_service._step("patch_mine", "pass", "1234 presets", details={"patches": 1234}),
        setup_service._step(
            "piano_roll_diagnostics",
            "warn",
            "Dialog open",
            details={"diagnostics": {"open_dialogs": ["Welcome to FL Studio"]}},
        ),
    ]
    health = console_server._health_from_self_test({"ok": True, "steps": real_steps})
    assert health["bridge_online"] is True
    assert health["fl_version"] == "26.2.0 [5858]"
    assert health["api_version"] == 45
    assert health["midi_port"] == "fLMCP"
    assert health["capture_backend"] == "WASAPI Process Loopback"
    assert health["patch_mine_count"] == 1234
    assert health["welcome_modal_open"] is True
    labels = [c["label"] for c in health["checks"]]
    assert "Check" not in labels
    assert "FL Studio Bridge" in labels
    assert "MIDI Wake Port" in labels
    assert "Patch Mine Index" in labels

    # 2. Offline Welcome wizard detection when connected=False and FL Studio is running.
    console_server._invalidate_health_cache()
    monkeypatch.setattr(console_server.sys, "platform", "win32")
    monkeypatch.setattr(cli, "fl_instance_count", lambda: 1)
    monkeypatch.setattr(fl_windows, "fl_welcome_wizard_open", lambda *, bridge_offline=False: bool(bridge_offline))
    offline_health = console_server._collect_studio_health(False, None)
    assert offline_health["welcome_modal_open"] is True
    assert "Welcome to FL Studio" in offline_health["open_dialogs"]
    assert any(c["id"] == "welcome_modal" and c["status"] == "warn" for c in offline_health["checks"])

    # 3. 400-digit int OverflowError is cleanly rejected (None -> HTTP 403), never crashes!
    huge = 10**400
    assert console_server._validate_and_sanitize_action("mixer_set_volume_db", {"track": 1, "db": huge}) is None
    assert console_server._validate_and_sanitize_action(
        "plugin_patch_morph", {"action": "morph", "t": huge},
    ) is None
    assert session_console._fnum(huge) is None

    # 4. Full-fields live metadata STILL produces < 150 B `event: meters` frame!
    full_meta = {
        "tempo": 140.555555,
        "is_playing": True,
        "is_recording": True,
        "bar": 128.75,
        "song_pos_bars": 128.75,
        "song_pos": 0.456789123,
        "position": "03:45:12",
        "time_str": "03:45",
        "peak_l": 0.876543,
        "peak_r": 0.765432,
    }
    delta = console_server._build_live_meters_delta((True, full_meta))
    delta_bytes = len(json.dumps(delta, separators=(",", ":")).encode("utf-8"))
    assert delta_bytes < 150, f"Full-fields event: meters must stay < 150 B, got {delta_bytes} B: {delta}"

    # 5. Live mixer strip console actions read LIVE trackInfo pre-edit (never stale cache) and
    #    rollback invalidates _MIXER_CACHE so quick-undo & FL-side fader moves always restore exact dB!
    live_track: dict[str, Any] = {"index": 1, "name": "Kick", "volume_db": -2.0, "is_muted": False, "is_solo": False}

    class _MixerBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, cmd: str, **kw: Any) -> dict[str, Any]:
            if cmd == "mixer.allTracks":
                return {"tracks": [dict(live_track)]}
            if cmd == "mixer.trackInfo":
                return dict(live_track)
            if cmd == "mixer.mute":
                live_track["is_muted"] = bool(kw["muted"])
                return {"ok": True, "track": kw["track"], "is_muted": live_track["is_muted"]}
            if cmd == "mixer.solo":
                live_track["is_solo"] = bool(kw["solo"])
                return {"ok": True, "track": kw["track"], "is_solo": live_track["is_solo"]}
            if cmd == "mixer.setVolumeDb":
                live_track["volume_db"] = float(kw["db"])
                return {"ok": True, "track": kw["track"], "expected_db": live_track["volume_db"], "clamped": False}
            return {"ok": True}

    fake_bridge = _MixerBridge()
    monkeypatch.setattr(bridge_client, "get_client", lambda: fake_bridge)
    monkeypatch.setattr(action_journal, "get_client", lambda: fake_bridge)
    j = action_journal.get_journal()
    j.clear()
    srv = console_server.ConsoleServer(port=0)

    # 5a. Quick edit (-2 -> -6 dB), undo (-6 -> -2 dB) invalidates cache, next edit (-2 -> -9 dB) & undo -> -2 dB!
    console_server._collect_mixer_tracks(True)
    res_vol1 = srv._dispatch_direct("mixer_set_volume_db", {"track": 1, "db": -6.0})
    assert res_vol1["previous_db"] == -2.0 and live_track["volume_db"] == -6.0
    # Populate cache at -6 dB, then rollback via fl_rollback -> cache MUST invalidate and FL returns to -2 dB!
    assert console_server._collect_mixer_tracks(True)[0]["volume_db"] == -6.0
    rb1 = srv._dispatch_direct("fl_rollback", {"steps": 1, "dry_run": False})
    assert rb1["ok"] is True and live_track["volume_db"] == -2.0
    assert console_server._collect_mixer_tracks(True)[0]["volume_db"] == -2.0
    res_vol2 = srv._dispatch_direct("mixer_set_volume_db", {"track": 1, "db": -9.0})
    assert res_vol2["previous_db"] == -2.0 and live_track["volume_db"] == -9.0
    rb2 = srv._dispatch_direct("fl_rollback", {"steps": 1, "dry_run": False})
    assert rb2["ok"] is True and live_track["volume_db"] == -2.0

    # 5b. Fader moved inside FL while cache is stale (-2 dB cached, FL moved to -20 dB):
    #     console edit to -12 dB -> undo MUST restore -20 dB (NOT stale -2 dB)!
    console_server._collect_mixer_tracks(True)  # cache holds -2.0 dB
    live_track["volume_db"] = -20.0             # user drags fader inside FL Studio
    res_vol3 = srv._dispatch_direct("mixer_set_volume_db", {"track": 1, "db": -12.0})
    assert res_vol3["previous_db"] == -20.0 and live_track["volume_db"] == -12.0
    rb3 = srv._dispatch_direct("fl_rollback", {"steps": 1, "dry_run": False})
    assert rb3["ok"] is True and live_track["volume_db"] == -20.0

    # 5c. Mute & solo capture live pre-edit state and undo via exact inverse!
    res_mute = srv._dispatch_direct("mixer_mute", {"track": 1, "muted": True})
    assert res_mute["previous_muted"] is False and live_track["is_muted"] is True
    rb4 = srv._dispatch_direct("fl_rollback", {"steps": 1, "dry_run": False})
    assert rb4["ok"] is True and live_track["is_muted"] is False
    hist = j.history(limit=10)["entries"]
    assert any(e["tool"] == "mixer_mute" and e["strategy"] == "inverse" for e in hist)
    assert any(e["tool"] == "mixer_set_volume_db" and e["strategy"] == "inverse" for e in hist)
    j.clear()

    # 6. fl_compose(action='variations') alias + distinct fl_script_generate/install errors.
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def _check_mcp() -> None:
        async with Client(build_app()) as client:
            h = await client.call_tool("fl_compose", {"action": "help", "args": {"action": "variations"}})
            assert not h.is_error
            assert h.structured_content["tool"] == "gen_compose_variations"

            err_none = await client.call_tool("fl_piano_roll", {"action": "script_generate", "args": {}})
            assert err_none.is_error
            assert "not both" not in err_none.content[0].text.lower()

            err_both = await client.call_tool(
                "fl_piano_roll",
                {"action": "script_generate", "args": {"template_id": "vfx_chord_trigger", "code": "x = 1"}},
            )
            assert err_both.is_error
            assert "not both" in err_both.content[0].text.lower()

    run(_check_mcp)
    console_server._invalidate_health_cache()
    console_server._invalidate_mixer_cache()
