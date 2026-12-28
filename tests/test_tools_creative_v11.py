"""Tests for v1.1 creative audio, generator, plugin tools, rich media, and background jobs."""

from __future__ import annotations

import importlib.util
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import (
    audio_analysis,
    job_manager,
    kit_builder,
    live_audio,
    patch_mine,
    sample_library,
    session_console,
    song_arranger,
    sound_design,
    stem_separation,
    variations,
    vocal_engine,
)
from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import generators as generator_tools
from fl_studio_mcp.tools import plugins as plugin_tools

HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def _write_pcm_wav(
    path: Path,
    *,
    freq: float = 220.0,
    seconds: float = 0.3,
    rate: int = 22050,
    channels: int = 1,
    amp: float = 0.4,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(seconds * rate))
    buf = bytearray()
    for i in range(n):
        v = int(amp * 32767 * math.sin(2.0 * math.pi * freq * i / rate))
        sample = struct.pack("<h", v)
        for _ in range(channels):
            buf += sample
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(bytes(buf))
    return path


def _write_float32_wav(path: Path, *, freq: float = 330.0, seconds: float = 0.25, rate: int = 22050) -> Path:
    n = max(1, int(seconds * rate))
    samples = [0.35 * math.sin(2.0 * math.pi * freq * i / rate) for i in range(n)]
    raw = struct.pack("<" + "f" * n, *samples)
    return live_audio.write_float32_wav(path, raw, rate, 1)


def _src_notes() -> list[dict[str, Any]]:
    chords = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)]
    return [
        {"midi": m, "time_bars": float(b), "duration_bars": 1.0, "velocity": 0.8}
        for b, triad in enumerate(chords)
        for m in triad
    ]


def _kicks() -> list[dict[str, Any]]:
    return [
        {"midi": 36, "time_bars": b + s / 16.0, "duration_bars": 0.0625, "velocity": 1.0}
        for b in range(4)
        for s in (0, 7, 10)
    ]


class FakeSynthBridge:
    """In-memory FL bridge for plugin mapping, shaping, variations, and transport audition."""

    PARAM_NAMES = [
        "Filter cutoff", "Filter resonance", "Amp attack", "Amp decay", "Amp sustain",
        "Amp release", "Master volume", "Coarse pitch", "Drive", "Chorus mix",
        "Reverb mix", "Unison detune", "Stereo width",
    ]

    def __init__(self, plugin_name: str = "Serum") -> None:
        self.plugin_name = plugin_name
        self.values = {i: round(0.25 + 0.04 * i, 4) for i in range(len(self.PARAM_NAMES))}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.playing = False

    def call(self, action: str, **p: Any) -> Any:
        self.calls.append((action, p))
        if action == "plugins.name":
            return {"name": self.plugin_name}
        if action == "plugins.paramCount":
            return {"count": len(self.PARAM_NAMES)}
        if action == "plugins.params":
            off, lim = p.get("offset", 0), p.get("limit", 128)
            return {
                "total": len(self.PARAM_NAMES),
                "params": [
                    {"idx": i, "name": self.PARAM_NAMES[i], "value": self.values[i], "value_string": f"{self.values[i]:.2f}"}
                    for i in range(off, min(len(self.PARAM_NAMES), off + lim))
                ]
            }
        if action == "plugins.getParam":
            v = self.values[p["param"]]
            return {"value": v, "value_string": f"{v:.2f}"}
        if action == "plugins.setParam":
            self.values[p["param"]] = float(p["value"])
            return {"ok": True}
        if action == "transport.status":
            return {"is_playing": self.playing, "tempo": 120.0, "loop_mode": "song"}
        if action == "transport.start":
            self.playing = True
            return {"ok": True}
        if action == "transport.stop":
            self.playing = False
            return {"ok": True}
        return {"ok": True}

    def call_batch(self, batch: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
        out = []
        for action, p in batch:
            out.append({"ok": True, "result": self.call(action, **p)})
        return out


class FakePatternBridge:
    """In-memory FL bridge for compose variation pattern creation/cloning + transport playback."""

    def __init__(self, used: int = 2) -> None:
        self.used = used
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.playing = False
        self.loop_mode = "song"

    def call(self, action: str, **p: Any) -> Any:
        self.calls.append((action, p))
        if action == "patterns.create":
            self.used += 1
            return {"index": self.used, "name": p["name"]}
        if action == "patterns.clone":
            self.used += 1
            return {"source_index": p["index"], "new_index": self.used, "name": p["new_name"]}
        if action in ("patterns.select", "patterns.clear"):
            return {"ok": True, "index": p["index"]}
        if action == "transport.status":
            return {"is_playing": self.playing, "tempo": 140.0, "loop_mode": self.loop_mode}
        if action == "transport.setLoopMode":
            self.loop_mode = p["mode"]
            return {"ok": True}
        if action == "transport.start":
            self.playing = True
            return {"ok": True}
        if action == "transport.stop":
            self.playing = False
            return {"ok": True}
        return {"ok": True}


@pytest.fixture(autouse=True)
def _clean_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session_console.clear_telemetry()
    monkeypatch.setenv("FLMCP_PATCH_STORE_DIR", str(tmp_path / "patches"))
    monkeypatch.setenv("FLMCP_PLUGIN_MAP_CACHE", str(tmp_path / "maps.json"))
    monkeypatch.setattr(variations, "_STORE", None)


# ---------------------------------------------------------------------------
# 1. Schema, registration, annotations, and compact router discovery
# ---------------------------------------------------------------------------


def test_new_and_upgraded_tools_schemas_and_compact_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    expected_new = {
        "audio_build_kit": (False, True),
        "audio_extract_structure": (True, False),
        "audio_acapella_match": (True, False),
        "gen_compose_variations": (False, True),
        "plugin_variations": (False, True),
    }
    upgraded_bg = (
        "audio_separate_stems",
        "audio_remix_to_flp",
        "audio_index_samples",
        "plugin_patch_mine_index",
    )

    async def check_flat() -> None:
        async with Client(build_app(), mode="legacy") as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            for name, (is_read, is_destructive) in expected_new.items():
                assert name in tools, f"missing tool {name}"
                tool = tools[name]
                assert tool.title and tool.title.strip()
                doc = tool.description or ""
                assert len(doc) >= 120, f"{name} description too short ({len(doc)})"
                assert "\n        " not in doc, f"{name} has un-dedented docstring"
                assert tool.annotations.read_only_hint is is_read
                assert tool.annotations.destructive_hint is is_destructive
                props = (tool.input_schema or {}).get("properties") or {}
                assert "ctx" not in props
                for pname, pspec in props.items():
                    assert pspec.get("description", "").strip(), f"{name}.{pname} missing description"

            # Verify upgraded params and that `ctx` never leaks into schemas.
            cap_props = tools["audio_capture_live"].input_schema["properties"]
            assert "strict_fl_only" in cap_props and "include_media" in cap_props
            assert cap_props["strict_fl_only"].get("description", "").strip()
            assert cap_props["include_media"].get("description", "").strip()

            for name in upgraded_bg:
                props = tools[name].input_schema["properties"]
                assert "background" in props, f"{name} missing background param"
                assert props["background"].get("description", "").strip()
                assert "ctx" not in props, f"{name} leaked ctx into schema"

    run(check_flat)

    # Compact routers expose short actions for every new tool automatically.
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def check_compact() -> None:
        async with Client(build_app(), mode="legacy") as client:
            audio_help = (await client.call_tool("fl_audio", {"action": "help"})).structured_content
            audio_actions = {a["action"] for a in audio_help["actions"]}
            assert {"build_kit", "extract_structure", "acapella_match"} <= audio_actions

            compose_help = (await client.call_tool("fl_compose", {"action": "help"})).structured_content
            compose_actions = {a["action"] for a in compose_help["actions"]}
            assert "compose_variations" in compose_actions

            plugin_help = (await client.call_tool("fl_plugins", {"action": "help"})).structured_content
            plugin_actions = {a["action"] for a in plugin_help["actions"]}
            assert "variations" in plugin_actions

            # Ensure `ctx` is excluded from compact_params help listings too.
            for a in audio_help["actions"]:
                assert all(not p.startswith("ctx") for p in a["params"])
            for a in plugin_help["actions"]:
                assert all(not p.startswith("ctx") for p in a["params"])

    run(check_compact)


# ---------------------------------------------------------------------------
# 2. audio_build_kit, audio_extract_structure, audio_acapella_match
# ---------------------------------------------------------------------------


def test_audio_build_kit_preserves_media_preview_through_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = tmp_path / "samples"
    files = {
        "kick": _write_pcm_wav(lib / "trap_kick.wav", freq=58.0, seconds=0.2),
        "snare": _write_pcm_wav(lib / "snare.wav", freq=220.0, seconds=0.18),
        "clap": _write_pcm_wav(lib / "clap.wav", freq=850.0, seconds=0.15),
        "hat_closed": _write_pcm_wav(lib / "closed_hat.wav", freq=5500.0, seconds=0.06),
        "hat_open": _write_pcm_wav(lib / "open_hat.wav", freq=5200.0, seconds=0.25),
        "perc": _write_pcm_wav(lib / "rim_perc.wav", freq=900.0, seconds=0.1),
        "808": _write_pcm_wav(lib / "808_Fs.wav", freq=46.25, seconds=0.45),
    }

    def fake_search(**kw: Any) -> dict[str, Any]:
        cat = kw["category"]
        mapping = {
            "kick": [files["kick"]],
            "snare": [files["snare"]],
            "clap": [files["clap"]],
            "hat": [files["hat_open"], files["hat_closed"]],
            "perc": [files["perc"]],
            "808": [files["808"]] if kw.get("key") in ("F#", None) else [],
        }
        return {
            "ok": True,
            "results": [
                {"path": str(p), "filename": p.name, "folder": p.parent.name, "category": cat}
                for p in mapping.get(cat, [])
            ],
        }

    monkeypatch.setattr(sample_library, "search_samples", fake_search)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "audio_build_kit",
                {
                    "style": "trap",
                    "key": "F#m",
                    "bpm": 140.0,
                    "output_dir": str(tmp_path / "kit_out"),
                    "synthesize_missing": False,
                    "use_patch_mine": False,
                    "preview_wav": True,
                },
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc["ok"] is True
            assert sc["style"] == "trap"
            assert sc["key"] == "F#"
            assert sc["filled"] == 7
            assert Path(sc["preview"]["path"]).is_file()
            # Rich media envelope converted `_media` into inline AudioContent + ResourceLink!
            block_types = [b.type for b in res.content]
            assert "audio" in block_types
            assert "resource_link" in block_types
            assert sc["media_attachments"][0]["kind"] == "audio"
            assert sc["media_attachments"][0]["delivered"] == "inline+link"

    run(exercise)


def test_audio_build_kit_forwards_all_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_build_kit(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"ok": True, "style": kwargs["style"]}

    monkeypatch.setattr(kit_builder, "build_kit", fake_build_kit)
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "fl_audio",
                {
                    "action": "build_kit",
                    "args": {
                        "style": "dark_trap",
                        "key": "C#",
                        "scale": "phrygian",
                        "bpm": 145.0,
                        "project_path": "beat.flp",
                        "output_dir": "out",
                        "include_808": False,
                        "prefer_local_samples": False,
                        "synthesize_missing": False,
                        "use_patch_mine": False,
                        "include_fx_slots": True,
                        "graft_808_patch": True,
                        "preview_wav": False,
                        "commit": True,
                        "reopen": True,
                    },
                },
            )
            assert not res.is_error
            assert res.structured_content == {"ok": True, "style": "dark_trap"}

    run(exercise)
    assert captured == {
        "style": "dark_trap",
        "key": "C#",
        "scale": "phrygian",
        "bpm": 145.0,
        "project_path": str(Path("beat.flp").resolve()),
        "output_dir": str(Path("out").resolve()),
        "include_808": False,
        "prefer_local_samples": False,
        "synthesize_missing": False,
        "use_patch_mine": False,
        "include_fx_slots": True,
        "graft_808_patch": True,
        "preview_wav": False,
        "commit": True,
        "reopen": True,
    }


def test_audio_extract_structure_delegates_and_runs_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[Any, dict[str, Any]]] = []
    real_extract = song_arranger.extract_audio_structure

    def spy_extract(audio_path: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append((str(audio_path), kwargs))
        if HAS_NUMPY and Path(audio_path).is_file():
            return real_extract(audio_path, **kwargs)
        return {
            "ok": True,
            "source": "audio_reference",
            "bpm": kwargs.get("bpm") or 120.0,
            "total_bars": 8,
            "sections": [{"name": "Intro", "start_bar": 1, "end_bar": 5, "bars": 4}],
            "energy_curve": {"sections": [], "reference": [], "current": [], "axis_unit": "bar"},
            "warnings": [],
        }

    wav = _write_pcm_wav(tmp_path / "ref.wav", freq=180.0, seconds=4.0, rate=22050)
    monkeypatch.setattr(song_arranger, "extract_audio_structure", spy_extract)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "audio_extract_structure",
                {
                    "audio_path": str(wav),
                    "bpm": 120.0,
                    "min_section_bars": 2,
                    "max_sections": 8,
                    "beats_per_bar": 4.0,
                },
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc["ok"] is True
            assert sc["bpm"] == 120.0
            assert sc["sections"]
            assert "energy_curve" in sc

    run(exercise)
    assert seen == [
        (str(wav), {"bpm": 120.0, "min_section_bars": 2, "max_sections": 8, "beats_per_bar": 4.0})
    ]


def test_audio_acapella_match_returns_alignment_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_path = tmp_path / "vox.wav"
    fake_path.write_bytes(b"RIFF")
    fake_analysis = SimpleNamespace(
        tempo_bpm=148.0,
        key_root="F#",
        key_scale="minor",
        key_confidence=0.88,
        duration_sec=16.0,
        loudness_db=-14.2,
    )
    monkeypatch.setattr(audio_analysis, "analyze_audio", lambda *a, **kw: fake_analysis)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    called: list[dict[str, Any]] = []
    real_match = vocal_engine.plan_acapella_match

    def spy_match(acapella_path: Any, **kw: Any) -> dict[str, Any]:
        called.append({"acapella_path": str(acapella_path), **kw})
        return real_match(acapella_path, **kw)

    monkeypatch.setattr(vocal_engine, "plan_acapella_match", spy_match)

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "audio_acapella_match",
                {
                    "acapella_path": str(fake_path),
                    "project_bpm": 74.0,
                    "project_key": "A",
                    "project_scale": "minor",
                },
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc["ok"] is True
            assert sc["recommended_bpm"] == 74.0
            assert sc["best_bpm_candidate"]["relation"] == "half_time"
            assert sc["transpose_semitones"] == -3
            tools_map = {t["tool"]: t["args"] for t in sc["recommended_tools"]}
            assert tools_map["piano_roll_transpose"] == {"semitones": -3}

    run(exercise)
    assert called == [{
        "acapella_path": str(fake_path),
        "project_bpm": 74.0,
        "project_key": "A",
        "project_scale": "minor",
    }]


# ---------------------------------------------------------------------------
# 3. Upgraded audio_capture_live: strict_fl_only, provenance, _media
# ---------------------------------------------------------------------------


def test_audio_capture_live_strict_provenance_and_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_wav = tmp_path / "live_cap.wav"
    seen_calls: list[dict[str, Any]] = []

    def fake_capture(
        seconds: float,
        output_path: Any = None,
        *,
        backend: str = "auto",
        device: Any = None,
        strict_fl_only: bool = False,
    ) -> dict[str, Any]:
        seen_calls.append({
            "seconds": seconds,
            "output_path": output_path,
            "backend": backend,
            "device": device,
            "strict_fl_only": strict_fl_only,
        })
        dest = Path(output_path) if output_path is not None else tmp_path / "temp_cap.wav"
        _write_pcm_wav(dest, freq=440.0, seconds=0.35)
        return {
            "ok": True,
            "backend": "wasapi_process_loopback",
            "device": "FL64.exe (PID 4242)",
            "path": str(dest),
            "sample_rate": 22050,
            "channels": 1,
            "seconds": seconds,
            "silent_capture": False,
            "temporary": output_path is None,
            "capture_provenance": {
                "backend": "wasapi_process_loopback",
                "isolated_to_fl": True,
                "fl_pid": 4242,
                "fallback_used": False,
                "fallback_reason": None,
            },
        }

    monkeypatch.setattr(live_audio, "capture_live", fake_capture)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            # 1) Saved WAV + strict_fl_only=True + include_media=True -> provenance + inline audio media!
            res = await client.call_tool(
                "audio_capture_live",
                {
                    "seconds": 1.0,
                    "output_path": str(out_wav),
                    "analyze": False,
                    "strict_fl_only": True,
                    "include_media": True,
                },
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc["ok"] is True
            assert sc["capture_provenance"]["isolated_to_fl"] is True
            assert sc["capture_provenance"]["fl_pid"] == 4242
            assert [b.type for b in res.content] == ["text", "audio", "resource_link"]
            assert sc["media_attachments"][0]["delivered"] == "inline+link"

            # 2) include_media=False omits _media even when file exists on disk.
            res_no_media = await client.call_tool(
                "audio_capture_live",
                {
                    "seconds": 1.0,
                    "output_path": str(out_wav),
                    "analyze": False,
                    "strict_fl_only": False,
                    "include_media": False,
                },
            )
            assert not res_no_media.is_error
            assert [b.type for b in res_no_media.content] == ["text"]
            assert "media_attachments" not in res_no_media.structured_content

            # 3) Temporary capture (output_path=None) cleans up temp file and attaches no broken media.
            res_tmp = await client.call_tool(
                "audio_capture_live",
                {
                    "seconds": 1.0,
                    "analyze": False,
                    "include_media": True,
                },
            )
            assert not res_tmp.is_error
            assert res_tmp.structured_content["capture"]["path"] is None
            assert [b.type for b in res_tmp.content] == ["text"]
            assert not (tmp_path / "temp_cap.wav").exists()

    run(exercise)
    assert seen_calls[0]["strict_fl_only"] is True
    assert seen_calls[1]["strict_fl_only"] is False
    assert seen_calls[2]["strict_fl_only"] is False


# ---------------------------------------------------------------------------
# 4. Background jobs + MCP progress notifications (audio & plugins)
# ---------------------------------------------------------------------------


def test_background_and_sync_progress_for_long_audio_and_patch_mine_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mgr = job_manager.BackgroundJobManager(max_workers=2)
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: mgr)

    wav = _write_pcm_wav(tmp_path / "track.wav", seconds=0.2)
    out_flp = tmp_path / "remix.flp"
    sample_dir = tmp_path / "packs"
    sample_dir.mkdir()

    monkeypatch.setattr(
        stem_separation,
        "separate_stems",
        lambda path, **kw: {"ok": True, "backend": "dsp", "stems": {"vocals": {"path": str(path)}}, "kw": kw},
    )
    monkeypatch.setattr(
        stem_separation,
        "remix_audio_to_flp",
        lambda audio_path, output_flp, **kw: {"ok": True, "output_flp": str(output_flp), "dry_run": kw.get("dry_run")},
    )
    monkeypatch.setattr(
        sample_library,
        "index_samples",
        lambda **kw: {"ok": True, "indexed": 3, "folders": kw.get("folders")},
    )
    monkeypatch.setattr(
        patch_mine,
        "index_patches",
        lambda roots=None, **kw: {"ok": True, "indexed": 5, "roots": roots},
    )
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    cases = [
        (
            "audio_separate_stems",
            {"path": str(wav), "output_dir": str(tmp_path / "stems"), "backend": "dsp"},
            lambda r: r["ok"] is True and r["backend"] == "dsp",
        ),
        (
            "audio_remix_to_flp",
            {"audio_path": str(wav), "output_flp": str(out_flp), "backend": "dsp", "dry_run": True},
            lambda r: r["ok"] is True and r["dry_run"] is True,
        ),
        (
            "audio_index_samples",
            {"folders": [str(sample_dir)], "max_files": 50},
            lambda r: r["ok"] is True and r["indexed"] == 3,
        ),
        (
            "plugin_patch_mine_index",
            {"roots": [str(sample_dir)], "max_files": 50},
            lambda r: r["ok"] is True and r["indexed"] == 5,
        ),
    ]

    try:
        async def exercise() -> None:
            async with Client(build_app(), mode="legacy") as client:
                for tool_name, base_args, check_result in cases:
                    # Sync path: exact underlying result + start/done progress notifications!
                    progress_events: list[tuple[float, float | None, str | None]] = []

                    async def on_progress(p: float, total: float | None, msg: str | None) -> None:
                        progress_events.append((p, total, msg))

                    sync_res = await client.call_tool(tool_name, base_args, progress_callback=on_progress)
                    assert not sync_res.is_error, f"{tool_name} sync failed: {sync_res.content}"
                    assert check_result(sync_res.structured_content)
                    assert "background" not in sync_res.structured_content
                    assert len(progress_events) >= 2
                    assert progress_events[0][0] == 0.0
                    assert progress_events[-1][0] == 1.0

                    # Background path: submits to job_manager, returns {ok, background, job_id, status}.
                    bg_res = await client.call_tool(tool_name, {**base_args, "background": True})
                    assert not bg_res.is_error, f"{tool_name} bg failed: {bg_res.content}"
                    bg = bg_res.structured_content
                    assert bg["ok"] is True
                    assert bg["background"] is True
                    assert bg["job_id"]
                    assert bg["status"] in (job_manager.QUEUED, job_manager.RUNNING, job_manager.COMPLETED)

                    snap = mgr.result(bg["job_id"], wait_sec=5.0)
                    assert snap["status"] == job_manager.COMPLETED, snap
                    assert check_result(snap["result"])

        run(exercise)
    finally:
        mgr.shutdown(wait=True)


# ---------------------------------------------------------------------------
# 5. gen_compose_variations: offline, live staging, audition, session_console
# ---------------------------------------------------------------------------


def test_gen_compose_variations_offline_and_live_audition_updates_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    # 1) Offline dry_run=True needs no bridge and populates session_console takes.
    async def exercise_offline() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "gen_compose_variations",
                {
                    "role": "countermelody",
                    "count": 3,
                    "source_notes": _src_notes(),
                    "bars": 4,
                    "dry_run": True,
                },
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc["ok"] is True
            assert sc["staged"] is False
            assert len(sc["takes"]) == 3
            assert len({t["take_id"] for t in sc["takes"]}) == 3
            takes_tel = session_console.latest_telemetry().get("takes")
            assert takes_tel is not None and len(takes_tel) == 3

    run(exercise_offline)

    # 2) Live staging + audition captures float32 WAV -> PCM16, attaches `_media`, updates Session Console!
    bridge = FakePatternBridge(used=3)
    staged_calls: list[dict[str, Any]] = []

    def fake_stage_and_run(actions: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
        staged_calls.append({"actions": actions, **kw})
        if actions == [{"action": "export_only"}]:
            return {"ok": True, "state": {"notes": _src_notes() if kw.get("channel") == 0 else _kicks()}}
        return {"ok": True, "state": {"notes": []}}

    def fake_capture_live(seconds: float, output_path: Any = None, **kw: Any) -> dict[str, Any]:
        dest = Path(output_path)
        _write_float32_wav(dest, freq=110.0, seconds=0.2)
        return {"ok": True, "path": str(dest), "temporary": False, "silent_capture": False}

    monkeypatch.setattr(generator_tools, "get_client", lambda: bridge)
    monkeypatch.setattr(generator_tools, "stage_and_run", fake_stage_and_run)
    monkeypatch.setattr(live_audio, "capture_live", fake_capture_live)

    session_console.clear_telemetry()

    async def exercise_live() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "gen_compose_variations",
                {
                    "role": "bass_locked",
                    "count": 2,
                    "target_channel": 4,
                    "source_channel": 0,
                    "kick_channel": 1,
                    "bars": 4,
                    "pattern": 2,
                    "audition": True,
                    "output_dir": str(tmp_path / "compose_takes"),
                    "dry_run": False,
                },
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc["ok"] is True
            assert sc["staged"] is True
            assert [t["pattern_index"] for t in sc["takes"]] == [4, 5]
            assert all(Path(t["audio_path"]).is_file() for t in sc["takes"])
            # 2 audio clips -> 2 AudioContent + 2 ResourceLink blocks!
            audio_blocks = [b for b in res.content if b.type == "audio"]
            link_blocks = [b for b in res.content if b.type == "resource_link"]
            assert len(audio_blocks) == 2
            assert len(link_blocks) == 2

            # Session Console telemetry has the takes with inline `data:audio/wav;base64,...` previews!
            tel_takes = session_console.latest_telemetry()["takes"]
            assert len(tel_takes) >= 2
            latest_two = tel_takes[:2]
            assert all(t["audio_uri"].startswith("data:audio/wav;base64,") for t in latest_two)

    run(exercise_live)
    # Verified: export_only ran for source_channel=0 and kick_channel=1, then add_notes for patterns 4 & 5.
    assert [c["channel"] for c in staged_calls[:2]] == [0, 1]
    assert [c["pattern"] for c in staged_calls[2:]] == [4, 5]
    # Transport restored to stopped & original loop mode.
    assert bridge.playing is False
    assert bridge.loop_mode == "song"


# ---------------------------------------------------------------------------
# 6. plugin_variations: patch mutation takes, audition, _media, session_console
# ---------------------------------------------------------------------------


def test_plugin_variations_channel_and_mixer_audition_updates_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = FakeSynthBridge("Serum")
    monkeypatch.setattr(plugin_tools, "get_client", lambda: bridge)

    def fake_capture_live(seconds: float, output_path: Any = None, **kw: Any) -> dict[str, Any]:
        dest = Path(output_path)
        _write_float32_wav(dest, freq=330.0, seconds=0.2)
        return {"ok": True, "path": str(dest), "temporary": False, "silent_capture": False}

    monkeypatch.setattr(live_audio, "capture_live", fake_capture_live)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def exercise() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "plugin_variations",
                {
                    "index": 0,
                    "count": 3,
                    "amount": 0.25,
                    "seed_base": 200,
                    "audition": True,
                    "audition_note": 60,
                    "output_dir": str(tmp_path / "plugin_takes"),
                    "dry_run": False,
                },
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc["ok"] is True
            assert sc["plugin"] == "Serum"
            assert sc["baseline_snapshot"].endswith("_base")
            assert len(sc["takes"]) == 3
            assert all(Path(t["audio_path"]).is_file() for t in sc["takes"])
            # Rich media blocks attached for all 3 auditioned takes!
            assert len([b for b in res.content if b.type == "audio"]) == 3
            assert len([b for b in res.content if b.type == "resource_link"]) == 3

            # Session Console updated with takes + inline data URIs.
            tel_takes = session_console.latest_telemetry()["takes"]
            assert len(tel_takes) == 3
            assert all(t["audio_uri"].startswith("data:audio/wav;base64,") for t in tel_takes)

            # Mixer FX variation audition uses transport playback instead of triggerNote.
            bridge.calls.clear()
            res_mix = await client.call_tool(
                "plugin_variations",
                {
                    "index": 2,
                    "slot": 0,
                    "location": "mixer",
                    "count": 2,
                    "audition": True,
                    "output_dir": str(tmp_path / "fx_takes"),
                    "dry_run": False,
                },
            )
            assert not res_mix.is_error
            assert len([b for b in res_mix.content if b.type == "audio"]) == 2
            assert any(act == "transport.start" for act, _ in bridge.calls)
            assert any(act == "transport.stop" for act, _ in bridge.calls)
            assert bridge.playing is False

            # Invalid audition_note raises ToolError.
            bad = await client.call_tool(
                "plugin_variations",
                {"index": 0, "audition": True, "audition_note": 200},
            )
            assert bad.is_error

    run(exercise)


# ---------------------------------------------------------------------------
# 7. Upgraded plugin_shape_sound: _media + session_console.record_ab_audio
# ---------------------------------------------------------------------------


def test_plugin_shape_sound_audition_attaches_media_and_records_ab_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = FakeSynthBridge("Serum")
    monkeypatch.setattr(plugin_tools, "get_client", lambda: bridge)

    capture_idx = {"n": 0}

    def fake_capture_live(seconds: float, output_path: Any = None, **kw: Any) -> dict[str, Any]:
        capture_idx["n"] += 1
        dest = Path(output_path) if output_path is not None else tmp_path / f"cap_{capture_idx['n']}.wav"
        # First capture (before): 220 Hz; second capture (after): 440 Hz float32 WAV!
        _write_float32_wav(dest, freq=220.0 * capture_idx["n"], seconds=0.25)
        return {"ok": True, "path": str(dest), "temporary": False, "silent_capture": False}

    monkeypatch.setattr(live_audio, "capture_live", fake_capture_live)
    monkeypatch.setenv("FLMCP_TOOLSETS", "all")

    async def exercise_real_audition() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "plugin_shape_sound",
                {
                    "index": 0,
                    "intent": "warm_pad",
                    "audition": True,
                    "audition_note": 48,
                    "dry_run": False,
                },
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc["ok"] is True
            assert sc["audition_before"]["path"] and Path(sc["audition_before"]["path"]).is_file()
            assert sc["audition_after"]["path"] and Path(sc["audition_after"]["path"]).is_file()
            assert len([b for b in res.content if b.type == "audio"]) == 2
            assert len([b for b in res.content if b.type == "resource_link"]) == 2
            assert len(sc["media_attachments"]) == 2

            ab = session_console.latest_telemetry().get("ab_audio")
            assert ab is not None
            assert ab["label"] == "Serum: warm_pad"
            assert ab["before_uri"].startswith("data:audio/wav;base64,")
            assert ab["after_uri"].startswith("data:audio/wav;base64,")

    run(exercise_real_audition)

    # Also verify monkeypatched `sound_design.audition_channel_sound` returning WAV paths + LUFS metrics.
    session_console.clear_telemetry()
    before_wav = _write_pcm_wav(tmp_path / "mock_before.wav", freq=220.0, seconds=0.25)
    after_wav = _write_pcm_wav(tmp_path / "mock_after.wav", freq=440.0, seconds=0.25)
    mock_returns = iter([
        {"ok": True, "path": str(before_wav), "integrated_lufs": -16.0, "true_peak_dbtp": -2.0},
        {"ok": True, "path": str(after_wav), "integrated_lufs": -13.5, "true_peak_dbtp": -0.8},
    ])
    monkeypatch.setattr(sound_design, "audition_channel_sound", lambda *a, **kw: next(mock_returns))

    async def exercise_mocked_audition() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "plugin_shape_sound",
                {
                    "index": 0,
                    "intent": "gritty",
                    "audition": True,
                    "dry_run": False,
                },
            )
            assert not res.is_error
            assert len([b for b in res.content if b.type == "audio"]) == 2
            ab = session_console.latest_telemetry()["ab_audio"]
            assert ab["before_lufs"] == -16.0
            assert ab["after_lufs"] == -13.5
            assert ab["lufs_delta"] == 2.5
            assert ab["tp_delta"] == 1.2

    run(exercise_mocked_audition)

    # Single-side WAV only: attaches `_media` for that clip and does NOT call record_ab_audio.
    session_console.clear_telemetry()
    single_returns = iter([
        {"ok": True, "path": str(before_wav)},
        {"ok": True, "silent": True},
    ])
    monkeypatch.setattr(sound_design, "audition_channel_sound", lambda *a, **kw: next(single_returns))

    async def exercise_single_side() -> None:
        async with Client(build_app(), mode="legacy") as client:
            res = await client.call_tool(
                "plugin_shape_sound",
                {"index": 0, "intent": "brighter", "audition": True, "dry_run": False},
            )
            assert not res.is_error
            assert len([b for b in res.content if b.type == "audio"]) == 1
            assert "ab_audio" not in session_console.latest_telemetry()

    run(exercise_single_side)


def test_compact_router_background_job_and_progress_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mgr = job_manager.BackgroundJobManager(max_workers=1)
    monkeypatch.setattr(job_manager, "get_job_manager", lambda: mgr)
    monkeypatch.setattr(
        patch_mine,
        "index_patches",
        lambda roots=None, **kw: {"ok": True, "indexed": 2},
    )
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")

    try:
        async def exercise() -> None:
            progress: list[tuple[float, float | None, str | None]] = []

            async def on_progress(p: float, total: float | None, msg: str | None) -> None:
                progress.append((p, total, msg))

            async with Client(build_app(), mode="legacy") as client:
                sync_res = await client.call_tool(
                    "fl_plugins",
                    {"action": "patch_mine_index", "args": {"roots": [str(tmp_path)]}},
                    progress_callback=on_progress,
                )
                assert not sync_res.is_error
                assert sync_res.structured_content == {"ok": True, "indexed": 2}
                assert len(progress) >= 2 and progress[0][0] == 0.0 and progress[-1][0] == 1.0

                bg_res = await client.call_tool(
                    "fl_plugins",
                    {"action": "patch_mine_index", "args": {"roots": [str(tmp_path)], "background": True}},
                )
                assert not bg_res.is_error
                bg = bg_res.structured_content
                assert bg["ok"] is True and bg["background"] is True and bg["job_id"]
                done = mgr.result(bg["job_id"], wait_sec=5.0)
                assert done["status"] == job_manager.COMPLETED
                assert done["result"] == {"ok": True, "indexed": 2}

        run(exercise)
    finally:
        mgr.shutdown(wait=True)
