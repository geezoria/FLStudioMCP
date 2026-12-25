"""FLBench core categories (1–6): discovery, composition, FLP compiler, stems, mixing, sound design."""

from __future__ import annotations

import contextlib
import json
import struct
from pathlib import Path
from typing import Any

from ._common import (
    BenchmarkFailure,
    BenchmarkTask,
    _am_f_c_g,
    _build_demo_flp,
    _check,
    _env,
    _fake_loudness,
    _FakeSynthClient,
    _mapped_serum,
    _patched,
    _result_text,
    _run_mcp,
    _schema_chars,
    _serum_inventory,
    _task,
    _write_synthetic_mix,
)

# --------------------------------------------------------------------------- 1. discovery


def t_discovery_compact_budget(tmp: Path) -> dict[str, Any]:
    async def lst(client: Any) -> list[Any]:
        return list((await client.list_tools()).tools)

    compact = _run_mcp("compact", lst)
    full = _run_mcp("all", lst)
    c_chars, a_chars = _schema_chars(compact), _schema_chars(full)
    reduction = 1.0 - c_chars / a_chars
    _check(len(compact) <= 15, f"compact exposes {len(compact)} tools (> 15)")
    _check(len(full) >= 200, f"'all' exposes only {len(full)} tools")
    _check(reduction >= 0.85, f"schema reduction {reduction:.1%} < 85%")
    return {
        "compact_tools": len(compact),
        "all_tools": len(full),
        "compact_schema_chars": c_chars,
        "all_schema_chars": a_chars,
        "schema_reduction_pct": round(reduction * 100.0, 1),
    }


def t_discovery_router_dispatch(tmp: Path) -> dict[str, Any]:
    async def go(client: Any) -> Any:
        return await client.call_tool(
            "fl_compose", {"action": "analyze_musical_context", "args": {"notes": _am_f_c_g(), "bars": 4}}
        )

    res = _run_mcp("compact", go)
    _check(not res.is_error, f"fl_compose dispatch failed: {_result_text(res)[:200]}")
    summary = (res.structured_content or {}).get("progression_summary")
    _check(summary == "Am | F | C | G", f"progression_summary={summary!r}")
    return {"router": "fl_compose", "action": "analyze_musical_context", "progression_summary": summary}


def t_discovery_search_tools(tmp: Path) -> dict[str, Any]:
    async def go(client: Any) -> Any:
        return await client.call_tool("fl_search_tools", {"query": "sidechain"})

    res = _run_mcp("compact", go)
    _check(not res.is_error, "fl_search_tools failed")
    rows = (res.structured_content or {}).get("tools") or []
    hit = next((r for r in rows if r.get("name") == "mixer_setup_sidechain"), None)
    _check(hit is not None, "mixer_setup_sidechain not found")
    _check(hit.get("router") == "fl_mixer", f"router={hit.get('router')!r}")
    _check(hit.get("router_action") == "setup_sidechain", f"router_action={hit.get('router_action')!r}")
    return {"matches": len(rows), "router": hit["router"], "router_action": hit["router_action"]}


def t_discovery_enable_atomic(tmp: Path) -> dict[str, Any]:
    async def go(client: Any) -> dict[str, Any]:
        before = sorted(t.name for t in (await client.list_tools()).tools)
        bad_only = await client.call_tool("fl_enable_toolsets", {"enable": ["definitely_not_a_toolset"]})
        mixed = await client.call_tool("fl_enable_toolsets", {"enable": ["patterns", "definitely_not_a_toolset"]})
        after = sorted(t.name for t in (await client.list_tools()).tools)
        good = await client.call_tool("fl_enable_toolsets", {"enable": ["patterns"]})
        grown = sorted(t.name for t in (await client.list_tools()).tools)
        return {
            "before": before, "after": after, "grown": grown,
            "bad_only": bad_only, "mixed": mixed, "good": good,
        }

    out = _run_mcp("compact", go)
    for key in ("bad_only", "mixed"):
        res = out[key]
        rejected = res.is_error or (res.structured_content or {}).get("ok") is False
        _check(rejected, f"{key} target was not rejected: {_result_text(res)[:200]}")
    _check(out["before"] == out["after"], "rejected enable changed the tool list")
    _check(not out["good"].is_error and len(out["grown"]) > len(out["before"]), "valid enable did not add tools")
    return {
        "tools_before": len(out["before"]),
        "tools_after_rejected": len(out["after"]),
        "tools_after_valid_enable": len(out["grown"]),
    }


def t_discovery_bulk_redos(tmp: Path) -> dict[str, Any]:
    from ..tools.mixer import _compile_bulk_pattern

    unsafe = ["(a+)+$", r"(a)\1", "a(?=b)", ".*a.*b", "(kick.*|snare).*"]
    blocked = 0
    for pat in unsafe:
        try:
            _compile_bulk_pattern(pat)
        except ValueError:
            blocked += 1
    _check(blocked == len(unsafe), f"only {blocked}/{len(unsafe)} unsafe patterns blocked")
    _compile_bulk_pattern("^Kick")  # a safe pattern still compiles

    async def flat(client: Any) -> Any:
        return await client.call_tool("mixer_bulk", {"action": "mute", "name_pattern": "(a+)+$"})

    async def compact(client: Any) -> Any:
        return await client.call_tool(
            "fl_mixer", {"action": "bulk", "args": {"action": "mute", "name_pattern": "(a+)+$"}}
        )

    with _env(FLMCP_BRIDGE_DIR=str(tmp / "bridge")):
        r_flat = _run_mcp("all", flat)
        r_compact = _run_mcp("compact", compact)
    for label, res in (("flat", r_flat), ("compact", r_compact)):
        _check(res.is_error and "unsafe" in _result_text(res).lower(), f"{label} path did not block the pattern")
    return {"unsafe_patterns_blocked": blocked, "flat_blocked": True, "compact_blocked": True}


# --------------------------------------------------------------------------- 2. composition


def t_comp_key_chords(tmp: Path) -> dict[str, Any]:
    from .. import compose_context

    ctx = compose_context.analyze_musical_context(_am_f_c_g(), bars=4)
    _check(ctx["ok"], "analysis failed")
    roots = [c["root"] for c in ctx["chords"]]
    quals = [c["quality"] for c in ctx["chords"]]
    _check(roots == ["A", "F", "C", "G"], f"roots={roots}")
    _check(quals == ["min", "maj", "maj", "maj"], f"qualities={quals}")
    _check(ctx["progression_summary"] == "Am | F | C | G", f"summary={ctx['progression_summary']!r}")
    _check(ctx["key"]["root"] in ("A", "C"), f"key={ctx['key']}")
    return {"key": ctx["key"].get("root"), "scale": ctx["key"].get("scale"), "progression": ctx["progression_summary"]}


def t_comp_bass_locked(tmp: Path) -> dict[str, Any]:
    from .. import compose_context

    ctx = compose_context.analyze_musical_context(_am_f_c_g(), bars=4)
    kicks = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.125, "velocity": 1.0},
        {"midi": 36, "time_bars": 0.375, "duration_bars": 0.125, "velocity": 0.95},
        {"midi": 36, "time_bars": 0.625, "duration_bars": 0.125, "velocity": 0.9},
    ]
    bass = compose_context.compose_companion(ctx, role="bass_locked", kick_notes=kicks, bars=4, include_slides=True)
    _check(bass["ok"] and bass["note_count"] >= 12, f"note_count={bass.get('note_count')}")
    slides = [n for n in bass["notes"] if n.get("slide") is True]
    _check(slides, "no slide notes")
    expected_pcs = [9, 5, 0, 7]  # A, F, C, G
    for bar, pc in enumerate(expected_pcs):
        downbeat = [n for n in bass["notes"] if n["time_bars"] == float(bar) and not n.get("slide")]
        _check(downbeat and downbeat[0]["midi"] % 12 == pc, f"bar {bar} root is not pitch class {pc}")
    return {"note_count": bass["note_count"], "slides": len(slides), "roots_locked": "A F C G"}


def t_comp_countermelody(tmp: Path) -> dict[str, Any]:
    from .. import compose_context

    lead = [{"midi": 64, "time_bars": float(b), "duration_bars": 0.5, "velocity": 0.8} for b in range(4)]
    lctx = compose_context.analyze_musical_context(lead, bars=4)
    counter = compose_context.compose_companion(lctx, role="countermelody", bars=4)
    _check(counter["ok"] and counter["note_count"] > 0, "no countermelody notes")
    offbeat = [n for n in counter["notes"] if (n["time_bars"] % 1.0) >= 0.45]
    _check(len(offbeat) == counter["note_count"], "countermelody notes overlap the lead")
    return {"note_count": counter["note_count"], "gap_fill_ratio": 1.0, "gaps_found": len(lctx.get("melodic_gaps") or [])}


def t_comp_drum_variation(tmp: Path) -> dict[str, Any]:
    from .. import compose_context

    ctx = compose_context.analyze_musical_context(_am_f_c_g(), bars=4)
    base = [
        {"midi": 36, "time_bars": 0.0, "duration_bars": 0.0625, "velocity": 0.95},
        {"midi": 38, "time_bars": 0.25, "duration_bars": 0.0625, "velocity": 0.9},
        {"midi": 42, "time_bars": 0.125, "duration_bars": 0.0625, "velocity": 0.7},
    ]
    var = compose_context.compose_companion(ctx, role="drum_variation", drum_notes=base, bars=4)
    _check(var["ok"] and var["note_count"] > len(base) * 4, f"note_count={var.get('note_count')}")
    fill = [n for n in var["notes"] if n["midi"] == 38 and 3.75 <= n["time_bars"] < 4.0]
    _check(len(fill) >= 4, f"only {len(fill)} fill snares in bar 4")
    hats = [n for n in var["notes"] if n["midi"] == 42]
    _check(len(hats) > 4, f"only {len(hats)} hats (no rolls)")
    return {"note_count": var["note_count"], "bar4_fill_snares": len(fill), "hats": len(hats)}


def t_comp_transfer_groove(tmp: Path) -> dict[str, Any]:
    from .. import compose_context

    src = [
        {"midi": 42, "time_bars": 0.0, "duration_bars": 0.05, "velocity": 0.95},
        {"midi": 42, "time_bars": 0.0625 + 0.015, "duration_bars": 0.05, "velocity": 0.40},
    ]
    tgt = [
        {"midi": 60, "time_bars": 0.0, "duration_bars": 0.05, "velocity": 0.80},
        {"midi": 62, "time_bars": 0.0625, "duration_bars": 0.05, "velocity": 0.80},
    ]
    res = compose_context.transfer_groove(src, tgt, timing_strength=1.0, velocity_strength=0.5)
    _check(res["ok"] and res["modified_count"] == 2, "groove was not applied")
    _check(abs(res["notes"][1]["time_bars"] - 0.0775) < 1e-4, "swing offset not transferred")
    _check(abs(res["notes"][1]["velocity"] - 0.60) < 0.01, "velocity not blended")
    mixed = [
        {"midi": 60, "position_ticks": 384, "length_ticks": 96, "velocity": 0.80, "pan": 0.25},
        {"midi": 64, "time": 8.0, "duration": 2.0, "velocity": 0.70},
        {"midi": 67, "start_bar": 1.5, "length_bars": 0.5, "velocity": 0.60, "muted": True, "release": 0.4},
    ]
    res2 = compose_context.transfer_groove(src, mixed, timing_strength=1.0, velocity_strength=0.0)
    by = {n["midi"]: n for n in res2["notes"]}
    _check(len(res2["notes"]) == 3, "notes were dropped")
    _check(abs(by[60]["time_bars"] - 1.0) < 0.02 and by[60]["pan"] == 0.25, "tick note lost position or pan")
    _check(abs(by[60]["duration_bars"] - 0.25) < 1e-4, "tick length not converted")
    _check(abs(by[64]["time_bars"] - 2.0) < 0.02 and abs(by[64]["duration_bars"] - 0.5) < 1e-4, "beat note moved")
    _check(by[67]["muted"] is True and by[67]["time_bars"] == 1.5 and by[67]["release"] == 0.4, "muted note changed")
    return {"modified_count": res["modified_count"], "preserved_fields": ["muted", "pan", "release"]}


# --------------------------------------------------------------------------- 3. flp_compiler


def t_flp_roundtrip(tmp: Path) -> dict[str, Any]:
    from .. import flp_parser

    out = tmp / "sketch.flp"
    res = _build_demo_flp(out)
    _check(res["ok"] and out.is_file(), "build failed")
    parsed = flp_parser.inspect_flp(out)
    _check(parsed["ok"], "inspect failed")
    _check(not parsed["warnings"], f"warnings: {parsed['warnings']}")
    _check(parsed["tempo"] == 140.0, f"tempo={parsed['tempo']}")
    _check(parsed["channels"][0]["sample_path"] == r"D:\Kits\kick_01.wav", "sample path lost")
    _check(parsed["channels"][1]["mixer_track"] == 2, "mixer routing lost")
    p1 = parsed["patterns"][0]
    _check(p1["note_count"] == 3 and p1["notes"][2]["slide"] is True, "notes or slide flag lost")
    return {"bytes": out.stat().st_size, "channels": len(parsed["channels"]), "notes": p1["note_count"], "warnings": 0}


def t_flp_binary_invariants(tmp: Path) -> dict[str, Any]:
    from .. import flp_builder, flp_parser

    out = tmp / "standalone_audio_clip.flp"
    res = flp_builder.build_flp(
        out,
        tempo=140.0,
        channels=[{"name": "Drums", "kind": "audio_clip", "sample_path": str(tmp / "drums.wav"), "mixer_track": 1}],
        placements=[{"channel": 0, "track": 1, "start_bar": 1.0, "length_bars": 4.0}],
        track_names={"1": "Drums"},
        mixer_tracks={"1": "Drums"},
        dry_run=False,
    )
    _check(res["ok"], "build failed")
    raw = out.read_bytes()
    dlen = struct.unpack_from("<I", raw, 18)[0]
    evs = list(flp_parser._iter_raw_events(raw[22 : 22 + dlen]))
    keys = {k for k, _, _ in evs}
    for k in (159, 215, 219, 237):
        _check(k in keys, f"event {k} missing")
    ev9 = next(d for k, d, _ in evs if k == 9)
    ev10 = next(d for k, d, _ in evs if k == 10)
    _check(ev9 == b"\x01", "Song Mode event is not 1")
    _check(ev10 == b"\x00", "the project would open FL's Song info window")
    ev103 = struct.unpack("<H", next(d for k, d, _ in evs if k == 103))[0]
    ev236 = [d for k, d, _ in evs if k == 236]
    _check(ev103 == len(ev236) == 18, f"mixer tracks ev103={ev103}, ev236={len(ev236)}")
    tracks = [d for k, d, _ in evs if k == 238]
    _check(tracks and all(len(d) == 70 for d in tracks), f"track event sizes {sorted({len(d) for d in tracks})}")
    ev233 = next(d for k, d, _ in evs if k == 233)
    _check(len(ev233) == 80, f"clip record is {len(ev233)} bytes")
    offsets = struct.unpack_from("<ff", ev233, 24)
    _check(offsets == (-1.0, -1.0), f"audio clip offsets {offsets}")
    return {"mixer_tracks": ev103, "track_events": len(tracks), "track_bytes": 70, "clip_offsets": list(offsets)}


def t_flp_arrange_cow(tmp: Path) -> dict[str, Any]:
    from .. import flp_parser, flp_writer

    src = tmp / "base.flp"
    _build_demo_flp(src, sections=None)
    original = src.read_bytes()
    out = tmp / "arranged.flp"
    try:
        flp_writer.arrange_flp(src, src, placements=[{"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1}], dry_run=False)
        raise BenchmarkFailure("in-place arrange was not refused")
    except ValueError:
        pass
    res = flp_writer.arrange_flp(
        src,
        out,
        placements=[
            {"pattern": 1, "track": 1, "start_bar": 1, "length_bars": 1, "repeat": 4},
            {"channel": 1, "track": 3, "start_bar": 1, "length_bars": 4},
        ],
        markers=[{"name": "Intro", "bar": 1}, {"name": "Drop", "bar": 5, "numerator": 3, "denominator": 4}],
        track_names={"1": "Drums", "3": "808"},
        dry_run=False,
    )
    _check(res["ok"] and res["clips_added"] == 5, f"clips_added={res.get('clips_added')}")
    _check(src.read_bytes() == original, "source bytes changed")
    parsed = flp_parser.inspect_flp(out)
    arr = parsed["arrangements"][0]
    kinds = [c.get("kind") for c in arr["clips"]]
    _check(kinds.count("pattern") == 4 and kinds.count("channel") == 1, f"clip kinds {kinds}")
    names = [m["name"] for m in arr["markers"]]
    _check(names == ["Intro", "Drop"], f"markers {names}")
    _check(not parsed["warnings"], f"warnings {parsed['warnings']}")
    return {"clips_after": res["clips_after"], "pattern_clips": 4, "channel_clips": 1, "markers": len(names), "source_unchanged": True}


def t_flp_audit(tmp: Path) -> dict[str, Any]:
    from .. import flp_builder, flp_writer

    udd = tmp / "udd"
    install = tmp / "fl"
    user_sample = udd / "FL Studio" / "Samples" / "user_clap.wav"
    factory_sample = install / "Data" / "Patches" / "Packs" / "Drums" / "factory_kick.wav"
    for p in (user_sample, factory_sample):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"RIFF")
    proj_dir = tmp / "project"
    proj_dir.mkdir()
    (proj_dir / "moved_hat.wav").write_bytes(b"RIFF")
    out = proj_dir / "audit.flp"
    channels = [
        {"name": "Factory Kick", "kind": "sampler", "mixer_track": 1,
         "sample_path": r"%FLStudioFactoryData%\Data\Patches\Packs\Drums\factory_kick.wav"},
        {"name": "User Clap", "kind": "sampler", "mixer_track": 2,
         "sample_path": r"%FLStudioUserData%\Samples\user_clap.wav"},
        {"name": "Moved Hat", "kind": "sampler", "mixer_track": 3, "sample_path": r"E:\Old Kits\moved_hat.wav"},
        {"name": "Win Missing", "kind": "sampler", "mixer_track": 4, "sample_path": r"C:\Nowhere\missing_snare.wav"},
        {"name": "Posix Missing", "kind": "sampler", "mixer_track": 5, "sample_path": "/Volumes/Gone/missing_perc.wav"},
    ]
    with _env(FLMCP_USER_DATA_DIR=str(udd), FLMCP_FL_INSTALL_DIR=str(install)):
        flp_builder.build_flp(out, tempo=120.0, channels=channels, dry_run=False)
        aud = flp_writer.audit_flp(out)
    _check(aud["ok"], "audit failed")
    counts = aud["counts"]
    _check(counts["found_samples"] == 3, f"found={counts['found_samples']}")
    _check(counts["missing_samples"] == 2, f"missing={counts['missing_samples']}")
    missing_text = json.dumps(aud["missing_samples"])
    _check("missing_snare" in missing_text and "missing_perc" in missing_text, "wrong missing samples")
    return {"found_samples": counts["found_samples"], "missing_samples": counts["missing_samples"], "macros_expanded": 2}


def t_flp_diff(tmp: Path) -> dict[str, Any]:
    from .. import flp_builder, flp_writer

    base = tmp / "base.flp"
    flp_builder.build_flp(base, tempo=120.0, channels=[{"name": "Original", "kind": "sampler", "mixer_track": 1}], dry_run=False)
    v2 = tmp / "v2.flp"
    flp_builder.build_flp(
        v2,
        source_path=base,
        tempo=128.0,
        channels=[{"name": "Added 808", "kind": "sampler", "sample_path": r"C:\808.wav", "mixer_track": 2}],
        patterns=[{"index": 1, "name": "Bass", "notes": [
            {"channel": 1, "midi": 36, "start_bar": 0.0, "length_bars": 0.5},
            {"channel": 1, "midi": 43, "start_bar": 0.5, "length_bars": 0.5},
        ]}],
        sections=[{"name": "Verse", "bars": 4, "patterns": [1]}, {"name": "Hook", "bars": 4, "patterns": [1]}],
        dry_run=False,
    )
    diff = flp_writer.diff_flp(base, v2)
    _check(diff["ok"] and diff["identical"] is False, "diff reported identical")
    _check(len(diff["channels"]["added"]) == 1, f"channels added {diff['channels']['added']}")
    _check(len(diff["patterns"]["added"]) == 1, f"patterns added {diff['patterns']['added']}")
    arrs = diff["arrangements"]
    clips_added = sum(int(a.get("clips_added_count") or 0) for a in arrs)
    markers_after = sum(len(a.get("markers_after") or []) if isinstance(a.get("markers_after"), list)
                        else int(a.get("markers_after") or 0) for a in arrs)
    _check(clips_added >= 2, f"clips_added={clips_added}")
    _check(markers_after >= 2, f"markers_after={markers_after}")
    _check(flp_writer.diff_flp(base, base)["identical"] is True, "self-diff not identical")
    return {"channels_added": 1, "patterns_added": 1, "clips_added": clips_added, "markers_after": markers_after}


# --------------------------------------------------------------------------- 4. stems_remix


def t_stems_dsp_separation(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from .. import stem_separation

    mix = _write_synthetic_mix(tmp / "mix.wav")
    res = stem_separation.separate_stems(mix, output_dir=tmp / "stems", backend="dsp")
    _check(res["ok"] and res["backend"] == "dsp", "separation failed")
    _check(set(res["stems"]) == set(stem_separation.STEM_NAMES), f"stems {sorted(res['stems'])}")
    mix_arr, _ = sf.read(str(mix), dtype="float64", always_2d=True)
    total = np.zeros_like(mix_arr)
    for name in stem_separation.STEM_NAMES:
        p = Path(res["stems"][name]["path"])
        info = sf.info(str(p))
        _check(info.subtype == "PCM_24", f"{name} is {info.subtype}")
        arr, sr = sf.read(str(p), dtype="float64", always_2d=True)
        _check(sr == 22050 and arr.shape == mix_arr.shape, f"{name} shape {arr.shape}")
        total += arr
    resid = float(np.sum((total - mix_arr) ** 2) / max(np.sum(mix_arr ** 2), 1e-12))
    energy_ratio = float(np.sum(total ** 2) / max(np.sum(mix_arr ** 2), 1e-12))
    _check(resid < 0.05, f"stem sum residual {resid:.4f} >= 5%")
    return {"stems": 4, "subtype": "PCM_24", "residual_energy_pct": round(resid * 100, 3),
            "energy_ratio": round(energy_ratio, 4)}


def t_stems_short_clips(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from .. import stem_separation

    frames = []
    for n in (64, 1500, 2047):
        wav = tmp / f"short_{n}.wav"
        arr = (0.2 * np.sin(np.linspace(0, 12.0, n))).astype(np.float32)
        sf.write(str(wav), np.stack([arr, arr], axis=1), 22050, subtype="PCM_24")
        res = stem_separation.separate_stems(wav, output_dir=tmp / f"out_{n}", backend="dsp")
        _check(res["ok"], f"{n}-frame clip failed")
        for name in stem_separation.STEM_NAMES:
            got = sf.info(res["stems"][name]["path"]).frames
            _check(got == n, f"{n}-frame clip produced {got}-frame {name}")
        frames.append(n)
    return {"clip_lengths": frames, "frames_preserved": True}


def t_stems_reject_nonfinite(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from .. import stem_separation

    rejected = []
    for label, bad in (("nan", np.nan), ("inf", np.inf)):
        arr = np.full((4096, 2), 0.1, dtype=np.float32)
        arr[100, 0] = bad
        wav = tmp / f"{label}.wav"
        sf.write(str(wav), arr, 22050, subtype="FLOAT")
        try:
            res = stem_separation.separate_stems(wav, output_dir=tmp / f"out_{label}", backend="dsp")
        except ValueError as exc:
            _check("non-finite" in str(exc).lower(), f"unexpected error: {exc}")
            rejected.append(label)
            continue
        _check(res.get("ok") is False and "non-finite" in str(res.get("error", "")).lower(), f"{label} audio accepted")
        rejected.append(label)
    leaked = [p for x in ("nan", "inf") for p in (tmp / f"out_{x}").glob("*.wav")]
    _check(not leaked, f"stems written for invalid audio: {leaked}")
    return {"rejected": rejected}


def t_stems_remix_lanes(tmp: Path) -> dict[str, Any]:
    from .. import flp_parser, stem_separation

    mix = _write_synthetic_mix(tmp / "song.wav")
    out = tmp / "song_remix.flp"
    res = stem_separation.remix_audio_to_flp(
        mix, out, stems_dir=tmp / "song_stems", style="trap", target_bpm=142.0, backend="dsp", bars=8, dry_run=False
    )
    _check(res["ok"] and out.is_file(), "remix failed")
    parsed = flp_parser.inspect_flp(out)
    _check(parsed["tempo"] == 142.0, f"tempo={parsed['tempo']}")
    _check(len(parsed["channels"]) == 8 and len(parsed["patterns"]) == 2, "unexpected channel/pattern count")
    _check(bool(res.get("synthesized_oneshots")), "missing synthesized one-shots in remix")
    arr = parsed["arrangements"][0]
    ch_lanes = sorted({c["track"] for c in arr["clips"] if c.get("kind") == "channel"})
    pat_lanes = sorted({c["track"] for c in arr["clips"] if c.get("kind") == "pattern"})
    _check(ch_lanes == [1, 2, 3, 4], f"stem lanes {ch_lanes}")
    _check(pat_lanes == [5, 6], f"pattern lanes {pat_lanes}")
    _check(len(arr["markers"]) == 2, f"markers {len(arr['markers'])}")
    return {"stem_lanes": ch_lanes, "pattern_lanes": pat_lanes, "channels": len(parsed["channels"]), "tempo": 142.0}


def t_stems_compact_router(tmp: Path) -> dict[str, Any]:
    mix = _write_synthetic_mix(tmp / "track.wav")
    stems_dir = tmp / "router_stems"

    async def go(client: Any) -> tuple[Any, Any]:
        sep = await client.call_tool("fl_audio", {"action": "separate_stems", "args": {
            "path": str(mix), "output_dir": str(stems_dir), "backend": "dsp"}})
        rmx = await client.call_tool("fl_audio", {"action": "remix_to_flp", "args": {
            "audio_path": str(mix), "output_flp": str(tmp / "dnb.flp"), "style": "dnb", "backend": "dsp", "dry_run": True}})
        return sep, rmx

    sep, rmx = _run_mcp("compact", go)
    _check(not sep.is_error and (sep.structured_content or {}).get("ok"), f"separate_stems: {_result_text(sep)[:200]}")
    _check(len((sep.structured_content or {}).get("stems") or {}) == 4, "router did not return 4 stems")
    _check(not rmx.is_error and (rmx.structured_content or {}).get("ok"), f"remix_to_flp: {_result_text(rmx)[:200]}")
    _check(not (tmp / "dnb.flp").exists(), "dry run wrote the FLP")
    return {"separate_stems": "ok", "remix_to_flp": "ok (dry run)", "style": "dnb"}


# --------------------------------------------------------------------------- 5. mixing_audio


def t_mix_loudness_report(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from .. import loudness

    sr = 48000
    t = np.arange(sr * 4) / sr
    amp = 10 ** (-18.0 / 20.0)
    sine = amp * np.sin(2 * np.pi * 1000.0 * t)
    ref = tmp / "sine_-18.wav"
    sf.write(str(ref), np.stack([sine, sine], axis=1), sr, subtype="FLOAT")
    m = loudness.measure(str(ref))
    _check(abs(m["integrated_lufs"] - (-18.0)) < 0.6, f"1 kHz -18 dBFS sine measured {m['integrated_lufs']} LUFS")

    rng = np.random.default_rng(3)
    mix = 0.3 * np.sin(2 * np.pi * 60.0 * t) + 0.05 * rng.standard_normal(t.size)
    mix_path = tmp / "mix.wav"
    sf.write(str(mix_path), np.stack([mix, mix * 0.9], axis=1), sr, subtype="FLOAT")
    rep = loudness.report(str(mix_path), target_lufs=-14.0)
    for key in ("integrated_lufs", "true_peak_dbtp", "sample_peak_dbfs", "lra_lu", "correlation"):
        _check(rep.get(key) is not None, f"{key} missing")
    _check(rep["true_peak_dbtp"] >= rep["sample_peak_dbfs"] - 0.05, "true peak below sample peak")
    _check(set(rep["bands"]) >= {"Sub", "Bass", "Mid", "Air"}, "band analysis missing")
    _check(rep["correlation"] > 0.9, f"correlation {rep['correlation']}")
    return {"sine_lufs": round(m["integrated_lufs"], 2), "mix_lufs": round(rep["integrated_lufs"], 2),
            "mix_true_peak_dbtp": round(rep["true_peak_dbtp"], 2), "flags": len(rep["flags"])}


def t_mix_master_iteration(tmp: Path) -> dict[str, Any]:
    from .. import mix_converge

    target = mix_converge.resolve_target(profile="modern_trap")
    groups = {idx: members for idx, _label, _hz, members in mix_converge._EQ_BAND_GROUPS}
    state = _fake_loudness(lufs=-14.0, tp=-6.0, width=0.80, high_mid=-16.0, air=-18.0)
    eq = [{"band": 0, "gain_db": 0.0}, {"band": 1, "gain_db": 0.0}, {"band": 2, "gain_db": 0.0}]
    vol, sep = 0.0, 0.0
    errors = [mix_converge.score_measurement(state, target)["composite_error"]]
    kinds: set[str] = set()
    first = None
    for _ in range(6):
        plan = mix_converge.plan_master_iteration(state, target, eq, vol, sep)
        if first is None:
            first = plan["actions"]
        if not plan["actions"]:
            break
        for act in plan["actions"]:
            kinds.add(act["kind"])
            if act["kind"] == "eq_band":
                eq[act["band"]]["gain_db"] = act["after_db"]
                for m in groups[act["band"]]:
                    state["bands"][m]["relative_db"] += act["delta_db"]
            elif act["kind"] == "master_volume_db":
                vol = act["after_db"]
                state["integrated_lufs"] += act["delta_db"]
                state["true_peak_dbtp"] += act["delta_db"]
            elif act["kind"] == "stereo_separation":
                sep = act["after"]
                state["width_side_mid"] -= act["delta"] * 0.8
        errors.append(mix_converge.score_measurement(state, target)["composite_error"])
    _check(first is not None, "no plan")
    by_kind = {a["kind"]: a for a in first}
    _check(by_kind.get("master_volume_db", {}).get("delta_db", 0) > 0, "quiet mix did not get a gain boost")
    _check(by_kind.get("stereo_separation", {}).get("delta", 0) > 0, "over-wide mix was not narrowed")
    high = [a for a in first if a["kind"] == "eq_band" and a["band"] == 2]
    _check(high and high[0]["delta_db"] > 0, "dull mix did not get a high-band boost")
    _check(all(b <= a + 1e-9 for a, b in zip(errors, errors[1:])), f"error not monotonic: {errors}")
    _check(errors[-1] < errors[0] * 0.6, f"error only fell from {errors[0]} to {errors[-1]}")
    return {"iterations": len(errors) - 1, "composite_error": [round(e, 3) for e in errors], "action_kinds": sorted(kinds)}


def t_mix_true_peak_rollback(tmp: Path) -> dict[str, Any]:
    from .. import live_audio, loudness, mix_converge
    from ..tools import mixer as mixer_tools

    target = mix_converge.resolve_target(profile="modern_trap")
    hot = mix_converge.plan_master_iteration(_fake_loudness(lufs=-7.0, tp=2.5), target, [], 0.0, 0.0)
    vol_actions = [a for a in hot["actions"] if a["kind"] == "master_volume_db"]
    _check(vol_actions and vol_actions[0]["delta_db"] < 0, "true-peak overshoot did not lower the master")

    class MasterStub:
        def __init__(self) -> None:
            self.eq = [{"band": i, "gain_db": 0.0} for i in range(3)]
            self.vol_db = 0.0
            self.sep = 0.0

        def call(self, action: str, **p: Any) -> dict[str, Any]:
            if action == "mixer.trackInfo":
                return {"track": 0, "volume_db": self.vol_db, "stereo_separation": self.sep}
            if action == "mixer.getEQ":
                return {"track": 0, "bands": list(self.eq)}
            if action == "mixer.setEQBand":
                self.eq[p["band"]]["gain_db"] = p["gain_db"]
            elif action == "mixer.setVolumeDb":
                self.vol_db = p["db"]
                return {"ok": True, "track": p["track"], "expected_db": self.vol_db, "clamped": False}
            elif action == "mixer.setStereoSep":
                self.sep = p["separation"]
            return {"ok": True}

    stub = MasterStub()
    saved: list[str] = []
    restored: list[str] = []
    seq = iter([_fake_loudness(lufs=-11.5, tp=-3.0), _fake_loudness(lufs=-7.0, tp=2.5)])
    counter = iter(range(100))

    def fake_capture(seconds: float, output_path: Any = None, **kw: Any) -> dict[str, Any]:
        p = tmp / f"capture_{next(counter)}.wav"
        p.write_bytes(b"RIFF")
        return {"ok": True, "path": str(p), "temporary": True, "silent_capture": False}

    async def go(client: Any) -> Any:
        return await client.call_tool("fl_mixer", {"action": "auto_match_reference", "args": {
            "profile": "modern_trap", "max_iterations": 2, "dry_run": False}})

    with contextlib.ExitStack() as stack:
        stack.enter_context(_patched(mixer_tools, "get_client", lambda: stub))
        stack.enter_context(_patched(mixer_tools.mix_session, "save", lambda name, **kw: saved.append(name) or {"ok": True}))
        stack.enter_context(_patched(mixer_tools.mix_session, "restore", lambda name, **kw: restored.append(name) or {"ok": True}))
        stack.enter_context(_patched(live_audio, "capture_live", fake_capture))
        stack.enter_context(_patched(loudness, "report", lambda wav, tgt: next(seq)))
        res = _run_mcp("compact", go)
    _check(not res.is_error, f"auto_match_reference failed: {_result_text(res)[:200]}")
    data = res.structured_content or {}
    _check(data.get("rolled_back") is True, "regression was not rolled back")
    _check(len(saved) >= 1 and len(restored) == 1, f"saved={saved} restored={restored}")
    return {"overshoot_gain_delta_db": vol_actions[0]["delta_db"], "rolled_back": True, "checkpoint": restored[0]}


def t_mix_unmask_carve(tmp: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    from .. import live_audio, mix_converge

    sr = 22050
    t = np.arange(sr * 2) / sr
    kick = 0.6 * np.sin(2 * np.pi * 70.0 * t) + 0.05 * np.sin(2 * np.pi * 3000.0 * t)
    bass = 0.6 * np.sin(2 * np.pi * 75.0 * t) + 0.05 * np.sin(2 * np.pi * 600.0 * t)
    a, b = tmp / "kick.wav", tmp / "bass.wav"
    sf.write(str(a), np.stack([kick, kick], axis=1), sr, subtype="FLOAT")
    sf.write(str(b), np.stack([bass, bass], axis=1), sr, subtype="FLOAT")
    report = live_audio.analyze_masking(str(a), str(b), "Kick", "808")
    _check(report.get("clashes"), "no clash detected between kick and 808")
    plan = mix_converge.plan_unmask_actions(
        report, primary_track=1, secondary_track=2,
        current_secondary_eq=[{"band": 0, "gain_db": 0.0}, {"band": 1, "gain_db": 0.0}, {"band": 2, "gain_db": 0.0}],
    )
    cuts = plan["eq_cuts"]
    _check(cuts, "no EQ cut proposed")
    low = [c for c in cuts if c["band"] == 0]
    _check(low and low[0]["after_db"] < 0, f"no low-band cut: {cuts}")
    _check(plan["recommend_sidechain"] is True, "low-end clash did not recommend sidechain")
    return {"clashes": len(report["clashes"]), "eq_cuts": [{k: c.get(k) for k in ("band", "after_db", "freq_hz")} for c in cuts],
            "recommend_sidechain": True, "planner": "plan_unmask_actions"}


def t_mix_stereo_sign(tmp: Path) -> dict[str, Any]:
    from .. import mix_converge

    target = mix_converge.resolve_target(profile="modern_trap")

    def sep_delta(**kw: Any) -> float:
        plan = mix_converge.plan_master_iteration(_fake_loudness(lufs=target.integrated_lufs, **kw), target, [], 0.0, 0.0,
                                                   adjust_eq=False, adjust_gain=False)
        acts = [a for a in plan["actions"] if a["kind"] == "stereo_separation"]
        return acts[0]["delta"] if acts else 0.0

    too_wide = sep_delta(width=0.95)
    too_narrow = sep_delta(width=0.05)
    mono_bass = sep_delta(low_corr=0.2)
    on_target = sep_delta(width=target.width_side_mid)
    _check(too_wide > 0, f"too-wide delta {too_wide} should move toward +1 (mono)")
    _check(too_narrow < 0, f"too-narrow delta {too_narrow} should move toward -1 (widest)")
    _check(mono_bass > 0, f"poor low-end correlation delta {mono_bass} should merge")
    _check(on_target == 0.0, "on-target width still moved")
    return {"too_wide": too_wide, "too_narrow": too_narrow, "poor_low_corr": mono_bass,
            "convention": "-1.0 widest .. +1.0 merged mono"}


# --------------------------------------------------------------------------- 6. sound_design


def t_sd_classifier(tmp: Path) -> dict[str, Any]:
    from .. import sound_design

    _check(len(sound_design.CONTROL_SPECS) == 24, f"{len(sound_design.CONTROL_SPECS)} control specs")
    mapped = sound_design.classify_parameters(_serum_inventory())
    expected = {"filter_cutoff": 7, "filter_resonance": 8, "amp_attack": 13, "amp_decay": 14, "amp_sustain": 15,
                "amp_release": 16, "osc_detune": 2, "osc_pitch": 4, "reverb_mix": 21, "master_volume": 0,
                "stereo_width": 22}
    wrong = {k: (mapped.get(k) or {}).get("idx") for k, v in expected.items() if (mapped.get(k) or {}).get("idx") != v}
    _check(not wrong, f"misclassified: {wrong}")
    spread = sound_design.classify_parameters([
        {"idx": 0, "name": "Stereo Spread", "value": 0.5},
        {"idx": 1, "name": "Unison Detune", "value": 0.3},
    ])
    _check(spread["stereo_width"]["idx"] == 0 and spread["osc_detune"]["idx"] == 1, "Stereo Spread vs Unison Detune confused")
    return {"control_specs": 24, "mapped": len(mapped), "checked": len(expected) + 2}


def t_sd_shape_sound(tmp: Path) -> dict[str, Any]:
    from .. import sound_design

    mapped = _mapped_serum()

    def changes(intent: str, base: dict[str, Any]) -> dict[str, dict[str, Any]]:
        plan = sound_design.plan_shape_sound(base, intent=intent)
        return {c["control"]: c for c in plan["changes"]}

    def apply(base: dict[str, Any], ch: dict[str, dict[str, Any]]) -> dict[str, Any]:
        ctrls = {k: dict(v) for k, v in base["controls"].items()}
        for name, c in ch.items():
            ctrls[name]["value"] = c["after"]
        return {**base, "controls": ctrls}

    reese = changes("reese_bass", mapped)
    dark_reese = apply(apply(mapped, reese), changes("darker", apply(mapped, reese)))
    pluck = changes("plucky_lead", mapped)
    bright_pluck = apply(apply(mapped, pluck), changes("brighter", apply(mapped, pluck)))
    base = mapped["controls"]
    _check(dark_reese["controls"]["osc_detune"]["value"] > base["osc_detune"]["value"], "dark_reese did not add detune")
    _check(dark_reese["controls"]["filter_cutoff"]["value"] < base["filter_cutoff"]["value"], "dark_reese did not close the filter")
    _check(bright_pluck["controls"]["filter_cutoff"]["value"] > base["filter_cutoff"]["value"], "bright_pluck did not open the filter")
    _check(bright_pluck["controls"]["amp_sustain"]["value"] < base["amp_sustain"]["value"], "bright_pluck kept a long sustain")
    return {
        "dark_reese": "reese_bass + darker",
        "bright_pluck": "plucky_lead + brighter",
        "dark_reese_cutoff": dark_reese["controls"]["filter_cutoff"]["value"],
        "bright_pluck_cutoff": bright_pluck["controls"]["filter_cutoff"]["value"],
    }


def t_sd_snapshot_roundtrip(tmp: Path) -> dict[str, Any]:
    from .. import sound_design

    client = _FakeSynthClient("Serum")
    with _env(FLMCP_PATCH_STORE_DIR=str(tmp / "patches"), FLMCP_PLUGIN_MAP_CACHE=str(tmp / "maps.json")):
        saved = sound_design.save_patch_snapshot(client, "init_pad", index=0)
        _check(saved["ok"] and saved["param_count"] == len(client.params), "snapshot not saved")
        client.params[21]["value"] = 0.6
        sound_design.save_patch_snapshot(client, "wet_pad", index=0)
        listing = sound_design.list_patch_snapshots("serum")
        loaded = sound_design.load_patch_snapshot("init_pad")
        try:
            sound_design.load_patch_snapshot("does_not_exist")
            raise BenchmarkFailure("missing snapshot loaded")
        except ValueError:
            pass
    names = sorted(r["name"] for r in listing["snapshots"])
    _check(names == ["init_pad", "wet_pad"], f"listing {names}")
    _check(loaded["plugin"] == "Serum" and abs(loaded["params"]["21"] - 0.15) < 1e-6, "loaded values differ")
    _check(all(abs(loaded["params"][str(p["idx"])] - v["value"]) < 1e-5
               for p, v in zip(_serum_inventory(), _serum_inventory())), "param vector changed")
    return {"snapshots": names, "param_count": saved["param_count"], "mapped_controls": saved["mapped_controls"]}


def t_sd_mutate_locks(tmp: Path) -> dict[str, Any]:
    from .. import sound_design

    mapped = _mapped_serum()
    a = sound_design.plan_mutate_patch(mapped, amount=0.25, seed=7, lock_groups=["level", "pitch"])
    b = sound_design.plan_mutate_patch(mapped, amount=0.25, seed=7, lock_groups=["level", "pitch"])
    c = sound_design.plan_mutate_patch(mapped, amount=0.25, seed=8, lock_groups=["level", "pitch"])
    _check(a["locked_groups"] == ["level", "pitch"], f"locked {a['locked_groups']}")
    _check(a["changes"], "mutation changed nothing")
    _check(a["changes"] == b["changes"], "same seed gave different results")
    _check(a["changes"] != c["changes"], "different seed gave identical results")
    touched = {ch["group"] for ch in a["changes"]}
    _check(not touched & {"level", "pitch"}, f"locked groups mutated: {touched}")
    _check(all(0.0 <= ch["after"] <= 1.0 for ch in a["changes"]), "value out of range")
    return {"changes": len(a["changes"]), "groups_touched": sorted(touched), "deterministic": True}


def t_sd_morph(tmp: Path) -> dict[str, Any]:
    from .. import sound_design

    ctrls = {"amp_attack": {"idx": 1, "group": "amp_env"}}
    sa = {"name": "a", "plugin": "Serum", "controls": ctrls, "params": {"0": 0.2, "1": 0.1, "2": 1.0}}
    sb = {"name": "b", "plugin": "Serum", "controls": ctrls, "params": {"0": 0.6, "1": 0.9, "3": 0.5}}
    plan = sound_design.plan_morph_patches(sa, sb, t=0.25)
    by = {c["param"]: c["after"] for c in plan["changes"]}
    _check(abs(by[0] - 0.3) < 1e-6 and abs(by[1] - 0.3) < 1e-6, f"interpolation wrong: {by}")
    _check(set(by) == {0, 1}, "non-shared params were morphed")
    locked = sound_design.plan_morph_patches(sa, sb, t=0.5, lock_groups=["amp_env"])
    _check({c["param"] for c in locked["changes"]} == {0}, "locked group was morphed")
    try:
        sound_design.plan_morph_patches(sa, {**sb, "plugin": "Vital"}, t=0.5)
        raise BenchmarkFailure("cross-plugin morph accepted")
    except ValueError as exc:
        _check("different plugins" in str(exc), f"unexpected error {exc}")
    return {"t": 0.25, "interpolated": by, "cross_plugin_rejected": True}


TASKS: tuple[BenchmarkTask, ...] = (
    _task("discovery.compact_budget", "discovery", "Compact default ≤15 tools with ≥85% schema reduction", t_discovery_compact_budget),
    _task("discovery.router_dispatch", "discovery", "fl_compose router dispatches analyze_musical_context", t_discovery_router_dispatch),
    _task("discovery.search_tools", "discovery", "fl_search_tools returns router and router_action", t_discovery_search_tools),
    _task("discovery.enable_atomic", "discovery", "fl_enable_toolsets rejects invalid targets atomically", t_discovery_enable_atomic),
    _task("discovery.bulk_redos", "discovery", "mixer_bulk ReDoS preflight on flat and compact paths", t_discovery_bulk_redos),
    _task("composition.key_chords", "composition", "Key and chord inference: Am | F | C | G", t_comp_key_chords),
    _task("composition.bass_locked", "composition", "Kick-locked 808 bass on chord roots with slides", t_comp_bass_locked),
    _task("composition.countermelody", "composition", "Countermelody fills the lead's gaps", t_comp_countermelody),
    _task("composition.drum_variation", "composition", "Drum variation adds a bar-4 fill and hat rolls", t_comp_drum_variation),
    _task("composition.transfer_groove", "composition", "Groove transfer keeps ticks, beats, mutes, pan and release", t_comp_transfer_groove),
    _task("flp_compiler.roundtrip", "flp_compiler", "Standalone .flp round-trips with 0 warnings", t_flp_roundtrip),
    _task("flp_compiler.binary_invariants", "flp_compiler", "FL 24–26 binary invariants (song mode, 18 inserts, 70 B tracks, clip offsets)", t_flp_binary_invariants),
    _task("flp_compiler.arrange_cow", "flp_compiler", "Copy-on-write arrange_flp adds clips and markers", t_flp_arrange_cow),
    _task("flp_compiler.audit", "flp_compiler", "audit_flp expands macros and finds missing Windows/POSIX assets", t_flp_audit),
    _task("flp_compiler.diff", "flp_compiler", "diff_flp reports added channels, notes, clips and markers", t_flp_diff),
    _task("stems_remix.dsp_separation", "stems_remix", "DSP 4-stem separation: 24-bit WAVs, energy conserved", t_stems_dsp_separation),
    _task("stems_remix.short_clips", "stems_remix", "Clips under 2048 samples separate with exact length", t_stems_short_clips),
    _task("stems_remix.reject_nonfinite", "stems_remix", "NaN/Inf audio is rejected", t_stems_reject_nonfinite),
    _task("stems_remix.remix_lanes", "stems_remix", "remix_audio_to_flp: stems on lanes 1–4, 808/Drums on 5–6", t_stems_remix_lanes),
    _task("stems_remix.compact_router", "stems_remix", "fl_audio router runs separate_stems and remix_to_flp", t_stems_compact_router),
    _task("mixing_audio.loudness_report", "mixing_audio", "BS.1770 loudness report on synthetic audio", t_mix_loudness_report),
    _task("mixing_audio.master_iteration", "mixing_audio", "plan_master_iteration converges monotonically to the profile", t_mix_master_iteration),
    _task("mixing_audio.true_peak_rollback", "mixing_audio", "True-peak overshoot lowers gain and rolls back", t_mix_true_peak_rollback),
    _task("mixing_audio.unmask_carve", "mixing_audio", "Masking clash yields a targeted EQ carve", t_mix_unmask_carve),
    _task("mixing_audio.stereo_sign", "mixing_audio", "Stereo separation sign: -1 widest, +1 merged mono", t_mix_stereo_sign),
    _task("sound_design.classifier", "sound_design", "24-control classifier maps synth parameters", t_sd_classifier),
    _task("sound_design.shape_sound", "sound_design", "plan_shape_sound: dark_reese and bright_pluck", t_sd_shape_sound),
    _task("sound_design.snapshot_roundtrip", "sound_design", "Patch snapshot save → list → load", t_sd_snapshot_roundtrip),
    _task("sound_design.mutate_locks", "sound_design", "Seeded mutation honours level/pitch locks", t_sd_mutate_locks),
    _task("sound_design.morph", "sound_design", "Patch morph interpolates and rejects cross-plugin", t_sd_morph),
)
