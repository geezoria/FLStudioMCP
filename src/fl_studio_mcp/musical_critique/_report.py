"""Issue synthesis, overall score weighting, fLMCP recommendations, and top-level critique entrypoints."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

from ._harmony_arrangement import _parse_key
from ._phase_groove import (
    MIN_CRITIQUE_SECONDS,
    _clamp,
    _prepare_audio_with_dc,
    _rf,
    _validate_bpm,
)


def _pkg() -> Any:
    """Resolve the package façade dynamically so monkeypatching `musical_critique.*` always works."""
    return sys.modules[__package__]


def _sanitize_json(obj: Any) -> Any:
    """Recursively guarantee no NaN or Inf floats exist in the returned structure."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _build_recommendations(
    issues: list[dict[str, Any]],
    *,
    genre: str | None = None,
    bpm_used: float | None = None,
    key_used: str | None = None,
    audio_path: str | None = None,
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    seen_cats: set[str] = set()

    for issue in issues:
        cat = str(issue.get("category") or "")
        if cat in seen_cats:
            continue
        seen_cats.add(cat)

        if cat == "sub_phase_cancellation":
            recs.append({
                "tool": "mixer_apply_intent",
                "router": "fl_mixer",
                "action": "apply_intent",
                "args": {"track": 0, "intent": "mono_bass", "dry_run": True},
                "why": "Mono-sum sub frequencies (< 120 Hz) to eliminate stereo phase cancellation on club and mono playback.",
            })
            recs.append({
                "tool": "mixer_set_stereo_separation",
                "router": "fl_mixer",
                "action": "set_stereo_separation",
                "args": {"track": 1, "separation": 1.0},
                "why": "Merge the sub/bass insert to mono (+1.0) so left and right channels reinforce instead of cancelling.",
            })
        elif cat == "low_end_crowding":
            recs.append({
                "tool": "mixer_setup_sidechain",
                "router": "fl_mixer",
                "action": "setup_sidechain",
                "args": {"source_track": 1, "target_track": 2, "style": "duck", "dry_run": True},
                "why": "Duck the 808/bass insert under the kick transient to clear sustained 20–120 Hz overlap.",
            })
        elif cat in ("low_mid_mud", "low_mid_harmonic_mud"):
            recs.append({
                "tool": "mixer_apply_intent",
                "router": "fl_mixer",
                "action": "apply_intent",
                "args": {"track": 0, "intent": "de_mud", "freq_hz": 280.0, "dry_run": True},
                "why": "Carve 200–450 Hz low-mid buildup to restore separation and midrange clarity.",
            })
        elif cat == "sloppy_timing":
            recs.append({
                "tool": "piano_roll_quantize",
                "router": "fl_piano_roll",
                "action": "quantize",
                "args": {"grid_bars": 0.0625, "strength": 0.75},
                "why": "Pull off-pocket transients closer to the 16th-note grid while preserving natural human feel.",
            })
        elif cat == "weak_rhythmic_pulse":
            recs.append({
                "tool": "mixer_apply_intent",
                "router": "fl_mixer",
                "action": "apply_intent",
                "args": {"track": 1, "intent": "compress_punchy", "dry_run": True},
                "why": "Add slow-attack punchy compression on the drum bus to sharpen transient attack.",
            })
        elif cat == "tonal_clash":
            metric = issue.get("metric") or {}
            notes = ", ".join(metric.get("clashing_notes") or []) or "out-of-scale tones"
            bar_val = issue.get("bar")
            loc = f"bar {bar_val} ({issue.get('time_sec')}s)" if bar_val is not None else f"{issue.get('time_sec')}s"
            recs.append({
                "tool": "piano_roll_read",
                "router": "fl_piano_roll",
                "action": "read",
                "args": {},
                "why": f"Inspect notes around {loc} to fix {notes} clashing against {key_used or 'the song key'}.",
            })
        elif cat == "arrangement_fatigue":
            sec_args: dict[str, Any] = {"bars_per_section": 8}
            if audio_path:
                sec_args["audio_path"] = audio_path
            if bpm_used:
                sec_args["bpm"] = round(float(bpm_used), 1)
            recs.append({
                "tool": "mixer_analyze_sections",
                "router": "fl_mixer",
                "action": "analyze_sections",
                "args": sec_args,
                "why": "Inspect section-by-section loudness and energy curves to carve contrast and build a stronger drop.",
            })
            recs.append({
                "tool": "audio_synthesize_oneshot",
                "router": "fl_audio",
                "action": "synthesize_oneshot",
                "args": {"kind": "riser", "duration_bars": 4.0, "bpm": round(float(bpm_used or 128.0), 1)},
                "why": "Synthesize a tempo-synced transition riser to break up the static loop before the next section.",
            })
        elif cat in ("silent_audio", "short_clip"):
            recs.append({
                "tool": "mixer_listen",
                "router": "fl_mixer",
                "action": "listen",
                "args": {"seconds": 8.0},
                "why": "Capture at least 4–8 seconds of active playback to evaluate groove, harmony, and low-end phase.",
            })

    if genre and audio_path:
        from ..mix_converge import GENRE_PROFILES

        g_key = genre.strip().lower()
        if g_key in GENRE_PROFILES:
            recs.append({
                "tool": "mixer_fit_eq2_master",
                "router": "fl_mixer",
                "action": "fit_eq2_master",
                "args": {"audio_path": audio_path, "target": g_key, "apply": False},
                "why": f"Plan a closed-loop 7-band EQ 2 + limiter pass matched to the '{g_key}' target profile.",
            })

    return recs


def critique_samples(
    audio: Any,
    sr: int | float,
    *,
    reference_audio: Any = None,
    reference_sr: int | float | None = None,
    reference_path: str | os.PathLike[str] | None = None,
    bpm: float | None = None,
    expected_key: str | None = None,
    genre: str | None = None,
    audio_path: str | None = None,
) -> dict[str, Any]:
    """Run all 4 musical/rhythmic analyzers on in-memory samples and synthesize a scored critique."""
    pkg = _pkg()
    bpm_val = _validate_bpm(bpm)
    if expected_key is not None:
        _parse_key(expected_key)
    if reference_path is not None:
        ref_p = Path(reference_path).expanduser()
        if not ref_p.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {ref_p}")

    arr, _mono, rate, is_stereo, duration_sec, is_silent, dc_offset = _prepare_audio_with_dc(audio, sr)

    if is_silent or duration_sec < MIN_CRITIQUE_SECONDS:
        low_end = pkg.analyze_sub_phase_and_low_end(arr, rate)
        groove = pkg.analyze_groove_and_pocket(arr, rate, bpm=bpm_val)
        tonal = pkg.analyze_tonal_and_harmonic_clash(arr, rate, expected_key=expected_key, bpm=bpm_val)
        arrangement = pkg.analyze_arrangement_and_impact(arr, rate, bpm=bpm_val)
        edge_cat = "silent_audio" if is_silent else "short_clip"
        edge_msg = (
            "Audio is silent; no musical or rhythmic content could be critiqued."
            if is_silent
            else f"Audio clip is very short ({duration_sec:.2f} s < {MIN_CRITIQUE_SECONDS:g} s); need a longer phrase for reliable musical critique."
        )
        issues = [{
            "severity": "low", "category": edge_cat, "message": edge_msg,
            "bar": None, "time_sec": 0.0,
            "metric": {"duration_sec": _rf(duration_sec, 3), "silent": is_silent},
        }]
        sub_scores = {
            "low_end_phase": _rf(low_end["score"], 1),
            "groove_pocket": _rf(groove["score"], 1),
            "tonal_clarity": _rf(tonal["score"], 1),
            "arrangement_dynamics": _rf(arrangement["score"], 1),
        }
        return _sanitize_json({
            "ok": True, "silent": is_silent, "too_short": duration_sec < MIN_CRITIQUE_SECONDS,
            "duration_sec": _rf(duration_sec, 3), "sample_rate": rate,
            "channels": int(arr.shape[1]), "dc_offset": _rf(dc_offset, 5),
            "genre": genre, "overall_score": 0.0 if is_silent else 50.0,
            "sub_scores": sub_scores, "low_end": low_end, "groove": groove,
            "tonal": tonal, "arrangement": arrangement, "issues": issues,
            "recommendations": pkg._build_recommendations(issues, genre=genre, bpm_used=bpm_val, audio_path=audio_path),
            "reference_comparison": None,
        })

    low_end = pkg.analyze_sub_phase_and_low_end(arr, rate)
    groove = pkg.analyze_groove_and_pocket(arr, rate, bpm=bpm_val)
    effective_bpm = bpm_val if bpm_val is not None else groove.get("bpm_used")
    tonal = pkg.analyze_tonal_and_harmonic_clash(arr, rate, expected_key=expected_key, bpm=effective_bpm)
    arrangement = pkg.analyze_arrangement_and_impact(arr, rate, bpm=bpm_val if bpm_val is not None else effective_bpm)

    genre_issues: list[dict[str, Any]] = []
    genre_key = genre.strip().lower() if isinstance(genre, str) and genre.strip() else None
    if genre_key is not None:
        from ..mix_converge import GENRE_PROFILES

        profile = GENRE_PROFILES.get(genre_key)
        if profile is not None:
            min_corr = float(profile.get("low_end_min_correlation", 0.5))
            already_phase = any(i["category"] == "sub_phase_cancellation" for i in low_end["issues"])
            if (
                is_stereo
                and low_end["sub_rms_dbfs"] > -55.0
                and low_end["sub_energy_ratio"] > 1e-4
                and not already_phase
                and low_end["sub_correlation"] < min_corr
            ):
                low_end["score"] = _rf(max(0.0, low_end["score"] - 12.0), 1)
                genre_issues.append({
                    "severity": "medium", "category": "sub_phase_cancellation",
                    "message": (
                        f"Sub-bass correlation ({low_end['sub_correlation']:+.2f}) is below the "
                        f"'{genre_key}' target ({min_corr:+.2f})."
                    ),
                    "bar": None, "time_sec": 0.0,
                    "metric": {
                        "sub_correlation": low_end["sub_correlation"],
                        "genre_min_correlation": min_corr,
                        "genre": genre_key,
                    },
                })

    all_issues = [*low_end["issues"], *genre_issues, *groove["issues"], *tonal["issues"], *arrangement["issues"]]
    sev_order = {"high": 0, "medium": 1, "low": 2}
    all_issues.sort(key=lambda x: (sev_order.get(x.get("severity", "low"), 3), x.get("time_sec") or 0.0))

    sub_scores = {
        "low_end_phase": _rf(low_end["score"], 1),
        "groove_pocket": _rf(groove["score"], 1),
        "tonal_clarity": _rf(tonal["score"], 1),
        "arrangement_dynamics": _rf(arrangement["score"], 1),
    }
    overall_score = _rf(
        _clamp(
            0.30 * sub_scores["low_end_phase"]
            + 0.25 * sub_scores["groove_pocket"]
            + 0.25 * sub_scores["tonal_clarity"]
            + 0.20 * sub_scores["arrangement_dynamics"],
            0.0,
            100.0,
        ),
        1,
    )

    ref_cmp: dict[str, Any] | None = None
    if reference_audio is not None and reference_sr is not None:
        ref_res = pkg.critique_samples(
            reference_audio, reference_sr, bpm=bpm_val, expected_key=expected_key, genre=genre,
        )
    elif reference_path is not None:
        ref_res = pkg.critique_audio(
            reference_path, bpm=bpm_val, expected_key=expected_key, genre=genre,
        )
    else:
        ref_res = None

    if ref_res is not None:
        ref_cmp = {
            "reference_overall_score": ref_res["overall_score"],
            "overall_score_delta": _rf(overall_score - ref_res["overall_score"], 1),
            "sub_correlation_delta": _rf(low_end["sub_correlation"] - ref_res["low_end"]["sub_correlation"], 3),
            "mono_loss_db_delta": _rf(low_end["mono_loss_db"] - ref_res["low_end"]["mono_loss_db"], 2),
            "swing_percent_delta": _rf(groove["swing_percent"] - ref_res["groove"]["swing_percent"], 1),
            "std_offset_ms_delta": _rf(groove["std_offset_ms"] - ref_res["groove"]["std_offset_ms"], 2),
            "drop_impact_db_delta": _rf(arrangement["drop_impact_db"] - ref_res["arrangement"]["drop_impact_db"], 2),
            "dynamic_range_db_delta": _rf(arrangement["dynamic_range_db"] - ref_res["arrangement"]["dynamic_range_db"], 2),
            "reference_key": ref_res["tonal"].get("detected_key"),
            "reference_bpm": ref_res["groove"].get("bpm_used"),
        }

    recs = pkg._build_recommendations(
        all_issues, genre=genre_key, bpm_used=effective_bpm, key_used=tonal.get("key_used"), audio_path=audio_path,
    )
    return _sanitize_json({
        "ok": True, "silent": False, "too_short": False,
        "duration_sec": _rf(duration_sec, 3), "sample_rate": rate,
        "channels": int(arr.shape[1]), "dc_offset": _rf(dc_offset, 5),
        "genre": genre_key, "overall_score": overall_score, "sub_scores": sub_scores,
        "low_end": low_end, "groove": groove, "tonal": tonal, "arrangement": arrangement,
        "issues": all_issues, "recommendations": recs, "reference_comparison": ref_cmp,
    })


def critique_audio(
    audio_path: str | os.PathLike[str],
    *,
    reference_path: str | os.PathLike[str] | None = None,
    bpm: float | None = None,
    expected_key: str | None = None,
    genre: str | None = None,
) -> dict[str, Any]:
    """Load an audio file and run full musical & rhythmic critique."""
    pkg = _pkg()
    _validate_bpm(bpm)
    if expected_key is not None:
        _parse_key(expected_key)
    if reference_path is not None:
        ref_p = Path(reference_path).expanduser()
        if not ref_p.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {ref_p}")
    samples, sr = pkg.load_audio_samples(audio_path)
    result = pkg.critique_samples(
        samples,
        sr,
        reference_path=reference_path,
        bpm=bpm,
        expected_key=expected_key,
        genre=genre,
        audio_path=str(audio_path),
    )
    result["path"] = str(audio_path)
    return result


def critique_mix(
    audio_or_path: Any,
    sr: int | float | None = None,
    *,
    reference_audio: Any = None,
    reference_sr: int | float | None = None,
    reference_path: str | os.PathLike[str] | None = None,
    bpm: float | None = None,
    expected_key: str | None = None,
    genre: str | None = None,
) -> dict[str, Any]:
    """Top-level convenience entrypoint accepting either an audio file path or `(samples, sr)`."""
    pkg = _pkg()
    if isinstance(audio_or_path, (str, os.PathLike)):
        return pkg.critique_audio(
            audio_or_path,
            reference_path=reference_path,
            bpm=bpm,
            expected_key=expected_key,
            genre=genre,
        )
    if sr is None:
        raise ValueError("sr is required when passing in-memory audio samples to critique_mix")
    return pkg.critique_samples(
        audio_or_path,
        sr,
        reference_audio=reference_audio,
        reference_sr=reference_sr,
        reference_path=reference_path,
        bpm=bpm,
        expected_key=expected_key,
        genre=genre,
    )
