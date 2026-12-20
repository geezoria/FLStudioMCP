"""Issue synthesis, overall score weighting, fLMCP recommendations, and top-level critique entrypoints."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

from ._metrics import (
    evaluate_reference_deficits,
    measure_clipping_and_headroom,
    measure_tonal_and_width_profile,
)
from ._phase_groove import (
    _clamp,
    _rf,
)

_RESOLVE_TRACK_HINT = "resolve track index via fl_project(action='snapshot')"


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


def _lookup_role_track(track_roles: dict[str, int] | None, *names: str) -> int | None:
    if not track_roles:
        return None
    lowered = {str(k).strip().lower(): v for k, v in track_roles.items()}
    for name in names:
        if name in lowered:
            val = lowered[name]
            if not isinstance(val, bool) and isinstance(val, int) and val >= 0:
                return val
    return None


def _build_recommendations(
    issues: list[dict[str, Any]],
    *,
    genre: str | None = None,
    bpm_used: float | None = None,
    key_used: str | None = None,
    audio_path: str | None = None,
    track_roles: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    seen_cats: set[str] = set()

    for issue in issues:
        cat = str(issue.get("category") or "")
        if cat in seen_cats:
            continue
        seen_cats.add(cat)

        if cat == "digital_clipping":
            metric = issue.get("metric") or {}
            pk_vals = [
                float(metric[k])
                for k in ("peak_dbfs", "true_peak_dbtp")
                if isinstance(metric.get(k), (int, float))
                and not isinstance(metric.get(k), bool)
                and math.isfinite(float(metric[k]))
            ]
            over_peak = max(pk_vals) if pk_vals else 0.0
            trim_db = round(-max(1.0, over_peak - (-1.0)), 2)
            recs.append({
                "tool": "mixer_gain_stage",
                "router": "fl_mixer",
                "action": "gain_stage",
                "args": {"target_master_db": -1.0, "dry_run": True},
                "trim_db": trim_db,
                "why": (
                    f"Pull Master/bus gain down relatively by ~{trim_db:+.2f} dB (avoid hardcoding an "
                    "absolute Master fader dB) and enforce a true-peak limiter ceiling <= -1.0 dBTP "
                    "to eliminate digital clipping and inter-sample overs."
                ),
            })
            if audio_path:
                recs.append({
                    "tool": "mixer_fit_eq2_master",
                    "router": "fl_mixer",
                    "action": "fit_eq2_master",
                    "args": {
                        "audio_path": audio_path,
                        "target": genre or "streaming_pop",
                        "ceiling_dbtp": -1.0,
                        "apply": False,
                    },
                    "why": "Plan a master limiter ceiling & gain-drive pass to restore clean true-peak headroom.",
                })
        elif cat == "sub_phase_cancellation":
            recs.append({
                "tool": "mixer_apply_intent",
                "router": "fl_mixer",
                "action": "apply_intent",
                "args": {"track": 0, "intent": "mono_bass", "dry_run": True},
                "why": "Mono-sum sub frequencies (< 120 Hz) to eliminate stereo phase cancellation on club and mono playback.",
            })
            bass_track = _lookup_role_track(track_roles, "bass", "sub", "808")
            sep_rec: dict[str, Any] = {
                "tool": "mixer_set_stereo_separation",
                "router": "fl_mixer",
                "action": "set_stereo_separation",
                "args": {"separation": 1.0},
                "role": "bass",
                "why": "Merge the sub/bass insert to mono (+1.0) so left and right channels reinforce instead of cancelling.",
            }
            if bass_track is not None:
                sep_rec["args"]["track"] = bass_track
            else:
                sep_rec["hint"] = _RESOLVE_TRACK_HINT
            recs.append(sep_rec)
        elif cat == "low_end_crowding":
            kick_track = _lookup_role_track(track_roles, "kick", "drums")
            bass_track = _lookup_role_track(track_roles, "bass", "sub", "808")
            sc_rec: dict[str, Any] = {
                "tool": "mixer_setup_sidechain",
                "router": "fl_mixer",
                "action": "setup_sidechain",
                "args": {"style": "duck", "dry_run": True},
                "role": "bass",
                "source_role": "kick",
                "target_role": "bass",
                "why": "Duck the 808/bass insert under the kick transient to clear sustained 20–120 Hz overlap.",
            }
            if kick_track is not None and bass_track is not None:
                sc_rec["args"]["source_track"] = kick_track
                sc_rec["args"]["target_track"] = bass_track
            else:
                sc_rec["hint"] = _RESOLVE_TRACK_HINT
            recs.append(sc_rec)
        elif cat in ("low_mid_mud", "low_mid_harmonic_mud"):
            recs.append({
                "tool": "mixer_apply_intent",
                "router": "fl_mixer",
                "action": "apply_intent",
                "args": {"track": 0, "intent": "de_mud", "freq_hz": 280.0, "dry_run": True},
                "why": "Carve 200–450 Hz low-mid buildup to restore separation and midrange clarity.",
            })
        elif cat == "dull_top_end":
            recs.append({
                "tool": "mixer_set_eq_band",
                "router": "fl_mixer",
                "action": "set_eq_band",
                "args": {"track": 0, "band": 2, "freq_hz": 10000.0, "gain_db": 2.5},
                "why": "Add a gentle high-shelf air lift around 10 kHz (or match EQ2 to the reference) to recover top-end sheen.",
            })
        elif cat == "mono_collapse":
            melodic_track = _lookup_role_track(track_roles, "melodic", "melodic_bus", "synth", "pad", "chords")
            wide_rec: dict[str, Any] = {
                "tool": "mixer_set_stereo_separation",
                "router": "fl_mixer",
                "action": "set_stereo_separation",
                "args": {"separation": -0.35},
                "role": "melodic_bus",
                "why": "Widen non-bass melodic/pad/FX buses (-0.35 stereo separation) to restore stereo width while keeping sub mono.",
            }
            if melodic_track is not None:
                wide_rec["args"]["track"] = melodic_track
            else:
                wide_rec["hint"] = _RESOLVE_TRACK_HINT
            recs.append(wide_rec)
        elif cat == "thin_low_end":
            bass_track = _lookup_role_track(track_roles, "bass", "sub", "808")
            sub_rec: dict[str, Any] = {
                "tool": "mixer_set_eq_band",
                "router": "fl_mixer",
                "action": "set_eq_band",
                "args": {"band": 0, "freq_hz": 60.0, "gain_db": 2.0},
                "role": "bass",
                "why": "Reinforce sub-bass weight around 50–80 Hz so the low end matches the reference.",
            }
            if bass_track is not None:
                sub_rec["args"]["track"] = bass_track
            else:
                sub_rec["hint"] = _RESOLVE_TRACK_HINT
            recs.append(sub_rec)
        elif cat == "sloppy_timing":
            recs.append({
                "tool": "piano_roll_quantize",
                "router": "fl_piano_roll",
                "action": "quantize",
                "args": {"grid_bars": 0.0625, "strength": 0.75},
                "why": "Pull off-pocket transients closer to the 16th-note grid while preserving natural human feel.",
            })
        elif cat == "weak_rhythmic_pulse":
            drums_track = _lookup_role_track(track_roles, "drums", "drum_bus", "perc")
            pulse_rec: dict[str, Any] = {
                "tool": "mixer_apply_intent",
                "router": "fl_mixer",
                "action": "apply_intent",
                "args": {"intent": "compress_punchy", "dry_run": True},
                "role": "drums",
                "why": "Add slow-attack punchy compression on the drum bus to sharpen transient attack.",
            }
            if drums_track is not None:
                pulse_rec["args"]["track"] = drums_track
            else:
                pulse_rec["hint"] = _RESOLVE_TRACK_HINT
            recs.append(pulse_rec)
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
        elif cat in ("arrangement_fatigue", "weak_drop_impact"):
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
                "why": (
                    "Audit build-up vs drop loudness so the drop hits louder with fresh sub-bass entry rather than dipping below the build."
                    if cat == "weak_drop_impact"
                    else "Inspect section-by-section loudness and energy curves to carve contrast and build a stronger drop."
                ),
            })
            if cat == "arrangement_fatigue":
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
        if g_key in GENRE_PROFILES and not any(r.get("tool") == "mixer_fit_eq2_master" for r in recs):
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
    track_roles: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run all 4 musical/rhythmic analyzers + headroom & reference honesty checks and synthesize a scored critique."""
    pkg = _pkg()
    bpm_val = pkg._validate_bpm(bpm)
    if expected_key is not None:
        pkg._parse_key(expected_key)
    if reference_path is not None:
        ref_p = Path(reference_path).expanduser()
        if not ref_p.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {ref_p}")

    arr, _mono, rate, is_stereo, duration_sec, is_silent, dc_offset = pkg._prepare_audio_with_dc(audio, sr)
    min_sec = pkg.MIN_CRITIQUE_SECONDS

    if is_silent or duration_sec < min_sec:
        low_end = pkg.analyze_sub_phase_and_low_end(arr, rate)
        groove = pkg.analyze_groove_and_pocket(arr, rate, bpm=bpm_val)
        tonal = pkg.analyze_tonal_and_harmonic_clash(arr, rate, expected_key=expected_key, bpm=bpm_val)
        arrangement = pkg.analyze_arrangement_and_impact(arr, rate, bpm=bpm_val)
        edge_cat = "silent_audio" if is_silent else "short_clip"
        edge_msg = (
            "Audio is silent; no musical or rhythmic content could be critiqued."
            if is_silent
            else f"Audio clip is very short ({duration_sec:.2f} s < {min_sec:g} s); need a longer phrase for reliable musical critique."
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
        return pkg._sanitize_json({
            "ok": True, "silent": is_silent, "too_short": duration_sec < min_sec,
            "duration_sec": _rf(duration_sec, 3), "sample_rate": rate,
            "channels": int(arr.shape[1]), "dc_offset": _rf(dc_offset, 5),
            "genre": genre, "overall_score": 0.0 if is_silent else 50.0,
            "sub_scores": sub_scores, "low_end": low_end, "groove": groove,
            "tonal": tonal, "arrangement": arrangement,
            "headroom": {
                "peak_dbfs": -120.0, "true_peak_dbtp": -120.0, "rms_dbfs": -120.0, "crest_db": 0.0,
                "overs_samples": 0, "clipped_runs": 0, "is_clipping": False,
                "score_penalty": 0.0, "score_cap": 100.0,
            },
            "issues": issues,
            "recommendations": pkg._build_recommendations(
                issues, genre=genre, bpm_used=bpm_val, audio_path=audio_path, track_roles=track_roles,
            ),
            "reference_comparison": None,
        })

    headroom = measure_clipping_and_headroom(audio, rate)
    spectral_profile = measure_tonal_and_width_profile(arr, rate)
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

    all_issues = [
        *headroom["issues"],
        *low_end["issues"],
        *genre_issues,
        *groove["issues"],
        *tonal["issues"],
        *arrangement["issues"],
    ]

    sub_scores = {
        "low_end_phase": _rf(low_end["score"], 1),
        "groove_pocket": _rf(groove["score"], 1),
        "tonal_clarity": _rf(tonal["score"], 1),
        "arrangement_dynamics": _rf(arrangement["score"], 1),
    }
    raw_overall = (
        0.30 * sub_scores["low_end_phase"]
        + 0.25 * sub_scores["groove_pocket"]
        + 0.25 * sub_scores["tonal_clarity"]
        + 0.20 * sub_scores["arrangement_dynamics"]
    )
    penalized_overall = raw_overall - float(headroom["score_penalty"])
    score_cap = float(headroom["score_cap"])

    # Hard cap <= 70.0 whenever audible stereo sub-bass suffers phase inversion or severe mono cancellation
    # so total mono sub cancellation can never receive a B+ / 80+ overall score!
    has_sub_energy = (
        is_stereo
        and float(low_end.get("sub_rms_dbfs", -90.0)) > -55.0
        and float(low_end.get("sub_energy_ratio", 0.0)) > 1e-4
    )
    if has_sub_energy and (
        float(low_end.get("sub_correlation", 1.0)) < 0.0
        or float(low_end.get("mono_loss_db", 0.0)) < -6.0
    ):
        score_cap = min(score_cap, 70.0)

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

    ref_deficits: dict[str, Any] | None = None
    if ref_res is not None:
        ref_profile = ref_res.get("spectral_profile")
        if isinstance(ref_profile, dict):
            ref_deficits = evaluate_reference_deficits(spectral_profile, ref_profile)
            all_issues.extend(ref_deficits["issues"])
            penalized_overall -= float(ref_deficits["score_penalty"])
            score_cap = min(score_cap, float(ref_deficits["score_cap"]))

    overall_score = _rf(_clamp(min(penalized_overall, score_cap), 0.0, 100.0), 1)

    sev_order = {"high": 0, "medium": 1, "low": 2}
    all_issues.sort(key=lambda x: (sev_order.get(x.get("severity", "low"), 3), x.get("time_sec") or 0.0))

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
        if ref_deficits is not None:
            ref_cmp.update({
                "air_delta_db": ref_deficits["air_delta_db"],
                "high_mid_delta_db": ref_deficits["high_mid_delta_db"],
                "sub_delta_db": ref_deficits["sub_delta_db"],
                "band_deltas_db": ref_deficits["band_deltas_db"],
                "width_ratio": ref_deficits["width_ratio"],
                "reference_width_ratio": ref_deficits["reference_width_ratio"],
                "width_delta": ref_deficits["width_delta"],
                "deficits_penalty": ref_deficits["score_penalty"],
            })

    recs = pkg._build_recommendations(
        all_issues,
        genre=genre_key,
        bpm_used=effective_bpm,
        key_used=tonal.get("key_used"),
        audio_path=audio_path,
        track_roles=track_roles,
    )
    headroom_summary = {k: v for k, v in headroom.items() if k != "issues"}
    return pkg._sanitize_json({
        "ok": True, "silent": False, "too_short": False,
        "duration_sec": _rf(duration_sec, 3), "sample_rate": rate,
        "channels": int(arr.shape[1]), "dc_offset": _rf(dc_offset, 5),
        "genre": genre_key, "overall_score": overall_score, "sub_scores": sub_scores,
        "headroom": headroom_summary, "spectral_profile": spectral_profile,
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
    track_roles: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Load an audio file and run full musical & rhythmic critique."""
    pkg = _pkg()
    pkg._validate_bpm(bpm)
    if expected_key is not None:
        pkg._parse_key(expected_key)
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
        track_roles=track_roles,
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
    track_roles: dict[str, int] | None = None,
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
            track_roles=track_roles,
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
        track_roles=track_roles,
    )
