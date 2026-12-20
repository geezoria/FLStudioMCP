"""1-Call "Match My Mix to Reference" audio & FLP mix profiling and comparison engine.

Provides three studio-grade producer workflows with zero eager heavy imports:

* ``analyze_audio_mix_profile(audio_path)`` — Measures 7 calibrated studio
  frequency bands (RMS-normalized relative energy in dB so loudness differences
  never distort tonal comparison), per-band stereo width ``side / (mid + side)``
  in ``0..1``, sub-120 Hz mono correlation (``-1..+1``), dynamic crest factor,
  and BS.1770 loudness / True Peak / DC offset / low-end mono loss via
  ``loudness.measure``.
* ``compare_mix_to_reference(mix_path, reference_path, ...)`` — Computes exact
  7-band tonal & stereo width deltas, LUFS & dynamics deltas, True Peak
  headroom, low-end mono safety, a calibrated ``0..100`` ``match_score``,
  bounded ``±max_eq_move_db`` 3-band FL Track EQ & 7-band Parametric EQ 2
  curves, platform delivery compliance, and prioritized ready-to-call
  ``fl_mixer`` compact tool recommendations.
* ``match_flp_to_reference(flp_path, reference_path, ...)`` — Renders a saved
  ``.flp`` offline in an auto-cleaned temporary directory via ``flp_preview``,
  compares it against the reference audio, and attaches ``flp_preview_audit``,
  ``track_rms_dbfs``, and track-aware recommendations flagging the loudest
  bass/kick/lead/mid mixer inserts behind spectral deviations.

Pure standard library (+ ``path_guard``) at import time so
``tests/test_lazy_imports.py`` stays green. Never prints to stdout.
"""

from __future__ import annotations

import logging
import math
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from . import path_guard

log = logging.getLogger(__name__)

# 7 calibrated studio frequency bands: (key, low_hz, high_hz, center_hz, eq2_shape, weight)
STUDIO_BANDS: tuple[tuple[str, float, float, float, str, float], ...] = (
    ("sub", 20.0, 60.0, 40.0, "low_shelf", 1.15),
    ("low_bass", 60.0, 120.0, 90.0, "peaking", 1.20),
    ("upper_bass", 120.0, 250.0, 180.0, "peaking", 1.10),
    ("low_mid", 250.0, 600.0, 400.0, "peaking", 1.25),
    ("mid", 600.0, 2000.0, 1100.0, "peaking", 1.15),
    ("presence", 2000.0, 6000.0, 3500.0, "peaking", 1.20),
    ("air", 6000.0, 16000.0, 10000.0, "high_shelf", 0.95),
)

VALID_PLATFORMS: tuple[str, ...] = (
    "spotify",
    "apple_music",
    "youtube",
    "club",
    "broadcast",
    "soundcloud",
)

# Canonical platform -> loudness.DELIVERY_TARGETS key + fallback spec (SoundCloud).
_PLATFORM_LOUDNESS_MAP: dict[str, str] = {
    "spotify": "spotify",
    "apple_music": "apple_music",
    "youtube": "youtube",
    "club": "club_dj",
    "broadcast": "broadcast_sync",
    "soundcloud": "spotify",
}

_PLATFORM_SPECS: dict[str, dict[str, Any]] = {
    "spotify": {"label": "Spotify", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
    "apple_music": {"label": "Apple Music (Sound Check)", "target_lufs": -16.0, "max_true_peak_dbtp": -1.0},
    "youtube": {"label": "YouTube", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
    "club": {"label": "Club / DJ Master", "target_lufs": -8.0, "max_true_peak_dbtp": -0.5},
    "broadcast": {"label": "Broadcast / TV Sync (EBU R128 / ATSC A/85)", "target_lufs": -24.0, "max_true_peak_dbtp": -2.0},
    "soundcloud": {"label": "SoundCloud", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
}

_FLOOR_DB = -120.0
_QUIET_BAND_REL_DB = -48.0
_SUBNORMAL_FLOOR = 1e-30
_MAX_RENDER_SECONDS = 300.0
_MAX_AUDIO_FILE_BYTES = 256 * 1024 * 1024
_MAX_AUDIO_FRAMES = 48_000 * 60 * 15  # 15 minutes @ 48 kHz

# Role patterns used to map mixer tracks to spectral regions for FLP-aware recommendations.
_BAND_TRACK_ROLE_PATTERNS: dict[str, tuple[tuple[str, ...], re.Pattern[str]]] = {
    "sub": (
        ("808", "bass"),
        re.compile(r"(?:^|[^a-z0-9])808(?:$|[^a-z0-9])|\b(?:sub|bass|kick|kik|reese|low)\b", re.IGNORECASE),
    ),
    "low_bass": (
        ("808", "bass", "drums"),
        re.compile(r"(?:^|[^a-z0-9])808(?:$|[^a-z0-9])|\b(?:sub|bass|kick|kik|drums?|reese|tom)\b", re.IGNORECASE),
    ),
    "upper_bass": (
        ("bass", "drums", "pad", "pluck"),
        re.compile(r"\b(?:bass|kick|snare|snr|pad|chords?|keys?|piano|guitar|rhodes|warm|low[\s_-]?mid)\b", re.IGNORECASE),
    ),
    "low_mid": (
        ("pad", "pluck", "bass", "lead"),
        re.compile(r"\b(?:pad|chords?|keys?|piano|rhodes|guitar|snare|vocal|vox|synth|brass|strings?|bass)\b", re.IGNORECASE),
    ),
    "mid": (
        ("lead", "pluck", "pad", "supersaw"),
        re.compile(r"\b(?:vocal|vox|lead|synth|piano|keys?|guitar|snare|clap|brass|strings?|pluck)\b", re.IGNORECASE),
    ),
    "presence": (
        ("lead", "supersaw", "drums", "pluck"),
        re.compile(r"\b(?:vocal|vox|lead|synth|supersaw|snare|clap|hat|hi[\s_-]?hat|perc|pluck|guitar|brass)\b", re.IGNORECASE),
    ),
    "air": (
        ("drums", "lead", "supersaw", "pad"),
        re.compile(r"\b(?:hat|hi[\s_-]?hat|cymbal|crash|ride|shaker|perc|vocal|vox|air|lead|supersaw|pad|fx)\b", re.IGNORECASE),
    ),
}


# ---------------------------------------------------------------------------
# Pure-stdlib validation & numeric sanitization helpers
# ---------------------------------------------------------------------------

def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _safe_round(val: Any, ndigits: int = 2) -> float | None:
    f = _finite_float(val)
    if f is None:
        return None
    r = round(f, ndigits)
    return 0.0 if r == 0.0 else r


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace non-finite floats (NaN/Inf) with None for strict ``allow_nan=False`` JSON."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _validate_platform(platform: str) -> str:
    if not isinstance(platform, str):
        raise ValueError(f"platform must be a string, got {type(platform).__name__}")
    key = platform.strip().lower()
    if key not in VALID_PLATFORMS:
        raise ValueError(
            f"Unsupported platform {platform!r}; choose from {', '.join(VALID_PLATFORMS)}"
        )
    return key


def _validate_max_eq_move_db(max_eq_move_db: float) -> float:
    val = _finite_float(max_eq_move_db)
    if val is None or not (0.0 < val <= 18.0):
        raise ValueError(f"max_eq_move_db must be a finite number in (0, 18], got {max_eq_move_db!r}")
    return val


def _select_temp_parent(fallback_dir: Path) -> Path | None:
    """Return OS tempdir when permitted by ``FLMCP_ALLOWED_DIRS``, else ``fallback_dir``."""
    roots = path_guard.allowed_roots()
    if not roots:
        return None
    sys_tmp = Path(tempfile.gettempdir())
    try:
        path_guard.guard_path(sys_tmp, mode="write", purpose="temp workspace", allow_missing=True)
        return sys_tmp
    except ValueError:
        return fallback_dir


def _build_platform_compliance(
    loudness_report: dict[str, Any],
    platform: str,
) -> dict[str, Any]:
    """Evaluate BS.1770 delivery compliance for ``platform`` using ``loudness.delivery_compliance_check``."""
    from . import loudness

    raw = loudness.delivery_compliance_check(loudness_report)
    raw_platforms = raw.get("platforms") or {}

    def _entry_for(plat: str) -> dict[str, Any]:
        mapped = _PLATFORM_LOUDNESS_MAP[plat]
        src = dict(raw_platforms.get(mapped) or {})
        spec = _PLATFORM_SPECS[plat]
        src["label"] = spec["label"]
        src["target_lufs"] = spec["target_lufs"]
        src["max_true_peak_dbtp"] = spec["max_true_peak_dbtp"]
        return src

    canonical_platforms = {p: _entry_for(p) for p in VALID_PLATFORMS}
    target_info = canonical_platforms[platform]
    ready = [p for p in VALID_PLATFORMS if canonical_platforms[p].get("status") == "pass"]

    return _sanitize_json({
        "target_platform": platform,
        "label": target_info.get("label"),
        "status": target_info.get("status", "fail"),
        "target_lufs": target_info.get("target_lufs"),
        "max_true_peak_dbtp": target_info.get("max_true_peak_dbtp"),
        "loudness_penalty_db": target_info.get("loudness_penalty_db"),
        "lufs_delta_db": target_info.get("lufs_delta_db"),
        "true_peak_ok": bool(target_info.get("true_peak_ok")),
        "lra_ok": bool(target_info.get("lra_ok")),
        "notes": list(target_info.get("notes") or []),
        "overall_ready_for": ready,
        "issues": list(raw.get("issues") or []),
        "platforms": canonical_platforms,
    })


def _measure_loudness_with_ogg_fallback(
    guarded_path: Path,
    stereo: Any,
    sr: int,
) -> dict[str, Any]:
    """Run ``loudness.measure`` directly, falling back to a temp PCM WAV for FL Ogg-in-WAV containers."""
    from . import loudness

    try:
        return loudness.measure(str(guarded_path))
    except Exception:
        # FL Studio Ogg-in-WAV (0x674F / 0x6750) cannot be opened by sf.SoundFile directly;
        # transcode the already-decoded stereo PCM into an auto-cleaned temporary WAV.
        import soundfile as sf

        tmp_parent = _select_temp_parent(guarded_path.parent)
        tmp_dir = tempfile.TemporaryDirectory(
            prefix=".flmcp-loud-",
            dir=str(tmp_parent) if tmp_parent is not None else None,
        )
        try:
            tmp_wav = Path(tmp_dir.name) / "decoded.wav"
            sf.write(str(tmp_wav), stereo, sr, subtype="PCM_24")
            return loudness.measure(str(tmp_wav))
        finally:
            tmp_dir.cleanup()


# ---------------------------------------------------------------------------
# 1. Single-audio Mix Profiler
# ---------------------------------------------------------------------------

def analyze_audio_mix_profile(audio_path: str | Path) -> dict[str, Any]:
    """Profile an audio mix or reference file across 7 studio frequency bands, stereo width, loudness, and mono safety.

    Reads WAV/FLAC/OGG (including FL Studio Ogg-in-WAV) lazily using NumPy, SciPy,
    SoundFile, and ``loudness.measure``. Normalizes band energy relative to overall
    RMS so loudness differences do not skew tonal balance measurements.
    """
    guarded = path_guard.guard_path(audio_path, mode="read", purpose="audio", allow_missing=False)
    if not guarded.is_file():
        raise ValueError(f"audio_path must be a regular file: {guarded}")

    file_size = guarded.stat().st_size
    if file_size == 0:
        raise ValueError(f"Audio file is empty: {guarded}")
    if file_size > _MAX_AUDIO_FILE_BYTES:
        raise ValueError(
            f"Audio file ({file_size:,} bytes) exceeds the {_MAX_AUDIO_FILE_BYTES:,} byte analysis limit"
        )

    import io
    try:
        import numpy as np
        import soundfile as sf
        from scipy import signal
    except ImportError as exc:
        raise RuntimeError(
            'Audio mix profiling requires optional `[audio]` dependencies (`numpy`, `scipy`, `soundfile`). '
            'Install with: pip install "flmcp-studio[audio]"'
        ) from exc

    from .sample_library import _extract_embedded_ogg
    from .stem_separation import _read_stereo_audio

    try:
        audio_info = sf.info(str(guarded))
    except Exception:
        audio_info = None
    if audio_info is None:
        # FL Studio Ogg-in-WAV (0x674F/0x6750): inspect embedded Ogg header pre-decode.
        try:
            ogg = _extract_embedded_ogg(guarded)
            if ogg is not None:
                audio_info = sf.info(io.BytesIO(ogg))
        except Exception:
            audio_info = None
    if audio_info is not None and int(getattr(audio_info, "frames", 0) or 0) > _MAX_AUDIO_FRAMES:
        raise ValueError(
            f"Audio file has {int(audio_info.frames):,} frames, exceeding the {_MAX_AUDIO_FRAMES:,} frame limit"
        )

    stereo_f32, sr = _read_stereo_audio(guarded)
    if len(stereo_f32) > _MAX_AUDIO_FRAMES:
        raise ValueError(
            f"Decoded audio has {len(stereo_f32):,} frames, exceeding the {_MAX_AUDIO_FRAMES:,} frame limit"
        )
    loud = _measure_loudness_with_ogg_fallback(guarded, stereo_f32, sr)

    n_frames = int(stereo_f32.shape[0])
    duration_sec = n_frames / float(sr)

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        stereo = np.asarray(stereo_f32, dtype=np.float64)
        stereo = np.where(np.abs(stereo) < _SUBNORMAL_FLOOR, 0.0, stereo)

        left = stereo[:, 0]
        right = stereo[:, 1]
        mid = 0.5 * (left + right)
        side = 0.5 * (left - right)
        mid = np.where(np.abs(mid) < _SUBNORMAL_FLOOR, 0.0, mid)
        side = np.where(np.abs(side) < _SUBNORMAL_FLOOR, 0.0, side)

        total_power = float(0.5 * (np.mean(left * left) + np.mean(right * right)))
        sample_peak = float(np.max(np.abs(stereo))) if n_frames > 0 else 0.0
        overall_rms_db = (10.0 * math.log10(total_power)) if total_power > 1e-18 else None
        sample_peak_db = (20.0 * math.log10(sample_peak)) if sample_peak > 1e-18 else None

        # Compute AC power (mean-subtracted) so pure DC offset is treated as silent, not valid audio.
        left_ac = left - float(np.mean(left)) if n_frames > 0 else left
        right_ac = right - float(np.mean(right)) if n_frames > 0 else right
        left_ac = np.where(np.abs(left_ac) < _SUBNORMAL_FLOOR, 0.0, left_ac)
        right_ac = np.where(np.abs(right_ac) < _SUBNORMAL_FLOOR, 0.0, right_ac)
        ac_power = float(0.5 * (np.mean(left_ac * left_ac) + np.mean(right_ac * right_ac))) if n_frames > 0 else 0.0
        ac_peak = (
            float(max(np.max(np.abs(left_ac)), np.max(np.abs(right_ac))))
            if n_frames > 0
            else 0.0
        )
        is_silent = ac_power <= 1e-12 or ac_peak <= 1e-6
        too_short = n_frames < int(0.25 * sr)
        profile_warnings: list[str] = []
        if is_silent and total_power > 1e-12:
            profile_warnings.append("Audio contains only DC offset (zero AC energy); treated as silent.")
        if too_short:
            profile_warnings.append(
                f"Audio is too short ({duration_sec:.3f} s; minimum 0.25 s required for reliable mix profiling)."
            )

        # Overall stereo width: side_rms / (mid_rms + side_rms) in [0.0, 1.0].
        mid_rms_all = math.sqrt(max(0.0, float(np.mean(mid * mid))))
        side_rms_all = math.sqrt(max(0.0, float(np.mean(side * side))))
        overall_width = (
            float(side_rms_all / (mid_rms_all + side_rms_all))
            if (mid_rms_all + side_rms_all) > 1e-12
            else 0.0
        )

        # Welch PSD with bounded nperseg <= n_frames to prevent SciPy warnings on short clips.
        nperseg = min(16384, n_frames)
        freqs, psd_l = signal.welch(left, fs=sr, nperseg=nperseg, detrend=False)
        _, psd_r = signal.welch(right, fs=sr, nperseg=nperseg, detrend=False)
        _, psd_m = signal.welch(mid, fs=sr, nperseg=nperseg, detrend=False)
        _, psd_s = signal.welch(side, fs=sr, nperseg=nperseg, detrend=False)

        psd_l = np.where(np.abs(psd_l) < _SUBNORMAL_FLOOR, 0.0, psd_l)
        psd_r = np.where(np.abs(psd_r) < _SUBNORMAL_FLOOR, 0.0, psd_r)
        psd_m = np.where(np.abs(psd_m) < _SUBNORMAL_FLOOR, 0.0, psd_m)
        psd_s = np.where(np.abs(psd_s) < _SUBNORMAL_FLOOR, 0.0, psd_s)
        psd_stereo = 0.5 * (psd_l + psd_r)

        df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(sr)
        nyquist = 0.5 * float(sr)

        bands_out: dict[str, dict[str, Any]] = {}
        for idx, (b_name, lo_hz, hi_hz, center_hz, shape, _weight) in enumerate(STUDIO_BANDS):
            if lo_hz >= nyquist:
                bands_out[b_name] = {
                    "hz": [lo_hz, hi_hz],
                    "center_hz": center_hz,
                    "shape": shape,
                    "rms_dbfs": None,
                    "relative_db": None,
                    "stereo_width": None,
                }
                continue
            eff_hi = min(hi_hz, nyquist)
            if idx == len(STUDIO_BANDS) - 1:
                mask = (freqs >= lo_hz) & (freqs <= eff_hi)
            else:
                mask = (freqs >= lo_hz) & (freqs < eff_hi)

            band_pwr = float(np.sum(psd_stereo[mask]) * df) if np.any(mask) else 0.0
            m_pwr = float(np.sum(psd_m[mask]) * df) if np.any(mask) else 0.0
            s_pwr = float(np.sum(psd_s[mask]) * df) if np.any(mask) else 0.0

            if band_pwr > 1e-18 and overall_rms_db is not None:
                band_db = 10.0 * math.log10(band_pwr)
                rel_db: float | None = band_db - overall_rms_db
            else:
                band_db = None
                rel_db = None

            m_rms = math.sqrt(max(0.0, m_pwr))
            s_rms = math.sqrt(max(0.0, s_pwr))
            if (m_rms + s_rms) > 1e-12:
                b_width: float | None = _clamp(s_rms / (m_rms + s_rms), 0.0, 1.0)
            else:
                b_width = 0.0

            bands_out[b_name] = {
                "hz": [lo_hz, hi_hz],
                "center_hz": center_hz,
                "shape": shape,
                "rms_dbfs": _safe_round(band_db, 2),
                "relative_db": _safe_round(rel_db, 2),
                "stereo_width": _safe_round(b_width, 4),
            }

        # Sub-120 Hz mono correlation (-1..+1).
        sub_cut = min(120.0, nyquist * 0.85)
        sub_120_corr: float | None = None
        if sub_cut > 10.0 and n_frames >= 16 and not is_silent:
            sos_sub = signal.butter(4, sub_cut, btype="lowpass", fs=sr, output="sos")
            sub_lr = signal.sosfilt(sos_sub, stereo, axis=0)
            sub_lr = np.where(np.abs(sub_lr) < _SUBNORMAL_FLOOR, 0.0, sub_lr)
            sl = sub_lr[:, 0] - float(np.mean(sub_lr[:, 0]))
            sr_c = sub_lr[:, 1] - float(np.mean(sub_lr[:, 1]))
            sl = np.where(np.abs(sl) < _SUBNORMAL_FLOOR, 0.0, sl)
            sr_c = np.where(np.abs(sr_c) < _SUBNORMAL_FLOOR, 0.0, sr_c)
            var_l = float(np.dot(sl, sl))
            var_r = float(np.dot(sr_c, sr_c))
            if var_l > 1e-14 and var_r > 1e-14:
                denom = math.sqrt(var_l * var_r)
                if denom > 1e-18:
                    sub_120_corr = _clamp(float(np.dot(sl, sr_c)) / denom, -1.0, 1.0)
            elif max(var_l, var_r) > 1e-14:
                # One channel has sub energy while the other is silent -> uncorrelated (0.0).
                sub_120_corr = 0.0

    # Prefer loudness.measure crest / peak / RMS, falling back to direct values if needed.
    rms_dbfs = _finite_float(loud.get("rms_dbfs"))
    if rms_dbfs is None:
        rms_dbfs = overall_rms_db
    peak_dbfs = _finite_float(loud.get("sample_peak_dbfs"))
    if peak_dbfs is None:
        peak_dbfs = sample_peak_db
    crest_db = _finite_float(loud.get("crest_db"))
    if crest_db is None and peak_dbfs is not None and rms_dbfs is not None:
        crest_db = peak_dbfs - rms_dbfs

    return _sanitize_json({
        "ok": True,
        "audio_path": str(guarded),
        "sample_rate": int(sr),
        "channels": int(loud.get("channels") or 2),
        "duration_sec": _safe_round(duration_sec, 4),
        "silent": bool(is_silent),
        "too_short": bool(too_short),
        "warnings": profile_warnings,
        "integrated_lufs": _safe_round(loud.get("integrated_lufs"), 2),
        "momentary_max_lufs": _safe_round(loud.get("momentary_max_lufs"), 2),
        "short_term_max_lufs": _safe_round(loud.get("short_term_max_lufs"), 2),
        "lra_lu": _safe_round(loud.get("lra_lu"), 2),
        "true_peak_dbtp": _safe_round(loud.get("true_peak_dbtp"), 2),
        "sample_peak_dbfs": _safe_round(peak_dbfs, 2),
        "rms_dbfs": _safe_round(rms_dbfs, 2),
        "crest_db": _safe_round(crest_db, 2),
        "dc_offset": _safe_round(loud.get("dc_offset"), 6),
        "mono_loss_db": _safe_round(loud.get("mono_loss_db"), 3),
        "low_end_mono_loss_db": _safe_round(loud.get("low_end_mono_loss_db"), 3),
        "correlation": _safe_round(loud.get("correlation"), 4),
        "low_end_correlation": _safe_round(loud.get("low_end_correlation"), 4),
        "sub_120_correlation": _safe_round(sub_120_corr, 4),
        "overall_stereo_width": _safe_round(overall_width, 4),
        "bands": bands_out,
        "_loudness_report": loud,
    })


def _strip_internal_fields(profile: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in profile.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# 2. Mix-to-Reference Comparison & Action Planner
# ---------------------------------------------------------------------------

def _build_master_eq_curve(
    band_deltas: dict[str, dict[str, Any]],
    *,
    max_eq_move_db: float,
    mix_path_str: str,
    ref_path_str: str,
) -> dict[str, Any]:
    """Compute bounded 7-band Parametric EQ 2 and 3-band FL Track EQ curves clamped to ±max_eq_move_db."""
    eq2_bands: list[dict[str, Any]] = []
    damping = 0.75

    for idx, (b_name, lo_hz, hi_hz, center_hz, shape, _weight) in enumerate(STUDIO_BANDS, start=1):
        bd = band_deltas[b_name]
        delta = _finite_float(bd.get("tonal_delta_db"))
        active = bool(bd.get("active"))
        if delta is not None and active and abs(delta) >= 0.75:
            raw_move = -delta * damping
            clamped_move = _clamp(raw_move, -max_eq_move_db, max_eq_move_db)
            was_clamped = abs(raw_move) > max_eq_move_db + 1e-9
        else:
            clamped_move = 0.0
            was_clamped = False
        eq2_bands.append({
            "band": idx,
            "name": b_name,
            "hz_range": [lo_hz, hi_hz],
            "freq_hz": center_hz,
            "shape": shape,
            "delta_db": _safe_round(delta, 2),
            "recommended_gain_db": _safe_round(clamped_move, 2),
            "clamped": was_clamped,
            "active": active,
        })

    # Aggregate into FL Studio's 3-band Mixer Track EQ (0 = Low, 1 = Mid, 2 = High).
    def _aggregate_track_band(
        track_band: int,
        label: str,
        member_names: tuple[str, ...],
        default_freq: float,
    ) -> dict[str, Any]:
        active_members = [
            (b["name"], float(b["delta_db"]), float(b["freq_hz"]))
            for b in eq2_bands
            if b["name"] in member_names and b["active"] and b["delta_db"] is not None
        ]
        if not active_members:
            return {
                "band": track_band,
                "label": label,
                "dominant_band": None,
                "sub_bands": [],
                "freq_hz": default_freq,
                "gain_db": 0.0,
                "delta_db": 0.0,
                "clamped": False,
                "fl_mixer_call": {
                    "tool": "fl_mixer",
                    "action": "set_eq_band",
                    "args": {"track": 0, "band": track_band, "freq_hz": default_freq, "gain_db": 0.0},
                },
            }
        avg_delta = sum(d for _, d, _ in active_members) / len(active_members)
        dominant = max(active_members, key=lambda item: abs(item[1]))
        # Bias toward the worst member when one sub-band has a strong peak/dip.
        eff_delta = 0.55 * avg_delta + 0.45 * dominant[1]
        freq_hz = dominant[2] if abs(dominant[1]) >= 1.5 else default_freq
        if abs(eff_delta) >= 0.75:
            raw_gain = -eff_delta * damping
            gain_db = _clamp(raw_gain, -max_eq_move_db, max_eq_move_db)
            was_clamped = abs(raw_gain) > max_eq_move_db + 1e-9
        else:
            gain_db = 0.0
            was_clamped = False
        gain_r = _safe_round(gain_db, 2) or 0.0
        return {
            "band": track_band,
            "label": label,
            "dominant_band": dominant[0],
            "sub_bands": [name for name, _, _ in active_members],
            "freq_hz": freq_hz,
            "gain_db": gain_r,
            "delta_db": _safe_round(eff_delta, 2),
            "clamped": was_clamped,
            "fl_mixer_call": {
                "tool": "fl_mixer",
                "action": "set_eq_band",
                "args": {"track": 0, "band": track_band, "freq_hz": freq_hz, "gain_db": gain_r},
            },
        }

    track_eq_3band = [
        _aggregate_track_band(0, "Low", ("sub", "low_bass"), 90.0),
        _aggregate_track_band(1, "Mid", ("upper_bass", "low_mid", "mid"), 400.0),
        _aggregate_track_band(2, "High", ("presence", "air"), 6000.0),
    ]

    return {
        "max_eq_move_db": max_eq_move_db,
        "parametric_eq2_7band": eq2_bands,
        "fl_track_eq_3band": track_eq_3band,
        "fit_eq2_master_call": {
            "tool": "fl_mixer",
            "action": "fit_eq2_master",
            "args": {
                "audio_path": mix_path_str,
                "target": ref_path_str,
                "master_track": 0,
                "max_step_db": max_eq_move_db,
                "apply": False,
            },
        },
    }


def compare_mix_to_reference(
    mix_path: str | Path,
    reference_path: str | Path,
    *,
    platform: str = "spotify",
    max_eq_move_db: float = 4.0,
) -> dict[str, Any]:
    """Compare a stereo mix WAV/FLAC/OGG against a reference track across 7 tonal bands, stereo width, dynamics, loudness, and mono safety.

    Returns exact ``mix - reference`` deltas, a calibrated ``0..100`` ``match_score``,
    bounded ``master_eq_curve`` (3-band FL Track EQ + 7-band Parametric EQ 2),
    ``delivery_compliance`` for ``platform``, and a prioritized list of concrete
    ``actions`` with ready-to-call ``fl_mixer`` suggestions.
    """
    plat = _validate_platform(platform)
    max_move = _validate_max_eq_move_db(max_eq_move_db)

    mix_prof_raw = analyze_audio_mix_profile(mix_path)
    ref_prof_raw = analyze_audio_mix_profile(reference_path)

    mix_loud = mix_prof_raw.get("_loudness_report") or {}
    mix_prof = _strip_internal_fields(mix_prof_raw)
    ref_prof = _strip_internal_fields(ref_prof_raw)

    compliance = _build_platform_compliance(mix_loud, plat)
    plat_spec = _PLATFORM_SPECS[plat]
    plat_target_lufs = float(plat_spec["target_lufs"])
    plat_max_tp = float(plat_spec["max_true_peak_dbtp"])

    def _diff(a: Any, b: Any) -> float | None:
        fa, fb = _finite_float(a), _finite_float(b)
        if fa is None or fb is None:
            return None
        return fa - fb

    # 1. Per-band tonal & stereo width deltas (`mix - ref`).
    band_deltas: dict[str, dict[str, Any]] = {}
    weighted_tonal_errs: list[tuple[float, float]] = []
    width_errs: list[float] = []

    for b_name, lo_hz, hi_hz, center_hz, shape, weight in STUDIO_BANDS:
        mb = mix_prof["bands"][b_name]
        rb = ref_prof["bands"][b_name]
        m_rel = _finite_float(mb.get("relative_db"))
        r_rel = _finite_float(rb.get("relative_db"))
        m_w = _finite_float(mb.get("stereo_width"))
        r_w = _finite_float(rb.get("stereo_width"))

        tonal_delta = _diff(m_rel, r_rel)
        rms_delta = _diff(mb.get("rms_dbfs"), rb.get("rms_dbfs"))
        width_delta = _diff(m_w, r_w)

        # Avoid wild phantom EQ suggestions when a band sits deep in the noise floor in both tracks.
        active = (
            m_rel is not None
            and r_rel is not None
            and max(m_rel, r_rel) > _QUIET_BAND_REL_DB
        )
        if active and tonal_delta is not None:
            weighted_tonal_errs.append((weight, max(0.0, abs(tonal_delta) - 0.3)))
            if width_delta is not None:
                width_errs.append(abs(width_delta))

        band_deltas[b_name] = {
            "hz": [lo_hz, hi_hz],
            "center_hz": center_hz,
            "shape": shape,
            "active": active,
            "mix_relative_db": _safe_round(m_rel, 2),
            "reference_relative_db": _safe_round(r_rel, 2),
            "tonal_delta_db": _safe_round(tonal_delta, 2),
            "rms_delta_db": _safe_round(rms_delta, 2),
            "mix_stereo_width": _safe_round(m_w, 4),
            "reference_stereo_width": _safe_round(r_w, 4),
            "stereo_width_delta": _safe_round(width_delta, 4),
        }

    # 2. Macro loudness, dynamics, stereo, and mono-safety deltas.
    lufs_delta = _diff(mix_prof.get("integrated_lufs"), ref_prof.get("integrated_lufs"))
    crest_delta = _diff(mix_prof.get("crest_db"), ref_prof.get("crest_db"))
    lra_delta = _diff(mix_prof.get("lra_lu"), ref_prof.get("lra_lu"))
    overall_w_delta = _diff(mix_prof.get("overall_stereo_width"), ref_prof.get("overall_stereo_width"))
    sub_corr_delta = _diff(mix_prof.get("sub_120_correlation"), ref_prof.get("sub_120_correlation"))

    mix_tp = _finite_float(mix_prof.get("true_peak_dbtp"))
    tp_headroom = (plat_max_tp - mix_tp) if mix_tp is not None else None
    mix_sub_corr = _finite_float(mix_prof.get("sub_120_correlation"))
    ref_sub_corr = _finite_float(ref_prof.get("sub_120_correlation"))
    mix_low_mono_loss = _finite_float(mix_prof.get("low_end_mono_loss_db"))
    mix_dc = _finite_float(mix_prof.get("dc_offset"))

    low_end_mono_safe = True
    if mix_sub_corr is not None and mix_sub_corr < 0.5:
        low_end_mono_safe = False
    if mix_low_mono_loss is not None and mix_low_mono_loss < -2.5:
        low_end_mono_safe = False

    deltas = {
        "convention": "mix_minus_reference",
        "integrated_lufs_delta_db": _safe_round(lufs_delta, 2),
        "crest_delta_db": _safe_round(crest_delta, 2),
        "lra_delta_lu": _safe_round(lra_delta, 2),
        "overall_stereo_width_delta": _safe_round(overall_w_delta, 4),
        "sub_120_correlation_delta": _safe_round(sub_corr_delta, 4),
        "true_peak_dbtp": _safe_round(mix_tp, 2),
        "platform_true_peak_ceiling_dbtp": plat_max_tp,
        "true_peak_headroom_db": _safe_round(tp_headroom, 2),
        "low_end_mono_safe": low_end_mono_safe,
        "bands": band_deltas,
    }

    # 3. Calibrated 0..100 match_score across 5 dimensions.
    too_short = bool(mix_prof.get("too_short") or ref_prof.get("too_short"))
    compare_warnings = [
        *(mix_prof.get("warnings") or []),
        *(ref_prof.get("warnings") or []),
    ]
    if mix_prof["silent"] or ref_prof["silent"] or too_short:
        sub_scores = {
            "tonal": 0.0,
            "stereo": 0.0,
            "dynamics": 0.0,
            "loudness": 0.0,
            "mono_safety": 0.0,
        }
        match_score = 0.0
    else:
        if weighted_tonal_errs:
            tot_w = sum(w for w, _ in weighted_tonal_errs)
            mean_tonal = sum(w * e for w, e in weighted_tonal_errs) / max(tot_w, 1e-9)
            max_tonal = max(e for _, e in weighted_tonal_errs)
            tonal_err = 0.65 * mean_tonal + 0.35 * max_tonal
            tonal_score = _clamp(100.0 * math.exp(-0.145 * tonal_err), 0.0, 100.0)
        else:
            tonal_score = 0.0

        band_w_err = (sum(width_errs) / len(width_errs)) if width_errs else 0.0
        ov_w_err = abs(overall_w_delta) if overall_w_delta is not None else 0.0
        eff_w_err = max(0.0, (0.6 * band_w_err + 0.4 * ov_w_err) - 0.015)
        stereo_score = _clamp(100.0 - 210.0 * eff_w_err, 0.0, 100.0)

        crest_err = max(0.0, abs(crest_delta) - 0.5) if crest_delta is not None else 0.0
        lra_err = max(0.0, abs(lra_delta) - 1.0) if lra_delta is not None else 0.0
        dyn_err = crest_err + 0.3 * lra_err
        dynamics_score = _clamp(100.0 - 11.0 * dyn_err, 0.0, 100.0)

        lufs_err = max(0.0, abs(lufs_delta) - 0.5) if lufs_delta is not None else 0.0
        # Penalize clipping above platform ceiling only if the mix clips worse than the reference.
        ref_tp = _finite_float(ref_prof.get("true_peak_dbtp"))
        mix_tp_over = max(0.0, (mix_tp - plat_max_tp)) if mix_tp is not None else 0.0
        ref_tp_over = max(0.0, (ref_tp - plat_max_tp)) if ref_tp is not None else 0.0
        rel_tp_over = max(0.0, mix_tp_over - ref_tp_over)
        loudness_score = _clamp(100.0 - 8.5 * lufs_err - 20.0 * rel_tp_over, 0.0, 100.0)

        # Penalize sub-120 Hz mono safety degradation relative to the reference so identical audio always scores ~100.
        mono_safety_score = 100.0
        if mix_sub_corr is not None:
            ref_target_corr = ref_sub_corr if ref_sub_corr is not None else 0.85
            corr_drop = max(0.0, min(0.85, ref_target_corr) - mix_sub_corr)
            if corr_drop > 0.05:
                mono_safety_score -= min(100.0, (corr_drop - 0.05) * 115.0)
        if mix_low_mono_loss is not None:
            ref_low_loss = _finite_float(ref_prof.get("low_end_mono_loss_db"))
            ref_base_loss = ref_low_loss if ref_low_loss is not None else -1.0
            extra_loss = max(0.0, ref_base_loss - mix_low_mono_loss)
            if extra_loss > 1.0:
                mono_safety_score -= min(60.0, (extra_loss - 1.0) * 12.0)
        mono_safety_score = _clamp(mono_safety_score, 0.0, 100.0)

        sub_scores = {
            "tonal": _safe_round(tonal_score, 1),
            "stereo": _safe_round(stereo_score, 1),
            "dynamics": _safe_round(dynamics_score, 1),
            "loudness": _safe_round(loudness_score, 1),
            "mono_safety": _safe_round(mono_safety_score, 1),
        }
        if not weighted_tonal_errs:
            match_score = 0.0
        else:
            match_score = _clamp(
                0.45 * tonal_score
                + 0.18 * stereo_score
                + 0.15 * dynamics_score
                + 0.12 * loudness_score
                + 0.10 * mono_safety_score,
                0.0,
                100.0,
            )

    # 4. Master EQ curve (7-band EQ2 + 3-band FL Track EQ clamped to ±max_eq_move_db).
    master_eq_curve = _build_master_eq_curve(
        band_deltas,
        max_eq_move_db=max_move,
        mix_path_str=mix_prof["audio_path"],
        ref_path_str=ref_prof["audio_path"],
    )

    # 5. Prioritized concrete actions with exact fl_mixer compact calls.
    actions_raw: list[tuple[int, float, dict[str, Any]]] = []

    if mix_prof["silent"]:
        actions_raw.append((
            1,
            100.0,
            {
                "category": "loudness",
                "priority": 1,
                "summary": "Mix audio is silent; verify routing, muted tracks, or render range before matching.",
                "delta": None,
                "recommended_move": "Check Mixer Master output and channel mute states before re-analyzing.",
                "fl_mixer_call": {"tool": "fl_mixer", "action": "all_tracks", "args": {"include_empty": False}},
            },
        ))
    elif too_short:
        actions_raw.append((
            1,
            100.0,
            {
                "category": "loudness",
                "priority": 1,
                "summary": "Audio clip is too short (< 0.25 s) for reliable spectral and loudness mix matching.",
                "delta": None,
                "recommended_move": "Render or capture at least 0.25 seconds (ideally >= 2 seconds) before matching.",
                "fl_mixer_call": {"tool": "fl_mixer", "action": "listen", "args": {"seconds": 4.0}},
            },
        ))
    else:
        # 5a. Mono safety actions (priority 1 when sub phase cancels).
        if not low_end_mono_safe:
            prio = 1 if ((mix_sub_corr is not None and mix_sub_corr < 0.0) or (mix_low_mono_loss is not None and mix_low_mono_loss < -4.0)) else 2
            corr_txt = f"sub-120 Hz correlation {mix_sub_corr:+.2f}" if mix_sub_corr is not None else "low-end phase loss"
            loss_txt = (
                f", low-end mono loss {mix_low_mono_loss:.1f} dB"
                if mix_low_mono_loss is not None
                else ""
            )
            actions_raw.append((
                prio,
                abs(mix_sub_corr or -0.5) * 10.0 + 5.0,
                {
                    "category": "mono_safety",
                    "priority": prio,
                    "summary": f"Low-end mono compatibility risk ({corr_txt}{loss_txt}).",
                    "delta": _safe_round(sub_corr_delta if sub_corr_delta is not None else mix_sub_corr, 3),
                    "recommended_move": "Mono-sum frequencies below 120–150 Hz and check bass/kick polarity.",
                    "fl_mixer_call": {
                        "tool": "fl_mixer",
                        "action": "apply_chain",
                        "args": {"track": 0, "chain": "sub_mono_tight", "dry_run": True},
                    },
                },
            ))

        # 5b. True-peak ceiling & DC offset loudness actions.
        if mix_tp is not None and mix_tp > plat_max_tp + 0.05:
            excess = mix_tp - plat_max_tp
            trim_db = round(_clamp(-excess - 0.2, -6.0, -0.2), 2)
            chain_name = "master_club" if plat == "club" else "master_gentle"
            actions_raw.append((
                1,
                excess * 10.0 + 4.0,
                {
                    "category": "loudness",
                    "priority": 1,
                    "summary": (
                        f"True peak ({mix_tp:+.2f} dBTP) exceeds {plat_spec['label']} ceiling "
                        f"({plat_max_tp:+.1f} dBTP) by {excess:.2f} dB."
                    ),
                    "delta": _safe_round(excess, 2),
                    "recommended_move": (
                        f"Lower master limiter ceiling to {plat_max_tp:+.1f} dBTP "
                        f"or trim master gain by {trim_db:+.2f} dB."
                    ),
                    "fl_mixer_call": {
                        "tool": "fl_mixer",
                        "action": "apply_chain",
                        "args": {"track": 0, "chain": chain_name, "dry_run": True},
                    },
                },
            ))

        if mix_dc is not None and abs(mix_dc) > 0.01:
            actions_raw.append((
                2,
                abs(mix_dc) * 100.0,
                {
                    "category": "eq",
                    "priority": 2,
                    "summary": f"DC offset detected ({mix_dc:.4f}); wastes limiter headroom.",
                    "delta": _safe_round(mix_dc, 5),
                    "recommended_move": "Apply a 25–30 Hz high-pass filter on Master before limiting.",
                    "fl_mixer_call": {
                        "tool": "fl_mixer",
                        "action": "apply_chain",
                        "args": {"track": 0, "chain": "sub_mono_tight", "dry_run": True},
                    },
                },
            ))

        # 5c. Aggregated 3-band FL Track EQ actions (at most one set_eq_band per (track=0, band) slot).
        # Full 7-band detail remains in master_eq_curve["parametric_eq2_7band"].
        band_ranges = {name: (lo_hz, hi_hz) for name, lo_hz, hi_hz, _, _, _ in STUDIO_BANDS}
        eq_candidates: list[tuple[float, dict[str, Any]]] = []
        for tb in master_eq_curve["fl_track_eq_3band"]:
            delta = _finite_float(tb.get("delta_db"))
            rec_gain = _finite_float(tb.get("gain_db"))
            if delta is None or rec_gain is None:
                continue
            if abs(delta) < 1.5 or abs(rec_gain) < 0.5:
                continue
            track_band = int(tb["band"])
            label = str(tb["label"])
            dom_name = str(tb.get("dominant_band") or label.lower())
            sub_names = list(tb.get("sub_bands") or [])
            freq_hz = float(tb["freq_hz"])
            lo_hz, hi_hz = band_ranges.get(dom_name, (20.0, 16000.0))
            verb = "Cut" if rec_gain < 0 else "Boost"
            prio = 1 if abs(delta) >= 4.5 else (2 if abs(delta) >= 2.5 else 3)
            eq_candidates.append((
                abs(delta),
                {
                    "category": "eq",
                    "priority": prio,
                    "band": dom_name,
                    "track_eq_band": track_band,
                    "track_eq_label": label,
                    "sub_bands": sub_names,
                    "freq_hz": freq_hz,
                    "summary": (
                        f"{label} band (led by {dom_name}, {int(lo_hz)}–{int(hi_hz)} Hz) is "
                        f"{delta:+.1f} dB vs reference after RMS level matching."
                    ),
                    "delta": _safe_round(delta, 2),
                    "recommended_move": (
                        f"{verb} {abs(rec_gain):.1f} dB around {int(round(freq_hz))} Hz on Master "
                        f"{label} EQ band {track_band} (bounded to ±{max_move:g} dB; "
                        f"see master_eq_curve.parametric_eq2_7band for 7-band detail)."
                    ),
                    "fl_mixer_call": {
                        "tool": "fl_mixer",
                        "action": "set_eq_band",
                        "args": {
                            "track": 0,
                            "band": track_band,
                            "freq_hz": freq_hz,
                            "gain_db": _safe_round(rec_gain, 2),
                        },
                    },
                },
            ))
        eq_candidates.sort(key=lambda item: item[0], reverse=True)
        for impact, act in eq_candidates:
            actions_raw.append((act["priority"], impact, act))

        # 5d. Stereo width actions (remember FL separation: +1.0 = merged mono, -1.0 = widest).
        mix_stereo_width = _finite_float(mix_prof.get("overall_stereo_width"))
        if overall_w_delta is not None and abs(overall_w_delta) >= 0.08:
            too_wide = overall_w_delta > 0.0
            prio = 2 if abs(overall_w_delta) >= 0.16 else 3
            if mix_stereo_width is not None and mix_stereo_width < 0.01:
                actions_raw.append((
                    prio,
                    abs(overall_w_delta) * 15.0,
                    {
                        "category": "stereo",
                        "priority": prio,
                        "summary": (
                            f"Mix is pure mono (stereo width {mix_stereo_width:.3f}, "
                            f"{overall_w_delta:+.2f} vs reference); stereo separation is a no-op when L - R == 0."
                        ),
                        "delta": _safe_round(overall_w_delta, 3),
                        "note": (
                            "Master set_stereo_separation only scales existing side (L - R) signal and has no "
                            "acoustic effect on pure mono audio. Pan complementary non-bass inserts L/R or add "
                            "stereo widening/chorus/room-reverb FX on melodic and percussion tracks instead."
                        ),
                        "recommended_move": (
                            "Pan non-bass melodic/percussion inserts L/R and preview stereo widening or room FX "
                            "(e.g. fl_mixer apply_intent 'stereo_widen'/'reverb_room' or apply_chain 'synth_wide' "
                            "on melodic inserts, keeping sub < 120 Hz mono)."
                        ),
                        "fl_mixer_call": {
                            "tool": "fl_mixer",
                            "action": "apply_intent",
                            "args": {"track": 0, "intent": "stereo_widen", "dry_run": True},
                        },
                    },
                ))
            else:
                # Positive FL separation merges/narrows; negative separates/widens.
                sep_move = _clamp(overall_w_delta * 0.85, -0.45, 0.45)
                direction = "narrow" if too_wide else "widen"
                actions_raw.append((
                    prio,
                    abs(overall_w_delta) * 15.0,
                    {
                        "category": "stereo",
                        "priority": prio,
                        "summary": (
                            f"Overall stereo width is {overall_w_delta:+.2f} vs reference "
                            f"({'wider' if too_wide else 'narrower'} than target)."
                        ),
                        "delta": _safe_round(overall_w_delta, 3),
                        "recommended_move": (
                            f"Adjust Master stereo separation toward {sep_move:+.2f} to {direction} the stereo image "
                            f"(recheck mono translation)."
                        ),
                        "fl_mixer_call": {
                            "tool": "fl_mixer",
                            "action": "set_stereo_separation",
                            "args": {"track": 0, "separation": _safe_round(sep_move, 2)},
                        },
                    },
                ))

        # 5e. Dynamics / crest factor actions.
        if crest_delta is not None and abs(crest_delta) >= 2.2:
            over_comp = crest_delta < 0.0
            prio = 2 if abs(crest_delta) >= 3.5 else 3
            if over_comp:
                rec_txt = (
                    "Mix is more compressed than reference: back off bus compression/limiting "
                    "by 1–2 dB or lengthen compressor attack to recover transient punch."
                )
                chain_choice = "master_gentle"
            else:
                rec_txt = (
                    "Mix has wider peak-to-RMS dynamics than reference: add gentle glue compression "
                    "(1.5–2:1) or soft clipping on the drum/master bus."
                )
                chain_choice = "master_club" if plat == "club" else "master_gentle"
            actions_raw.append((
                prio,
                abs(crest_delta) * 1.4,
                {
                    "category": "dynamics",
                    "priority": prio,
                    "summary": f"Dynamic crest factor differs by {crest_delta:+.1f} dB vs reference.",
                    "delta": _safe_round(crest_delta, 2),
                    "recommended_move": rec_txt,
                    "fl_mixer_call": {
                        "tool": "fl_mixer",
                        "action": "apply_chain",
                        "args": {"track": 0, "chain": chain_choice, "dry_run": True},
                    },
                },
            ))

        # 5f. Loudness vs reference / platform actions.
        mix_lufs = _finite_float(mix_prof.get("integrated_lufs"))
        ref_lufs = _finite_float(ref_prof.get("integrated_lufs"))
        if lufs_delta is not None and abs(lufs_delta) >= 1.5:
            gain_step = _clamp(-lufs_delta, -6.0, 6.0)
            target_lufs_val = _clamp(
                ref_lufs if ref_lufs is not None else plat_target_lufs,
                -30.0,
                -3.0,
            )
            prio = 2 if abs(lufs_delta) >= 3.0 else 3
            actions_raw.append((
                prio,
                abs(lufs_delta) * 1.2,
                {
                    "category": "loudness",
                    "priority": prio,
                    "summary": (
                        f"Integrated loudness is {lufs_delta:+.1f} LU vs reference "
                        f"(mix {mix_lufs:+.1f} LUFS; {plat_spec['label']} target {plat_target_lufs:+.1f} LUFS)."
                        if mix_lufs is not None
                        else f"Integrated loudness differs by {lufs_delta:+.1f} LU vs reference."
                    ),
                    "delta": _safe_round(lufs_delta, 2),
                    "recommended_move": (
                        f"Adjust master limiter drive/gain staging by approximately {gain_step:+.1f} dB "
                        f"(never push Master fader above 0 dB) via closed-loop convergence toward "
                        f"{target_lufs_val:+.1f} LUFS while keeping true peak <= {plat_max_tp:+.1f} dBTP."
                    ),
                    "fl_mixer_call": {
                        "tool": "fl_mixer",
                        "action": "converge_mix",
                        "args": {
                            "mode": "full",
                            "target_lufs": _safe_round(target_lufs_val, 1),
                            "ceiling_dbtp": _safe_round(_clamp(plat_max_tp, -6.0, 0.0), 1),
                            "dry_run": True,
                        },
                    },
                },
            ))

    actions_raw.sort(key=lambda item: (item[0], -item[1]))
    actions = [item[2] for item in actions_raw[:10]]

    return _sanitize_json({
        "ok": True,
        "mix_path": mix_prof["audio_path"],
        "reference_path": ref_prof["audio_path"],
        "platform": plat,
        "max_eq_move_db": max_move,
        "too_short": too_short,
        "warnings": compare_warnings,
        "match_score": _safe_round(match_score, 1),
        "sub_scores": sub_scores,
        "deltas": deltas,
        "master_eq_curve": master_eq_curve,
        "delivery_compliance": compliance,
        "actions": actions,
        "mix_profile": mix_prof,
        "reference_profile": ref_prof,
    })


# ---------------------------------------------------------------------------
# 3. Direct FLP-to-Reference Matcher (Offline Preview + Track-Aware Advice)
# ---------------------------------------------------------------------------

def _build_track_profiles(
    graph: dict[str, Any],
    track_rms_dbfs: dict[str, Any],
) -> list[dict[str, Any]]:
    """Combine FLP mixer track metadata, routed channels/roles, and rendered per-track RMS dBFS."""
    mt_names = {
        int(mt["index"]): (mt.get("name") or f"Insert {mt['index']}")
        for mt in (graph.get("mixer_tracks") or [])
        if isinstance(mt, dict) and mt.get("index") is not None
    }
    ch_by_track: dict[int, list[dict[str, Any]]] = {}
    for ch in graph.get("channels") or []:
        if not isinstance(ch, dict) or ch.get("kind") == "automation_clip":
            continue
        t_idx = int(ch.get("mixer_track") or 0)
        ch_by_track.setdefault(t_idx, []).append(ch)

    profiles: list[dict[str, Any]] = []
    for k, raw_rms in track_rms_dbfs.items():
        try:
            t_idx = int(k)
        except (TypeError, ValueError):
            continue
        rms_val = _finite_float(raw_rms)
        if rms_val is None:
            continue
        chs = ch_by_track.get(t_idx) or []
        roles = sorted({str(c.get("role") or "") for c in chs if c.get("role")})
        ch_names = [str(c.get("name") or "") for c in chs if c.get("name")]
        profiles.append({
            "track": t_idx,
            "name": mt_names.get(t_idx, "Master" if t_idx == 0 else f"Insert {t_idx}"),
            "rms_dbfs": _safe_round(rms_val, 2),
            "roles": roles,
            "channels": ch_names,
        })
    profiles.sort(key=lambda item: (item["track"] == 0, -(item["rms_dbfs"] if item["rms_dbfs"] is not None else -120.0)))
    return profiles


def _pick_suspect_track_for_band(
    band_name: str,
    insert_profiles: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Select the loudest active non-Master insert track most likely driving ``band_name``."""
    audible = [
        p for p in insert_profiles
        if p["track"] > 0 and p["rms_dbfs"] is not None and p["rms_dbfs"] > -75.0
    ]
    if not audible:
        return None
    role_hints, name_rx = _BAND_TRACK_ROLE_PATTERNS.get(
        band_name,
        ((), re.compile(r"$^")),
    )
    matched: list[dict[str, Any]] = []
    for prof in audible:
        haystack = " ".join([prof["name"], *prof["channels"], *prof["roles"]])
        if any(r in role_hints for r in prof["roles"]) or name_rx.search(haystack):
            matched.append(prof)
    pool = matched if matched else audible
    return max(pool, key=lambda p: p["rms_dbfs"])


def match_flp_to_reference(
    flp_path: str | Path,
    reference_path: str | Path,
    *,
    platform: str = "spotify",
    max_seconds: float = 30.0,
    max_eq_move_db: float = 4.0,
) -> dict[str, Any]:
    """Render a saved ``.flp`` offline in a temporary directory and match it against a reference track.

    Automatically cleans up the temporary preview WAV in a ``finally:`` block,
    attaches ``flp_preview_audit`` and ``track_rms_dbfs``, and adds track-aware
    recommendations pinpointing the loudest bass/kick/lead/mid inserts behind
    spectral deviations from the reference.
    """
    t0 = time.perf_counter()
    plat = _validate_platform(platform)
    max_move = _validate_max_eq_move_db(max_eq_move_db)
    max_sec = _finite_float(max_seconds)
    if max_sec is None or not (0.0 < max_sec <= _MAX_RENDER_SECONDS):
        raise ValueError(
            f"max_seconds must be a finite number in (0, {_MAX_RENDER_SECONDS}], got {max_seconds!r}"
        )

    guarded_flp = path_guard.guard_path(flp_path, mode="read", purpose="project", allow_missing=False)
    if not guarded_flp.is_file() or guarded_flp.suffix.lower() != ".flp":
        raise ValueError(f"flp_path must be an existing .flp file: {guarded_flp}")

    from . import flp_parser, flp_preview

    flp_size = guarded_flp.stat().st_size
    if flp_size > flp_parser._MAX_BYTES:
        raise ValueError(
            f"FLP file ({flp_size:,} bytes) exceeds inspection limit ({flp_parser._MAX_BYTES:,} bytes)"
        )

    guarded_ref = path_guard.guard_path(
        reference_path, mode="read", purpose="reference audio", allow_missing=False
    )
    if not guarded_ref.is_file():
        raise ValueError(f"reference_path must be an existing audio file: {guarded_ref}")

    graph = flp_preview.inspect_flp_render_graph(guarded_flp)

    tmp_parent = _select_temp_parent(guarded_flp.parent)
    tmp_dir = tempfile.TemporaryDirectory(
        prefix=".flmcp-refmatch-",
        dir=str(tmp_parent) if tmp_parent is not None else None,
    )
    try:
        tmp_wav = Path(tmp_dir.name) / "flp_preview.wav"
        preview_res = flp_preview.render_flp_preview(
            guarded_flp,
            output_path=tmp_wav,
            sample_rate=44100,
            max_seconds=max_sec,
            overwrite=True,
        )
        comparison = compare_mix_to_reference(
            tmp_wav,
            guarded_ref,
            platform=plat,
            max_eq_move_db=max_move,
        )
    finally:
        tmp_dir.cleanup()

    audit = dict(preview_res.get("audit") or {})
    track_rms_dbfs = dict(audit.get("track_rms_dbfs") or {})
    track_profiles = _build_track_profiles(graph, track_rms_dbfs)
    insert_profiles = [p for p in track_profiles if p["track"] > 0]

    band_to_track_eq = {
        "sub": 0,
        "low_bass": 0,
        "upper_bass": 1,
        "low_mid": 1,
        "mid": 1,
        "presence": 2,
        "air": 2,
    }
    track_eq_labels = {0: "Low", 1: "Mid", 2: "High"}
    damping = 0.75
    grouped_track_eq: dict[tuple[int, int], list[dict[str, Any]]] = {}
    band_deltas = (comparison.get("deltas") or {}).get("bands") or {}

    for b_info in (comparison.get("master_eq_curve") or {}).get("parametric_eq2_7band") or []:
        b_name = str(b_info["name"])
        delta = _finite_float(b_info.get("delta_db"))
        rec_gain = _finite_float(b_info.get("recommended_gain_db"))
        if not b_info.get("active") or delta is None or rec_gain is None:
            continue
        if abs(delta) < 1.8 or abs(rec_gain) < 0.6:
            continue
        suspect = _pick_suspect_track_for_band(b_name, insert_profiles)
        if suspect is None:
            continue
        t_idx = int(suspect["track"])
        t_band = band_to_track_eq[b_name]
        grouped_track_eq.setdefault((t_idx, t_band), []).append({
            "name": b_name,
            "delta": delta,
            "freq_hz": float(b_info["freq_hz"]),
            "suspect": suspect,
        })

    track_recommendations: list[dict[str, Any]] = []
    for (t_idx, t_band), members in grouped_track_eq.items():
        suspect = members[0]["suspect"]
        t_name = str(suspect["name"])
        dominant = max(members, key=lambda item: abs(item["delta"]))
        if len(members) == 1:
            eff_delta = float(dominant["delta"])
        else:
            avg_delta = sum(float(m["delta"]) for m in members) / len(members)
            eff_delta = 0.55 * avg_delta + 0.45 * float(dominant["delta"])
        if abs(eff_delta) < 1.5:
            continue
        rec_gain = _clamp(-eff_delta * damping, -max_move, max_move)
        if abs(rec_gain) < 0.5:
            continue
        rec_gain_r = _safe_round(rec_gain, 2) or 0.0
        freq_hz = float(dominant["freq_hz"])
        dom_name = str(dominant["name"])
        sub_names = [str(m["name"]) for m in members]
        band_desc = (
            dom_name
            if len(sub_names) == 1
            else f"{track_eq_labels[t_band]} ({', '.join(sub_names)})"
        )
        verb = "Cut" if rec_gain_r < 0 else "Boost"
        track_recommendations.append({
            "band": dom_name,
            "track_eq_band": t_band,
            "sub_bands": sub_names,
            "delta_db": _safe_round(eff_delta, 2),
            "track": t_idx,
            "track_name": t_name,
            "track_rms_dbfs": suspect["rms_dbfs"],
            "track_roles": suspect["roles"],
            "summary": (
                f"Track {t_idx} ('{t_name}', {suspect['rms_dbfs']:+.1f} dBFS) is the loudest contributor "
                f"for {band_desc} ({eff_delta:+.1f} dB vs reference)."
            ),
            "recommended_move": (
                f"{verb} {abs(rec_gain_r):.1f} dB around {int(round(freq_hz))} Hz on Track {t_idx} ('{t_name}') "
                f"{track_eq_labels[t_band]} EQ band {t_band} before adjusting Master EQ."
            ),
            "fl_mixer_call": {
                "tool": "fl_mixer",
                "action": "set_eq_band",
                "args": {
                    "track": t_idx,
                    "band": t_band,
                    "freq_hz": freq_hz,
                    "gain_db": rec_gain_r,
                },
            },
        })
    track_recommendations.sort(
        key=lambda item: (-abs(float(item.get("delta_db") or 0.0)), int(item["track"]), int(item["track_eq_band"]))
    )

    # Also add a targeted mono-safety track call if low-end mono safety failed and we found a bass/kick insert.
    if not (comparison.get("deltas") or {}).get("low_end_mono_safe", True):
        low_suspect = _pick_suspect_track_for_band("sub", insert_profiles)
        if low_suspect is not None:
            t_idx = int(low_suspect["track"])
            t_name = str(low_suspect["name"])
            track_recommendations.insert(0, {
                "band": "sub",
                "delta_db": _safe_round((band_deltas.get("sub") or {}).get("tonal_delta_db"), 2),
                "track": t_idx,
                "track_name": t_name,
                "track_rms_dbfs": low_suspect["rms_dbfs"],
                "track_roles": low_suspect["roles"],
                "summary": (
                    f"Low-end mono safety alert: mono-sum Track {t_idx} ('{t_name}', "
                    f"{low_suspect['rms_dbfs']:+.1f} dBFS)."
                ),
                "recommended_move": f"Set Track {t_idx} ('{t_name}') stereo separation to +1.0 (100% merged mono).",
                "fl_mixer_call": {
                    "tool": "fl_mixer",
                    "action": "set_stereo_separation",
                    "args": {"track": t_idx, "separation": 1.0},
                },
            })

    # Enrich top-level actions with top track-specific moves so callers inspecting `actions` get them too.
    actions = list(comparison.get("actions") or [])
    for tr in track_recommendations[:3]:
        actions.append({
            "category": "mono_safety" if "mono" in tr["summary"].lower() else "eq",
            "priority": 1 if "mono" in tr["summary"].lower() else 2,
            "track": tr["track"],
            "track_name": tr["track_name"],
            "band": tr["band"],
            "summary": tr["summary"],
            "delta": tr["delta_db"],
            "recommended_move": tr["recommended_move"],
            "fl_mixer_call": tr["fl_mixer_call"],
        })
    actions.sort(key=lambda a: int(a.get("priority", 3)))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    comparison["flp_path"] = str(guarded_flp)
    comparison["mix_path"] = str(guarded_flp)
    if isinstance(comparison.get("mix_profile"), dict):
        comparison["mix_profile"]["audio_path"] = str(guarded_flp)
    if isinstance(comparison.get("master_eq_curve"), dict):
        comparison["master_eq_curve"]["fit_eq2_master_call"] = {
            "ready": False,
            "requires_rendered_wav": True,
            "render_first": {
                "tool": "fl_flp",
                "action": "flp_preview",
                "args": {"flp_path": str(guarded_flp)},
            },
            "then_call": {
                "tool": "fl_mixer",
                "action": "fit_eq2_master",
                "args": {
                    "audio_path": "<rendered_wav_path>",
                    "target": str(guarded_ref),
                    "master_track": 0,
                    "max_step_db": max_move,
                    "apply": False,
                },
            },
        }
    comparison["flp_preview_audit"] = audit
    comparison["track_rms_dbfs"] = track_rms_dbfs
    comparison["track_profiles"] = track_profiles
    comparison["track_recommendations"] = track_recommendations
    comparison["actions"] = actions[:12]
    comparison["elapsed_ms"] = _safe_round(elapsed_ms, 2)
    return _sanitize_json(comparison)


__all__ = [
    "STUDIO_BANDS",
    "VALID_PLATFORMS",
    "analyze_audio_mix_profile",
    "compare_mix_to_reference",
    "match_flp_to_reference",
]
