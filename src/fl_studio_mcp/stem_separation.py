"""Audio stem separation (Apple Silicon MPS / CUDA / CPU Demucs + built-in DSP fallback)
and one-shot audio-to-FLP remix pipeline.

Heavy dependencies (`numpy`, `scipy`, `soundfile`, `torch`, `demucs`, `librosa`) are
imported strictly lazily so core server startup stays light.
"""

from __future__ import annotations

import importlib.util
import io
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import compose_context, flp_builder

STEM_NAMES: tuple[str, ...] = ("vocals", "drums", "bass", "other")

_REMIX_DRUM_GRIDS: dict[str, dict[int, list[int]]] = {
    "trap": {
        36: [0, 7, 10],                          # Kick
        38: [8],                                 # Half-time Snare on beat 3
        42: [0, 2, 4, 6, 8, 10, 12, 13, 14, 15], # Rolling Hats
    },
    "dnb": {
        36: [0, 10],
        38: [4, 12],
        42: [0, 2, 4, 6, 8, 10, 12, 14],
    },
    "house": {
        36: [0, 4, 8, 12],
        39: [4, 12],
        42: [2, 6, 10, 14],
    },
    "boom_bap": {
        36: [0, 7, 10],
        38: [4, 12],
        42: [0, 2, 4, 6, 8, 10, 12, 14],
    },
}


def detect_stem_capabilities() -> dict[str, Any]:
    """Detect available neural (`demucs` + MPS/CUDA/CPU) and built-in DSP stem separation backends."""
    has_dsp = all(importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "scipy", "soundfile"))
    has_demucs = importlib.util.find_spec("demucs") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    device = "none"
    if has_torch:
        try:
            import torch
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        except Exception:
            device = "cpu"
    recommended = "demucs" if (has_demucs and has_torch) else ("dsp" if has_dsp else "unavailable")
    return {
        "recommended_backend": recommended,
        "dsp_available": has_dsp,
        "demucs_available": has_demucs and has_torch,
        "torch_device": device,
        "platform": sys.platform,
    }


def _read_stereo_audio(path: Path) -> tuple[Any, int]:
    """Read mono/stereo audio (including FL Studio Ogg-in-WAV) as float32 `(frames, 2)`."""
    import numpy as np
    import soundfile as sf

    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        # Handle FL Studio Ogg-in-WAV (0x674F / 0x6750) containers transparently.
        from .sample_library import _extract_embedded_ogg

        ogg = _extract_embedded_ogg(path)
        if ogg is None:
            raise
        data, sr = sf.read(io.BytesIO(ogg), dtype="float32", always_2d=True)

    if data.size == 0 or sr < 4000:
        raise ValueError("Expected non-empty audio at >= 4 kHz")
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def _stem_stats(arr: Any) -> dict[str, float]:
    import numpy as np

    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    return {
        "rms_dbfs": round(20.0 * math.log10(rms), 2) if rms > 1e-9 else -96.0,
        "peak_dbfs": round(20.0 * math.log10(peak), 2) if peak > 1e-9 else -96.0,
    }


def _separate_dsp(audio_path: Path, out_dir: Path) -> dict[str, Any]:
    """Zero-model 4-stem DSP separator using STFT median HPSS + Mid/Side vocal isolation + LR4 bass split."""
    import numpy as np
    import soundfile as sf
    from scipy import ndimage, signal

    audio, sr = _read_stereo_audio(audio_path)
    n_samples = audio.shape[0]
    nperseg = min(2048, max(256, 1 << (min(n_samples, 2048) - 1).bit_length()))
    noverlap = nperseg // 2

    # 1. Harmonic-Percussive Separation (STFT median filtering per channel).
    harm = np.zeros_like(audio)
    perc = np.zeros_like(audio)
    kernel = 17
    for ch in range(2):
        _f, _t, Z = signal.stft(audio[:, ch], fs=sr, nperseg=nperseg, noverlap=noverlap)
        mag = np.abs(Z)
        # Median across time enhances harmonic lines; median across frequency enhances percussive transients.
        h_mag = ndimage.median_filter(mag, size=(1, min(kernel, max(1, mag.shape[1]))))
        p_mag = ndimage.median_filter(mag, size=(min(kernel, max(1, mag.shape[0])), 1))
        denom = (h_mag * h_mag) + (p_mag * p_mag) + 1e-12
        h_mask = (h_mag * h_mag) / denom
        p_mask = (p_mag * p_mag) / denom
        _, h_rec = signal.istft(Z * h_mask, fs=sr, nperseg=nperseg, noverlap=noverlap)
        _, p_rec = signal.istft(Z * p_mask, fs=sr, nperseg=nperseg, noverlap=noverlap)
        harm[:, ch] = h_rec[:n_samples]
        perc[:, ch] = p_rec[:n_samples]

    # 2. Sub/Bass split on harmonic layer (< 220 Hz) via zero-phase Butterworth crossover.
    nyq = sr * 0.5
    bass_cut = min(220.0, nyq * 0.45)
    sos_lp = signal.butter(4, bass_cut, btype="lowpass", fs=sr, output="sos")
    sos_hp = signal.butter(4, bass_cut, btype="highpass", fs=sr, output="sos")
    bass = signal.sosfiltfilt(sos_lp, harm, axis=0).astype(np.float32)
    upper_harm = signal.sosfiltfilt(sos_hp, harm, axis=0).astype(np.float32)

    # 3. Center-panned vocal band isolation (240 Hz - 6000 Hz Mid component).
    mid = 0.5 * (upper_harm[:, 0] + upper_harm[:, 1])
    side = 0.5 * (upper_harm[:, 0] - upper_harm[:, 1])
    vox_hi = min(6000.0, nyq * 0.85)
    vox_lo = min(240.0, vox_hi * 0.5)
    sos_vox = signal.butter(4, [vox_lo, vox_hi], btype="bandpass", fs=sr, output="sos")
    vox_mid = signal.sosfiltfilt(sos_vox, mid).astype(np.float32)
    vocals = np.stack([vox_mid, vox_mid], axis=1)

    # Residual harmonic + stereo side energy becomes `other`.
    other_mid = mid - vox_mid
    other = np.stack([other_mid + side, other_mid - side], axis=1).astype(np.float32)
    drums = perc.astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    stems_info: dict[str, dict[str, Any]] = {}
    for name, arr in (("vocals", vocals), ("drums", drums), ("bass", bass), ("other", other)):
        clipped = np.clip(arr, -1.0, 1.0)
        dest = out_dir / f"{name}.wav"
        sf.write(str(dest), clipped, sr, subtype="PCM_24")
        stems_info[name] = {"path": str(dest.resolve()), **_stem_stats(clipped)}

    return {
        "ok": True,
        "backend": "dsp",
        "device": "cpu",
        "sample_rate": sr,
        "duration_sec": round(n_samples / sr, 3),
        "output_dir": str(out_dir.resolve()),
        "stems": stems_info,
        "note": (
            "Separated using built-in zero-download DSP HPSS + Mid/Side + LR4 crossover. "
            "Install `demucs` (`pip install demucs`) for neural Apple Silicon MPS / GPU separation."
        ),
    }


def _separate_demucs(audio_path: Path, out_dir: Path, *, model: str = "htdemucs", device: str = "auto") -> dict[str, Any]:
    """Run neural 4-stem separation via Demucs CLI, auto-selecting Apple Silicon MPS or CUDA."""
    import soundfile as sf

    caps = detect_stem_capabilities()
    if not caps["demucs_available"]:
        raise RuntimeError("`demucs` (with `torch`) is not installed. Install with `pip install demucs` or use backend='dsp'.")
    chosen_device = caps["torch_device"] if device == "auto" else device
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(out_dir), prefix=".flmcp-demucs-") as tmp:
        cmd = [
            sys.executable, "-m", "demucs.separate",
            "-n", model,
            "-d", chosen_device,
            "-o", tmp,
            str(audio_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Demucs failed (exit {res.returncode}): {(res.stderr or res.stdout).strip()[:300]}")
        track_dir = Path(tmp) / model / audio_path.stem
        if not track_dir.is_dir():
            # Fallback: find folder containing vocals.wav inside tmp.
            matches = list(Path(tmp).rglob("vocals.wav"))
            if not matches:
                raise RuntimeError("Demucs exited 0 but produced no stem WAV files")
            track_dir = matches[0].parent

        stems_info: dict[str, dict[str, Any]] = {}
        sr = 44100
        duration = 0.0
        for name in STEM_NAMES:
            src_wav = track_dir / f"{name}.wav"
            if not src_wav.is_file():
                continue
            dest = out_dir / f"{name}.wav"
            src_wav.replace(dest)
            arr, sr = sf.read(str(dest), dtype="float32", always_2d=True)
            duration = arr.shape[0] / sr if sr > 0 else 0.0
            stems_info[name] = {"path": str(dest.resolve()), **_stem_stats(arr)}

    return {
        "ok": True,
        "backend": "demucs",
        "model": model,
        "device": chosen_device,
        "sample_rate": sr,
        "duration_sec": round(duration, 3),
        "output_dir": str(out_dir.resolve()),
        "stems": stems_info,
    }


def separate_stems(
    audio_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    backend: str = "auto",
    model: str = "htdemucs",
    device: str = "auto",
) -> dict[str, Any]:
    """Split an audio file into 4 WAV stems (`vocals`, `drums`, `bass`, `other`)."""
    src = Path(audio_path).expanduser().resolve()
    if not src.is_file():
        return {"ok": False, "error": f"Audio file not found: {src}"}
    if backend not in {"auto", "demucs", "dsp"}:
        raise ValueError("backend must be 'auto', 'demucs', or 'dsp'")

    caps = detect_stem_capabilities()
    chosen = caps["recommended_backend"] if backend == "auto" else backend
    if chosen == "unavailable" or (chosen == "dsp" and not caps["dsp_available"]):
        return {
            "ok": False,
            "error": 'Stem separation requires optional `[audio]` dependencies (`numpy`, `scipy`, `soundfile`). Install with: pip install "flmcp-studio[audio]"',
        }

    target_dir = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else src.parent / f"{src.stem}_stems"
    )
    if chosen == "demucs":
        return _separate_demucs(src, target_dir, model=model, device=device)
    return _separate_dsp(src, target_dir)


def _extract_stem_harmony_and_tempo(stem_wav: Path, *, fallback_bpm: float = 128.0) -> tuple[float, list[dict[str, Any]]]:
    """Estimate BPM and pitch notes from an isolated stem (`librosa` when installed, else pure numpy/scipy)."""
    if importlib.util.find_spec("librosa") is not None:
        try:
            from .audio_analysis import analyze_audio

            analysis = analyze_audio(str(stem_wav), extract_melody=True, polyphonic=False)
            bpm = float(analysis.tempo_bpm) if analysis.tempo_bpm and 55 <= analysis.tempo_bpm <= 210 else fallback_bpm
            notes = [n.as_piano_roll_note(bpm=bpm) for n in (analysis.notes or [])]
            if notes:
                return round(bpm, 1), notes
        except Exception:
            pass

    # Pure numpy/scipy pitch-contour fallback (works without librosa!).
    audio, sr = _read_stereo_audio(stem_wav)
    mono = audio.mean(axis=1)
    from .sample_library import _estimate_pitch_autocorr

    step_ds = max(1, sr // 8000)
    ds = mono[::step_ds]
    ds_sr = max(1, sr // step_ds)
    bpm = fallback_bpm
    sec_per_beat = 60.0 / bpm
    beat_samples = max(256, int(ds_sr * sec_per_beat))
    notes: list[dict[str, Any]] = []
    max_beats = min(32, max(1, len(ds) // beat_samples))
    for beat_idx in range(max_beats):
        seg = ds[beat_idx * beat_samples : (beat_idx + 1) * beat_samples][:1600].tolist()
        f0, conf = _estimate_pitch_autocorr(seg, ds_sr, fmin=60.0, fmax=800.0)
        if f0 is not None and conf >= 0.45:
            midi = max(36, min(84, int(round(69.0 + 12.0 * math.log2(f0 / 440.0)))))
            notes.append({
                "midi": midi,
                "time_bars": round(beat_idx * 0.25, 4),
                "duration_bars": 0.25,
                "velocity": 0.78,
            })
    return round(bpm, 1), notes


def remix_audio_to_flp(
    audio_path: str | Path,
    output_flp: str | Path,
    *,
    stems_dir: str | Path | None = None,
    style: str = "trap",
    target_bpm: float | None = None,
    backend: str = "auto",
    include_bass: bool = True,
    include_drums: bool = True,
    bars: int = 8,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """One-shot remix pipeline: Audio -> 4 WAV stems -> Harmony/Key analysis -> Companion 808/Drums -> Ready FLP."""
    if style not in _REMIX_DRUM_GRIDS:
        raise ValueError(f"Unknown remix style {style!r}. Choose from {', '.join(_REMIX_DRUM_GRIDS)}")
    if not 2 <= bars <= 64:
        raise ValueError("bars must be between 2 and 64")

    src = Path(audio_path).expanduser().resolve()
    if not src.is_file():
        return {"ok": False, "error": f"Audio file not found: {src}"}
    out_flp = Path(output_flp).expanduser().resolve()
    if out_flp.suffix.lower() != ".flp":
        raise ValueError("output_flp must end with .flp")

    final_stems_dir = (
        Path(stems_dir).expanduser().resolve()
        if stems_dir is not None
        else out_flp.parent / f"{out_flp.stem}_stems"
    )

    def _run_pipeline(work_stems_dir: Path) -> dict[str, Any]:
        sep = separate_stems(src, output_dir=work_stems_dir, backend=backend)
        if not sep.get("ok"):
            return sep

        stems = sep["stems"]
        # Extract harmony from the cleanest melodic stem (`other` preferred, fallback `vocals` or `bass`).
        harmonic_path = Path(stems.get("other", stems.get("vocals", stems["bass"]))["path"])
        default_bpm = 174.0 if style == "dnb" else (140.0 if style == "trap" else (124.0 if style == "house" else 92.0))
        detected_bpm, extracted_notes = _extract_stem_harmony_and_tempo(harmonic_path, fallback_bpm=default_bpm)
        project_bpm = float(target_bpm) if target_bpm is not None else detected_bpm

        if not extracted_notes:
            # Safe A-minor seed when source audio is purely percussive/atonal.
            extracted_notes = [
                {"midi": 57, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
                {"midi": 60, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
                {"midi": 64, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
            ]

        ctx = compose_context.analyze_musical_context(extracted_notes, bars=min(4, bars))

        # Build drum notes for the chosen remix style.
        drum_notes: list[dict[str, Any]] = []
        kick_notes: list[dict[str, Any]] = []
        if include_drums:
            grid = _REMIX_DRUM_GRIDS[style]
            for b in range(min(4, bars)):
                for midi_note, steps in grid.items():
                    for st in steps:
                        t_bar = round(b + st * 0.0625, 5)
                        entry = {"midi": midi_note, "time_bars": t_bar, "duration_bars": 0.0625, "velocity": 0.9 if midi_note == 36 else 0.82}
                        drum_notes.append(entry)
                        if midi_note == 36:
                            kick_notes.append(entry)

        bass_notes: list[dict[str, Any]] = []
        if include_bass:
            comp = compose_context.compose_companion(
                ctx,
                role="bass_locked",
                kick_notes=kick_notes or None,
                bars=min(4, bars),
                include_slides=True,
            )
            bass_notes = comp["notes"]

        # Map channels: 0..3 = 4 Audio Clip stems (using final_stems_dir paths!), 4 = Remix 808, 5 = Remix Drums.
        stem_colors = {"vocals": "cyan", "drums": "orange", "bass": "purple", "other": "blue"}
        channels: list[dict[str, Any]] = []
        mixer_tracks: dict[str, str] = {"0": "Master"}
        for idx, sname in enumerate(STEM_NAMES):
            stem_file = str((final_stems_dir / f"{sname}.wav").resolve())
            channels.append({
                "name": f"Stem - {sname.title()}",
                "kind": "audio_clip",
                "sample_path": stem_file,
                "mixer_track": idx + 1,
                "color": stem_colors[sname],
            })
            mixer_tracks[str(idx + 1)] = f"Stem {sname.title()}"

        patterns: list[dict[str, Any]] = []
        active_pats: list[int] = []
        if include_bass:
            bass_ch = len(channels)
            channels.append({"name": "Remix 808", "kind": "generator", "plugin": "3x Osc", "mixer_track": 5, "color": "red"})
            mixer_tracks["5"] = "Remix 808"
            patterns.append({
                "index": 1,
                "name": "Remix 808",
                "notes": [{**n, "channel": bass_ch} for n in bass_notes],
            })
            active_pats.append(1)

        if include_drums:
            drum_ch = len(channels)
            channels.append({"name": "Remix Drums", "kind": "generator", "plugin": "FPC", "mixer_track": 6, "color": "yellow"})
            mixer_tracks["6"] = "Remix Drums"
            pat_idx = len(patterns) + 1
            patterns.append({
                "index": pat_idx,
                "name": f"{style.upper()} Drums",
                "notes": [{**n, "channel": drum_ch} for n in drum_notes],
            })
            active_pats.append(pat_idx)

        intro_bars = max(2, bars // 4)
        drop_bars = max(2, bars - intro_bars)
        sections = [
            {"name": "Intro", "bars": intro_bars, "patterns": active_pats[:1]},
            {"name": "Drop", "bars": drop_bars, "patterns": active_pats},
        ]

        built = flp_builder.build_flp(
            out_flp,
            tempo=project_bpm,
            title=f"{src.stem} ({style.upper()} Remix)",
            genre=style.upper(),
            channels=channels,
            patterns=patterns,
            sections=sections,
            track_names={"1": "Remix 808", "2": "Remix Drums"},
            mixer_tracks=mixer_tracks,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        return {
            "ok": True,
            "dry_run": dry_run,
            "source_audio": str(src),
            "output_flp": str(out_flp),
            "stems_dir": str(final_stems_dir),
            "separation": {
                "backend": sep["backend"],
                "device": sep["device"],
                "duration_sec": sep["duration_sec"],
                "stems": {k: {"rms_dbfs": v["rms_dbfs"], "peak_dbfs": v["peak_dbfs"]} for k, v in stems.items()},
            },
            "musical_analysis": {
                "detected_bpm": detected_bpm,
                "project_bpm": project_bpm,
                "key": f"{ctx['key']['root']} {ctx['key']['scale']}",
                "progression": ctx["progression_summary"],
            },
            "flp": built["verified"],
        }

    if dry_run:
        with tempfile.TemporaryDirectory(prefix="flmcp-remix-preview-") as td:
            return _run_pipeline(Path(td))
    return _run_pipeline(final_stems_dir)
