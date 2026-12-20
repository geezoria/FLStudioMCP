"""Audio stem separation (BS-Roformer / Demucs / built-in DSP fallback)
and one-shot multi-stem audio-to-MIDI-to-FLP remix pipeline.

The remix engine transcribes the drum stem (`drum_transcribe`) into kick / snare /
hi-hat hits, extracts the drum micro-timing groove (`stem_transcription`),
transcribes the isolated bass stem (with pitch-glide slide notes) and harmonic
chord stem (`stem_transcription`), synthesizes key-tuned 808 and style-matched
drum one-shots (`audio_synth`), and wires playable Sampler & factory-grafted
generator channels into a verified `.flp`.

Heavy dependencies (`numpy`, `scipy`, `soundfile`, `torch`, `demucs`,
`audio_separator`, `onnxruntime`, `librosa`) are imported strictly lazily so
core server startup stays light.
"""

from __future__ import annotations

import gc
import importlib.util
import inspect
import io
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from . import compose_context, flp_builder, path_guard

log = logging.getLogger(__name__)

STEM_NAMES: tuple[str, ...] = ("vocals", "drums", "bass", "other")
DEFAULT_BS_ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
_BARE_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MODEL_CHECKPOINT_EXTENSIONS: frozenset[str] = frozenset({".onnx", ".ckpt", ".pth", ".th"})


def validate_stem_model(model: str, *, backend: str = "auto") -> str:
    """Strictly validate a stem separation model name or local checkpoint path.

    * Bare model names/filenames (e.g. ``'htdemucs'``, ``'model_bs_roformer_ep_317_sdr_12.9755.ckpt'``)
      must match ``^[A-Za-z0-9._-]+$`` and must not start with ``'-'`` or contain ``'..'``
      or control characters.
    * Path-like checkpoints (containing ``'/'``, ``'\\'``, or a Windows drive prefix) are
      rejected for ``demucs`` and ``dsp`` (preventing CLI flag / path injection), and for
      ``bs_roformer`` / ``auto`` must pass ``path_guard.guard_path(..., mode='read',
      purpose='model checkpoint', allow_missing=False)`` and end with ``.onnx``, ``.ckpt``,
      ``.pth``, or ``.th``.
    """
    if not isinstance(model, str):
        raise ValueError(f"model must be a string, got {type(model).__name__}")
    if not model or not model.strip():
        raise ValueError("model must not be empty")
    if "\x00" in model or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in model):
        raise ValueError(f"model must not contain control characters: {model!r}")

    has_sep = ("/" in model) or ("\\" in model)
    has_win_drive = len(model) >= 2 and model[0].isascii() and model[0].isalpha() and model[1] == ":"
    is_path_like = has_sep or has_win_drive

    if is_path_like:
        if backend == "demucs":
            raise ValueError(
                f"Path-like model checkpoint {model!r} is not allowed for backend='demucs'; "
                "pass a bare model name such as 'htdemucs'."
            )
        if backend == "dsp":
            raise ValueError(
                f"Path-like model checkpoint {model!r} is not supported for backend='dsp'; "
                "pass a bare model name."
            )
        guarded = path_guard.guard_path(
            model, mode="read", purpose="model checkpoint", allow_missing=False
        )
        if not guarded.is_file():
            raise ValueError(f"model checkpoint must be an existing file: {guarded}")
        if guarded.suffix.lower() not in _MODEL_CHECKPOINT_EXTENSIONS:
            allowed = ", ".join(sorted(_MODEL_CHECKPOINT_EXTENSIONS))
            raise ValueError(
                f"Unsupported model checkpoint extension {guarded.suffix!r} for {model!r}; "
                f"expected one of: {allowed}"
            )
        return str(guarded)

    if model.startswith("-"):
        raise ValueError(f"Invalid stem model name {model!r}: must not start with '-'")
    if model in (".", "..") or ".." in model:
        raise ValueError(f"Invalid stem model name {model!r}: must not contain '..'")
    if not _BARE_MODEL_NAME_RE.fullmatch(model):
        raise ValueError(
            f"Invalid stem model name {model!r}: only letters, digits, '.', '_', and '-' are allowed"
        )
    return model
PREVIEW_PREFIX = "flmcp-remix-preview-"
_SAMPLER_ROOT_MIDI = 60  # FL's Sampler plays a sample at its own pitch on C5 (MIDI 60)
_DRUM_PARTS: tuple[str, ...] = ("kick", "snare", "hihat")
_DRUM_PART_NAMES = {"kick": "Remix Kick", "snare": "Remix Snare", "hihat": "Remix Hi-Hat"}
_DRUM_PART_COLORS = {"kick": "orange", "snare": "yellow", "hihat": "teal"}
# General MIDI / FPC numbers (grids and drum_transcribe) -> remix drum part.
_MIDI_TO_DRUM_PART = {35: "kick", 36: "kick", 37: "snare", 38: "snare", 39: "snare", 40: "snare",
                      42: "hihat", 44: "hihat", 46: "hihat"}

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
    """Detect available neural (`bs_roformer`, `demucs` + MPS/CUDA/CPU) and built-in DSP stem backends."""
    has_dsp = all(importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "scipy", "soundfile"))
    has_audio_sep = importlib.util.find_spec("audio_separator") is not None
    has_onnx = importlib.util.find_spec("onnxruntime") is not None
    has_demucs = importlib.util.find_spec("demucs") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    has_bs_roformer = has_audio_sep and (has_onnx or has_torch)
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
    elif has_onnx:
        device = "cpu"
    if has_bs_roformer:
        recommended = "bs_roformer"
    elif has_demucs and has_torch:
        recommended = "demucs"
    elif has_dsp:
        recommended = "dsp"
    else:
        recommended = "unavailable"
    return {
        "recommended_backend": recommended,
        "dsp_available": has_dsp,
        "bs_roformer_available": has_bs_roformer,
        "demucs_available": has_demucs and has_torch,
        "onnxruntime_available": has_onnx,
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
    if not np.isfinite(data).all():
        raise ValueError("Audio contains non-finite (NaN/Inf) samples")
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


def _extract_sub_kick_transients(bass: Any, perc: Any, sr: int) -> Any:
    """Isolate sub-120 Hz impulsive kick attacks leaking into the HPSS harmonic bass layer.

    STFT HPSS uses a 17-bin vertical median (~180–365 Hz wide), which attenuates narrow-band
    50 Hz kick fundamentals and lets >50% of kick energy bleed into `bass`. This pass detects
    impulsive sub-120 Hz attacks (rapid rise + short decay, or rise above a sustained bass floor
    coincident with a percussive transient) and builds a smooth energy-conserving transfer mask
    so kick attacks move back to `drums` while steady bass tones remain intact in `bass`.
    """
    import numpy as np
    from scipy import signal

    n_samples = bass.shape[0]
    if n_samples < 512 or sr < 4000:
        return np.zeros_like(bass, dtype=np.float32)

    nyq = 0.5 * sr
    sub_cut = min(120.0, nyq * 0.45)
    sos_sub = signal.butter(4, sub_cut, btype="lowpass", fs=sr, output="sos")
    padlen = min(27, max(0, n_samples - 1))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        sub120 = signal.sosfiltfilt(sos_sub, bass, axis=0, padlen=padlen).astype(np.float64)
    sub120[np.abs(sub120) < 1e-30] = 0.0

    sub_mono = sub120.mean(axis=1)
    perc_mono = perc[:n_samples].mean(axis=1).astype(np.float64)
    if float(np.max(np.abs(sub_mono))) < 1e-5:
        return np.zeros_like(bass, dtype=np.float32)

    hop = max(1, int(round(0.005 * sr)))   # 5 ms hop
    win = max(8, int(round(0.025 * sr)))   # 25 ms window (~1.25 cycles at 50 Hz, 2 cycles at 80 Hz)
    n_frames = 1 + max(0, (n_samples - win) // hop)
    if n_frames < 8:
        return np.zeros_like(bass, dtype=np.float32)

    def _frame_rms(sig: Any) -> Any:
        cs = np.concatenate([[0.0], np.cumsum(sig * sig)])
        starts = np.arange(n_frames) * hop
        ends = np.minimum(n_samples, starts + win)
        return np.sqrt(np.maximum(0.0, (cs[ends] - cs[starts]) / np.maximum(ends - starts, 1)))

    e_sub = _frame_rms(sub_mono)
    e_perc = _frame_rms(perc_mono)
    global_sub_pk = float(np.max(e_sub))
    if global_sub_pk < 1e-5:
        return np.zeros_like(bass, dtype=np.float32)
    global_perc_pk = float(np.max(e_perc))
    med_perc = float(np.median(e_perc))

    hop_sec = hop / float(sr)
    refractory_frames = max(4, int(round(0.095 / hop_sec)))
    mask = np.zeros(n_samples, dtype=np.float64)
    last_kick = -refractory_frames

    k = 0
    while k < n_frames - 2:
        # Look for a rising sub-120 Hz leading edge (or start-of-file burst at k=0).
        if k > 0 and e_sub[k + 1] <= e_sub[k]:
            k += 1
            continue
        if k - last_kick < refractory_frames:
            k += 1
            continue

        pre_lo = max(0, k - 14)  # -70 ms
        pre_hi = max(0, k - 3)   # -15 ms
        pre_lvl = float(np.min(e_sub[pre_lo:pre_hi])) if pre_hi > pre_lo else (0.0 if k <= 2 else float(e_sub[0]))

        pk_hi = min(n_frames, k + 9)  # +45 ms
        rel_pk = int(np.argmax(e_sub[k:pk_hi]))
        pk_idx = k + rel_pk
        pk_lvl = float(e_sub[pk_idx])

        if pk_lvl < 0.14 * global_sub_pk:
            k += 1
            continue
        # Must actually surge above the pre-onset level.
        if pk_lvl < max(1.55 * max(pre_lvl, 1e-6), pre_lvl + 0.14 * global_sub_pk):
            k += 1
            continue

        # Measure post-attack tail at 150..290 ms after peak to separate impulsive kicks from held bass notes.
        tail_lo = min(n_frames - 1, pk_idx + 30)
        tail_hi = min(n_frames, pk_idx + 58)
        if tail_hi > tail_lo + 1:
            tail_lvl = float(np.median(e_sub[tail_lo:tail_hi]))
        elif pk_idx + 6 < n_frames:
            tail_lvl = float(np.min(e_sub[pk_idx + 6 : n_frames]))
        else:
            tail_lvl = pk_lvl

        # Check concurrent percussive energy (kick click / pitch-sweep harmonics in HPSS perc layer).
        p_lo = max(0, k - 3)
        p_hi = min(n_frames, pk_idx + 4)
        perc_burst = float(np.max(e_perc[p_lo:p_hi])) if p_hi > p_lo else 0.0
        has_perc_click = (
            global_perc_pk > 1e-5
            and perc_burst >= max(2.0 * max(med_perc, 1e-6), 0.12 * global_perc_pk)
        )

        # Pure impulsive kick decays strongly within 150-290 ms; kick over sustained bass shows
        # both a sub-120 Hz surge above the bass floor AND a concurrent percussive transient.
        is_impulsive_decay = tail_lvl <= 0.58 * pk_lvl
        is_layered_kick = (
            has_perc_click
            and tail_lvl <= 0.78 * pk_lvl
            and (pk_lvl - pre_lvl) >= 0.16 * global_sub_pk
        )
        if not (is_impulsive_decay or is_layered_kick):
            k += 1
            continue

        # Transfer only the kick's excess energy above any steady underlying bass floor.
        floor_lvl = min(pre_lvl, tail_lvl)
        if floor_lvl <= 0.15 * pk_lvl:
            depth = 0.96
        else:
            depth = float(np.clip((pk_lvl - 0.85 * floor_lvl) / max(pk_lvl, 1e-9), 0.25, 0.92))

        # Locate how long this kick burst rings before dropping back near floor (clamped to 120..260 ms).
        decay_target = floor_lvl + 0.12 * max(0.0, pk_lvl - floor_lvl)
        d_end = pk_idx + 1
        max_decay_idx = min(n_frames - 1, pk_idx + 52)  # <= 260 ms
        while d_end < max_decay_idx and e_sub[d_end] > decay_target:
            d_end += 1
        decay_sec = max(0.11, min(0.24, (d_end - k) * hop_sec))

        t_on = k * hop_sec
        s_pre = max(0, int(round((t_on - 0.008) * sr)))
        s_on = max(s_pre + 1, int(round(t_on * sr)))
        s_hold = min(n_samples, int(round((t_on + 0.55 * decay_sec) * sr)))
        s_end = min(n_samples, int(round((t_on + decay_sec + 0.04) * sr)))

        if s_on > s_pre:
            ramp_up = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, s_on - s_pre))) * depth
            mask[s_pre:s_on] = np.maximum(mask[s_pre:s_on], ramp_up)
        if s_hold > s_on:
            mask[s_on:s_hold] = np.maximum(mask[s_on:s_hold], depth)
        if s_end > s_hold:
            ramp_dn = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, s_end - s_hold))) * depth
            mask[s_hold:s_end] = np.maximum(mask[s_hold:s_end], ramp_dn)

        last_kick = k
        k = max(k + 1, pk_idx + 4)

    return (sub120 * mask[:, None]).astype(np.float32)


def _separate_dsp(audio_path: Path, out_dir: Path) -> dict[str, Any]:
    """Zero-model 4-stem DSP separator using STFT median HPSS + sub-120 Hz kick pass + Mid/Side vocal isolation + LR4 bass split."""
    import numpy as np
    import soundfile as sf
    from scipy import ndimage, signal

    audio, sr = _read_stereo_audio(audio_path)
    n_samples = audio.shape[0]
    # Zero-pad very short clips so STFT (nperseg=2048) and 8th-order sosfiltfilt (padlen=27) never fail.
    min_len = 2048
    if n_samples < min_len:
        work = np.pad(audio, ((0, min_len - n_samples), (0, 0)), mode="constant")
    else:
        work = audio
    n_work = work.shape[0]
    nperseg = 2048
    noverlap = 1024

    # 1. Harmonic-Percussive Separation (STFT median filtering per channel).
    harm = np.zeros_like(work)
    perc = np.zeros_like(work)
    kernel = 17
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for ch in range(2):
            _f, _t, Z = signal.stft(work[:, ch], fs=sr, nperseg=nperseg, noverlap=noverlap)
            mag = np.abs(Z)
            # Median across time enhances harmonic lines; median across frequency enhances percussive transients.
            h_mag = ndimage.median_filter(mag, size=(1, min(kernel, max(1, mag.shape[1]))))
            p_mag = ndimage.median_filter(mag, size=(min(kernel, max(1, mag.shape[0])), 1))
            denom = (h_mag * h_mag) + (p_mag * p_mag) + 1e-12
            h_mask = (h_mag * h_mag) / denom
            p_mask = (p_mag * p_mag) / denom
            _, h_rec = signal.istft(Z * h_mask, fs=sr, nperseg=nperseg, noverlap=noverlap)
            _, p_rec = signal.istft(Z * p_mask, fs=sr, nperseg=nperseg, noverlap=noverlap)
            harm[:, ch] = h_rec[:n_work]
            perc[:, ch] = p_rec[:n_work]

        # 2. Sub/Bass split on harmonic layer (< 220 Hz) via zero-phase Butterworth crossover.
        nyq = sr * 0.5
        bass_cut = min(220.0, nyq * 0.45)
        sos_lp = signal.butter(4, bass_cut, btype="lowpass", fs=sr, output="sos")
        sos_hp = signal.butter(4, bass_cut, btype="highpass", fs=sr, output="sos")
        bass = signal.sosfiltfilt(sos_lp, harm, axis=0)[:n_samples].astype(np.float32)
        upper_harm = signal.sosfiltfilt(sos_hp, harm, axis=0)[:n_samples].astype(np.float32)

        # 3. Center-panned vocal band isolation (240 Hz - 6000 Hz Mid component).
        mid = 0.5 * (upper_harm[:, 0] + upper_harm[:, 1])
        side = 0.5 * (upper_harm[:, 0] - upper_harm[:, 1])
        vox_hi = min(6000.0, nyq * 0.85)
        vox_lo = min(240.0, vox_hi * 0.5)
        sos_vox = signal.butter(4, [vox_lo, vox_hi], btype="bandpass", fs=sr, output="sos")
        vox_pad = min(27, max(0, len(mid) - 1))
        vox_mid = signal.sosfiltfilt(sos_vox, mid, padlen=vox_pad).astype(np.float32) if len(mid) > 3 else mid.astype(np.float32)
        vocals = np.stack([vox_mid, vox_mid], axis=1)

        # Residual harmonic + stereo side energy becomes `other`.
        other_mid = mid - vox_mid
        other = np.stack([other_mid + side, other_mid - side], axis=1).astype(np.float32)
        drums = perc[:n_samples].astype(np.float32)

        # 4. Sub-120 Hz percussive onset/transient pass: route 50 Hz kick attacks back to `drums`.
        if n_samples >= 2048:
            kick_sub = _extract_sub_kick_transients(bass, drums, sr)
            bass = (bass - kick_sub).astype(np.float32)
            drums = (drums + kick_sub).astype(np.float32)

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

    model = validate_stem_model(model, backend="demucs")
    caps = detect_stem_capabilities()
    if not caps["demucs_available"]:
        raise RuntimeError("`demucs` (with `torch`) is not installed. Install with `pip install demucs` or use backend='dsp'.")
    chosen_device = caps["torch_device"] if device == "auto" else device
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(out_dir), prefix=".flmcp-demucs-") as tmp:
        tmp_path = Path(tmp)
        demucs_out = tmp_path / "out"
        demucs_out.mkdir(parents=True, exist_ok=True)
        demucs_input = audio_path
        # Transcode FL Studio Ogg-in-WAV containers into plain PCM WAV so torchaudio/ffmpeg can read them.
        try:
            from .sample_library import _extract_embedded_ogg
            if _extract_embedded_ogg(audio_path) is not None:
                pcm_arr, pcm_sr = _read_stereo_audio(audio_path)
                in_dir = tmp_path / "__input"
                in_dir.mkdir(parents=True, exist_ok=True)
                demucs_input = in_dir / f"{audio_path.stem}.wav"
                sf.write(str(demucs_input), pcm_arr, pcm_sr, subtype="PCM_24")
        except Exception:
            pass

        cmd = [
            sys.executable, "-m", "demucs.separate",
            "-n", model,
            "-d", chosen_device,
            "-o", str(demucs_out),
            str(demucs_input),
        ]
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Demucs stem separation timed out after 600 s") from exc
        if res.returncode != 0:
            raise RuntimeError(f"Demucs failed (exit {res.returncode}): {(res.stderr or res.stdout).strip()[:300]}")
        track_dir = demucs_out / model / demucs_input.stem
        if not track_dir.is_dir():
            matches = list(demucs_out.rglob("vocals.wav"))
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
        if not stems_info:
            raise RuntimeError("Demucs exited 0 but no expected stem WAVs (vocals/drums/bass/other) were found")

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


_ROFORMER_PAREN_RE = re.compile(
    r"\((vocals|drums|bass|other|instrumental|no[\s_-]?vocals)\)",
    re.IGNORECASE,
)
_ROFORMER_WORD_RE = re.compile(
    r"(?<![a-z0-9])(no[\s_-]?vocals|instrumental|vocals|drums|bass|other)(?![a-z0-9])",
    re.IGNORECASE,
)


def _normalize_roformer_label(label: str) -> str:
    norm = re.sub(r"[\s_-]+", "_", label.strip().lower())
    return "instrumental" if norm in ("no_vocals", "novocals") else norm


def _classify_roformer_stem(path: Path, *, source_stem: str | None = None) -> str | None:
    """Map an `audio-separator` output filename to a canonical stem name or `'instrumental'`."""
    lower = path.stem.lower()
    target = lower
    if source_stem:
        src_l = source_stem.lower()
        if target.startswith(src_l) and len(target) > len(src_l) and target[len(src_l)] in " _-(":
            target = target[len(src_l) :]

    # 1. Check parenthesized stem labels FIRST (last match wins if source filename had parens).
    paren_matches = _ROFORMER_PAREN_RE.findall(target)
    if paren_matches:
        return _normalize_roformer_label(paren_matches[-1])

    # 2. Strict word-boundary fallback only when no parenthesized label exists.
    word_matches = _ROFORMER_WORD_RE.findall(target)
    if word_matches:
        return _normalize_roformer_label(word_matches[-1])
    return None


def _detect_separator_device(separator: Any, fallback: str) -> str:
    """Read the actual runtime execution device from an `audio_separator.Separator` instance."""
    for attr in ("torch_device", "device"):
        val = getattr(separator, attr, None)
        if val is None:
            continue
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
        dev_type = getattr(val, "type", None)
        if isinstance(dev_type, str) and dev_type.strip():
            return dev_type.strip().lower()
    ep = getattr(separator, "onnx_execution_provider", None)
    if ep:
        joined = " ".join(str(x) for x in ep).lower() if isinstance(ep, (list, tuple)) else str(ep).lower()
        if "cuda" in joined:
            return "cuda"
        if "coreml" in joined:
            return "mps"
        if "dml" in joined or "directml" in joined:
            return "directml"
        if "cpu" in joined:
            return "cpu"
    return fallback


def _separate_bs_roformer(
    audio_path: Path,
    out_dir: Path,
    *,
    model: str = DEFAULT_BS_ROFORMER_MODEL,
    device: str = "auto",
) -> dict[str, Any]:
    """Run neural stem separation via `audio-separator` BS-Roformer, producing canonical 4 stems."""
    caps = detect_stem_capabilities()
    if not caps["bs_roformer_available"]:
        raise RuntimeError(
            "`audio-separator` (with `onnxruntime` or `torch`) is not installed. "
            "Install with `pip install audio-separator` or use backend='demucs'/'dsp'."
        )
    import soundfile as sf
    from audio_separator.separator import Separator

    roformer_model = (
        DEFAULT_BS_ROFORMER_MODEL
        if model in ("", "htdemucs")
        else validate_stem_model(model, backend="bs_roformer")
    )
    req_device = (device or "auto").strip().lower()
    detected_device = caps["torch_device"] if caps["torch_device"] != "none" else "cpu"
    chosen_device = detected_device if req_device == "auto" else req_device
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=str(out_dir), prefix=".flmcp-roformer-") as tmp:
        tmp_path = Path(tmp)
        sep_out = tmp_path / "out"
        sep_out.mkdir(parents=True, exist_ok=True)
        sep_input = audio_path
        try:
            from .sample_library import _extract_embedded_ogg

            if _extract_embedded_ogg(audio_path) is not None:
                pcm_arr, pcm_sr = _read_stereo_audio(audio_path)
                in_dir = tmp_path / "__input"
                in_dir.mkdir(parents=True, exist_ok=True)
                sep_input = in_dir / f"{audio_path.stem}.wav"
                sf.write(str(sep_input), pcm_arr, pcm_sr, subtype="PCM_24")
        except Exception:
            pass

        sep_kwargs: dict[str, Any] = {
            "output_dir": str(sep_out),
            "output_format": "WAV",
        }
        try:
            sig_params = inspect.signature(Separator).parameters
        except (TypeError, ValueError):
            sig_params = {}

        passed_device_kw = False
        if req_device != "auto":
            if "device" in sig_params:
                sep_kwargs["device"] = chosen_device
                passed_device_kw = True
            elif "use_cpu" in sig_params and chosen_device == "cpu":
                sep_kwargs["use_cpu"] = True
                passed_device_kw = True
            elif "cpu" in sig_params and chosen_device == "cpu":
                sep_kwargs["cpu"] = True
                passed_device_kw = True
        if "use_autocast" in sig_params:
            sep_kwargs["use_autocast"] = chosen_device.startswith(("cuda", "mps"))

        use_cpu_env_guard = req_device == "cpu" and not passed_device_kw
        had_cuda_visible = False
        prev_cuda_visible: str | None = None
        if use_cpu_env_guard:
            had_cuda_visible = "CUDA_VISIBLE_DEVICES" in os.environ
            prev_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            separator = Separator(**sep_kwargs)
            if req_device == "cpu" and not passed_device_kw:
                cpu_dev = getattr(separator, "torch_device_cpu", None)
                if cpu_dev is not None and hasattr(separator, "torch_device"):
                    separator.torch_device = cpu_dev
                if hasattr(separator, "onnx_execution_provider"):
                    separator.onnx_execution_provider = ["CPUExecutionProvider"]
            separator.load_model(model_filename=roformer_model)
            raw_outputs = separator.separate(str(sep_input)) or []
            fallback_dev = (
                chosen_device
                if passed_device_kw
                else ("cpu" if (use_cpu_env_guard and detected_device != "mps") else detected_device)
            )
            actual_device = _detect_separator_device(separator, fallback_dev)
        finally:
            if use_cpu_env_guard:
                if had_cuda_visible and prev_cuda_visible is not None:
                    os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_visible
                else:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

        found: dict[str, Path] = {}
        for raw_item in raw_outputs:
            cand = Path(raw_item)
            if not cand.is_file():
                cand = sep_out / cand.name
            if not cand.is_file():
                continue
            kind = _classify_roformer_stem(cand, source_stem=sep_input.stem)
            if kind and kind not in found:
                found[kind] = cand

        stems_info: dict[str, dict[str, Any]] = {}
        sr = 44100
        duration = 0.0

        def _commit_stem(stem_name: str, src_wav: Path) -> None:
            nonlocal sr, duration
            dest = out_dir / f"{stem_name}.wav"
            shutil.move(str(src_wav), str(dest))
            arr, sr = sf.read(str(dest), dtype="float32", always_2d=True)
            duration = arr.shape[0] / sr if sr > 0 else 0.0
            stems_info[stem_name] = {"path": str(dest.resolve()), **_stem_stats(arr)}

        for sname in STEM_NAMES:
            if sname in found:
                _commit_stem(sname, found[sname])

        # 2-stem BS-Roformer models output `vocals` + `instrumental`; split `instrumental`
        # cleanly into `drums`, `bass`, `other` so all 4 canonical stems are always present.
        missing_inst = [s for s in ("drums", "bass", "other") if s not in stems_info]
        if missing_inst and "instrumental" in found and caps["dsp_available"]:
            inst_dir = tmp_path / "inst_split"
            inst_sep = _separate_dsp(found["instrumental"], inst_dir)
            if inst_sep.get("ok"):
                for sname in missing_inst:
                    if sname in inst_sep["stems"]:
                        _commit_stem(sname, Path(inst_sep["stems"][sname]["path"]))

        if not stems_info:
            raise RuntimeError(
                "BS-Roformer completed but no expected stem WAVs (vocals/drums/bass/other) were produced"
            )

    return {
        "ok": True,
        "backend": "bs_roformer",
        "model": roformer_model,
        "device": actual_device,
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
    if backend not in {"auto", "bs_roformer", "demucs", "dsp"}:
        raise ValueError("backend must be 'auto', 'bs_roformer', 'demucs', or 'dsp'")
    validated_model = validate_stem_model(model, backend=backend)

    src = path_guard.guard_path(audio_path, mode="read", purpose="audio file", allow_missing=True)
    raw_target_dir = output_dir if output_dir is not None else src.parent / f"{src.stem}_stems"
    target_dir = path_guard.guard_path(
        raw_target_dir, mode="write", purpose="stems output directory", allow_missing=True
    )
    if not src.is_file():
        return {"ok": False, "error": f"Audio file not found: {src}"}

    caps = detect_stem_capabilities()
    chosen = caps["recommended_backend"] if backend == "auto" else backend
    if chosen == "unavailable" or (chosen == "dsp" and not caps["dsp_available"]):
        return {
            "ok": False,
            "error": 'Stem separation requires optional `[audio]` dependencies (`numpy`, `scipy`, `soundfile`). Install with: pip install "flmcp-studio[audio]"',
        }
    validated_model = validate_stem_model(validated_model, backend=chosen)

    if chosen == "bs_roformer":
        return _separate_bs_roformer(src, target_dir, model=validated_model, device=device)
    if chosen == "demucs":
        return _separate_demucs(src, target_dir, model=validated_model, device=device)
    return _separate_dsp(src, target_dir)


_TEMPO_RANGE = (55.0, 210.0)


def _valid_tempo(bpm: Any) -> float | None:
    try:
        v = float(bpm)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and _TEMPO_RANGE[0] <= v <= _TEMPO_RANGE[1] else None


def _estimate_source_tempo(src: Path) -> float | None:
    """Tempo of the full source mix, or None when it is unclear.

    The mix still carries every onset; a separated harmonic stem doesn't (under the
    DSP backend the `other` stem is HPSS-harmonic, so its tempo reads as 0).
    """
    from . import drum_transcribe

    try:
        bpm = _valid_tempo(drum_transcribe.estimate_tempo(src).get("bpm"))
    except Exception as exc:  # noqa: BLE001 - fall through to the next estimator
        log.info("Source-mix tempo estimate failed: %s", exc)
        bpm = None
    if bpm is None and importlib.util.find_spec("librosa") is not None:
        try:
            from .audio_analysis import analyze_audio

            bpm = _valid_tempo(analyze_audio(str(src)).tempo_bpm)
        except Exception as exc:  # noqa: BLE001
            log.info("librosa source-mix tempo estimate failed: %s", exc)
    return round(bpm, 2) if bpm is not None else None


def _extract_stem_harmony(stem_wav: Path, *, bpm: float) -> list[dict[str, Any]]:
    """Pitch notes from an isolated stem, timed at `bpm` (`librosa` when installed, else pure numpy/scipy)."""
    if importlib.util.find_spec("librosa") is not None:
        try:
            from .audio_analysis import analyze_audio

            analysis = analyze_audio(str(stem_wav), extract_melody=True, polyphonic=False)
            notes = [n.as_piano_roll_note(bpm=bpm) for n in (analysis.notes or [])]
            if notes:
                return notes
        except Exception:
            pass

    # Pure numpy/scipy pitch-contour fallback (works without librosa!).
    audio, sr = _read_stereo_audio(stem_wav)
    mono = audio.mean(axis=1)
    from .sample_library import _estimate_pitch_autocorr

    step_ds = max(1, sr // 8000)
    ds = mono[::step_ds]
    ds_sr = max(1, sr // step_ds)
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
    return notes


def _rmtree_retry(path: Path, attempts: int = 6) -> None:
    """Remove a folder, retrying while Windows still holds a handle on a just-closed WAV."""
    for attempt in range(attempts):
        if not path.exists():
            return
        gc.collect()
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            return
        time.sleep(0.05 * (attempt + 1))
    if path.exists():
        log.warning("Could not remove remix preview folder %s", path)


def _sub_808_midi(root_pc: int) -> int:
    """MIDI note of the 808 for key root `root_pc`, in the ~37–69 Hz sub register.

    Picks octave 1 or 2 (scientific pitch, C2 = MIDI 36 = 65.41 Hz) by whichever is
    closer to 50 Hz on a log scale.
    """
    pc = int(root_pc) % 12
    low, high = 24 + pc, 36 + pc
    hz = lambda m: 440.0 * 2.0 ** ((m - 69) / 12.0)  # noqa: E731
    return low if abs(math.log(hz(low) / 50.0)) <= abs(math.log(hz(high) / 50.0)) else high


def _sampler_808_notes(notes: list[dict[str, Any]], root_midi: int) -> list[dict[str, Any]]:
    """Re-pitch bass notes for a Sampler holding an 808 tuned to `root_midi`.

    FL's Sampler plays its sample unshifted on MIDI 60, so a note at pitch P plays at
    `60 + P - root_midi`. The line moves by whole octaves so its median lands on the
    808's own register; slides and rhythm are kept.
    """
    if not notes:
        return []
    pitches = sorted(int(n["midi"]) for n in notes)
    median = pitches[len(pitches) // 2]
    shift = 12 * round((root_midi - median) / 12.0)
    out = []
    for n in notes:
        midi = _SAMPLER_ROOT_MIDI + int(n["midi"]) + shift - root_midi
        out.append({**n, "midi": max(0, min(127, midi))})
    return out


def _transcribe_drums(drum_wav: Path, *, bpm: float | None, bars: int) -> dict[str, Any]:
    """Kick / snare / hi-hat notes from the drum stem, or a reason why not.

    `bpm=None` lets the transcriber estimate the tempo from the stem itself.
    """
    from . import drum_transcribe

    tx = drum_transcribe.transcribe_drum_stem(
        drum_wav, bpm=bpm if bpm is not None and 40.0 <= bpm <= 300.0 else None, bars=bars,
    )
    notes = []
    for n in tx.get("notes") or []:
        part = _MIDI_TO_DRUM_PART.get(int(n["midi"]))
        if part is None or float(n["time_bars"]) >= bars:
            continue
        notes.append({**n, "part": part})
    return {
        "notes": notes,
        "hit_counts": tx.get("hit_counts") or {},
        "bpm": tx.get("bpm"),
        "bpm_source": tx.get("bpm_source"),
        "estimated_groove_swing": tx.get("estimated_groove_swing"),
        "warnings": list(tx.get("warnings") or []),
    }


def _synthesize_remix_oneshots(
    out_dir: Path,
    *,
    style: str,
    root_midi: int | None,
    parts: tuple[str, ...],
    overwrite: bool = True,
) -> dict[str, dict[str, Any]]:
    """Render the 808 (when `root_midi` is set) and drum `parts` as 24-bit WAVs in `out_dir`."""
    from . import audio_synth

    out_dir.mkdir(parents=True, exist_ok=True)
    made: dict[str, dict[str, Any]] = {}
    if root_midi is not None:
        made["808"] = audio_synth.synthesize_808(
            out_dir / "808.wav", root_note=int(root_midi), duration_sec=1.6, punch=0.75,
            grit=0.3 if style in ("trap", "dnb") else 0.2, decay_ms=1100.0, overwrite=overwrite,
        )
    synth_style = style if style in audio_synth.KICK_STYLES else "trap"
    if "kick" in parts:
        made["kick"] = audio_synth.synthesize_kick(out_dir / "kick.wav", style=synth_style, overwrite=overwrite)
    if "snare" in parts:
        made["snare"] = audio_synth.synthesize_snare(out_dir / "snare.wav", style=synth_style, overwrite=overwrite)
    if "hihat" in parts:
        made["hihat"] = audio_synth.synthesize_hihat(
            out_dir / "hihat.wav", brightness=0.8 if style == "trap" else 0.7, overwrite=overwrite,
        )
    return made


_PATCH_ID_RE = re.compile(r"^(?:patch:|id:|#)?(\d+)$", re.IGNORECASE)
_PATH_CHAN_INDEX_RE = re.compile(r"^(.+):(\d+)$")
_PATH_BAD_COLON_RE = re.compile(r"^(.+\.(?:flp|fst)):(.*)$", re.IGNORECASE)


def _score_808_channel(ch: dict[str, Any]) -> tuple[int, int]:
    """Score a harvested FLP channel for 808/bass suitability (higher wins, lower index breaks ties)."""
    tags = set(ch.get("role_tags") or ())
    name_low = str(ch.get("name") or "").lower()
    plug_low = str(ch.get("plugin") or "").lower()
    score = 0
    if "808" in tags or "808" in name_low:
        score += 100
    if "bass" in tags or any(tok in name_low for tok in ("bass", "sub", "reese")):
        score += 50
    if any(tok in plug_low for tok in ("boobass", "transistor bass")):
        score += 30
    if ch.get("ch_type") == 2:
        score += 10
    if "drums" in tags and "808" not in tags and "bass" not in tags:
        score -= 20
    return (score, -int(ch.get("channel_index", 0)))


def _resolve_patch_mine_808(spec: str | int) -> dict[str, Any]:
    """Resolve `patch_mine_808` from a `patch_id`, `'path:channel_index'`, `.fst`, or `.flp` (auto-selecting 808/bass)."""
    from . import patch_mine

    if isinstance(spec, bool):
        raise ValueError(f"patch_mine_808 must be a path, 'path:channel_index', or integer patch_id, got {spec!r}")
    if isinstance(spec, int):
        if spec < 1:
            raise ValueError(f"patch_mine_808 patch_id must be >= 1, got {spec}")
        graft = patch_mine.get_patch_graft(spec)
        if graft.get("kind") != "channel":
            raise ValueError(f"Indexed patch {spec} is a {graft.get('kind')!r} patch, not a generator channel")
        if graft.get("source_path"):
            path_guard.guard_path(graft["source_path"], mode="read", purpose="808 patch", allow_missing=True)
        return graft

    if not isinstance(spec, (str, os.PathLike)):
        raise ValueError(f"patch_mine_808 must be a path or patch_id, got {type(spec).__name__}")
    text = os.fspath(spec).strip()
    m_id = _PATCH_ID_RE.fullmatch(text)
    if m_id:
        patch_id = int(m_id.group(1))
        if patch_id < 1:
            raise ValueError(f"patch_mine_808 patch_id must be >= 1, got {patch_id}")
        graft = patch_mine.get_patch_graft(patch_id)
        if graft.get("kind") != "channel":
            raise ValueError(f"Indexed patch {patch_id} is a {graft.get('kind')!r} patch, not a generator channel")
        if graft.get("source_path"):
            path_guard.guard_path(graft["source_path"], mode="read", purpose="808 patch", allow_missing=True)
        return graft

    explicit_index: int | None = None
    raw_path = text
    m_col = _PATH_CHAN_INDEX_RE.fullmatch(text)
    if m_col and len(m_col.group(1)) >= 2:
        raw_path = m_col.group(1)
        explicit_index = int(m_col.group(2))
    else:
        m_bad = _PATH_BAD_COLON_RE.fullmatch(text)
        if m_bad:
            raise ValueError(
                f"Invalid channel_index suffix in patch_mine_808 {text!r}; expected non-negative integer 'path:index'"
            )

    guarded = path_guard.guard_path(raw_path, mode="read", purpose="808 patch", allow_missing=True)
    if explicit_index is not None:
        return patch_mine.extract_channel_graft(str(guarded), channel_index=explicit_index)

    if guarded.suffix.lower() == ".flp" and guarded.is_file():
        harvested = patch_mine.harvest_file(guarded).get("channels") or []
        if harvested:
            best = max(harvested, key=_score_808_channel)
            return patch_mine.extract_channel_graft(str(guarded), channel_index=int(best["channel_index"]))

    return patch_mine.extract_channel_graft(str(guarded))


def _ks_key_scores(pc_hist: list[float]) -> dict[tuple[int, str], float]:
    """Compute Krumhansl-Schmuckler correlation for all 24 `(root_pc, scale)` keys."""
    total = sum(pc_hist)
    if total <= 1e-12:
        return {}
    out: dict[tuple[int, str], float] = {}
    for root in range(12):
        rotated = [pc_hist[(root + i) % 12] for i in range(12)]
        out[(root, "major")] = compose_context._pearson(rotated, compose_context._KS_MAJOR)
        out[(root, "minor")] = compose_context._pearson(rotated, compose_context._KS_MINOR)
    return out


def _notes_pc_histogram(notes: list[dict[str, Any]]) -> list[float]:
    hist = [0.0] * 12
    for n in notes:
        dur = max(0.05, float(n.get("duration_bars", 0.25)))
        vel = float(n.get("velocity", 0.8))
        hist[int(n["midi"]) % 12] += dur * (0.5 + 0.5 * vel)
    return hist


def _estimate_full_mix_key_scores(src: Path) -> tuple[dict[tuple[int, str], float], list[float]]:
    """Estimate full-mix 12-bin chroma and 24-key KS scores purely via stereo-safe numpy/scipy."""
    try:
        from . import stem_transcription

        stereo, sr = stem_transcription._load_stereo_audio(src)
        n = stereo.shape[0]
        if n < 256:
            return {}, [0.0] * 12
        # Sample up to 8 evenly spaced 2-second slices across the track for fast, accurate full-mix chroma.
        slice_len = min(n, int(sr * 2.0))
        if n <= slice_len * 2:
            starts = [0]
            slice_len = n
        else:
            n_slices = min(8, max(2, n // slice_len))
            step = max(1, (n - slice_len) // max(1, n_slices - 1))
            starts = [min(n - slice_len, i * step) for i in range(n_slices)]
        acc = [0.0] * 12
        for s0 in starts:
            c, _ = stem_transcription._window_chroma_stereo(stereo[s0 : s0 + slice_len], sr)
            for pc in range(12):
                acc[pc] += float(c[pc])
        if sum(acc) <= 1e-9:
            return {}, acc
        return _ks_key_scores(acc), acc
    except Exception as exc:  # noqa: BLE001
        log.debug("Full-mix key analysis skipped: %s", exc)
        return {}, [0.0] * 12


def _derive_consensus_key(
    *,
    chord_notes: list[dict[str, Any]],
    detected_chords: list[dict[str, Any]],
    bass_carriers: list[dict[str, Any]],
    src: Path,
) -> dict[str, Any]:
    """Derive project key & 808 root via harmonic + bass stem consensus, falling back to full-mix chroma."""
    harm_scores = _ks_key_scores(_notes_pc_histogram(chord_notes)) if (detected_chords and chord_notes) else {}
    bass_scores = _ks_key_scores(_notes_pc_histogram(bass_carriers)) if len(bass_carriers) >= 2 else {}
    mix_scores, _ = _estimate_full_mix_key_scores(src)

    if harm_scores and bass_scores:
        weights = (0.45, 0.35, 0.20 if mix_scores else 0.0)
        key_source = "harmonic+bass_consensus"
    elif harm_scores:
        weights = (0.65, 0.0, 0.35 if mix_scores else 0.0)
        key_source = "harmonic_stem"
    elif bass_scores:
        weights = (0.0, 0.60, 0.40 if mix_scores else 0.0)
        key_source = "bass_stem"
    elif mix_scores:
        weights = (0.0, 0.0, 1.0)
        key_source = "full_mix"
    else:
        return {
            "root": "A",
            "root_pc": 9,
            "scale": "minor",
            "confidence": 0.0,
            "source": "fallback",
        }

    w_sum = sum(weights) or 1.0
    wh, wb, wm = (w / w_sum for w in weights)

    # Tonic anchors: first detected chord root/quality + dominant/bar-1 bass root.
    first_chord_pc: int | None = None
    first_chord_scale: str | None = None
    if detected_chords:
        r_name = str(detected_chords[0].get("root") or "")
        if r_name in compose_context.NOTE_NAMES:
            first_chord_pc = compose_context.NOTE_NAMES.index(r_name)
        q_low = str(detected_chords[0].get("quality") or "").lower()
        if q_low.startswith("min"):
            first_chord_scale = "minor"
        elif q_low in ("major", "maj7", "maj9"):
            first_chord_scale = "major"

    bass_anchor_pc: int | None = None
    if bass_carriers:
        bass_hist = _notes_pc_histogram(bass_carriers)
        first_bass_pc = int(bass_carriers[0]["midi"]) % 12
        top_bass_pc = max(range(12), key=lambda pc: bass_hist[pc])
        bass_anchor_pc = first_bass_pc if bass_hist[first_bass_pc] >= 0.6 * bass_hist[top_bass_pc] else top_bass_pc

    best_key = (9, "minor")
    best_score = -1e9
    best_corr = 0.0
    for root in range(12):
        for sc in ("major", "minor"):
            k = (root, sc)
            corr = (
                wh * harm_scores.get(k, 0.0)
                + wb * bass_scores.get(k, 0.0)
                + wm * mix_scores.get(k, 0.0)
            )
            bonus = 0.0
            if first_chord_pc == root:
                bonus += 0.14 if (first_chord_scale == sc) else 0.06
            if bass_anchor_pc == root:
                bonus += 0.14
            total_s = corr + bonus
            if total_s > best_score:
                best_score = total_s
                best_corr = corr
                best_key = k

    if key_source == "full_mix" and best_corr < 0.25:
        return {
            "root": "A",
            "root_pc": 9,
            "scale": "minor",
            "confidence": round(max(0.0, min(1.0, (best_corr + 1.0) / 2.0)), 3),
            "source": "fallback",
        }

    return {
        "root": compose_context.NOTE_NAMES[best_key[0]],
        "root_pc": best_key[0],
        "scale": best_key[1],
        "confidence": round(max(0.0, min(1.0, (best_corr + 1.0) / 2.0)), 3),
        "source": key_source,
    }


def _apply_groove_to_notes(
    source_notes: list[dict[str, Any]],
    notes: list[dict[str, Any]],
    *,
    pattern_bars: int,
    timing_strength: float = 0.65,
    velocity_strength: float = 0.35,
) -> tuple[list[dict[str, Any]], int]:
    """Apply extracted drum micro-timing groove to compiled MIDI notes while keeping bar bounds valid."""
    if not source_notes or not notes:
        return notes, 0
    res = compose_context.transfer_groove(
        source_notes,
        notes,
        timing_strength=timing_strength,
        velocity_strength=velocity_strength,
    )
    max_t = max(0.0, float(pattern_bars) - 0.015625)
    out: list[dict[str, Any]] = []
    for n in res.get("notes") or []:
        t_b = max(0.0, min(max_t, float(n.get("time_bars", 0.0))))
        d_b = max(0.015625, min(float(n.get("duration_bars", 0.0625)), float(pattern_bars) - t_b))
        out.append({**n, "time_bars": round(t_b, 5), "duration_bars": round(d_b, 5)})
    return out, int(res.get("modified_count", 0))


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
    use_transcribed_drums: bool = True,
    synthesize_oneshots: bool = True,
    patch_mine_808: str | int | None = None,
    transcribe_bass: bool = True,
    transcribe_chords: bool = True,
    extract_groove: bool = True,
) -> dict[str, Any]:
    """One-shot remix pipeline: Audio -> 4 WAV stems -> Multi-stem MIDI & Groove -> Ready FLP.

    `use_transcribed_drums` replays the drum stem's own kick / snare / hi-hat hits
    (falling back to the style grid below 2 hits). `transcribe_bass` transcribes the
    isolated bass stem with YIN F0 + FL slide notes (falling back to `compose_companion`
    when fewer than 2 bass notes are detected). `transcribe_chords` recognizes chords on
    the isolated harmonic (`other`) stem and emits a playable `Remix Chords` pattern +
    factory-grafted generator channel whenever polyphonic chords are detected.
    Project key and 808 tuning are derived from `transcribe_harmonic_stem` +
    `transcribe_bass_stem` consensus (falling back to full-mix chroma analysis).
    `extract_groove` extracts per-step drum micro-timing offsets and swing into
    `groove_template` and transfers that pocket onto compiled MIDI remix patterns.
    `synthesize_oneshots` renders a key-tuned 808 and style-matched kick / snare / hi-hat
    into `<stems_dir>/oneshots/` and wires them as playable Sampler channels.
    `patch_mine_808` accepts a generator `.fst`, a `'path:channel_index'` spec, an
    indexed integer `patch_id`, or an `.flp` (auto-selecting the best 808/bass channel).
    Replaced or tempo-clashing instrumental stems are muted while keeping `vocals`
    unmuted and gain-staging all remix channels for clean headroom (`<= -1 dBFS`).
    """
    if style not in _REMIX_DRUM_GRIDS:
        raise ValueError(f"Unknown remix style {style!r}. Choose from {', '.join(_REMIX_DRUM_GRIDS)}")
    if not isinstance(bars, int) or isinstance(bars, bool) or not 2 <= bars <= 64:
        raise ValueError("bars must be an integer between 2 and 64")
    if target_bpm is not None and (not math.isfinite(target_bpm) or not 10.0 <= target_bpm <= 999.0):
        raise ValueError("target_bpm must be finite and between 10 and 999 BPM")

    src = path_guard.guard_path(audio_path, mode="read", purpose="audio file", allow_missing=True)
    out_flp = path_guard.guard_path(output_flp, mode="write", purpose="output project", allow_missing=True)
    raw_stems_dir = stems_dir if stems_dir is not None else out_flp.parent / f"{out_flp.stem}_stems"
    final_stems_dir = path_guard.guard_path(
        raw_stems_dir, mode="write", purpose="stems output directory", allow_missing=True
    )
    if not src.is_file():
        return {"ok": False, "error": f"Audio file not found: {src}"}
    if out_flp.suffix.lower() != ".flp":
        raise ValueError("output_flp must end with .flp")
    # Fail fast BEFORE running expensive stem separation if output already exists!
    if out_flp.exists() and not overwrite and not dry_run:
        raise ValueError(f"output_flp already exists: {out_flp} (pass overwrite=True to replace)")
    if isinstance(patch_mine_808, str) and not patch_mine_808.strip():
        patch_mine_808 = None  # an empty form field means "no Patch Mine 808"
    graft_808: dict[str, Any] | None = None
    if patch_mine_808 is not None and include_bass:
        graft_808 = _resolve_patch_mine_808(patch_mine_808)  # raises ValueError early
    if not overwrite and not dry_run:
        existing_stems = [f"{n}.wav" for n in STEM_NAMES if (final_stems_dir / f"{n}.wav").exists()]
        if existing_stems:
            raise ValueError(
                f"Existing stems in {final_stems_dir} ({', '.join(existing_stems)}) would be "
                "overwritten; pass a distinct stems_dir or overwrite=True."
            )
    if not overwrite and not dry_run and synthesize_oneshots:
        oneshot_dir = final_stems_dir / "oneshots"
        planned = []
        if include_bass and graft_808 is None:
            planned.append("808.wav")
        if include_drums:
            planned.extend(f"{part}.wav" for part in _DRUM_PARTS)
        existing_shots = [name for name in planned if (oneshot_dir / name).exists()]
        if existing_shots:
            raise ValueError(
                f"Existing synthesized one-shots in {oneshot_dir} ({', '.join(existing_shots)}) would be "
                "overwritten; pass a distinct stems_dir or overwrite=True."
            )

    def _run_pipeline(work_stems_dir: Path) -> dict[str, Any]:
        sep = separate_stems(src, output_dir=work_stems_dir, backend=backend)
        if not sep.get("ok"):
            return sep

        stems = sep["stems"]
        if not any(k in stems for k in STEM_NAMES):
            return {"ok": False, "error": "Stem separation produced no usable stem WAV files"}
        default_bpm = 174.0 if style == "dnb" else (140.0 if style == "trap" else (124.0 if style == "house" else 92.0))
        pattern_bars = bars

        # Tempo: the source mix first, then the drum stem's own estimate, and only then
        # the style's default (which would otherwise mis-time every transcribed hit).
        detected_bpm: float | None = _estimate_source_tempo(src)
        bpm_source = "source_mix" if detected_bpm is not None else None
        drum_tx: dict[str, Any] | None = None
        drum_tx_error: str | None = None
        drum_stem = Path(stems["drums"]["path"]) if "drums" in stems else None
        if drum_stem is not None and ((include_drums and use_transcribed_drums) or detected_bpm is None):
            try:
                # Hits are timed against the source's own tempo: bars stay the same when
                # the project plays them back at target_bpm.
                drum_tx = _transcribe_drums(drum_stem, bpm=detected_bpm, bars=pattern_bars)
            except Exception as exc:  # noqa: BLE001 - fall back to the style grid
                log.info("Drum transcription failed: %s", exc)
                drum_tx_error = str(exc)
        if (detected_bpm is None and drum_tx is not None and len(drum_tx["notes"]) >= 2
                and str(drum_tx.get("bpm_source") or "").startswith("estimated")):
            detected_bpm = _valid_tempo(drum_tx.get("bpm"))
            bpm_source = "drum_stem" if detected_bpm is not None else None
        if detected_bpm is None:
            detected_bpm, bpm_source = default_bpm, "style_default"
        detected_bpm = round(float(detected_bpm), 2)
        project_bpm = float(target_bpm) if target_bpm is not None else detected_bpm

        # 1. Transcribe harmonic (`other`) and `bass` stems FIRST (skipping near-silent residuals)
        #    so project key and 808 root come from harmonic + bass consensus (or full-mix chroma),
        #    NEVER from monophonic pyin on a quiet residual stem.
        chord_notes: list[dict[str, Any]] = []
        detected_chords: list[dict[str, Any]] = []
        chord_tx_summary: dict[str, Any] = {
            "source": "none",
            "used": False,
            "chord_count": 0,
            "note_count": 0,
            "melody_note_count": 0,
            "progression": "",
        }
        other_stem = Path(stems["other"]["path"]) if "other" in stems else None
        max_stem_rms = max((float(v.get("rms_dbfs", -96.0)) for v in stems.values()), default=-96.0)
        other_rms = float((stems.get("other") or {}).get("rms_dbfs", -96.0))
        other_is_residual = other_rms <= max(-50.0, max_stem_rms - 22.0)
        if transcribe_chords and other_stem is not None and not other_is_residual:
            try:
                from . import stem_transcription

                htx = stem_transcription.transcribe_harmonic_stem(
                    other_stem, bpm=detected_bpm, extract_melody=True,
                )
                detected_chords = htx.get("chords") or []
                for n in htx.get("chord_notes") or []:
                    t_b = float(n.get("time_bars", 0.0))
                    if not (0.0 <= t_b < float(pattern_bars)):
                        continue
                    dur_b = min(float(n.get("duration_bars", 0.5)), float(pattern_bars) - t_b)
                    chord_notes.append({
                        "midi": int(n["midi"]),
                        "time_bars": round(t_b, 5),
                        "duration_bars": round(max(0.0625, dur_b), 5),
                        "velocity": float(n.get("velocity", 0.72)),
                    })
                if detected_chords and chord_notes:
                    chord_tx_summary = {
                        "source": "transcribed",
                        "used": True,
                        "chord_count": len(detected_chords),
                        "note_count": len(chord_notes),
                        "melody_note_count": len(htx.get("melody_notes") or []),
                        "progression": str(htx.get("progression_summary") or ""),
                        "chords": detected_chords,
                    }
            except Exception as exc:  # noqa: BLE001 - safe fallback
                log.info("Harmonic stem chord transcription failed: %s", exc)
                chord_tx_summary["error"] = str(exc)

        transcribed_bass: list[dict[str, Any]] = []
        bass_tx_summary: dict[str, Any] = {"source": "none", "used": False, "note_count": 0, "slide_count": 0}
        bass_stem = Path(stems["bass"]["path"]) if "bass" in stems else None
        bass_rms = float((stems.get("bass") or {}).get("rms_dbfs", -96.0))
        if include_bass and transcribe_bass and bass_stem is not None and bass_rms > -42.0:
            try:
                from . import stem_transcription

                btx = stem_transcription.transcribe_bass_stem(
                    bass_stem,
                    bpm=detected_bpm,
                    include_slides=True,
                )
                for n in btx.get("notes") or []:
                    t_b = float(n.get("time_bars", 0.0))
                    if not (0.0 <= t_b < float(pattern_bars)):
                        continue
                    dur_b = min(float(n.get("duration_bars", 0.25)), float(pattern_bars) - t_b)
                    clean_note: dict[str, Any] = {
                        "midi": int(n["midi"]),
                        "time_bars": round(t_b, 5),
                        "duration_bars": round(max(0.03125, dur_b), 5),
                        "velocity": float(n.get("velocity", 0.85)),
                    }
                    if n.get("slide"):
                        clean_note["slide"] = True
                    transcribed_bass.append(clean_note)
                carrier_cnt = sum(1 for n in transcribed_bass if not n.get("slide"))
                slide_cnt = sum(1 for n in transcribed_bass if n.get("slide"))
                if carrier_cnt >= 2:
                    bass_tx_summary = {
                        "source": "transcribed",
                        "used": True,
                        "note_count": len(transcribed_bass),
                        "carrier_count": carrier_cnt,
                        "slide_count": slide_cnt,
                        "key_hint": btx.get("key_hint"),
                    }
                else:
                    bass_tx_summary = {
                        "source": "compose_companion",
                        "used": False,
                        "note_count": len(transcribed_bass),
                        "slide_count": slide_cnt,
                        "reason": f"only {carrier_cnt} bass note(s) detected; fell back to compose_companion",
                    }
            except Exception as exc:  # noqa: BLE001 - safe fallback to compose_companion
                log.info("Bass stem transcription failed: %s", exc)
                bass_tx_summary = {
                    "source": "compose_companion",
                    "used": False,
                    "note_count": 0,
                    "slide_count": 0,
                    "error": str(exc),
                }
        elif include_bass:
            bass_tx_summary = {"source": "compose_companion", "used": False, "note_count": 0, "slide_count": 0}

        bass_carriers = [n for n in transcribed_bass if not n.get("slide")]
        consensus_key = _derive_consensus_key(
            chord_notes=chord_notes,
            detected_chords=detected_chords,
            bass_carriers=bass_carriers,
            src=src,
        )

        # Build musical context anchored to the consensus key (using transcribed chords/bass when present).
        root_pc = int(consensus_key["root_pc"])
        scale_name = str(consensus_key["scale"])
        triad_ivs = (0, 3, 7) if scale_name == "minor" else (0, 4, 7)
        context_seed_notes = (
            chord_notes
            if chord_notes
            else bass_carriers
            if len(bass_carriers) >= 2
            else [
                {"midi": 48 + ((root_pc + iv) % 12), "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8}
                for iv in triad_ivs
            ]
        )
        ctx = compose_context.analyze_musical_context(context_seed_notes, bars=pattern_bars)
        ctx["key"] = {
            **ctx["key"],
            "root": consensus_key["root"],
            "root_pc": root_pc,
            "scale": scale_name,
            "confidence": consensus_key["confidence"],
            "source": consensus_key["source"],
        }
        if not chord_notes and len(bass_carriers) < 2:
            # Ensure chords align cleanly with the consensus key when no harmonic/bass notes existed.
            ctx["chords"] = compose_context.detect_bar_chords(context_seed_notes, pattern_bars, ctx["key"])
            ctx["progression_summary"] = " | ".join(c["chord"] for c in ctx["chords"])

        # 2. Build drum notes: the drum stem's own hits, else the chosen style's grid.
        drum_notes: list[dict[str, Any]] = []
        kick_notes: list[dict[str, Any]] = []
        drum_summary: dict[str, Any] = {"source": "none", "used": False}
        if include_drums:
            if use_transcribed_drums and drum_stem is not None:
                if drum_tx_error is not None or drum_tx is None:
                    drum_summary = {"source": "style_grid", "used": False,
                                    "error": drum_tx_error or "drum transcription did not run"}
                else:
                    tx = drum_tx
                    drum_summary = {"source": "style_grid", "used": False, "hit_counts": tx["hit_counts"],
                                    "hits": len(tx["notes"]), "bpm": tx["bpm"], "bpm_source": tx["bpm_source"],
                                    "estimated_groove_swing": tx["estimated_groove_swing"],
                                    "warnings": tx["warnings"]}
                    if len(tx["notes"]) >= 2:
                        drum_summary.update(source="transcribed", used=True)
                        for n in tx["notes"]:
                            drum_notes.append({
                                "midi": int(n["midi"]), "part": n["part"],
                                "time_bars": float(n["time_bars"]),
                                "duration_bars": float(n.get("duration_bars") or 0.0625),
                                "velocity": float(n.get("velocity", 0.85)),
                            })
                    else:
                        drum_summary["reason"] = f"only {len(tx['notes'])} hit(s) detected; using the {style} grid"
            else:
                drum_summary = {"source": "style_grid", "used": False}
            if not drum_notes:
                grid = _REMIX_DRUM_GRIDS[style]
                for b in range(pattern_bars):
                    for midi_note, steps in grid.items():
                        for st in steps:
                            t_bar = round(b + st * 0.0625, 5)
                            drum_notes.append({
                                "midi": midi_note, "part": _MIDI_TO_DRUM_PART.get(midi_note, "snare"),
                                "time_bars": t_bar, "duration_bars": 0.0625,
                                "velocity": 0.9 if midi_note == 36 else 0.82,
                            })
            kick_notes = [{k: v for k, v in n.items() if k != "part"} for n in drum_notes if n["part"] == "kick"]

        # 3. Synthesize key-tuned 808 (using consensus root_pc) and style-matched drum one-shots.
        root_808 = _sub_808_midi(root_pc)
        oneshots: dict[str, dict[str, Any]] = {}
        oneshot_error: str | None = None
        if synthesize_oneshots and (include_drums or (include_bass and graft_808 is None)):
            try:
                oneshots = _synthesize_remix_oneshots(
                    work_stems_dir / "oneshots",
                    style=style,
                    root_midi=root_808 if include_bass and graft_808 is None else None,
                    parts=_DRUM_PARTS if include_drums else (),
                    overwrite=True if dry_run else overwrite,
                )
            except Exception as exc:  # noqa: BLE001 - fall back to stock FL generators
                log.info("One-shot synthesis failed: %s", exc)
                oneshot_error = str(exc)
                oneshots = {}
        final_oneshot_dir = final_stems_dir / "oneshots"

        def final_path(kind: str) -> str:
            return str((final_oneshot_dir / Path(oneshots[kind]["path"]).name).resolve())

        bass_notes: list[dict[str, Any]] = []
        if include_bass:
            if bass_tx_summary.get("used"):
                bass_notes = transcribed_bass
            else:
                comp = compose_context.compose_companion(
                    ctx,
                    role="bass_locked",
                    kick_notes=kick_notes or None,
                    bars=pattern_bars,
                    include_slides=True,
                )
                bass_notes = comp["notes"]

        # 4. Extract drum micro-timing groove template and transfer it onto compiled MIDI remix patterns.
        groove_template_result: dict[str, Any] | None = None
        groove_tx_summary: dict[str, Any] = {"extracted": False, "applied": False}
        if extract_groove and drum_stem is not None:
            try:
                from . import stem_transcription

                gres = stem_transcription.extract_audio_groove(drum_stem, bpm=detected_bpm, grid_steps=16)
                if gres.get("ok"):
                    groove_template_result = gres.get("groove_template")
                    groove_source_notes = (groove_template_result or {}).get("source_notes") or []
                    total_nudged = 0
                    if groove_source_notes:
                        if drum_notes:
                            drum_notes, mod_d = _apply_groove_to_notes(
                                groove_source_notes, drum_notes, pattern_bars=pattern_bars,
                                timing_strength=0.65, velocity_strength=0.30,
                            )
                            total_nudged += mod_d
                        if bass_notes:
                            bass_notes, mod_b = _apply_groove_to_notes(
                                groove_source_notes, bass_notes, pattern_bars=pattern_bars,
                                timing_strength=0.65, velocity_strength=0.25,
                            )
                            total_nudged += mod_b
                        if chord_tx_summary.get("used") and chord_notes:
                            chord_notes, mod_c = _apply_groove_to_notes(
                                groove_source_notes, chord_notes, pattern_bars=pattern_bars,
                                timing_strength=0.50, velocity_strength=0.20,
                            )
                            total_nudged += mod_c
                    groove_tx_summary = {
                        "extracted": True,
                        "applied": bool(groove_source_notes),
                        "modified_notes": total_nudged,
                        "onset_count": gres.get("onset_count", 0),
                        "swing_pct": gres.get("swing_pct", 50.0),
                        "active_slots": len((gres.get("groove") or {}).get("active_slots") or []),
                    }
            except Exception as exc:  # noqa: BLE001
                log.info("Drum groove extraction failed: %s", exc)
                groove_tx_summary["error"] = str(exc)

        # 5. Map channels & mixer gain staging:
        #    - Mute original audio stems replaced by compiled MIDI (drums, bass, and other when chords
        #      are compiled), AND mute tempo-clashing instrumental stems whenever target_bpm != detected_bpm.
        #    - Keep `vocals` unmuted (with an explicit time-stretch warning if target_bpm != detected_bpm).
        #    - Trim Remix Drums / 808 / Chords / active stems so flp_preview guarantees <= -1.0 dBFS.
        stem_colors = {"vocals": "cyan", "drums": "orange", "bass": "purple", "other": "blue"}
        channels: list[dict[str, Any]] = []
        mixer_tracks: dict[str, Any] = {"0": "Master"}
        track_names: dict[str, str] = {}
        stem_placements: list[dict[str, Any]] = []
        stem_dur_sec = float(sep.get("duration_sec") or 0.0)
        stem_bars = max(0.25, min(float(bars), stem_dur_sec * (project_bpm / 60.0) / 4.0)) if stem_dur_sec > 0 else float(bars)

        tempo_changed = target_bpm is not None and abs(float(project_bpm) - float(detected_bpm)) > 0.5
        chords_compiled = bool(chord_tx_summary.get("used") and chord_notes)
        muted_stems: list[str] = []
        remix_warnings: list[str] = []

        available_stems = [s for s in STEM_NAMES if s in stems]
        other_will_play = ("other" in available_stems) and not (chords_compiled or tempo_changed)
        for idx, sname in enumerate(available_stems):
            stem_file = str((final_stems_dir / f"{sname}.wav").resolve())
            lane = idx + 1
            should_mute = (
                (sname == "drums" and (include_drums or tempo_changed))
                or (sname == "bass" and (include_bass or tempo_changed))
                or (sname == "other" and (chords_compiled or tempo_changed))
            )
            ch_spec: dict[str, Any] = {
                "name": f"Stem - {sname.title()}",
                "kind": "audio_clip",
                "sample_path": stem_file,
                "mixer_track": lane,
                "color": stem_colors[sname],
            }
            if should_mute:
                ch_spec["volume"] = 0.0
                mixer_tracks[str(lane)] = {"name": f"Stem {sname.title()}", "volume": 0.0}
                muted_stems.append(sname)
            else:
                if sname == "vocals":
                    stem_trim_db = -10.0 if other_will_play else -8.5
                else:
                    stem_trim_db = -11.0
                mixer_tracks[str(lane)] = {"name": f"Stem {sname.title()}", "volume_db": stem_trim_db}
            channels.append(ch_spec)
            track_names[str(lane)] = f"Stem {sname.title()}"
            stem_placements.append({
                "channel": idx,
                "track": lane,
                "start_bar": 1.0,
                "length_bars": round(stem_bars, 4),
            })

        if tempo_changed and "vocals" in available_stems:
            remix_warnings.append(
                f"Target tempo ({project_bpm:g} BPM) differs from detected source tempo ({detected_bpm:g} BPM): "
                f"time-stretch 'Stem - Vocals' in FL Studio (Channel Settings -> Time stretching -> Mode: Stretch) "
                f"to lock vocals to {project_bpm:g} BPM; tempo-clashing instrumental stems "
                f"({', '.join(muted_stems)}) were muted."
            )

        next_lane = len(available_stems) + 1
        next_mixer_insert = next_lane
        patterns: list[dict[str, Any]] = []
        active_pat_entries: list[dict[str, Any]] = []
        if include_bass:
            bass_ch = len(channels)
            pattern_bass = bass_notes
            if graft_808 is not None:
                channels.append({"name": "Remix 808", "patch_graft": graft_808, "mixer_track": next_mixer_insert,
                                 "color": "red"})
            elif "808" in oneshots:
                channels.append({"name": "Remix 808", "kind": "sampler", "sample_path": final_path("808"),
                                 "mixer_track": next_mixer_insert, "color": "red"})
                pattern_bass = _sampler_808_notes(bass_notes, root_808)
            else:
                channels.append({"name": "Remix 808", "kind": "generator", "plugin": "3x Osc",
                                 "mixer_track": next_mixer_insert, "color": "red"})
            mixer_tracks[str(next_mixer_insert)] = {"name": "Remix 808", "volume_db": -6.5}
            track_names[str(next_lane)] = "Remix 808"
            patterns.append({
                "index": 1,
                "name": "Remix 808",
                "length_bars": pattern_bars,
                "notes": [
                    {**n, "channel": bass_ch, "velocity": round(max(0.15, float(n.get("velocity", 0.8)) * 0.52), 3)}
                    for n in pattern_bass
                ],
            })
            active_pat_entries.append({"pattern": 1, "track": next_lane})
            next_lane += 1
            next_mixer_insert += 1

        drum_lane = next_lane
        if include_drums:
            pat_notes: list[dict[str, Any]] = []
            if all(part in oneshots for part in _DRUM_PARTS):
                # One playable Sampler per drum part, each on its own gain-staged mixer insert.
                part_trim_db = {"kick": -6.0, "snare": -6.5, "hihat": -8.5}
                part_vel_scale = {"kick": 0.55, "snare": 0.52, "hihat": 0.48}
                part_channel: dict[str, int] = {}
                for part in _DRUM_PARTS:
                    part_channel[part] = len(channels)
                    channels.append({"name": _DRUM_PART_NAMES[part], "kind": "sampler",
                                     "sample_path": final_path(part), "mixer_track": next_mixer_insert,
                                     "color": _DRUM_PART_COLORS[part]})
                    mixer_tracks[str(next_mixer_insert)] = {
                        "name": _DRUM_PART_NAMES[part],
                        "volume_db": part_trim_db[part],
                    }
                    next_mixer_insert += 1
                for n in drum_notes:
                    note = {k: v for k, v in n.items() if k != "part"}
                    vel = round(max(0.15, float(note.get("velocity", 0.8)) * part_vel_scale[n["part"]]), 3)
                    pat_notes.append({**note, "midi": _SAMPLER_ROOT_MIDI, "velocity": vel, "channel": part_channel[n["part"]]})
            else:
                drum_ch = len(channels)
                channels.append({"name": "Remix Drums", "kind": "generator", "plugin": "FPC",
                                 "mixer_track": next_mixer_insert, "color": "yellow"})
                mixer_tracks[str(next_mixer_insert)] = {"name": "Remix Drums", "volume_db": -6.5}
                next_mixer_insert += 1
                pat_notes = [
                    {
                        **{k: v for k, v in n.items() if k != "part"},
                        "channel": drum_ch,
                        "velocity": round(max(0.15, float(n.get("velocity", 0.8)) * 0.55), 3),
                    }
                    for n in drum_notes
                ]
            track_names[str(drum_lane)] = "Remix Drums"
            pat_idx = len(patterns) + 1
            patterns.append({
                "index": pat_idx,
                "name": f"{style.upper()} Drums",
                "length_bars": pattern_bars,
                "notes": pat_notes,
            })
            active_pat_entries.append({"pattern": pat_idx, "track": drum_lane})
            next_lane += 1

        if chords_compiled:
            chords_ch = len(channels)
            chord_lane = next_lane
            channels.append({
                "name": "Remix Chords",
                "kind": "generator",
                "plugin": "Sytrus",
                "role": "chords",
                "mixer_track": next_mixer_insert,
                "color": "blue",
            })
            mixer_tracks[str(next_mixer_insert)] = {"name": "Remix Chords", "volume_db": -9.5}
            track_names[str(chord_lane)] = "Remix Chords"
            pat_idx = len(patterns) + 1
            patterns.append({
                "index": pat_idx,
                "name": "Remix Chords",
                "length_bars": pattern_bars,
                "notes": [
                    {**n, "channel": chords_ch, "velocity": round(max(0.15, float(n.get("velocity", 0.72)) * 0.55), 3)}
                    for n in chord_notes
                ],
            })
            active_pat_entries.append({"pattern": pat_idx, "track": chord_lane})
            next_lane += 1
            next_mixer_insert += 1

        intro_bars = max(1, bars // 4) if bars < 4 else max(2, bars // 4)
        drop_bars = max(1, bars - intro_bars)
        sections = [
            {"name": "Intro", "bars": intro_bars, "patterns": active_pat_entries[:1]},
            {"name": "Drop", "bars": drop_bars, "patterns": active_pat_entries},
        ]

        built = flp_builder.build_flp(
            out_flp,
            tempo=project_bpm,
            title=f"{src.stem} ({style.upper()} Remix)",
            genre=style.upper(),
            channels=channels,
            patterns=patterns,
            placements=stem_placements,
            sections=sections,
            track_names=track_names,
            mixer_tracks=mixer_tracks,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        effective_progression = chord_tx_summary.get("progression") or ctx["progression_summary"]
        return {
            "ok": True,
            "dry_run": dry_run,
            "source_audio": str(src),
            "output_flp": str(out_flp),
            "stems_dir": str(final_stems_dir),
            "muted_stems": muted_stems,
            "warnings": remix_warnings,
            "separation": {
                "backend": sep["backend"],
                "device": sep["device"],
                "duration_sec": sep["duration_sec"],
                "stems": {k: {"rms_dbfs": v["rms_dbfs"], "peak_dbfs": v["peak_dbfs"]} for k, v in stems.items()},
            },
            "musical_analysis": {
                "detected_bpm": detected_bpm,
                "bpm_source": bpm_source,
                "project_bpm": project_bpm,
                "key": f"{ctx['key']['root']} {ctx['key']['scale']}",
                "key_source": consensus_key["source"],
                "progression": effective_progression,
            },
            "drum_transcription": drum_summary,
            "groove_template": groove_template_result,
            "stem_transcription": {
                "bass": bass_tx_summary,
                "chords": {k: v for k, v in chord_tx_summary.items() if k != "chords"},
                "groove": groove_tx_summary,
            },
            "synthesized_oneshots": {
                kind: {
                    "path": final_path(kind),
                    "written": not dry_run,
                    "peak_dbfs": info.get("peak_dbfs"),
                    "bit_depth": info.get("bit_depth"),
                    "duration_sec": info.get("duration_sec"),
                    "fundamental_hz": info.get("fundamental_hz"),
                    **({"root_midi": root_808} if kind == "808" else {}),
                }
                for kind, info in oneshots.items()
            },
            **({"oneshot_error": oneshot_error} if oneshot_error else {}),
            "remix_808": (
                "patch_mine" if include_bass and graft_808 is not None
                else "sampler" if include_bass and "808" in oneshots
                else "3x_osc" if include_bass else None
            ),
            "flp": built["verified"],
        }

    if dry_run:
        # Preview in a throwaway folder (stems and one-shots included) that never outlives the call.
        tmp_parent: str | None = None
        roots = path_guard.allowed_roots()
        if roots:
            sys_tmp = Path(tempfile.gettempdir()).resolve(strict=False)
            if not any(path_guard._is_within(sys_tmp, r) for r in roots):
                if out_flp.parent.is_dir():
                    tmp_parent = str(out_flp.parent)
                else:
                    for r in roots:
                        if r.is_dir():
                            tmp_parent = str(r)
                            break
        tmp = tempfile.TemporaryDirectory(prefix=PREVIEW_PREFIX, dir=tmp_parent, ignore_cleanup_errors=True)
        tmp_path = Path(tmp.name)
        try:
            return _run_pipeline(tmp_path)
        finally:
            tmp.cleanup()
            _rmtree_retry(tmp_path)
    return _run_pipeline(final_stems_dir)
