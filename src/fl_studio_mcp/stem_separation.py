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


def _separate_dsp(audio_path: Path, out_dir: Path) -> dict[str, Any]:
    """Zero-model 4-stem DSP separator using STFT median HPSS + Mid/Side vocal isolation + LR4 bass split."""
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
    patch_mine_808: str | None = None,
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
    `extract_groove` extracts per-step drum micro-timing offsets and swing into
    `groove_template`. `synthesize_oneshots` renders a key-tuned 808 and style-matched
    kick / snare / hi-hat into `<stems_dir>/oneshots/` and wires them as playable
    Sampler channels. `patch_mine_808` (a generator `.fst` or `.flp`) grafts that
    plugin state as the Remix 808 instead of the sampled 808. A dry run works in a
    temporary folder that is always removed.

    The source tempo comes from the full mix first, then from the drum stem's own
    onsets, and the style's default tempo only as a last resort;
    `musical_analysis.bpm_source` says which ("source_mix", "drum_stem" or
    "style_default"). With `overwrite=False` the run refuses to replace existing
    stems in the explicit `stems_dir` or the default `<output_flp_stem>_stems`.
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
        patch_mine_808 = str(
            path_guard.guard_path(patch_mine_808, mode="read", purpose="808 patch", allow_missing=True)
        )
        from . import patch_mine

        graft_808 = patch_mine.extract_channel_graft(patch_mine_808)  # raises ValueError early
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
        # Extract harmony from the cleanest available melodic stem (lazy lookup!).
        harmonic_entry = next((stems[k] for k in ("other", "vocals", "bass", "drums") if k in stems), None)
        if harmonic_entry is None:
            return {"ok": False, "error": "Stem separation produced no usable stem WAV files"}
        harmonic_path = Path(harmonic_entry["path"])
        default_bpm = 174.0 if style == "dnb" else (140.0 if style == "trap" else (124.0 if style == "house" else 92.0))
        pattern_bars = min(4, bars)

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
        extracted_notes = _extract_stem_harmony(harmonic_path, bpm=detected_bpm)
        project_bpm = float(target_bpm) if target_bpm is not None else detected_bpm

        if not extracted_notes:
            # Safe A-minor seed when source audio is purely percussive/atonal.
            extracted_notes = [
                {"midi": 57, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
                {"midi": 60, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
                {"midi": 64, "time_bars": 0.0, "duration_bars": 1.0, "velocity": 0.8},
            ]

        ctx = compose_context.analyze_musical_context(extracted_notes, bars=min(4, bars))

        # Build drum notes: the drum stem's own hits, else the chosen style's grid.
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

        # Key-tuned 808 and style-matched drum one-shots (rendered next to the stems).
        root_pc = int(ctx["key"].get("root_pc", 0))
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
        bass_tx_summary: dict[str, Any] = {"source": "none", "used": False, "note_count": 0, "slide_count": 0}
        if include_bass:
            transcribed_bass: list[dict[str, Any]] = []
            bass_stem = Path(stems["bass"]["path"]) if "bass" in stems else None
            if transcribe_bass and bass_stem is not None:
                try:
                    from . import stem_transcription

                    btx = stem_transcription.transcribe_bass_stem(
                        bass_stem,
                        bpm=detected_bpm,
                        key=f"{ctx['key']['root']} {ctx['key']['scale']}",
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
                        bass_notes = transcribed_bass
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
            else:
                bass_tx_summary = {"source": "compose_companion", "used": False, "note_count": 0, "slide_count": 0}

            if not bass_notes:
                comp = compose_context.compose_companion(
                    ctx,
                    role="bass_locked",
                    kick_notes=kick_notes or None,
                    bars=min(4, bars),
                    include_slides=True,
                )
                bass_notes = comp["notes"]

        # Transcribe chords (and melody summary) from isolated harmonic `other` stem.
        chord_notes: list[dict[str, Any]] = []
        chord_tx_summary: dict[str, Any] = {
            "source": "none",
            "used": False,
            "chord_count": 0,
            "note_count": 0,
            "melody_note_count": 0,
            "progression": "",
        }
        other_stem = Path(stems["other"]["path"]) if "other" in stems else None
        if transcribe_chords and other_stem is not None:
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

        # Extract drum micro-timing groove template from isolated drum stem.
        groove_template_result: dict[str, Any] | None = None
        groove_tx_summary: dict[str, Any] = {"extracted": False}
        if extract_groove and drum_stem is not None:
            try:
                from . import stem_transcription

                gres = stem_transcription.extract_audio_groove(drum_stem, bpm=detected_bpm, grid_steps=16)
                if gres.get("ok"):
                    groove_template_result = gres.get("groove_template")
                    groove_tx_summary = {
                        "extracted": True,
                        "onset_count": gres.get("onset_count", 0),
                        "swing_pct": gres.get("swing_pct", 50.0),
                        "active_slots": len((gres.get("groove") or {}).get("active_slots") or []),
                    }
            except Exception as exc:  # noqa: BLE001
                log.info("Drum groove extraction failed: %s", exc)
                groove_tx_summary["error"] = str(exc)

        # Map channels: 0..k-1 = Audio Clip stems placed onto Playlist lanes 1..k,
        # followed by Remix 808 / Remix Drums / optional Remix Chords.
        stem_colors = {"vocals": "cyan", "drums": "orange", "bass": "purple", "other": "blue"}
        channels: list[dict[str, Any]] = []
        mixer_tracks: dict[str, str] = {"0": "Master"}
        track_names: dict[str, str] = {}
        stem_placements: list[dict[str, Any]] = []
        stem_dur_sec = float(sep.get("duration_sec") or 0.0)
        stem_bars = max(0.25, min(float(bars), stem_dur_sec * (project_bpm / 60.0) / 4.0)) if stem_dur_sec > 0 else float(bars)

        available_stems = [s for s in STEM_NAMES if s in stems]
        for idx, sname in enumerate(available_stems):
            stem_file = str((final_stems_dir / f"{sname}.wav").resolve())
            lane = idx + 1
            channels.append({
                "name": f"Stem - {sname.title()}",
                "kind": "audio_clip",
                "sample_path": stem_file,
                "mixer_track": lane,
                "color": stem_colors[sname],
            })
            mixer_tracks[str(lane)] = f"Stem {sname.title()}"
            track_names[str(lane)] = f"Stem {sname.title()}"
            stem_placements.append({
                "channel": idx,
                "track": lane,
                "start_bar": 1.0,
                "length_bars": round(stem_bars, 4),
            })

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
            mixer_tracks[str(next_mixer_insert)] = "Remix 808"
            track_names[str(next_lane)] = "Remix 808"
            patterns.append({
                "index": 1,
                "name": "Remix 808",
                "notes": [
                    {**n, "channel": bass_ch, "velocity": round(max(0.15, float(n.get("velocity", 0.8)) * 0.58), 3)}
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
                # One playable Sampler per drum part, each on its own mixer insert.
                part_channel: dict[str, int] = {}
                for part in _DRUM_PARTS:
                    part_channel[part] = len(channels)
                    channels.append({"name": _DRUM_PART_NAMES[part], "kind": "sampler",
                                     "sample_path": final_path(part), "mixer_track": next_mixer_insert,
                                     "color": _DRUM_PART_COLORS[part]})
                    mixer_tracks[str(next_mixer_insert)] = _DRUM_PART_NAMES[part]
                    next_mixer_insert += 1
                for n in drum_notes:
                    note = {k: v for k, v in n.items() if k != "part"}
                    vel = round(max(0.15, float(note.get("velocity", 0.8)) * 0.58), 3)
                    pat_notes.append({**note, "midi": _SAMPLER_ROOT_MIDI, "velocity": vel, "channel": part_channel[n["part"]]})
            else:
                drum_ch = len(channels)
                channels.append({"name": "Remix Drums", "kind": "generator", "plugin": "FPC",
                                 "mixer_track": next_mixer_insert, "color": "yellow"})
                mixer_tracks[str(next_mixer_insert)] = "Remix Drums"
                next_mixer_insert += 1
                pat_notes = [{**{k: v for k, v in n.items() if k != "part"}, "channel": drum_ch} for n in drum_notes]
            track_names[str(drum_lane)] = "Remix Drums"
            pat_idx = len(patterns) + 1
            patterns.append({
                "index": pat_idx,
                "name": f"{style.upper()} Drums",
                "notes": pat_notes,
            })
            active_pat_entries.append({"pattern": pat_idx, "track": drum_lane})
            next_lane += 1

        if chord_tx_summary.get("used") and chord_notes:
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
            mixer_tracks[str(next_mixer_insert)] = "Remix Chords"
            track_names[str(chord_lane)] = "Remix Chords"
            pat_idx = len(patterns) + 1
            patterns.append({
                "index": pat_idx,
                "name": "Remix Chords",
                "notes": [
                    {**n, "channel": chords_ch, "velocity": round(max(0.15, float(n.get("velocity", 0.72)) * 0.72), 3)}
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
