"""Local semantic sample library indexer & acoustic similarity search ("AI Crate Digger 2.0").

Scans FL Studio's sample folders (or user-specified sample packs), extracts
musical & acoustic metadata (category, duration, root pitch/key, BPM, spectral
centroid, rolloff, flatness, zero-crossing rate, decay time, sub/low-mid/mid/high
band ratios, crest factor, attack time, RMS/peak, legacy 8-D vector, and a 40-D
multi-scale timbral fingerprint), and persists an incremental SQLite index with
optional local CLAP embeddings.

Pure-stdlib WAV decoding + DSP works with zero optional packages; `numpy`,
`soundfile`, `onnxruntime`, `transformers`, and `torch` are imported strictly
lazily when available.
"""

from __future__ import annotations

import heapq
import importlib.util
import io
import json
import logging
import math
import os
import re
import sqlite3
import struct
import time
import wave
from pathlib import Path
from typing import Any

from . import paths

log = logging.getLogger(__name__)

AUDIO_EXTENSIONS = frozenset({".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff"})
FEATURE_VEC_V2_DIM = 40
MAX_SEARCH_LIMIT = 200
_DEFAULT_CLAP_MODEL = "laion/larger_clap_music_and_audioset"


def _validate_int_arg(
    name: str,
    value: Any,
    *,
    min_val: int,
    max_val: int | None = None,
) -> int:
    """Validate an integer argument, rejecting booleans, non-ints, NaN/Inf, and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < min_val or (max_val is not None and value > max_val):
        if max_val is not None:
            raise ValueError(f"{name} must be between {min_val} and {max_val}, got {value}")
        raise ValueError(f"{name} must be >= {min_val}, got {value}")
    return value


def _validate_finite_float_arg(
    name: str,
    value: Any,
    *,
    min_val: float | None = None,
    exclusive_min: bool = False,
) -> float:
    """Validate a finite numeric argument, rejecting booleans, NaN, Inf, and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if (exclusive_min and fval <= min_val) or (not exclusive_min and fval < min_val):
            op = ">" if exclusive_min else ">="
            raise ValueError(f"{name} must be {op} {min_val}, got {fval}")
    return fval

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_ENHARMONIC: dict[str, str] = {
    "DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#",
    "CB": "B", "FB": "E", "E#": "F", "B#": "C",
}

_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("loop", ("loop", "loops", "break", "breaks", "brk", "top_loop", "drumloop", "groove", "amen")),
    ("hat", ("hihat", "hi-hat", "hi_hat", "hats", "hat", "hh", "chh", "ohh", "ch", "oh", "cymbal", "cymbals", "ride", "crash", "shaker")),
    ("snare", ("snare", "snares", "snr", "sd", "rimshot", "rim")),
    ("clap", ("clap", "claps", "clp", "snap")),
    ("kick", ("kick", "kicks", "bd", "bassdrum", "kik")),
    ("perc", ("perc", "percs", "tom", "toms", "conga", "bongo", "cowbell", "clave", "woodblock", "tamb", "maraca")),
    ("808", ("808", "808s", "sub_bass", "subbass", "reese")),
    ("vox", ("vox", "vocal", "vocals", "acapella", "chant", "choir", "voice")),
    ("pad", ("pad", "pads", "atmo", "ambient", "texture", "drone", "strings")),
    ("bass", ("bass", "sub")),
    ("synth", ("synth", "synths", "lead", "leads", "pluck", "arp", "keys", "piano", "chord", "stab", "bell", "mallet", "guitar", "brass", "rhodes")),
    ("fx", ("fx", "sfx", "riser", "sweep", "impact", "downlifter", "uplifter", "foley", "noise", "transition", "whoosh")),
)

_CANONICAL_CATEGORIES: frozenset[str] = frozenset(cat for cat, _words in _CATEGORY_RULES)

_CATEGORY_ALIASES: dict[str, str] = {
    "hihat": "hat",
    "hi-hat": "hat",
    "hi_hat": "hat",
    "hats": "hat",
    "hh": "hat",
    "chh": "hat",
    "ohh": "hat",
    "ch": "hat",
    "oh": "hat",
    "cymbal": "hat",
    "cymbals": "hat",
    "crash": "hat",
    "ride": "hat",
    "shaker": "hat",
    "kicks": "kick",
    "bd": "kick",
    "bassdrum": "kick",
    "snares": "snare",
    "snr": "snare",
    "sd": "snare",
    "rim": "snare",
    "rimshot": "snare",
    "claps": "clap",
    "clp": "clap",
    "808s": "808",
    "sub_bass": "808",
    "subbass": "808",
    "percs": "perc",
    "percussion": "perc",
    "loops": "loop",
    "breaks": "loop",
    "vocal": "vox",
    "vocals": "vox",
    "voice": "vox",
    "pads": "pad",
    "synths": "synth",
    "lead": "synth",
    "leads": "synth",
    "keys": "synth",
    "piano": "synth",
    "sfx": "fx",
}


def _normalize_category(category: str | None) -> str | None:
    if category is None:
        return None
    norm = category.strip().lower()
    if not norm:
        return None
    return _CATEGORY_ALIASES.get(norm, norm)


def _split_filename_tokens(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens plus camelCase & letter/digit sub-tokens."""
    # Insert boundary before camelCase capitals (e.g. 'OpenHat01' -> 'Open Hat01')
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    lowered = spaced.lower()
    tokens = set(re.findall(r"[a-z0-9#]+", lowered))
    # Also split alpha/digit junctions so 'Hat01' -> {'hat01', 'hat', '01'} and '808CH' -> {'808ch', '808', 'ch'}.
    for tok in list(tokens):
        for part in re.findall(r"[a-z]+|[0-9]+", tok):
            if part:
                tokens.add(part)
    # Preserve hyphenated / underscored multi-word descriptors like 'hi-hat', 'hi_hat', 'sub_bass'.
    for compound in re.findall(r"[a-z0-9]+[-_][a-z0-9]+", lowered):
        tokens.add(compound)
    return tokens


def _match_category_rules(text: str, token_set: set[str]) -> str | None:
    lowered = text.lower()
    for cat, words in _CATEGORY_RULES:
        for w in words:
            if w in token_set:
                return cat
            if len(w) >= 4 and w in lowered:
                return cat
    return None

_BPM_RE = re.compile(r"(?:^|[_\-\s(\[])(?P<bpm>\d{2,3})(?:\s*bpm|bpm)(?:$|[_\-\s)\].])", re.IGNORECASE)
_BPM_LOOSE_RE = re.compile(r"(?:^|[_\-\s])(?P<bpm>(?:7\d|8\d|9\d|1\d\d|200))(?:$|[_\-\s.])")
_KEY_RE = re.compile(
    r"(?:^|[_\-\s(\[])(?P<note>[A-G](?:#|b)?)(?P<qual>maj|min|m|minor|major)?(?P<oct>[0-6])?(?:$|[_\-\s)\].])",
    re.IGNORECASE,
)


def normalize_note(note: str) -> str | None:
    """Normalize a musical note / key root (e.g. 'F#m', 'Gb', 'c# minor') to canonical pitch class ('F#')."""
    text = note.strip()
    if not text:
        return None
    m = re.match(r"^([A-Ga-g])([#b]?)", text)
    if not m:
        return None
    raw = (m.group(1) + m.group(2)).upper()
    canon = _ENHARMONIC.get(raw, raw)
    return canon if canon in _NOTE_NAMES else None


_ACRONYM_SKIP = frozenset({"FM", "AM", "GM", "DB", "FX", "EQ", "BPM", "DM", "EM", "CM"})


def _parse_filename_hints(path: Path) -> dict[str, Any]:
    stem = path.stem
    parent = path.parent.name
    stem_tokens = _split_filename_tokens(stem)
    parent_tokens = _split_filename_tokens(parent)

    # Filename stem takes strict precedence over parent folder, and explicit percussion
    # types (hat/ch/oh/crash/ride/cymbal, snare, clap, kick, perc) take precedence over '808'.
    category = _match_category_rules(stem, stem_tokens)
    if category is None:
        category = _match_category_rules(parent, parent_tokens)

    has_808_token = bool(stem_tokens & {"808", "808s"})

    bpm: float | None = None
    m_bpm = _BPM_RE.search(stem)
    if m_bpm:
        val = int(m_bpm.group("bpm"))
        if 55 <= val <= 220:
            bpm = float(val)
    elif category == "loop":
        m_loose = _BPM_LOOSE_RE.search(stem)
        if m_loose:
            val = int(m_loose.group("bpm"))
            if 65 <= val <= 200:
                bpm = float(val)

    root_note: str | None = None
    key_scale: str | None = None
    for m_key in _KEY_RE.finditer(stem):
        raw_note = m_key.group("note")
        qual_raw = m_key.group("qual") or ""
        qual = qual_raw.lower()
        oct_s = m_key.group("oct")
        whole = (raw_note + qual_raw).upper()
        # Avoid matching common all-caps audio acronyms like FM_Bass, AM_Loop, GM_Snare, DB_Kick.
        if whole in _ACRONYM_SKIP and (raw_note + qual_raw).isupper() and not oct_s:
            continue
        # Require either sharp/flat, scale quality, octave, or standalone uppercase letter to avoid matching words like "a".
        if not (len(raw_note) == 2 or qual or oct_s or (raw_note.isupper() and len(stem) <= 24)):
            continue
        norm = normalize_note(raw_note)
        if norm:
            root_note = norm
            if qual in ("m", "min", "minor"):
                key_scale = "minor"
            elif qual in ("maj", "major"):
                key_scale = "major"
            break

    return {
        "category": category,
        "has_808_token": has_808_token,
        "bpm": bpm,
        "root_note": root_note,
        "key_scale": key_scale,
    }


_MAX_WAV_BYTES = 128 * 1024 * 1024


def _read_wav_mono_stdlib(path: Path, max_seconds: float = 12.0) -> tuple[list[float], int, int, int, float]:
    """Decode PCM WAV (8/16/24/32-bit) or IEEE float32/extensible WAV using pure stdlib.

    Returns `(samples, orig_sr, analysis_sr, channels, duration_sec)`.
    """
    if path.stat().st_size > _MAX_WAV_BYTES:
        raise ValueError("WAV file exceeds 128 MiB indexing limit")
    with path.open("rb") as fh:
        header = fh.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError("Not a RIFF WAVE file")

    try:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            total_frames = wf.getnframes()
            duration = total_frames / sr if sr > 0 else 0.0
            read_frames = min(total_frames, int(sr * max_seconds))
            raw = wf.readframes(read_frames)
    except wave.Error:
        # Handle IEEE float32 / WAVE_FORMAT_EXTENSIBLE WAV, which stdlib `wave` rejects.
        return _read_float32_wav_stdlib(path, max_seconds=max_seconds)

    if sr < 4000 or ch < 1 or not raw:
        return [], sr, sr, ch, duration

    frame_bytes = ch * sw
    frame_count = len(raw) // frame_bytes
    # Keep analysis_sr >= 8000 Hz so pitch and high-band Goertzel stay accurate on long files.
    max_stride = max(1, sr // 8000)
    stride = min(max_stride, max(1, sr // 22050))
    samples: list[float] = []

    if sw == 2:
        for i in range(0, frame_count, stride):
            off = i * frame_bytes
            acc = 0.0
            for c in range(ch):
                acc += struct.unpack_from("<h", raw, off + c * 2)[0] / 32768.0
            samples.append(acc / ch)
    elif sw == 1:
        for i in range(0, frame_count, stride):
            off = i * frame_bytes
            acc = sum((raw[off + c] - 128) / 128.0 for c in range(ch))
            samples.append(acc / ch)
    elif sw == 3:
        for i in range(0, frame_count, stride):
            off = i * frame_bytes
            acc = 0.0
            for c in range(ch):
                b0, b1, b2 = raw[off + c * 3 : off + c * 3 + 3]
                val = b0 | (b1 << 8) | (b2 << 16)
                if val & 0x800000:
                    val -= 0x1000000
                acc += val / 8388608.0
            samples.append(acc / ch)
    elif sw == 4:
        for i in range(0, frame_count, stride):
            off = i * frame_bytes
            acc = 0.0
            for c in range(ch):
                acc += struct.unpack_from("<i", raw, off + c * 4)[0] / 2147483648.0
            samples.append(acc / ch)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")

    return samples, sr, max(1, sr // stride), ch, duration


def _read_float32_wav_stdlib(path: Path, max_seconds: float = 12.0) -> tuple[list[float], int, int, int, float]:
    if path.stat().st_size > _MAX_WAV_BYTES:
        raise ValueError("WAV file exceeds 128 MiB indexing limit")
    data = path.read_bytes()
    pos = 12
    fmt_tag = ch = sr = bits = 0
    sub_tag = 0
    audio_bytes = b""
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        csize = struct.unpack_from("<I", data, pos + 4)[0]
        pos += 8
        chunk = data[pos : pos + csize]
        pos += csize + (csize & 1)
        if cid == b"fmt " and len(chunk) >= 16:
            fmt_tag, ch, sr, _br, _ba, bits = struct.unpack_from("<HHIIHH", chunk, 0)
            if fmt_tag == 0xFFFE and len(chunk) >= 40:
                sub_tag = struct.unpack_from("<H", chunk, 24)[0]
        elif cid == b"data":
            audio_bytes = chunk
            break
    eff_tag = sub_tag if fmt_tag == 0xFFFE else fmt_tag
    if eff_tag not in (1, 3) or ch < 1 or sr < 4000:
        raise ValueError(f"Unsupported WAV format tag={fmt_tag}, bits={bits}")
    sw = bits // 8
    if eff_tag == 3 and bits != 32:
        raise ValueError(f"Unsupported float WAV bit depth: {bits}")
    if eff_tag == 1 and sw not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported PCM WAV bit depth: {bits}")

    frame_bytes = ch * sw
    total_frames = len(audio_bytes) // frame_bytes
    duration = total_frames / sr
    read_frames = min(total_frames, int(sr * max_seconds))
    max_stride = max(1, sr // 8000)
    stride = min(max_stride, max(1, sr // 22050))
    samples: list[float] = []
    for i in range(0, read_frames, stride):
        off = i * frame_bytes
        acc = 0.0
        for c in range(ch):
            if eff_tag == 3:
                acc += struct.unpack_from("<f", audio_bytes, off + c * 4)[0]
            elif sw == 2:
                acc += struct.unpack_from("<h", audio_bytes, off + c * 2)[0] / 32768.0
            elif sw == 3:
                b0, b1, b2 = audio_bytes[off + c * 3 : off + c * 3 + 3]
                val = b0 | (b1 << 8) | (b2 << 16)
                if val & 0x800000:
                    val -= 0x1000000
                acc += val / 8388608.0
            elif sw == 4:
                acc += struct.unpack_from("<i", audio_bytes, off + c * 4)[0] / 2147483648.0
            else:
                acc += (audio_bytes[off + c] - 128) / 128.0
        samples.append(acc / ch)
    return samples, sr, max(1, sr // stride), ch, duration


_OGG_WAV_TAGS = frozenset({0x674F, 0x6750, 0x6751, 0x676F, 0x6770, 0x6771})


def _extract_embedded_ogg(path: Path) -> bytes | None:
    """Extract the exact Ogg Vorbis `data` chunk from FL Studio's Ogg-in-WAV (0x674F/0x6750) container."""
    try:
        if path.stat().st_size > _MAX_WAV_BYTES:
            return None
        with path.open("rb") as fh:
            head = fh.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            fmt_tag = None
            while True:
                chdr = fh.read(8)
                if len(chdr) < 8:
                    break
                cid = chdr[:4]
                csize = struct.unpack_from("<I", chdr, 4)[0]
                if cid == b"fmt ":
                    body = fh.read(min(csize, 64))
                    if len(body) >= 2:
                        fmt_tag = struct.unpack_from("<H", body, 0)[0]
                    rem = csize - len(body) + (csize & 1)
                    if rem > 0:
                        fh.seek(rem, os.SEEK_CUR)
                elif cid == b"data":
                    if fmt_tag not in _OGG_WAV_TAGS:
                        return None
                    payload = fh.read(csize)
                    ogg_pos = payload.find(b"OggS")
                    if ogg_pos < 0:
                        return None
                    return payload[ogg_pos:]
                else:
                    fh.seek(csize + (csize & 1), os.SEEK_CUR)
    except OSError:
        return None
    return None


def _load_audio_mono(path: Path, max_seconds: float = 12.0) -> tuple[Any, int, int, int, float, bool]:
    """Return `(samples, orig_sr, analysis_sr, channels, duration_sec, is_numpy)`."""
    # Prefer fast numpy + soundfile when installed (handles WAV/FLAC/OGG/MP3 + FL Ogg-in-WAV).
    have_soundfile = False
    try:
        import numpy as np
        import soundfile as sf
        have_soundfile = True

        with sf.SoundFile(str(path)) as fh:
            sr = fh.samplerate
            ch = fh.channels
            duration = fh.frames / sr if sr > 0 else 0.0
            n_read = min(fh.frames, int(sr * max_seconds))
            arr = fh.read(n_read, dtype="float32", always_2d=True)
        mono = arr.mean(axis=1, dtype=np.float64) if arr.size else np.empty(0, dtype=np.float64)
        return mono, sr, sr, ch, duration, True
    except Exception:
        pass

    # FL Studio factory Packs store ~94% of `.wav` samples as Ogg-Vorbis-in-WAV (0x674F / 0x6750).
    if path.suffix.lower() == ".wav":
        ogg_bytes = _extract_embedded_ogg(path)
        if ogg_bytes is not None:
            if have_soundfile:
                import numpy as np
                import soundfile as sf

                with sf.SoundFile(io.BytesIO(ogg_bytes)) as fh:
                    sr = fh.samplerate
                    ch = fh.channels
                    duration = fh.frames / sr if sr > 0 else 0.0
                    n_read = min(fh.frames, int(sr * max_seconds))
                    arr = fh.read(n_read, dtype="float32", always_2d=True)
                mono = arr.mean(axis=1, dtype=np.float64) if arr.size else np.empty(0, dtype=np.float64)
                return mono, sr, sr, ch, duration, True
            raise RuntimeError(
                "FL Studio Ogg-compressed WAV (0x674F/0x6750) requires optional `[audio]` dependencies "
                "(`soundfile`/`numpy`). Install with: pip install \"flmcp-studio[audio]\""
            )
        samples, orig_sr, analysis_sr, ch, duration = _read_wav_mono_stdlib(path, max_seconds=max_seconds)
        return samples, orig_sr, analysis_sr, ch, duration, False

    raise RuntimeError(
        f"Reading {path.suffix} requires optional `[audio]` dependencies (`soundfile`/`numpy`). "
        "PCM WAV files work without extra packages."
    )


def _goertzel_power(samples: list[float], sr: int, freq_hz: float) -> float:
    """Single-frequency Goertzel power estimate in pure Python."""
    if freq_hz >= sr * 0.48 or not samples:
        return 0.0
    n = len(samples)
    w = 2.0 * math.pi * freq_hz / sr
    coeff = 2.0 * math.cos(w)
    s0 = s1 = s2 = 0.0
    for x in samples:
        s0 = x + coeff * s1 - s2
        s2 = s1
        s1 = s0
    power = s1 * s1 + s2 * s2 - coeff * s1 * s2
    return max(0.0, power) / (n * n)


def _fft_sub_fundamental_peak(
    seg: list[float],
    sr: int,
    fmin: float,
    fmax: float,
) -> tuple[float | None, float, float]:
    """Compute `(peak_hz, spectral_centroid_hz, peak_concentration)` for low-register sub cross-check."""
    n = len(seg)
    if n < 128 or sr < 4000:
        return None, 9999.0, 0.0
    try:
        import numpy as np

        arr = np.asarray(seg, dtype=np.float64)
        arr = np.where(np.abs(arr) < 1e-30, 0.0, arr)
        win = np.hanning(n)
        n_fft = max(8192, 1 << (n + 1).bit_length())
        spec = np.fft.rfft(arr * win, n=n_fft)
        pwr = spec.real * spec.real + spec.imag * spec.imag
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
        total_p = float(np.sum(pwr))
        if total_p <= 1e-20:
            return None, 9999.0, 0.0
        centroid = float(np.sum(freqs * pwr) / total_p)
        if centroid >= 120.0:
            return None, centroid, 0.0

        sub_hi = min(160.0, fmax)
        mask = (freqs >= max(20.0, fmin)) & (freqs <= sub_hi)
        idx_band = np.flatnonzero(mask)
        if idx_band.size < 3:
            return None, centroid, 0.0
        band_p = pwr[idx_band]
        max_p = float(np.max(band_p))
        if max_p <= 1e-20:
            return None, centroid, 0.0

        # Pick the lowest strong local spectral peak (>= 45% of max) to avoid locking onto the 2nd harmonic.
        peak_k = int(idx_band[int(np.argmax(band_p))])
        for k in idx_band:
            ki = int(k)
            if 0 < ki < len(pwr) - 1 and float(pwr[ki]) >= 0.45 * max_p:
                if float(pwr[ki]) >= float(pwr[ki - 1]) and float(pwr[ki]) >= float(pwr[ki + 1]):
                    peak_k = ki
                    break

        # Parabolic log-magnitude interpolation for sub-0.1 Hz fundamental precision.
        df = float(sr) / float(n_fft)
        if 0 < peak_k < len(pwr) - 1:
            y0 = 0.5 * math.log(max(float(pwr[peak_k - 1]), 1e-30))
            y1 = 0.5 * math.log(max(float(pwr[peak_k]), 1e-30))
            y2 = 0.5 * math.log(max(float(pwr[peak_k + 1]), 1e-30))
            denom = y0 - 2.0 * y1 + y2
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom)) if abs(denom) > 1e-12 else 0.0
            peak_hz = (peak_k + delta) * df
        else:
            peak_hz = peak_k * df

        lo_n = max(0, peak_k - 4)
        hi_n = min(len(pwr), peak_k + 5)
        conc = float(np.sum(pwr[lo_n:hi_n])) / total_p
        return peak_hz, centroid, conc
    except ImportError:
        # Pure-stdlib Goertzel sweep for sub-bass fundamentals (30..160 Hz in 0.5 Hz steps).
        probe_freqs = [f for f in (40.0, 70.0, 110.0, 220.0, 440.0, 880.0, 2000.0) if f < sr * 0.48]
        p_num = 0.0
        p_den = 0.0
        for pf in probe_freqs:
            gp = _goertzel_power(seg, sr, pf)
            p_num += pf * gp
            p_den += gp
        centroid = p_num / p_den if p_den > 1e-18 else 9999.0
        if centroid >= 120.0:
            return None, centroid, 0.0
        best_f = None
        best_gp = 0.0
        total_gp = 0.0
        f_cur = max(28.0, fmin)
        f_lim = min(160.0, fmax, sr * 0.48)
        while f_cur <= f_lim:
            gp = _goertzel_power(seg, sr, f_cur)
            total_gp += gp
            if gp > best_gp:
                best_gp = gp
                best_f = f_cur
            f_cur += 0.5
        if best_f is None or best_gp <= 1e-18:
            return None, centroid, 0.0
        conc = min(1.0, (best_gp * 4.0) / max(total_gp, 1e-18))
        return best_f, centroid, conc


def _estimate_pitch_autocorr(samples: list[float], sr: int, fmin: float = 30.0, fmax: float = 500.0) -> tuple[float | None, float]:
    """Estimate fundamental pitch (Hz) and periodicity confidence (0..1) via post-transient autocorrelation + sub FFT check."""
    if len(samples) < 256 or sr < 4000:
        return None, 0.0

    # Shift analysis window past the initial 50 ms attack/pitch-drop transient using a 200 ms sustained window,
    # falling back gracefully on very short samples so sub 808 bodies are measured cleanly.
    win = min(len(samples), max(512, int(sr * 0.20)))
    peak_i = max(range(len(samples)), key=lambda i: abs(samples[i]))
    peak_amp = abs(samples[peak_i])
    post_start = peak_i + int(0.05 * sr)
    min_post_len = max(256, int(sr * 0.08))

    seg: list[float] | None = None
    if post_start + min_post_len <= len(samples):
        cand = samples[post_start : min(len(samples), post_start + win)]
        cand_rms = math.sqrt(sum(x * x for x in cand) / len(cand))
        if peak_amp > 0.0 and cand_rms >= 0.04 * peak_amp:
            seg = cand
    if seg is None:
        start = max(0, min(len(samples) - win, peak_i))
        seg = samples[start : start + win]

    mean = sum(seg) / len(seg)
    seg = [x - mean for x in seg]
    energy = sum(x * x for x in seg)
    if energy <= 1e-10:
        return None, 0.0

    min_lag = max(2, int(sr / fmax))
    max_lag = min(len(seg) // 2, int(sr / fmin))
    if max_lag <= min_lag:
        return None, 0.0

    # Compute normalized autocorrelation (vectorized FFT when numpy is present, pure Python fallback otherwise).
    corrs: list[float] = [0.0] * (max_lag + 1)
    n = len(seg)
    try:
        import numpy as np

        x = np.asarray(seg, dtype=np.float64)
        x = np.where(np.abs(x) < 1e-30, 0.0, x)
        n_fft = 1 << (2 * n - 1).bit_length()
        xf = np.fft.rfft(x, n=n_fft)
        ac = np.fft.irfft(xf * np.conj(xf), n=n_fft)[: max_lag + 1]
        sq = x * x
        csq = np.concatenate(([0.0], np.cumsum(sq)))
        lags = np.arange(min_lag, max_lag + 1)
        den1 = csq[n - lags]
        den2 = csq[n] - csq[lags]
        denom = np.sqrt(np.maximum(0.0, den1 * den2))
        vals = np.where(denom > 1e-12, ac[lags] / np.maximum(denom, 1e-12), 0.0)
        for lag_i, v in zip(lags.tolist(), vals.tolist()):
            corrs[lag_i] = float(v)
    except ImportError:
        for lag in range(min_lag, max_lag + 1):
            num = 0.0
            den1 = 0.0
            den2 = 0.0
            limit = n - lag
            for j in range(limit):
                a = seg[j]
                b = seg[j + lag]
                num += a * b
                den1 += a * a
                den2 += b * b
            denom_f = math.sqrt(den1 * den2)
            corrs[lag] = num / denom_f if denom_f > 1e-12 else 0.0

    best_corr = max(corrs[min_lag : max_lag + 1], default=0.0)
    best_lag = 0
    if best_corr >= 0.55:
        # Prefer the first strong local peak (>= 93% of global max) so low subs never jump down an octave.
        peak_thresh = max(0.55, 0.93 * best_corr)
        for lag in range(min_lag, max_lag + 1):
            c_val = corrs[lag]
            if c_val < peak_thresh:
                continue
            prev_ok = (lag == min_lag) or (c_val >= corrs[lag - 1])
            next_ok = (lag == max_lag) or (c_val >= corrs[lag + 1])
            if prev_ok and next_ok:
                best_lag = lag
                best_corr = c_val
                break
        if best_lag == 0:
            best_lag = max(range(min_lag, max_lag + 1), key=lambda i: corrs[i])
            best_corr = corrs[best_lag]

    f_ac: float | None = None
    if best_lag > 0 and best_corr >= 0.55:
        refined_lag = float(best_lag)
        if min_lag < best_lag < max_lag:
            a, b, c = corrs[best_lag - 1], corrs[best_lag], corrs[best_lag + 1]
            denom_p = a - 2.0 * b + c
            if abs(denom_p) > 1e-12:
                shift = max(-0.5, min(0.5, 0.5 * (a - c) / denom_p))
                refined_lag = best_lag + shift
        f_ac = sr / max(1e-6, refined_lag)

    # FFT fundamental peak cross-check for low-centroid sub samples (< 120 Hz).
    f_fft, seg_centroid, fft_conc = _fft_sub_fundamental_peak(seg, sr, fmin, fmax)
    if seg_centroid < 120.0 and f_fft is not None and fft_conc >= 0.25:
        eff_conf = max(best_corr, min(0.99, 0.65 + 0.34 * fft_conc))
        if f_ac is None or abs(12.0 * math.log2(max(f_ac, 1e-6) / max(f_fft, 1e-6))) > 0.35:
            return f_fft, round(eff_conf, 3)
        return f_fft, round(eff_conf, 3)

    if f_ac is None:
        return None, round(best_corr, 3)
    return f_ac, round(best_corr, 3)


def _freq_to_note(freq_hz: float) -> tuple[str, int]:
    midi = int(round(69.0 + 12.0 * math.log2(freq_hz / 440.0)))
    midi = max(0, min(127, midi))
    return _NOTE_NAMES[midi % 12], midi


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + max(0.0, hz) / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_edges_hz(n_bands: int, fmin: float, fmax: float) -> list[float]:
    m_lo = _hz_to_mel(fmin)
    m_hi = _hz_to_mel(max(fmin + 10.0, fmax))
    return [_mel_to_hz(m_lo + (m_hi - m_lo) * i / (n_bands + 1)) for i in range(n_bands + 2)]


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0] * len(vec)
    return [round(v / norm, 5) for v in vec]


def _build_feature_vec_v2(
    *,
    mel_12: list[float],
    delta_6: list[float],
    env_6: list[float],
    sub_ratio: float,
    low_mid_ratio: float,
    mid_ratio: float,
    high_ratio: float,
    centroid_hz: float,
    rolloff_hz: float,
    flatness: float,
    zcr: float,
    tonality: float,
    crest_db: float,
    attack_ms: float,
    decay_ms: float,
    duration: float,
) -> list[float]:
    """Assemble and L2-normalize the 40-D multi-scale timbral fingerprint."""
    low_to_high_slope = max(
        0.0,
        min(1.0, 0.5 + 0.5 * ((sub_ratio + low_mid_ratio) - (mid_ratio + high_ratio))),
    )
    noise_ratio = max(0.0, min(1.0, flatness * (1.0 - 0.55 * tonality)))
    band_sum = max(0.05, sub_ratio + low_mid_ratio + mid_ratio + high_ratio)
    sub_dominance = max(0.0, min(1.0, (sub_ratio / band_sum) * (1.0 if duration >= 0.4 else 0.65)))
    scalars_12 = [
        min(1.0, math.log1p(max(0.0, centroid_hz)) / math.log1p(12000.0)),
        min(1.0, math.log1p(max(0.0, rolloff_hz)) / math.log1p(12000.0)),
        max(0.0, min(1.0, flatness)),
        max(0.0, min(1.0, zcr * 2.5)),
        max(0.0, min(1.0, tonality)),
        max(0.0, min(1.0, crest_db / 24.0)),
        min(1.0, math.log1p(max(0.0, attack_ms)) / math.log1p(500.0)),
        min(1.0, math.log1p(max(0.0, decay_ms)) / math.log1p(2500.0)),
        min(1.0, math.log1p(max(0.0, duration)) / math.log1p(10.0)),
        low_to_high_slope,
        noise_ratio,
        sub_dominance,
    ]
    raw_40 = (
        list(mel_12[:12])
        + list(delta_6[:6])
        + list(env_6[:6])
        + [
            max(0.0, min(1.0, sub_ratio)),
            max(0.0, min(1.0, low_mid_ratio)),
            max(0.0, min(1.0, mid_ratio)),
            max(0.0, min(1.0, high_ratio)),
        ]
        + scalars_12
    )
    assert len(raw_40) == FEATURE_VEC_V2_DIM
    return _l2_normalize(raw_40)


def _compute_extra_features_np(
    samples: Any,
    sr: int,
    peak_idx: int,
    peak: float,
    freqs: Any,
    pwr: Any,
    total_p: float,
) -> tuple[float, float, float, float, list[float], list[float], list[float]]:
    """Compute rolloff, active-band flatness, normalized ZCR, decay_ms, mel12, delta6, env6 with numpy."""
    import numpy as np

    n = int(len(samples))
    # 1. Spectral rolloff (85% cumulative energy)
    cum = np.cumsum(pwr)
    if cum.size == 0 or float(cum[-1]) <= 1e-16:
        rolloff_hz = 0.0
    else:
        roll_idx = int(np.searchsorted(cum, 0.85 * float(cum[-1])))
        roll_idx = min(max(0, roll_idx), len(freqs) - 1)
        rolloff_hz = float(freqs[roll_idx])

    # 2. Active-band spectral flatness (between 5% and 95% cumulative spectral energy)
    lo_idx = int(np.searchsorted(cum, 0.05 * total_p))
    hi_idx = int(np.searchsorted(cum, 0.95 * total_p))
    if hi_idx - lo_idx < 8:
        mid_i = (lo_idx + hi_idx) // 2
        lo_idx = max(1, mid_i - 4)
        hi_idx = min(len(pwr), lo_idx + 8)
    active_p = np.maximum(pwr[max(1, lo_idx) : max(2, hi_idx)], 1e-18)
    arith = float(np.mean(active_p))
    geo = float(math.exp(float(np.mean(np.log(active_p))))) if arith > 1e-18 else 0.0
    flatness = max(0.0, min(1.0, geo / arith)) if arith > 1e-18 else 0.0

    # 3. Sample-rate-normalized Zero-Crossing Rate over active frames (>= 10% peak)
    abs_s = np.abs(samples)
    active_mask = abs_s >= (0.10 * peak) if peak > 1e-9 else np.ones(n, dtype=bool)
    active_idx = np.flatnonzero(active_mask)
    if active_idx.size >= 4:
        a0, a1 = int(active_idx[0]), int(active_idx[-1]) + 1
        seg_z = samples[a0:a1]
    else:
        seg_z = samples
    if len(seg_z) >= 2:
        crossings = int(np.sum((seg_z[:-1] >= 0.0) != (seg_z[1:] >= 0.0)))
        zcr_per_sec = crossings * (sr / max(1.0, float(len(seg_z) - 1)))
        zcr = max(0.0, min(1.0, zcr_per_sec / 44100.0))
    else:
        zcr = 0.0

    # 4. Decay time (-20 dB RMS drop after peak_idx)
    win_ms = max(1, int(round(sr * 0.010)))  # 10 ms RMS blocks
    tail = samples[peak_idx:]
    n_blocks = max(1, len(tail) // win_ms)
    if n_blocks >= 2:
        trimmed = tail[: n_blocks * win_ms].reshape(n_blocks, win_ms)
        block_rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-18)
        pk_rms = float(np.max(block_rms))
        thresh = pk_rms * 0.10  # -20 dB
        below = np.flatnonzero(block_rms <= thresh)
        if below.size > 0:
            decay_ms = float(below[0]) * (win_ms * 1000.0 / sr)
        else:
            decay_ms = len(tail) * 1000.0 / sr
    else:
        decay_ms = len(tail) * 1000.0 / sr

    # 5. 12 log-mel band energies
    fmax = min(11000.0, sr * 0.48)
    edges = _mel_edges_hz(12, 30.0, fmax)
    mel_energies: list[float] = []
    for k in range(12):
        f_lo, f_mid, f_hi = edges[k], edges[k + 1], edges[k + 2]
        mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(mask):
            mel_energies.append(0.0)
            continue
        f_sub = freqs[mask]
        p_sub = pwr[mask]
        w_up = np.clip((f_sub - f_lo) / max(1e-6, f_mid - f_lo), 0.0, 1.0)
        w_dn = np.clip((f_hi - f_sub) / max(1e-6, f_hi - f_mid), 0.0, 1.0)
        w = np.minimum(w_up, w_dn)
        mel_energies.append(float(np.sum(p_sub * w)))
    mel_sum = sum(mel_energies) + 1e-18
    log_denom = math.log1p(40.0)
    mel_raw = [math.log1p(40.0 * e / mel_sum) / log_denom for e in mel_energies]
    # Mild auditory-band smoothing keeps same-timbre instruments at different pitches aligned.
    mel_12 = [
        0.18 * mel_raw[max(0, i - 1)] + 0.64 * mel_raw[i] + 0.18 * mel_raw[min(11, i + 1)]
        for i in range(12)
    ]

    # 6. 6 early-vs-late spectral contrast deltas (zero-centered so stationary sounds don't share a DC bias)
    split_pt = min(max(64, int(round(sr * 0.060))), max(64, n // 3))
    coarse_edges = _mel_edges_hz(6, 30.0, fmax)

    def _coarse6(chunk: Any) -> list[float]:
        if len(chunk) < 32:
            return [0.0] * 6
        c_len = min(4096, 1 << (len(chunk) - 1).bit_length())
        sub = chunk[:c_len]
        if len(sub) < c_len:
            sub = np.pad(sub, (0, c_len - len(sub)))
        cp = np.abs(np.fft.rfft(sub * np.hanning(c_len))) ** 2
        cf = np.fft.rfftfreq(c_len, d=1.0 / sr)
        ctot = float(cp.sum()) + 1e-18
        vals = []
        for idx_b in range(6):
            m = (cf >= coarse_edges[idx_b]) & (cf < coarse_edges[idx_b + 2])
            vals.append(float(cp[m].sum()) / ctot)
        return vals

    if n >= 192 and split_pt < n - 32:
        early6 = _coarse6(samples[:split_pt])
        late6 = _coarse6(samples[split_pt : min(n, split_pt + 8192)])
        delta_6 = [0.6 * math.tanh(2.5 * (l_v - e_v)) for e_v, l_v in zip(early6, late6)]
    else:
        delta_6 = [0.0] * 6

    # 7. 6-segment normalized RMS temporal envelope profile
    seg_rms: list[float] = []
    for i in range(6):
        s0 = (i * n) // 6
        s1 = max(s0 + 1, ((i + 1) * n) // 6)
        seg_rms.append(math.sqrt(float(np.mean(samples[s0:s1] ** 2)) + 1e-18))
    max_seg = max(seg_rms) + 1e-18
    env_6 = [v / max_seg for v in seg_rms]

    return rolloff_hz, flatness, zcr, decay_ms, mel_12, delta_6, env_6


def _compute_extra_features_stdlib(
    samples: list[float],
    sr: int,
    peak_idx: int,
    peak: float,
    probe: list[float],
) -> tuple[float, float, float, float, list[float], list[float], list[float]]:
    """Pure-stdlib equivalent of rolloff, flatness, ZCR, decay_ms, mel12, delta6, env6."""
    n = len(samples)
    fmax = min(11000.0, sr * 0.48)
    edges = _mel_edges_hz(12, 30.0, fmax)
    centers = edges[1:-1]
    powers = [_goertzel_power(probe, sr, f) for f in centers]
    raw_p_sum = sum(powers)
    p_sum = raw_p_sum + 1e-18

    # 1. Rolloff (85% cumulative energy across mel probe frequencies)
    if raw_p_sum <= 1e-16:
        rolloff_hz = 0.0
    else:
        acc = 0.0
        rolloff_hz = centers[-1]
        for f, p in zip(centers, powers):
            acc += p
            if acc >= 0.85 * raw_p_sum:
                rolloff_hz = f
                break

    # 2. Active-band flatness across mel probe bins carrying energy
    active_p = [max(p, 1e-18) for p in powers if p >= 0.01 * max(powers)] or [1e-18]
    arith = sum(active_p) / len(active_p)
    geo = math.exp(sum(math.log(p) for p in active_p) / len(active_p))
    flatness = max(0.0, min(1.0, geo / arith)) if arith > 1e-18 else 0.0

    # 3. Sample-rate-normalized ZCR over active region
    thresh_z = 0.10 * peak if peak > 1e-9 else 0.0
    a0 = 0
    a1 = n
    for i, x in enumerate(samples):
        if abs(x) >= thresh_z:
            a0 = i
            break
    for i in range(n - 1, a0, -1):
        if abs(samples[i]) >= thresh_z:
            a1 = i + 1
            break
    seg_len = max(2, a1 - a0)
    crossings = 0
    for i in range(a0, a1 - 1):
        if (samples[i] >= 0.0) != (samples[i + 1] >= 0.0):
            crossings += 1
    zcr = max(0.0, min(1.0, (crossings * (sr / max(1.0, float(seg_len - 1)))) / 44100.0))

    # 4. Decay time (-20 dB RMS drop after peak_idx)
    win_ms = max(1, int(round(sr * 0.010)))
    tail = samples[peak_idx:]
    n_blocks = max(1, len(tail) // win_ms)
    if n_blocks >= 2:
        b_rms = [
            math.sqrt(sum(x * x for x in tail[b * win_ms : (b + 1) * win_ms]) / win_ms + 1e-18)
            for b in range(n_blocks)
        ]
        thresh_d = max(b_rms) * 0.10
        decay_ms = len(tail) * 1000.0 / sr
        for b_i, rv in enumerate(b_rms):
            if rv <= thresh_d:
                decay_ms = b_i * (win_ms * 1000.0 / sr)
                break
    else:
        decay_ms = len(tail) * 1000.0 / sr

    # 5. 12 log-mel band energies
    log_denom = math.log1p(40.0)
    mel_raw = [math.log1p(40.0 * p / p_sum) / log_denom for p in powers]
    mel_12 = [
        0.18 * mel_raw[max(0, i - 1)] + 0.64 * mel_raw[i] + 0.18 * mel_raw[min(11, i + 1)]
        for i in range(12)
    ]

    # 6. 6 early-vs-late contrast deltas (zero-centered)
    coarse_centers = _mel_edges_hz(6, 30.0, fmax)[1:-1]
    split_pt = min(max(64, int(round(sr * 0.060))), max(64, n // 3))
    if n >= 192 and split_pt < n - 32:
        early_chunk = samples[: min(split_pt, 1024)]
        late_chunk = samples[split_pt : min(n, split_pt + 2048)]
        ep = [_goertzel_power(early_chunk, sr, f) for f in coarse_centers]
        lp = [_goertzel_power(late_chunk, sr, f) for f in coarse_centers]
        es, ls = sum(ep) + 1e-18, sum(lp) + 1e-18
        delta_6 = [0.6 * math.tanh(2.5 * (lv / ls - ev / es)) for ev, lv in zip(ep, lp)]
    else:
        delta_6 = [0.0] * 6

    # 7. 6-segment normalized RMS temporal envelope
    seg_rms: list[float] = []
    for i in range(6):
        s0 = (i * n) // 6
        s1 = max(s0 + 1, ((i + 1) * n) // 6)
        chunk = samples[s0:s1]
        seg_rms.append(math.sqrt(sum(x * x for x in chunk) / len(chunk) + 1e-18))
    max_seg = max(seg_rms) + 1e-18
    env_6 = [v / max_seg for v in seg_rms]

    return rolloff_hz, flatness, zcr, decay_ms, mel_12, delta_6, env_6


def _extract_features(path: Path) -> dict[str, Any]:
    """Compute acoustic + filename features (v1 + v2 40-D fingerprint) for a single audio file."""
    hints = _parse_filename_hints(path)
    samples, orig_sr, sr, ch, duration, is_np = _load_audio_mono(path)

    if is_np:
        import numpy as np

        samples = np.asarray(samples, dtype=np.float64)
        n = int(len(samples))
        if n == 0:
            raise ValueError("Audio file contains zero frames")
        if not np.isfinite(samples).all():
            raise ValueError("Audio contains non-finite (NaN/Inf) samples")
        abs_s = np.abs(samples)
        peak = float(abs_s.max())
        if peak > 0.0:
            scaled = samples / peak
            rms = float(peak * math.sqrt(float(np.mean(scaled * scaled))))
        else:
            rms = 0.0
        peak_idx = int(np.argmax(abs_s))
        attack_ms = round((peak_idx / sr) * 1000.0, 2) if sr > 0 else 0.0

        # Scale-invariant spectral/temporal analysis avoids overflow on extreme finite float values.
        if peak > 1e6:
            work_samples = samples / peak
            work_peak = 1.0
        else:
            work_samples = samples
            work_peak = peak

        # FFT spectral features on up to 65536 samples centered near peak energy.
        fft_len = min(65536, 1 << (n - 1).bit_length()) if n >= 256 else max(256, n)
        seg_start = max(0, min(n - fft_len, peak_idx - fft_len // 4)) if n > fft_len else 0
        seg = work_samples[seg_start : seg_start + fft_len]
        if len(seg) < fft_len:
            seg = np.pad(seg, (0, fft_len - len(seg)))
        win = np.hanning(len(seg))
        mag = np.abs(np.fft.rfft(seg * win))
        pwr = mag * mag
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        total_p = float(pwr.sum()) + 1e-18
        centroid_hz = float((freqs * pwr).sum() / total_p)
        sub_ratio = float(pwr[(freqs >= 20) & (freqs < 100)].sum() / total_p)
        low_mid_ratio = float(pwr[(freqs >= 100) & (freqs < 600)].sum() / total_p)
        mid_ratio = float(pwr[(freqs >= 600) & (freqs < 2500)].sum() / total_p)
        high_ratio = float(pwr[freqs >= 2500].sum() / total_p)

        rolloff_hz, flatness, zcr, decay_ms, mel_12, delta_6, env_6 = _compute_extra_features_np(
            work_samples, sr, peak_idx, work_peak, freqs, pwr, total_p,
        )

        # Autocorrelation + sub-FFT pitch on downsampled window with room past the 50 ms attack transient.
        step = max(1, sr // 8000)
        ds_sr = max(1, sr // step)
        ds_all = work_samples[::step]
        ds_peak = min(len(ds_all) - 1, peak_idx // step) if len(ds_all) else 0
        slice_len = max(3200, int(ds_sr * 0.40))
        w_start = max(0, min(max(0, len(ds_all) - slice_len), ds_peak - int(ds_sr * 0.02)))
        ds = ds_all[w_start : w_start + slice_len].tolist()
        f0_hz, tonality = _estimate_pitch_autocorr(ds, ds_sr, fmin=30.0, fmax=1000.0)
    else:
        n = len(samples)
        if n == 0:
            raise ValueError("Audio file contains zero frames")
        if not all(math.isfinite(x) for x in samples):
            raise ValueError("Audio contains non-finite (NaN/Inf) samples")
        peak = max(abs(x) for x in samples)
        rms = peak * math.sqrt(sum((x / peak) ** 2 for x in samples) / n) if peak > 0.0 else 0.0
        peak_idx = max(range(n), key=lambda i: abs(samples[i]))
        attack_ms = round((peak_idx / sr) * 1000.0, 2) if sr > 0 else 0.0

        work_samples_std = [x / peak for x in samples] if peak > 1e6 else samples
        work_peak_std = 1.0 if peak > 1e6 else peak

        # Probe representative frequencies across bands with Goertzel.
        probe_start = max(0, min(max(0, n - 4096), peak_idx - 512))
        probe = work_samples_std[probe_start : probe_start + min(n, 4096)]
        band_freqs = {
            "sub": (40.0, 65.0, 90.0),
            "low_mid": (150.0, 280.0, 450.0),
            "mid": (800.0, 1400.0, 2100.0),
            "high": (3500.0, 6500.0, 10000.0),
        }
        band_p: dict[str, float] = {}
        num_c = 0.0
        den_c = 0.0
        for bname, flist in band_freqs.items():
            bp = 0.0
            for f in flist:
                gp = _goertzel_power(probe, sr, f)
                bp += gp
                num_c += f * gp
                den_c += gp
            band_p[bname] = bp
        total_p = den_c + 1e-18
        centroid_hz = num_c / total_p
        sub_ratio = band_p["sub"] / total_p
        low_mid_ratio = band_p["low_mid"] / total_p
        mid_ratio = band_p["mid"] / total_p
        high_ratio = band_p["high"] / total_p

        rolloff_hz, flatness, zcr, decay_ms, mel_12, delta_6, env_6 = _compute_extra_features_stdlib(
            work_samples_std, sr, peak_idx, work_peak_std, probe,
        )

        step = max(1, sr // 8000)
        ds_sr = max(1, sr // step)
        ds_all = work_samples_std[::step]
        ds_peak = min(len(ds_all) - 1, peak_idx // step) if ds_all else 0
        slice_len = max(3200, int(ds_sr * 0.40))
        w_start = max(0, min(max(0, len(ds_all) - slice_len), ds_peak - int(ds_sr * 0.02)))
        ds = ds_all[w_start : w_start + slice_len]
        f0_hz, tonality = _estimate_pitch_autocorr(ds, ds_sr, fmin=30.0, fmax=1000.0)

    rms_dbfs = round(20.0 * math.log10(rms), 2) if rms > 1e-9 else -96.0
    peak_dbfs = round(20.0 * math.log10(peak), 2) if peak > 1e-9 else -96.0
    crest_db = round(max(0.0, peak_dbfs - rms_dbfs), 2)

    root_note = hints["root_note"]
    root_midi: int | None = None
    if root_note is not None:
        root_midi = _NOTE_NAMES.index(root_note) + 36  # default C2..B2 pitch class anchor
    elif f0_hz is not None and tonality >= 0.62:
        root_note, root_midi = _freq_to_note(f0_hz)

    # Infer category acoustically if filename/folder didn't give one.
    # For ambiguous "808 Kick" names, keep "kick" for punchy short hits and promote to "808"
    # only when sustained tonal sub-bass energy confirms a pitched 808 bass.
    category = hints["category"]
    if category == "kick" and hints.get("has_808_token"):
        if sub_ratio >= 0.45 and duration >= 0.45 and tonality >= 0.6:
            category = "808"
    if category is None:
        if duration >= 1.5 and attack_ms >= 100.0:
            category = "pad"
        elif duration >= 2.2:
            category = "loop"
        elif sub_ratio >= 0.45 and duration >= 0.45 and tonality >= 0.6:
            category = "808"
        elif sub_ratio + low_mid_ratio >= 0.65 and attack_ms < 45.0 and duration < 0.8:
            category = "kick"
        elif high_ratio >= 0.50 and duration < 0.6:
            category = "hat"
        elif (crest_db >= 10.0 or (mid_ratio >= 0.25 and flatness >= 0.15)) and duration < 0.7 and high_ratio < 0.55 and sub_ratio < 0.35:
            category = "snare"
        elif tonality >= 0.65:
            category = "synth"
        else:
            category = "perc"

    # Build unit-normalized legacy 8-D acoustic similarity vector (kept for v1 compat).
    raw_vec = [
        min(1.0, math.log1p(duration) / math.log1p(10.0)),
        min(1.0, math.log1p(max(0.0, centroid_hz)) / math.log1p(12000.0)),
        min(1.0, max(0.0, sub_ratio)),
        min(1.0, max(0.0, low_mid_ratio)),
        min(1.0, max(0.0, mid_ratio)),
        min(1.0, max(0.0, high_ratio)),
        min(1.0, crest_db / 24.0),
        min(1.0, tonality),
    ]
    vec = _l2_normalize(raw_vec)
    vec_v2 = _build_feature_vec_v2(
        mel_12=mel_12,
        delta_6=delta_6,
        env_6=env_6,
        sub_ratio=sub_ratio,
        low_mid_ratio=low_mid_ratio,
        mid_ratio=mid_ratio,
        high_ratio=high_ratio,
        centroid_hz=centroid_hz,
        rolloff_hz=rolloff_hz,
        flatness=flatness,
        zcr=zcr,
        tonality=tonality,
        crest_db=crest_db,
        attack_ms=attack_ms,
        decay_ms=decay_ms,
        duration=duration,
    )

    return {
        "path": str(path.resolve()),
        "filename": path.name,
        "folder": path.parent.name,
        "category": category,
        "duration_sec": round(duration, 3),
        "sample_rate": int(orig_sr),
        "channels": int(ch),
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "crest_db": crest_db,
        "centroid_hz": round(centroid_hz, 1),
        "rolloff_hz": round(rolloff_hz, 1),
        "flatness": round(flatness, 4),
        "zcr": round(zcr, 5),
        "decay_ms": round(decay_ms, 2),
        "sub_ratio": round(sub_ratio, 4),
        "low_mid_ratio": round(low_mid_ratio, 4),
        "mid_ratio": round(mid_ratio, 4),
        "high_ratio": round(high_ratio, 4),
        "attack_ms": attack_ms,
        "tonality": tonality,
        "root_note": root_note,
        "root_midi": root_midi,
        "key_scale": hints["key_scale"],
        "bpm": hints["bpm"],
        "feature_vec": vec,
        "feature_vec_v2": vec_v2,
    }


# ---------------------------------------------------------------------------
# Optional Tier B: Local CLAP Embeddings (strictly lazy-imported!)
# ---------------------------------------------------------------------------


def detect_clap_capabilities() -> dict[str, Any]:
    """Detect optional local CLAP embedding runtimes (`onnxruntime`, `transformers`+`torch`) without importing them."""
    has_onnx = importlib.util.find_spec("onnxruntime") is not None
    has_transformers = importlib.util.find_spec("transformers") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    if has_onnx:
        recommended = "onnx"
    elif has_transformers and has_torch:
        recommended = "transformers"
    else:
        recommended = "acoustic_40d"
    return {
        "onnxruntime_available": has_onnx,
        "transformers_available": has_transformers,
        "torch_available": has_torch,
        "recommended_backend": recommended,
        "default_model": _DEFAULT_CLAP_MODEL,
    }


def _encode_vec_blob(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))


def _decode_vec_blob(raw: Any) -> list[float]:
    if raw is None:
        return []
    if isinstance(raw, (bytes, bytearray, memoryview)):
        buf = bytes(raw)
        if len(buf) % 4 == 0 and len(buf) > 0:
            n = len(buf) // 4
            return [v if math.isfinite(v) else 0.0 for v in struct.unpack(f"<{n}f", buf)]
        return [float(x) if math.isfinite(float(x)) else 0.0 for x in json.loads(buf.decode("utf-8"))]
    if isinstance(raw, str):
        return [float(x) if math.isfinite(float(x)) else 0.0 for x in json.loads(raw)]
    return [float(x) if math.isfinite(float(x)) else 0.0 for x in raw]


class _TransformersClapProvider:
    """Lazy HuggingFace CLAP embedding provider (loaded only when explicitly requested and installed)."""

    def __init__(self, model_name: str = _DEFAULT_CLAP_MODEL) -> None:
        self.model_name = model_name
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import ClapModel, ClapProcessor

        self._processor = ClapProcessor.from_pretrained(self.model_name)
        self._model = ClapModel.from_pretrained(self.model_name)
        self._model.eval()

    def embed_audio(self, path: Path) -> list[float]:
        import numpy as np
        import torch

        self._ensure_loaded()
        samples, _orig_sr, sr, _ch, _dur, is_np = _load_audio_mono(path, max_seconds=10.0)
        arr = np.asarray(samples, dtype=np.float32) if not is_np else samples.astype(np.float32, copy=False)
        target_sr = 48000
        if sr != target_sr and arr.size > 1:
            n_out = max(1, int(round(arr.size * target_sr / sr)))
            arr = np.interp(
                np.linspace(0.0, arr.size - 1, n_out),
                np.arange(arr.size),
                arr,
            ).astype(np.float32)
        inputs = self._processor(audios=arr, sampling_rate=target_sr, return_tensors="pt")
        with torch.no_grad():
            feat = self._model.get_audio_features(**inputs)[0].cpu().numpy().tolist()
        return _l2_normalize([float(x) for x in feat])

    def embed_text(self, text: str) -> list[float]:
        import torch

        self._ensure_loaded()
        inputs = self._processor(text=[text], return_tensors="pt", padding=True)
        with torch.no_grad():
            feat = self._model.get_text_features(**inputs)[0].cpu().numpy().tolist()
        return _l2_normalize([float(x) for x in feat])


def _resolve_clap_provider(clap_backend: str = "auto", clap_provider: Any = None) -> tuple[Any, str]:
    """Resolve an optional CLAP provider or gracefully return `(None, 'acoustic_40d')`."""
    if clap_backend not in {"auto", "onnx", "transformers", "none"}:
        raise ValueError("clap_backend must be 'auto', 'onnx', 'transformers', or 'none'")
    if clap_provider is not None:
        return clap_provider, getattr(clap_provider, "backend_name", "custom")
    if clap_backend == "none":
        return None, "acoustic_40d"
    caps = detect_clap_capabilities()
    chosen = caps["recommended_backend"] if clap_backend == "auto" else clap_backend
    if chosen == "transformers" and caps["transformers_available"] and caps["torch_available"]:
        try:
            return _TransformersClapProvider(), "transformers"
        except Exception as exc:  # noqa: BLE001 - graceful fallback
            log.info("CLAP transformers backend unavailable (%s); falling back to 40-D acoustic search", exc)
    # ONNX CLAP requires local exported audio/text ONNX graphs via FLMCP_CLAP_ONNX_DIR or a custom provider.
    return None, "acoustic_40d"


_V2_SAMPLE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("feature_vec_v2", "TEXT"),
    ("rolloff_hz", "REAL"),
    ("flatness", "REAL"),
    ("zcr", "REAL"),
    ("decay_ms", "REAL"),
)

_VEC_BLOB_COLUMNS: tuple[tuple[str, str], ...] = (
    ("feature_vec_v2_blob", "BLOB"),
    ("feature_vec_blob", "BLOB"),
)


def _ensure_vec_blob_columns(conn: sqlite3.Connection) -> None:
    """Lazily add binary float32 BLOB vector columns via ALTER TABLE on upsert/read."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(samples)")}
    for col_name, col_type in _VEC_BLOB_COLUMNS:
        if col_name not in cols:
            try:
                conn.execute(f"ALTER TABLE samples ADD COLUMN {col_name} {col_type}")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise


def _batch_dot_float32_blobs(
    blobs: list[bytes | bytearray | memoryview],
    query_vec: list[float],
    dim: int,
) -> list[float]:
    """Compute batch dot products ``M @ q`` over packed little-endian float32 BLOBs.

    Validates exact byte length ``n * dim * 4`` and sanitizes non-finite (NaN/Inf)
    and subnormal float32 values so corrupted DB BLOBs never propagate NaN/Inf into
    scores or JSON output. Uses NumPy ``np.frombuffer(..., dtype="<f4")`` with
    ``np.errstate(all="ignore")`` (zero Apple Accelerate/BLAS warnings), falling back
    cleanly to pure-stdlib ``struct.unpack`` when NumPy is unavailable.
    """
    n = len(blobs)
    if n == 0:
        return []
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}")
    expected_blob_bytes = dim * 4
    expected_total_bytes = n * expected_blob_bytes
    if len(query_vec) != dim:
        raise ValueError(f"query_vec length {len(query_vec)} does not match dim {dim}")
    try:
        import numpy as np

        raw = b"".join(blobs)
        if len(raw) != expected_total_bytes:
            raise ValueError(
                f"Invalid float32 BLOB batch length: expected {expected_total_bytes} bytes "
                f"({n}x{dim}x4), got {len(raw)}"
            )
        mat = np.frombuffer(memoryview(raw), dtype="<f4").reshape(n, dim)
        if mat.dtype != np.float32:
            mat = mat.astype(np.float32)
        q = np.asarray(query_vec, dtype=np.float32)
        with np.errstate(all="ignore"):
            mat_clean = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
            mat_safe = np.where(np.abs(mat_clean) < np.float32(1e-30), np.float32(0.0), mat_clean)
            q_clean = np.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0)
            q_safe = np.where(np.abs(q_clean) < np.float32(1e-30), np.float32(0.0), q_clean)
            dots = mat_safe @ q_safe
            dots = np.nan_to_num(dots, nan=0.0, posinf=0.0, neginf=0.0)
        return dots.tolist()
    except ImportError:
        fmt = f"<{dim}f"
        unpack = struct.unpack
        isfinite = math.isfinite
        q_tup = tuple(float(x) if isfinite(float(x)) else 0.0 for x in query_vec)
        out: list[float] = []
        total_len = 0
        for b in blobs:
            blen = len(b)
            total_len += blen
            if blen != expected_blob_bytes:
                raise ValueError(
                    f"Invalid float32 BLOB length: expected {expected_blob_bytes} bytes, got {blen}"
                )
            vec = unpack(fmt, b)
            acc = 0.0
            for x, y in zip(q_tup, vec):
                if isfinite(y):
                    prod = x * y
                    if isfinite(prod):
                        acc += prod
            out.append(acc if isfinite(acc) else 0.0)
        if total_len != expected_total_bytes:
            raise ValueError(
                f"Invalid float32 BLOB batch length: expected {expected_total_bytes} bytes, got {total_len}"
            )
        return out


def _backfill_vec_blobs_conn(conn: sqlite3.Connection) -> int:
    """Backfill binary float32 BLOB columns from existing JSON vectors on an open writable connection."""
    _ensure_vec_blob_columns(conn)
    rows = conn.execute(
        """
        SELECT path, feature_vec, feature_vec_v2, feature_vec_blob, feature_vec_v2_blob
        FROM samples
        WHERE (feature_vec_blob IS NULL AND feature_vec IS NOT NULL)
           OR (feature_vec_v2_blob IS NULL AND feature_vec_v2 IS NOT NULL)
        """
    ).fetchall()
    if not rows:
        return 0
    updates: list[tuple[bytes | None, bytes | None, str]] = []
    for row in rows:
        v1_blob = row["feature_vec_blob"]
        v2_blob = row["feature_vec_v2_blob"]
        if v1_blob is None and row["feature_vec"]:
            try:
                v1 = json.loads(row["feature_vec"])
                if isinstance(v1, list) and len(v1) == 8:
                    v1_blob = _encode_vec_blob(v1)
            except (ValueError, TypeError):
                pass
        if v2_blob is None and row["feature_vec_v2"]:
            try:
                v2 = json.loads(row["feature_vec_v2"])
                if isinstance(v2, list) and len(v2) == FEATURE_VEC_V2_DIM:
                    v2_blob = _encode_vec_blob(v2)
            except (ValueError, TypeError):
                pass
        if v1_blob is not None or v2_blob is not None:
            updates.append((v1_blob, v2_blob, row["path"]))
    if updates:
        conn.executemany(
            "UPDATE samples SET feature_vec_blob = COALESCE(?, feature_vec_blob), "
            "feature_vec_v2_blob = COALESCE(?, feature_vec_v2_blob) WHERE path = ?",
            updates,
        )
    return len(updates)


def _backfill_vec_blobs_best_effort(db_path: Path) -> bool:
    """Lazily migrate and backfill binary float32 BLOB columns on read when writable."""
    try:
        conn = _open_db(db_path, read_only=False)
    except (sqlite3.Error, OSError):
        return False
    try:
        _begin_immediate(conn)
        updated = _backfill_vec_blobs_conn(conn)
        conn.commit()
        if updated:
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.Error:
                pass
        return updated >= 0
    except (sqlite3.Error, OSError):
        try:
            if conn.in_transaction:
                conn.rollback()
        except sqlite3.Error:
            pass
        return False
    finally:
        conn.close()


def _begin_immediate(conn: sqlite3.Connection, attempts: int = 20) -> None:
    """Start a write transaction, retrying briefly on transient SQLite lock/WAL-transition contention."""
    for attempt in range(attempts):
        try:
            conn.execute("BEGIN IMMEDIATE")
            return
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if "locked" not in msg and "busy" not in msg:
                raise
            if attempt == attempts - 1:
                raise
            time.sleep(0.01 * (attempt + 1))


def _migrate_db(conn: sqlite3.Connection) -> None:
    """Safely upgrade existing v1 sample index databases in place with v2 columns & CLAP table."""
    started_tx = not conn.in_transaction
    if started_tx:
        _begin_immediate(conn)
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(samples)")}
        for col_name, col_type in _V2_SAMPLE_COLUMNS:
            if col_name not in cols:
                try:
                    conn.execute(f"ALTER TABLE samples ADD COLUMN {col_name} {col_type}")
                except sqlite3.OperationalError as exc:
                    if "duplicate column name" not in str(exc).lower():
                        raise
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS clap_embeddings (
                path TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vec BLOB NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_cat ON samples(category)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_root ON samples(root_note)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_bpm ON samples(bpm)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_duration ON samples(duration_sec)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_cat_root ON samples(category, root_note)")
        if started_tx:
            conn.commit()
    except Exception:
        if started_tx and conn.in_transaction:
            conn.rollback()
        raise


def _open_db(db_path: Path | None = None, *, read_only: bool = False) -> sqlite3.Connection:
    target = db_path or paths.sample_index_db_path()
    if read_only:
        conn = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 10000")
        try:
            conn.execute("PRAGMA mmap_size = 67108864")
        except sqlite3.Error:
            pass
        return conn
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 10000")
        for attempt in range(10):
            try:
                conn.execute("PRAGMA journal_mode = WAL")
                break
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if "locked" not in msg and "busy" not in msg:
                    raise
                if attempt < 9:
                    time.sleep(0.01 * (attempt + 1))
        _begin_immediate(conn)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    path TEXT PRIMARY KEY,
                    mtime_ns INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    folder TEXT NOT NULL,
                    category TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    sample_rate INTEGER NOT NULL,
                    channels INTEGER NOT NULL,
                    rms_dbfs REAL NOT NULL,
                    peak_dbfs REAL NOT NULL,
                    crest_db REAL NOT NULL,
                    centroid_hz REAL NOT NULL,
                    sub_ratio REAL NOT NULL,
                    low_mid_ratio REAL NOT NULL,
                    mid_ratio REAL NOT NULL,
                    high_ratio REAL NOT NULL,
                    attack_ms REAL NOT NULL,
                    tonality REAL NOT NULL,
                    root_note TEXT,
                    root_midi INTEGER,
                    key_scale TEXT,
                    bpm REAL,
                    feature_vec TEXT NOT NULL,
                    feature_vec_v2 TEXT,
                    rolloff_hz REAL,
                    flatness REAL,
                    zcr REAL,
                    decay_ms REAL
                )
                """
            )
            _migrate_db(conn)
            conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
    except Exception:
        conn.close()
        raise
    return conn


def index_samples(
    folders: list[str | Path] | None = None,
    *,
    db_path: Path | None = None,
    max_files: int = 5000,
    prune_missing: bool = True,
    compute_clap: bool = False,
    clap_backend: str = "auto",
    clap_provider: Any = None,
) -> dict[str, Any]:
    """Incrementally scan sample folders into the local SQLite semantic sample index (v2 40-D + optional CLAP)."""
    max_files = _validate_int_arg("max_files", max_files, min_val=1)
    if clap_backend not in {"auto", "onnx", "transformers", "none"}:
        raise ValueError("clap_backend must be 'auto', 'onnx', 'transformers', or 'none'")
    if folders:
        roots = [Path(f).expanduser().resolve() for f in folders]
        missing = [str(r) for r in roots if not r.is_dir()]
        if missing:
            raise ValueError(f"Sample folder(s) not found: {', '.join(missing)}")
    else:
        roots = paths.sample_search_dirs()
        if not roots:
            return {
                "ok": False,
                "error": "No FL Studio sample directories found automatically; pass `folders=[...]` explicitly.",
            }

    provider: Any = None
    clap_backend_used = "acoustic_40d"
    if compute_clap or clap_provider is not None:
        provider, clap_backend_used = _resolve_clap_provider(clap_backend, clap_provider)

    target_db = db_path or paths.sample_index_db_path()
    conn = _open_db(target_db)
    indexed = updated = skipped = errors = removed = clap_indexed = 0
    seen_paths: set[str] = set()
    sample_errors: list[dict[str, str]] = []

    try:
        _ensure_vec_blob_columns(conn)
        existing = {
            row["path"]: (row["mtime_ns"], row["size_bytes"], row["feature_vec_v2"] is not None)
            for row in conn.execute("SELECT path, mtime_ns, size_bytes, feature_vec_v2 FROM samples")
        }
        existing_clap = (
            {row["path"] for row in conn.execute("SELECT path FROM clap_embeddings")}
            if provider is not None
            else set()
        )
        analyzed = 0
        for root in roots:
            for dirpath, _dirnames, filenames in os.walk(root):
                for fname in filenames:
                    if analyzed >= max_files:
                        break
                    p = Path(dirpath) / fname
                    if p.suffix.lower() not in AUDIO_EXTENSIONS:
                        continue
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    key = str(p.resolve())
                    seen_paths.add(key)
                    prev = existing.get(key)
                    needs_acoustic = prev is None or prev[0] != st.st_mtime_ns or prev[1] != st.st_size or not prev[2]
                    needs_clap = provider is not None and (needs_acoustic or key not in existing_clap)
                    if not needs_acoustic and not needs_clap:
                        skipped += 1
                        continue
                    analyzed += 1
                    if needs_acoustic:
                        try:
                            feat = _extract_features(p)
                        except Exception as exc:
                            errors += 1
                            if len(sample_errors) < 10:
                                sample_errors.append({"path": key, "error": str(exc)})
                            continue
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO samples (
                                path, mtime_ns, size_bytes, filename, folder, category,
                                duration_sec, sample_rate, channels, rms_dbfs, peak_dbfs,
                                crest_db, centroid_hz, sub_ratio, low_mid_ratio, mid_ratio,
                                high_ratio, attack_ms, tonality, root_note, root_midi,
                                key_scale, bpm, feature_vec,
                                feature_vec_v2, feature_vec_v2_blob, feature_vec_blob,
                                rolloff_hz, flatness, zcr, decay_ms
                            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                            """,
                            (
                                feat["path"], st.st_mtime_ns, st.st_size, feat["filename"], feat["folder"],
                                feat["category"], feat["duration_sec"], feat["sample_rate"], feat["channels"],
                                feat["rms_dbfs"], feat["peak_dbfs"], feat["crest_db"], feat["centroid_hz"],
                                feat["sub_ratio"], feat["low_mid_ratio"], feat["mid_ratio"], feat["high_ratio"],
                                feat["attack_ms"], feat["tonality"], feat["root_note"], feat["root_midi"],
                                feat["key_scale"], feat["bpm"], json.dumps(feat["feature_vec"], allow_nan=False),
                                json.dumps(feat["feature_vec_v2"], allow_nan=False),
                                _encode_vec_blob(feat["feature_vec_v2"]),
                                _encode_vec_blob(feat["feature_vec"]),
                                feat["rolloff_hz"], feat["flatness"], feat["zcr"], feat["decay_ms"],
                            ),
                        )
                        if prev is None:
                            indexed += 1
                        else:
                            updated += 1
                    else:
                        skipped += 1

                    if needs_clap and provider is not None:
                        try:
                            cvec = _l2_normalize([float(x) for x in provider.embed_audio(p)])
                            if cvec:
                                model_id = str(getattr(provider, "model_name", _DEFAULT_CLAP_MODEL))
                                conn.execute(
                                    "INSERT OR REPLACE INTO clap_embeddings (path, model, dim, vec) VALUES (?,?,?,?)",
                                    (key, model_id, len(cvec), _encode_vec_blob(cvec)),
                                )
                                clap_indexed += 1
                        except Exception as exc:  # noqa: BLE001 - optional CLAP failure never blocks indexing
                            log.info("CLAP audio embedding failed for %s: %s", key, exc)
                if analyzed >= max_files:
                    break

        if prune_missing and folders is None:
            for old_path in list(existing):
                if old_path not in seen_paths and not Path(old_path).exists():
                    conn.execute("DELETE FROM samples WHERE path = ?", (old_path,))
                    conn.execute("DELETE FROM clap_embeddings WHERE path = ?", (old_path,))
                    removed += 1

        _backfill_vec_blobs_conn(conn)
        conn.commit()
        cat_counts = {
            row["category"]: row["c"]
            for row in conn.execute("SELECT category, COUNT(*) AS c FROM samples GROUP BY category ORDER BY c DESC")
        }
        total = sum(cat_counts.values())
    finally:
        conn.close()

    return {
        "ok": True,
        "db_path": str(target_db),
        "scanned_folders": [str(r) for r in roots],
        "total_indexed": total,
        "new": indexed,
        "updated": updated,
        "unchanged_skipped": skipped,
        "removed": removed,
        "errors": errors,
        "sample_errors": sample_errors,
        "categories": cat_counts,
        "clap_backend": clap_backend_used,
        "clap_indexed": clap_indexed,
    }


def _cosine(a: list[float], b: list[float]) -> float:
    acc = 0.0
    isfinite = math.isfinite
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        if isfinite(fx) and isfinite(fy):
            prod = fx * fy
            if isfinite(prod):
                acc += prod
    return acc if isfinite(acc) else 0.0


# ---------------------------------------------------------------------------
# Acoustic-Semantic Descriptor Ontology (AI Crate Digger 2.0)
# ---------------------------------------------------------------------------

_TOKEN_SYNONYMS: dict[str, str] = {
    "hi-hat": "hihat",
    "hi_hat": "hihat",
    "hats": "hihat",
    "hh": "hihat",
    "chh": "hihat",
    "ohh": "hihat",
    "lo-fi": "lofi",
    "lo_fi": "lofi",
    "sub-bass": "sub",
    "subbass": "sub",
    "808s": "808",
    "kicks": "kick",
    "bd": "kick",
    "bassdrum": "kick",
    "snares": "snare",
    "snr": "snare",
    "sd": "snare",
    "claps": "clap",
    "pads": "pad",
    "leads": "lead",
    "synths": "synth",
    "vocals": "vocal",
    "voice": "vocal",
    "chords": "chord",
    "loops": "loop",
    "breaks": "loop",
    "percs": "perc",
    "percussion": "perc",
    "cymbals": "cymbal",
    "shakers": "shaker",
    "crisp": "crispy",
    "sub-heavy": "subby",
    "bass-heavy": "subby",
    "lowend": "sub",
    "atmospheric": "ambient",
    "atmo": "ambient",
    "reverby": "wet",
    "washed": "wet",
    "overdriven": "distorted",
    "fuzzy": "distorted",
    "grit": "gritty",
    "crunch": "crunchy",
    "tape": "vintage",
    "retro": "vintage",
    "oldschool": "vintage",
    "warmth": "warm",
    "punch": "punchy",
    "snappy": "punchy",
    "knocking": "punchy",
    "thumpy": "punchy",
    "plucked": "pluck",
    "plucky": "pluck",
    "melodic": "tonal",
    "pitched": "tonal",
    "pure": "clean",
    "glassy": "bright",
    "sparkly": "bright",
    "shimmery": "airy",
    "tinny": "metallic",
    "sizzly": "crispy",
    "sizzling": "crispy",
    "muffled": "dark",
    "muddy": "dark",
    "deepest": "deep",
    "boomy": "deep",
    "sustained": "long",
    "evolving": "slow",
    "swell": "slow",
    "swelling": "slow",
    "staccato": "short",
    "quick": "short",
    "fast": "short",
    "snare-like": "snare",
    "hip-hop": "hiphop",
    "hip_hop": "hiphop",
    "boom-bap": "boombap",
    "boom_bap": "boombap",
    "r&b": "rnb",
    "r-n-b": "rnb",
    "d&b": "dnb",
    "drum-and-bass": "dnb",
}

# Maps normalized semantic producer descriptors & instrument archetypes to signed
# weights over `_perceptual_profile(row)` keys.
SEMANTIC_DESCRIPTOR_WEIGHTS: dict[str, dict[str, float]] = {
    # --- Low-end & 808 / Bass descriptors ---
    "deep": {"sub": 1.4, "dark": 0.8, "sustain": 0.4, "high": -1.0, "bright": -0.6},
    "sub": {"sub": 1.6, "dark": 0.6, "tonal": 0.4, "high": -1.1, "mid": -0.5},
    "subby": {"sub": 1.7, "dark": 0.7, "tonal": 0.4, "high": -1.1, "mid": -0.5},
    "808": {"arch_808": 2.4, "sub": 1.2, "sustain": 0.9, "tonal": 0.6, "short": -0.9, "high": -1.0, "noisy": -0.7},
    "bass": {"arch_808": 1.2, "sub": 1.3, "low_mid": 0.6, "tonal": 0.7, "sustain": 0.5, "high": -1.0, "noisy": -0.6},
    "reese": {"sub": 1.0, "low_mid": 0.9, "sustain": 0.8, "long": 0.6, "dark": 0.6, "high": -0.8},
    "fat": {"sub": 0.8, "low_mid": 0.8, "warm": 0.6, "saturated": 0.4, "high": -0.5},
    "thick": {"sub": 0.7, "low_mid": 0.9, "warm": 0.6, "saturated": 0.5, "high": -0.5},
    "heavy": {"sub": 1.0, "low_mid": 0.6, "punchy": 0.6, "high": -0.6},
    # --- Kick / Transient / Punch descriptors ---
    "kick": {"arch_kick": 2.4, "sub": 0.7, "low_mid": 0.9, "short": 0.9, "tight": 0.9, "punchy": 0.8, "sustain": -1.1, "high": -0.9, "slow_attack": -1.0},
    "punchy": {"punchy": 1.4, "fast_attack": 0.9, "tight": 0.7, "short": 0.5, "slow_attack": -1.2, "sustain": -0.5},
    "dry": {"dry": 1.2, "tight": 1.0, "short": 0.7, "fast_attack": 0.5, "sustain": -0.9, "slow_attack": -0.9, "long": -0.8},
    "tight": {"tight": 1.4, "short": 0.9, "fast_attack": 0.6, "sustain": -1.0, "long": -0.9, "slow_attack": -0.8},
    "short": {"short": 1.4, "tight": 0.7, "long": -1.2, "sustain": -0.9, "slow_attack": -0.6},
    "hard": {"punchy": 1.1, "fast_attack": 0.8, "saturated": 0.5, "slow_attack": -0.9},
    # --- Snare / Dusty / Vintage / Lo-Fi descriptors ---
    "snare": {"arch_snare": 2.5, "mid": 1.1, "noisy": 1.0, "short": 0.8, "fast_attack": 0.6, "sub": -1.1, "ultra_high": -0.7, "slow_attack": -0.9},
    "dusty": {"dusty": 1.6, "mid": 0.9, "noisy": 0.8, "warm": 0.5, "ultra_high": -0.9, "sub": -0.7, "clean": -0.6},
    "vintage": {"dusty": 1.2, "warm": 0.9, "mid": 0.8, "noisy": 0.5, "ultra_high": -0.9, "high": -0.6},
    "lofi": {"dusty": 1.5, "warm": 0.8, "mid": 0.8, "noisy": 0.7, "ultra_high": -1.0, "high": -0.7},
    "vinyl": {"dusty": 1.3, "noisy": 0.9, "mid": 0.7, "warm": 0.5, "ultra_high": -0.8},
    "warm": {"warm": 1.3, "dark": 0.6, "low_mid": 0.5, "ultra_high": -1.0, "high": -0.8},
    "analog": {"warm": 1.0, "low_mid": 0.6, "saturated": 0.5, "ultra_high": -0.6},
    "gritty": {"noisy": 0.9, "dusty": 0.8, "saturated": 0.7, "mid": 0.5, "clean": -0.7},
    "raw": {"noisy": 0.7, "punchy": 0.5, "dusty": 0.6, "clean": -0.4},
    "crunchy": {"noisy": 0.9, "mid": 0.7, "saturated": 0.7, "dusty": 0.6},
    "clap": {"arch_snare": 1.5, "mid": 1.0, "high": 0.5, "noisy": 1.1, "short": 0.8, "sub": -1.1},
    "perc": {"short": 0.9, "fast_attack": 0.8, "punchy": 0.7, "mid": 0.6, "long": -0.8},
    "rim": {"short": 1.1, "fast_attack": 0.9, "mid": 0.9, "tight": 0.9, "sub": -0.9},
    "tom": {"low_mid": 1.1, "short": 0.8, "punchy": 0.7, "tonal": 0.5, "high": -0.7},
    # --- Hi-Hat / Bright / Crispy / Metallic descriptors ---
    "hat": {"arch_hat": 2.5, "ultra_high": 1.5, "high": 1.3, "short": 0.9, "noisy": 0.7, "sub": -1.2, "low_mid": -1.0},
    "hihat": {"arch_hat": 2.5, "ultra_high": 1.5, "high": 1.3, "short": 0.9, "noisy": 0.7, "sub": -1.2, "low_mid": -1.0},
    "cymbal": {"arch_hat": 1.8, "ultra_high": 1.4, "high": 1.3, "noisy": 0.8, "sub": -1.2},
    "shaker": {"arch_hat": 1.5, "high": 1.2, "ultra_high": 1.0, "noisy": 1.0, "sub": -1.1},
    "crispy": {"ultra_high": 1.4, "high": 1.2, "bright": 0.9, "fast_attack": 0.6, "short": 0.6, "noisy": 0.5, "dark": -0.9, "sub": -0.8},
    "bright": {"bright": 1.4, "high": 0.9, "dark": -1.2, "sub": -0.7},
    "metallic": {"ultra_high": 1.4, "high": 1.2, "bright": 0.8, "noisy": 0.7, "short": 0.5, "sub": -1.0, "warm": -0.7},
    "airy": {"high": 1.1, "ultra_high": 0.9, "bright": 0.8, "sub": -0.8},
    "harsh": {"high": 1.1, "bright": 1.0, "noisy": 0.8, "warm": -0.8},
    "thin": {"high": 0.8, "mid": 0.5, "sub": -1.1, "low_mid": -0.7},
    # --- Pad / Ambient / Dark / Lush / Slow descriptors ---
    "pad": {"arch_pad": 2.5, "slow_attack": 1.4, "long": 1.3, "sustain": 1.1, "tonal": 0.7, "short": -1.2, "fast_attack": -1.0},
    "dark": {"dark": 1.4, "warm": 0.7, "bright": -1.2, "high": -1.0, "ultra_high": -1.0},
    "lush": {"sustain": 1.2, "long": 1.1, "slow_attack": 1.1, "tonal": 0.8, "warm": 0.5, "short": -1.0, "noisy": -0.7},
    "ambient": {"slow_attack": 1.3, "long": 1.3, "sustain": 1.1, "wet": 1.0, "short": -1.2, "fast_attack": -0.9},
    "slow": {"slow_attack": 1.5, "long": 1.1, "sustain": 0.9, "fast_attack": -1.2, "short": -1.0},
    "long": {"long": 1.5, "sustain": 1.1, "short": -1.3, "tight": -0.9},
    "wet": {"wet": 1.2, "sustain": 1.0, "long": 0.8, "slow_attack": 0.6, "dry": -1.0, "tight": -0.8},
    "soft": {"slow_attack": 0.9, "warm": 0.7, "tonal": 0.5, "punchy": -0.8, "noisy": -0.6},
    "mellow": {"warm": 0.9, "dark": 0.7, "tonal": 0.6, "sustain": 0.5, "harsh": -0.5, "high": -0.7},
    "smooth": {"tonal": 0.8, "clean": 0.7, "sustain": 0.6, "noisy": -0.8},
    "strings": {"arch_pad": 1.8, "slow_attack": 1.1, "long": 1.1, "tonal": 0.9, "sustain": 0.9},
    "drone": {"arch_pad": 1.6, "long": 1.4, "sustain": 1.2, "dark": 0.6, "short": -1.1},
    "texture": {"long": 1.1, "sustain": 0.9, "slow_attack": 0.8, "noisy": 0.4},
    # --- Synth / Lead / Tonal / Clean / Harmonic descriptors ---
    "lead": {"arch_lead": 2.4, "tonal": 1.2, "clean": 1.1, "bright": 0.8, "fast_attack": 0.6, "sub": -1.0, "noisy": -1.1, "slow_attack": -0.8},
    "synth": {"arch_lead": 2.0, "tonal": 1.2, "clean": 1.0, "bright": 0.6, "noisy": -1.0, "sub": -0.6},
    "tonal": {"tonal": 1.6, "clean": 1.1, "noisy": -1.3},
    "clean": {"clean": 1.5, "tonal": 1.2, "noisy": -1.3, "dusty": -0.8},
    "harmonic": {"tonal": 1.4, "clean": 1.2, "bright": 0.5, "noisy": -1.2, "sub": -0.5},
    "chord": {"tonal": 1.1, "clean": 0.8, "sustain": 0.7, "mid": 0.5, "noisy": -0.9},
    "keys": {"arch_lead": 1.2, "tonal": 1.2, "clean": 0.9, "fast_attack": 0.6, "mid": 0.5, "noisy": -0.9},
    "piano": {"arch_lead": 1.2, "tonal": 1.2, "clean": 1.0, "fast_attack": 0.7, "mid": 0.5, "noisy": -0.9},
    "bell": {"arch_lead": 1.2, "tonal": 1.1, "bright": 1.0, "clean": 0.9, "fast_attack": 0.7, "sub": -0.9},
    "pluck": {"arch_lead": 1.1, "tonal": 1.1, "fast_attack": 1.0, "short": 0.7, "tight": 0.7, "noisy": -0.8},
    # --- Misc / Production descriptors ---
    "vocal": {"mid": 1.1, "tonal": 0.9, "sub": -0.9, "ultra_high": -0.7},
    "vox": {"mid": 1.1, "tonal": 0.9, "sub": -0.9, "ultra_high": -0.7},
    "loop": {"long": 1.2, "fast_attack": 0.5, "short": -1.1},
    "distorted": {"saturated": 1.2, "noisy": 0.6, "mid": 0.5, "clean": -0.9},
    "saturated": {"saturated": 1.2, "warm": 0.6, "low_mid": 0.5, "clean": -0.6},
    "wide": {"sustain": 0.6, "long": 0.5, "tonal": 0.4},
    "mono": {"sub": 0.5, "tight": 0.5, "dry": 0.5},
    "fx": {"long": 0.8, "noisy": 0.6},
    "riser": {"long": 1.2, "slow_attack": 1.2, "bright": 0.5},
    "impact": {"sub": 1.0, "long": 1.0, "punchy": 0.8, "fast_attack": 0.7},
    # --- Genre & style descriptors (never confuse with unknown literal pack names) ---
    "trap": {"sub": 0.7, "punchy": 0.6, "fast_attack": 0.5, "tight": 0.4, "slow_attack": -0.5},
    "drill": {"sub": 0.8, "dark": 0.6, "punchy": 0.6, "fast_attack": 0.5, "bright": -0.3},
    "house": {"punchy": 0.8, "tight": 0.7, "fast_attack": 0.6, "clean": 0.5, "slow_attack": -0.6},
    "dnb": {"punchy": 0.8, "fast_attack": 0.8, "tight": 0.7, "sub": 0.5, "slow_attack": -0.7},
    "boom": {"dusty": 0.8, "warm": 0.7, "punchy": 0.7, "low_mid": 0.5, "ultra_high": -0.5},
    "bap": {"dusty": 0.9, "warm": 0.7, "punchy": 0.7, "mid": 0.5, "ultra_high": -0.5},
    "boombap": {"dusty": 0.9, "warm": 0.7, "punchy": 0.7, "mid": 0.5, "ultra_high": -0.5},
    "rnb": {"warm": 0.9, "tonal": 0.7, "clean": 0.6, "sustain": 0.4, "noisy": -0.4},
    "pop": {"clean": 0.8, "bright": 0.6, "punchy": 0.6, "tight": 0.5, "dusty": -0.4},
    "edm": {"punchy": 0.8, "bright": 0.6, "fast_attack": 0.6, "clean": 0.5, "dusty": -0.5},
    "techno": {"punchy": 0.8, "tight": 0.7, "dark": 0.5, "fast_attack": 0.6, "slow_attack": -0.5},
    "club": {"punchy": 0.8, "sub": 0.6, "tight": 0.6, "fast_attack": 0.5, "slow_attack": -0.5},
    "hiphop": {"punchy": 0.7, "warm": 0.6, "sub": 0.6, "dusty": 0.4, "slow_attack": -0.4},
}


_LOG1P_320 = math.log1p(320.0)
_LOG1P_BRIGHT_SPAN = math.log1p(6500.0) - _LOG1P_320
_LOG1P = math.log1p


def _row_get(row: sqlite3.Row, key: str, default: Any = None) -> Any:
    try:
        val = row[key]
        return default if val is None else val
    except (IndexError, KeyError):
        return default


_PROFILE_KEYS: tuple[str, ...] = (
    "sub",
    "low_mid",
    "mid",
    "high",
    "bright",
    "dark",
    "ultra_high",
    "warm",
    "tonal",
    "noisy",
    "clean",
    "dusty",
    "fast_attack",
    "slow_attack",
    "punchy",
    "short",
    "long",
    "tight",
    "sustain",
    "dry",
    "wet",
    "saturated",
    "arch_808",
    "arch_kick",
    "arch_hat",
    "arch_snare",
    "arch_pad",
    "arch_lead",
)
_PROFILE_INDEX: dict[str, int] = {k: i for i, k in enumerate(_PROFILE_KEYS)}


def _perceptual_profile_tuple(
    dur: float,
    centroid: float,
    sub_r: float,
    lm_r: float,
    mid_r: float,
    hi_r: float,
    crest: float,
    attack: float,
    tonal_raw: float,
    cat: str,
    r_raw: Any = None,
    flat_raw: Any = None,
    decay_raw: Any = None,
) -> tuple[float, ...]:
    """Compute normalized `[0, 1]` perceptual acoustic & archetype features as a compact 28-float tuple."""
    rolloff = float(r_raw) if r_raw is not None else min(11000.0, centroid * 1.8)
    if flat_raw is None:
        flatness = max(0.0, min(1.0, (1.0 - tonal_raw) * (0.45 + 0.55 * (mid_r + hi_r))))
    else:
        flatness = max(0.0, min(1.0, float(flat_raw)))
    decay_ms = float(decay_raw) if decay_raw is not None else max(40.0, dur * 650.0)

    sub = 1.0 if sub_r >= 0.65 else sub_r / 0.65
    low_mid = 1.0 if lm_r >= 0.55 else lm_r / 0.55
    mid = 1.0 if mid_r >= 0.55 else mid_r / 0.55
    high = 1.0 if hi_r >= 0.55 else hi_r / 0.55

    bright = (_LOG1P(centroid if centroid > 0.0 else 0.0) - _LOG1P_320) / _LOG1P_BRIGHT_SPAN
    bright = 0.0 if bright < 0.0 else (1.0 if bright > 1.0 else bright)
    dark = 1.0 - bright
    u_ro = (rolloff - 3800.0) / 5000.0
    u_ro = 0.0 if u_ro < 0.0 else (1.0 if u_ro > 1.0 else u_ro)
    ultra_high = 0.5 * u_ro + 0.5 * (1.0 if hi_r >= 0.60 else hi_r / 0.60)
    hi_damp = 1.0 if hi_r * 2.4 >= 1.0 else hi_r * 2.4
    warm = (sub_r + lm_r + 0.55 * mid_r) * (1.0 - hi_damp)
    warm = 0.0 if warm < 0.0 else (1.0 if warm > 1.0 else warm)
    tonal = tonal_raw * (1.0 - 0.55 * flatness)
    tonal = 0.0 if tonal < 0.0 else (1.0 if tonal > 1.0 else tonal)
    noisy = 0.65 * flatness + 0.35 * (1.0 - tonal_raw)
    noisy = 0.0 if noisy < 0.0 else (1.0 if noisy > 1.0 else noisy)
    clean = tonal * (1.0 - flatness) * (1.0 - 0.35 * sub_r)
    clean = 0.0 if clean < 0.0 else (1.0 if clean > 1.0 else clean)
    dusty = (0.65 * mid + 0.35 * (1.0 - high)) * (0.35 + 0.65 * noisy) * (0.0 if sub >= 1.0 else 1.0 - sub)
    dusty = 0.0 if dusty < 0.0 else (1.0 if dusty > 1.0 else dusty)

    fast_attack = 1.0 - attack / 85.0
    fast_attack = 0.0 if fast_attack < 0.0 else (1.0 if fast_attack > 1.0 else fast_attack)
    slow_attack = (attack - 55.0) / 240.0
    slow_attack = 0.0 if slow_attack < 0.0 else (1.0 if slow_attack > 1.0 else slow_attack)
    c15 = 1.0 if crest >= 15.0 else crest / 15.0
    punchy = c15 * (1.0 if attack < 35.0 else (0.15 if 1.0 - attack / 220.0 < 0.15 else 1.0 - attack / 220.0))
    short = 1.0 - (dur - 0.12) / 0.85
    short = 0.0 if short < 0.0 else (1.0 if short > 1.0 else short)
    long_f = (dur - 0.60) / 1.60
    long_f = 0.0 if long_f < 0.0 else (1.0 if long_f > 1.0 else long_f)
    t_dec = 1.0 - (decay_ms - 60.0) / 360.0
    t_dec = 0.0 if t_dec < 0.0 else (1.0 if t_dec > 1.0 else t_dec)
    tight = t_dec * fast_attack
    sustain = (decay_ms - 220.0) / 950.0
    sustain = 0.0 if sustain < 0.0 else (1.0 if sustain > 1.0 else sustain)
    dry = tight * (0.45 + 0.55 * (1.0 if crest >= 14.0 else crest / 14.0))
    wet = sustain * (0.35 + 0.65 * slow_attack)
    saturated = (1.0 - (1.0 if crest >= 18.0 else crest / 18.0)) * (1.0 - 0.35 * hi_r)
    saturated = 0.0 if saturated < 0.0 else (1.0 if saturated > 1.0 else saturated)

    arch_808 = 0.38 * sub + 0.26 * sustain + 0.20 * tonal + 0.16 * (1.0 - short) - 0.25 * high + (0.20 if cat == "808" else 0.0)
    slm = (sub_r + lm_r) / 0.70
    arch_kick = 0.32 * (1.0 if slm > 1.0 else slm) + 0.26 * tight + 0.22 * short + 0.20 * fast_attack - 0.30 * sustain - 0.25 * high + (0.20 if cat == "kick" else 0.0)
    arch_hat = 0.48 * ultra_high + 0.27 * high + 0.15 * short + 0.10 * noisy - 0.30 * sub + (0.20 if cat == "hat" else 0.0)
    arch_snare = 0.32 * mid + 0.26 * noisy + 0.22 * short + 0.12 * fast_attack + 0.08 * (1.0 - ultra_high) - 0.30 * sub - 0.25 * ultra_high + (0.20 if cat in ("snare", "clap") else 0.0)
    arch_pad = 0.38 * slow_attack + 0.28 * long_f + 0.20 * sustain + 0.14 * tonal - 0.25 * short + (0.20 if cat == "pad" else 0.0)
    arch_lead = 0.34 * clean + 0.26 * tonal + 0.20 * bright + 0.12 * fast_attack + 0.08 * (1.0 - slow_attack) - 0.30 * noisy - 0.25 * sub - 0.20 * slow_attack + (0.20 if cat == "synth" else 0.0)

    return (
        sub,
        low_mid,
        mid,
        high,
        bright,
        dark,
        ultra_high,
        warm,
        tonal,
        noisy,
        clean,
        dusty,
        fast_attack,
        slow_attack,
        punchy,
        short,
        long_f,
        tight,
        sustain,
        dry,
        wet,
        saturated,
        0.0 if arch_808 < 0.0 else (1.2 if arch_808 > 1.2 else arch_808),
        0.0 if arch_kick < 0.0 else (1.2 if arch_kick > 1.2 else arch_kick),
        0.0 if arch_hat < 0.0 else (1.2 if arch_hat > 1.2 else arch_hat),
        0.0 if arch_snare < 0.0 else (1.2 if arch_snare > 1.2 else arch_snare),
        0.0 if arch_pad < 0.0 else (1.2 if arch_pad > 1.2 else arch_pad),
        0.0 if arch_lead < 0.0 else (1.2 if arch_lead > 1.2 else arch_lead),
    )


def _perceptual_profile_vals(
    dur: float,
    centroid: float,
    sub_r: float,
    lm_r: float,
    mid_r: float,
    hi_r: float,
    crest: float,
    attack: float,
    tonal_raw: float,
    cat: str,
    r_raw: Any = None,
    flat_raw: Any = None,
    decay_raw: Any = None,
) -> dict[str, float]:
    """Compute normalized `[0, 1]` perceptual acoustic & archetype features from scalar values."""
    vals = _perceptual_profile_tuple(
        dur, centroid, sub_r, lm_r, mid_r, hi_r, crest, attack, tonal_raw, cat, r_raw, flat_raw, decay_raw,
    )
    return dict(zip(_PROFILE_KEYS, vals))


def _compile_semantic_weights_indexed(sem_tokens: list[str]) -> tuple[tuple[int, float], ...]:
    """Compile semantic weights directly to ``(profile_index, weight)`` pairs for zero-dict scoring."""
    compiled = _compile_semantic_weights(sem_tokens)
    return tuple((_PROFILE_INDEX[fn], w) for fn, w in compiled if fn in _PROFILE_INDEX)


def _batch_sem_scores_hydrated_np(
    hydrated_rows: list[tuple[Any, ...]],
    sem_idx_weights: tuple[tuple[int, float], ...],
    has_v2_cols: bool,
) -> Any:
    """Vectorized NumPy semantic score array over hydrated full metadata tuples.

    Expected row layout matches ``base_cols [+ rolloff_hz, flatness, decay_ms]``:
    ``(path, filename, folder, category, duration_sec, root_note, key_scale, bpm,
       centroid_hz, crest_db, sub_ratio, low_mid_ratio, mid_ratio, high_ratio,
       attack_ms, tonality, rms_dbfs, [rolloff_hz, flatness, decay_ms])``.
    """
    import numpy as np

    n = len(hydrated_rows)
    if n == 0 or not sem_idx_weights:
        return np.zeros(n, dtype=np.float64)

    if has_v2_cols:
        mat = np.asarray(
            [
                (
                    r[4], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15],
                    -1.0 if r[17] is None else r[17],
                    -1.0 if r[18] is None else r[18],
                    -1.0 if r[19] is None else r[19],
                )
                for r in hydrated_rows
            ],
            dtype=np.float64,
        )
        dur, centroid, crest, sub_r, lm_r, mid_r, hi_r, attack, tonal_raw, r_col, f_col, d_col = mat.T
        rolloff = np.where(r_col >= 0.0, r_col, np.minimum(11000.0, centroid * 1.8))
        flatness = np.where(
            f_col >= 0.0,
            np.clip(f_col, 0.0, 1.0),
            np.clip((1.0 - tonal_raw) * (0.45 + 0.55 * (mid_r + hi_r)), 0.0, 1.0),
        )
        decay_ms = np.where(d_col >= 0.0, d_col, np.maximum(40.0, dur * 650.0))
    else:
        mat = np.asarray(
            [(r[4], r[8], r[9], r[10], r[11], r[12], r[13], r[14], r[15]) for r in hydrated_rows],
            dtype=np.float64,
        )
        dur, centroid, crest, sub_r, lm_r, mid_r, hi_r, attack, tonal_raw = mat.T
        rolloff = np.minimum(11000.0, centroid * 1.8)
        flatness = np.clip((1.0 - tonal_raw) * (0.45 + 0.55 * (mid_r + hi_r)), 0.0, 1.0)
        decay_ms = np.maximum(40.0, dur * 650.0)

    sub = np.minimum(1.0, sub_r / 0.65)
    low_mid = np.minimum(1.0, lm_r / 0.55)
    mid = np.minimum(1.0, mid_r / 0.55)
    high = np.minimum(1.0, hi_r / 0.55)

    bright = np.clip((np.log1p(np.maximum(0.0, centroid)) - _LOG1P_320) / _LOG1P_BRIGHT_SPAN, 0.0, 1.0)
    dark = 1.0 - bright
    u_ro = np.clip((rolloff - 3800.0) / 5000.0, 0.0, 1.0)
    ultra_high = 0.5 * u_ro + 0.5 * np.minimum(1.0, hi_r / 0.60)
    warm = np.clip((sub_r + lm_r + 0.55 * mid_r) * (1.0 - np.minimum(1.0, hi_r * 2.4)), 0.0, 1.0)
    tonal = np.clip(tonal_raw * (1.0 - 0.55 * flatness), 0.0, 1.0)
    noisy = np.clip(0.65 * flatness + 0.35 * (1.0 - tonal_raw), 0.0, 1.0)
    clean = np.clip(tonal * (1.0 - flatness) * (1.0 - 0.35 * sub_r), 0.0, 1.0)
    dusty = np.clip((0.65 * mid + 0.35 * (1.0 - high)) * (0.35 + 0.65 * noisy) * np.maximum(0.0, 1.0 - sub), 0.0, 1.0)

    fast_attack = np.clip(1.0 - attack / 85.0, 0.0, 1.0)
    slow_attack = np.clip((attack - 55.0) / 240.0, 0.0, 1.0)
    punchy = np.minimum(1.0, crest / 15.0) * np.where(attack < 35.0, 1.0, np.maximum(0.15, 1.0 - attack / 220.0))
    short = np.clip(1.0 - (dur - 0.12) / 0.85, 0.0, 1.0)
    long_f = np.clip((dur - 0.60) / 1.60, 0.0, 1.0)
    tight = np.clip(1.0 - (decay_ms - 60.0) / 360.0, 0.0, 1.0) * fast_attack
    sustain = np.clip((decay_ms - 220.0) / 950.0, 0.0, 1.0)
    dry = tight * (0.45 + 0.55 * np.minimum(1.0, crest / 14.0))
    wet = sustain * (0.35 + 0.65 * slow_attack)
    saturated = np.clip((1.0 - np.minimum(1.0, crest / 18.0)) * (1.0 - 0.35 * hi_r), 0.0, 1.0)

    needed_idx = {idx for idx, _w in sem_idx_weights}
    cols_map: dict[int, Any] = {
        0: sub, 1: low_mid, 2: mid, 3: high, 4: bright, 5: dark, 6: ultra_high, 7: warm,
        8: tonal, 9: noisy, 10: clean, 11: dusty, 12: fast_attack, 13: slow_attack,
        14: punchy, 15: short, 16: long_f, 17: tight, 18: sustain, 19: dry, 20: wet, 21: saturated,
    }
    if needed_idx & {22, 23, 24, 25, 26, 27}:
        cats = [str(r[3]).lower() for r in hydrated_rows]
        if 22 in needed_idx:
            b808 = np.fromiter((0.20 if c == "808" else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[22] = np.clip(0.38 * sub + 0.26 * sustain + 0.20 * tonal + 0.16 * (1.0 - short) - 0.25 * high + b808, 0.0, 1.2)
        if 23 in needed_idx:
            bkick = np.fromiter((0.20 if c == "kick" else 0.0 for c in cats), dtype=np.float64, count=n)
            slm = np.minimum(1.0, (sub_r + lm_r) / 0.70)
            cols_map[23] = np.clip(0.32 * slm + 0.26 * tight + 0.22 * short + 0.20 * fast_attack - 0.30 * sustain - 0.25 * high + bkick, 0.0, 1.2)
        if 24 in needed_idx:
            bhat = np.fromiter((0.20 if c == "hat" else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[24] = np.clip(0.48 * ultra_high + 0.27 * high + 0.15 * short + 0.10 * noisy - 0.30 * sub + bhat, 0.0, 1.2)
        if 25 in needed_idx:
            bsnr = np.fromiter((0.20 if c in ("snare", "clap") else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[25] = np.clip(0.32 * mid + 0.26 * noisy + 0.22 * short + 0.12 * fast_attack + 0.08 * (1.0 - ultra_high) - 0.30 * sub - 0.25 * ultra_high + bsnr, 0.0, 1.2)
        if 26 in needed_idx:
            bpad = np.fromiter((0.20 if c == "pad" else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[26] = np.clip(0.38 * slow_attack + 0.28 * long_f + 0.20 * sustain + 0.14 * tonal - 0.25 * short + bpad, 0.0, 1.2)
        if 27 in needed_idx:
            blead = np.fromiter((0.20 if c == "synth" else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[27] = np.clip(0.34 * clean + 0.26 * tonal + 0.20 * bright + 0.12 * fast_attack + 0.08 * (1.0 - slow_attack) - 0.30 * noisy - 0.25 * sub - 0.20 * slow_attack + blead, 0.0, 1.2)

    acc = np.zeros(n, dtype=np.float64)
    for idx, w in sem_idx_weights:
        acc += w * cols_map[idx]
    return acc


def _batch_perceptual_scores_np(
    active_rows: list[tuple[tuple[Any, ...], float, str, str]],
    sem_idx_weights: tuple[tuple[int, float], ...],
    char_idx_weights: tuple[tuple[int, float], ...],
    has_v2_cols: bool,
) -> tuple[list[float] | None, list[float] | None]:
    """Vectorized NumPy perceptual profile scoring across all active rows (zero dict allocation)."""
    import numpy as np

    n = len(active_rows)
    if n == 0:
        return ([] if sem_idx_weights else None), ([] if char_idx_weights else None)

    if has_v2_cols:
        mat = np.asarray(
            [
                (
                    r[0][4], r[0][8], r[0][9], r[0][10], r[0][11], r[0][12], r[0][13], r[0][14], r[0][15],
                    -1.0 if r[0][17] is None else r[0][17],
                    -1.0 if r[0][18] is None else r[0][18],
                    -1.0 if r[0][19] is None else r[0][19],
                )
                for r in active_rows
            ],
            dtype=np.float64,
        )
        dur, centroid, crest, sub_r, lm_r, mid_r, hi_r, attack, tonal_raw, r_col, f_col, d_col = mat.T
        rolloff = np.where(r_col >= 0.0, r_col, np.minimum(11000.0, centroid * 1.8))
        flatness = np.where(
            f_col >= 0.0,
            np.clip(f_col, 0.0, 1.0),
            np.clip((1.0 - tonal_raw) * (0.45 + 0.55 * (mid_r + hi_r)), 0.0, 1.0),
        )
        decay_ms = np.where(d_col >= 0.0, d_col, np.maximum(40.0, dur * 650.0))
    else:
        mat = np.asarray(
            [
                (r[0][4], r[0][8], r[0][9], r[0][10], r[0][11], r[0][12], r[0][13], r[0][14], r[0][15])
                for r in active_rows
            ],
            dtype=np.float64,
        )
        dur, centroid, crest, sub_r, lm_r, mid_r, hi_r, attack, tonal_raw = mat.T
        rolloff = np.minimum(11000.0, centroid * 1.8)
        flatness = np.clip((1.0 - tonal_raw) * (0.45 + 0.55 * (mid_r + hi_r)), 0.0, 1.0)
        decay_ms = np.maximum(40.0, dur * 650.0)

    sub = np.minimum(1.0, sub_r / 0.65)
    low_mid = np.minimum(1.0, lm_r / 0.55)
    mid = np.minimum(1.0, mid_r / 0.55)
    high = np.minimum(1.0, hi_r / 0.55)

    bright = np.clip((np.log1p(np.maximum(0.0, centroid)) - _LOG1P_320) / _LOG1P_BRIGHT_SPAN, 0.0, 1.0)
    dark = 1.0 - bright
    u_ro = np.clip((rolloff - 3800.0) / 5000.0, 0.0, 1.0)
    ultra_high = 0.5 * u_ro + 0.5 * np.minimum(1.0, hi_r / 0.60)
    warm = np.clip((sub_r + lm_r + 0.55 * mid_r) * (1.0 - np.minimum(1.0, hi_r * 2.4)), 0.0, 1.0)
    tonal = np.clip(tonal_raw * (1.0 - 0.55 * flatness), 0.0, 1.0)
    noisy = np.clip(0.65 * flatness + 0.35 * (1.0 - tonal_raw), 0.0, 1.0)
    clean = np.clip(tonal * (1.0 - flatness) * (1.0 - 0.35 * sub_r), 0.0, 1.0)
    dusty = np.clip((0.65 * mid + 0.35 * (1.0 - high)) * (0.35 + 0.65 * noisy) * np.maximum(0.0, 1.0 - sub), 0.0, 1.0)

    fast_attack = np.clip(1.0 - attack / 85.0, 0.0, 1.0)
    slow_attack = np.clip((attack - 55.0) / 240.0, 0.0, 1.0)
    punchy = np.minimum(1.0, crest / 15.0) * np.where(attack < 35.0, 1.0, np.maximum(0.15, 1.0 - attack / 220.0))
    short = np.clip(1.0 - (dur - 0.12) / 0.85, 0.0, 1.0)
    long_f = np.clip((dur - 0.60) / 1.60, 0.0, 1.0)
    tight = np.clip(1.0 - (decay_ms - 60.0) / 360.0, 0.0, 1.0) * fast_attack
    sustain = np.clip((decay_ms - 220.0) / 950.0, 0.0, 1.0)
    dry = tight * (0.45 + 0.55 * np.minimum(1.0, crest / 14.0))
    wet = sustain * (0.35 + 0.65 * slow_attack)
    saturated = np.clip((1.0 - np.minimum(1.0, crest / 18.0)) * (1.0 - 0.35 * hi_r), 0.0, 1.0)

    needed_idx = {idx for idx, _w in sem_idx_weights} | {idx for idx, _w in char_idx_weights}
    cols_map: dict[int, Any] = {
        0: sub, 1: low_mid, 2: mid, 3: high, 4: bright, 5: dark, 6: ultra_high, 7: warm,
        8: tonal, 9: noisy, 10: clean, 11: dusty, 12: fast_attack, 13: slow_attack,
        14: punchy, 15: short, 16: long_f, 17: tight, 18: sustain, 19: dry, 20: wet, 21: saturated,
    }
    if needed_idx & {22, 23, 24, 25, 26, 27}:
        cats = [str(r[0][3]).lower() for r in active_rows]
        if 22 in needed_idx:
            b808 = np.fromiter((0.20 if c == "808" else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[22] = np.clip(0.38 * sub + 0.26 * sustain + 0.20 * tonal + 0.16 * (1.0 - short) - 0.25 * high + b808, 0.0, 1.2)
        if 23 in needed_idx:
            bkick = np.fromiter((0.20 if c == "kick" else 0.0 for c in cats), dtype=np.float64, count=n)
            slm = np.minimum(1.0, (sub_r + lm_r) / 0.70)
            cols_map[23] = np.clip(0.32 * slm + 0.26 * tight + 0.22 * short + 0.20 * fast_attack - 0.30 * sustain - 0.25 * high + bkick, 0.0, 1.2)
        if 24 in needed_idx:
            bhat = np.fromiter((0.20 if c == "hat" else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[24] = np.clip(0.48 * ultra_high + 0.27 * high + 0.15 * short + 0.10 * noisy - 0.30 * sub + bhat, 0.0, 1.2)
        if 25 in needed_idx:
            bsnr = np.fromiter((0.20 if c in ("snare", "clap") else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[25] = np.clip(0.32 * mid + 0.26 * noisy + 0.22 * short + 0.12 * fast_attack + 0.08 * (1.0 - ultra_high) - 0.30 * sub - 0.25 * ultra_high + bsnr, 0.0, 1.2)
        if 26 in needed_idx:
            bpad = np.fromiter((0.20 if c == "pad" else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[26] = np.clip(0.38 * slow_attack + 0.28 * long_f + 0.20 * sustain + 0.14 * tonal - 0.25 * short + bpad, 0.0, 1.2)
        if 27 in needed_idx:
            blead = np.fromiter((0.20 if c == "synth" else 0.0 for c in cats), dtype=np.float64, count=n)
            cols_map[27] = np.clip(0.34 * clean + 0.26 * tonal + 0.20 * bright + 0.12 * fast_attack + 0.08 * (1.0 - slow_attack) - 0.30 * noisy - 0.25 * sub - 0.20 * slow_attack + blead, 0.0, 1.2)

    sem_out: list[float] | None = None
    if sem_idx_weights:
        acc = np.zeros(n, dtype=np.float64)
        for idx, w in sem_idx_weights:
            acc += w * cols_map[idx]
        sem_out = acc.tolist()

    char_out: list[float] | None = None
    if char_idx_weights:
        acc_c = np.zeros(n, dtype=np.float64)
        for idx, w in char_idx_weights:
            acc_c += w * cols_map[idx]
        char_out = np.maximum(0.0, acc_c).tolist()

    return sem_out, char_out


def _perceptual_profile(row: sqlite3.Row, *, has_v2: bool | None = None) -> dict[str, float]:
    """Compute normalized `[0, 1]` perceptual acoustic & archetype features for a sample row."""
    if has_v2 is True:
        r_raw, flat_raw, decay_raw = row["rolloff_hz"], row["flatness"], row["decay_ms"]
    elif has_v2 is False:
        r_raw = flat_raw = decay_raw = None
    else:
        r_raw = _row_get(row, "rolloff_hz", None)
        flat_raw = _row_get(row, "flatness", None)
        decay_raw = _row_get(row, "decay_ms", None)
    return _perceptual_profile_vals(
        float(row["duration_sec"]),
        float(row["centroid_hz"]),
        float(row["sub_ratio"]),
        float(row["low_mid_ratio"]),
        float(row["mid_ratio"]),
        float(row["high_ratio"]),
        float(row["crest_db"]),
        float(row["attack_ms"]),
        float(row["tonality"]),
        str(row["category"]).lower(),
        r_raw,
        flat_raw,
        decay_raw,
    )


def _tokenize_query(query: str) -> tuple[list[str], list[str], list[str]]:
    """Split a natural-language query into `(raw_words, semantic_tokens, literal_tokens)`."""
    raw_words = [w for w in re.findall(r"[\w#\-]+", query.casefold()) if w]
    sem_tokens: list[str] = []
    lit_tokens: list[str] = []
    for raw in raw_words:
        canon = _TOKEN_SYNONYMS.get(raw, raw)
        if canon in SEMANTIC_DESCRIPTOR_WEIGHTS:
            sem_tokens.append(canon)
            continue
        # Handle compound tokens like "hi_hat" or "sub-808".
        parts = [p for p in re.split(r"[\-_]+", raw) if p]
        if len(parts) > 1:
            part_sems = [_TOKEN_SYNONYMS.get(p, p) for p in parts]
            if all(ps in SEMANTIC_DESCRIPTOR_WEIGHTS for ps in part_sems):
                sem_tokens.extend(part_sems)
                continue
        lit_tokens.append(raw)
    return raw_words, sem_tokens, lit_tokens


def _compile_semantic_weights(sem_tokens: list[str]) -> tuple[tuple[str, float], ...]:
    """Pre-merge per-token acoustic weights into a single flat feature-weight tuple once per query."""
    merged: dict[str, float] = {}
    weight_sum = 0.0
    for tok in sem_tokens:
        weights = SEMANTIC_DESCRIPTOR_WEIGHTS.get(tok)
        if not weights:
            continue
        pos_norm = sum(w for w in weights.values() if w > 0.0)
        scale = 1.0 / max(1.0, pos_norm)
        for feat_name, w in weights.items():
            merged[feat_name] = merged.get(feat_name, 0.0) + w * scale
        weight_sum += 1.0
    if weight_sum <= 0.0:
        return ()
    inv = 1.0 / weight_sum
    return tuple((k, v * inv) for k, v in merged.items())


def _semantic_query_score(
    row: sqlite3.Row,
    sem_tokens: list[str],
    *,
    compiled: tuple[tuple[str, float], ...] | None = None,
    has_v2: bool | None = None,
) -> float:
    """Score how well a sample's acoustic profile matches a list of semantic descriptor tokens."""
    weights = compiled if compiled is not None else _compile_semantic_weights(sem_tokens)
    if not weights:
        return 0.0
    prof = _perceptual_profile(row, has_v2=has_v2)
    return sum(w * prof.get(feat_name, 0.0) for feat_name, w in weights)


def _character_score(row: sqlite3.Row, character: str) -> float:
    c = character.strip().lower()
    if c == "dark":
        return max(0.0, 1.0 - row["centroid_hz"] / 3500.0)
    if c == "bright":
        return min(1.0, row["centroid_hz"] / 5000.0)
    if c == "punchy":
        return min(1.0, row["crest_db"] / 16.0) * (1.0 if row["attack_ms"] < 35.0 else 0.5)
    if c == "subby":
        return min(1.0, row["sub_ratio"] * 2.2)
    if c == "short":
        return max(0.0, 1.0 - row["duration_sec"] / 1.0)
    if c == "long":
        return min(1.0, row["duration_sec"] / 4.0)
    if c == "tonal":
        return float(row["tonality"])
    canon = _TOKEN_SYNONYMS.get(c, c)
    if canon in SEMANTIC_DESCRIPTOR_WEIGHTS:
        return max(0.0, _semantic_query_score(row, [canon]))
    return 0.0


def search_samples(
    *,
    query: str = "",
    category: str | None = None,
    key: str | None = None,
    bpm: float | None = None,
    bpm_min: float | None = None,
    bpm_max: float | None = None,
    bpm_tolerance: float = 6.0,
    allow_half_double_bpm: bool = True,
    strict_bpm: bool = False,
    character: str | None = None,
    duration_min: float | None = None,
    duration_max: float | None = None,
    similar_to: str | None = None,
    limit: int = 20,
    db_path: Path | None = None,
    semantic_mode: str = "auto",
    clap_backend: str = "auto",
    clap_provider: Any = None,
) -> dict[str, Any]:
    """Search the local semantic sample index by natural-language timbre, category, key, BPM, character, or audio similarity."""
    limit = _validate_int_arg("limit", limit, min_val=1, max_val=MAX_SEARCH_LIMIT)
    bpm_tolerance = _validate_finite_float_arg("bpm_tolerance", bpm_tolerance, min_val=0.0)
    if bpm is not None:
        bpm = _validate_finite_float_arg("bpm", bpm, min_val=0.0, exclusive_min=True)
    if bpm_min is not None:
        bpm_min = _validate_finite_float_arg("bpm_min", bpm_min, min_val=0.0)
    if bpm_max is not None:
        bpm_max = _validate_finite_float_arg("bpm_max", bpm_max, min_val=0.0)
    if duration_min is not None:
        duration_min = _validate_finite_float_arg("duration_min", duration_min, min_val=0.0)
    if duration_max is not None:
        duration_max = _validate_finite_float_arg("duration_max", duration_max, min_val=0.0)
    if semantic_mode not in {"auto", "acoustic", "clap", "literal"}:
        raise ValueError("semantic_mode must be 'auto', 'acoustic', 'clap', or 'literal'")
    if clap_backend not in {"auto", "onnx", "transformers", "none"}:
        raise ValueError("clap_backend must be 'auto', 'onnx', 'transformers', or 'none'")

    target_db = db_path or paths.sample_index_db_path()
    if not target_db.is_file():
        return {
            "ok": False,
            "error": "Sample library index has not been built yet. Run `audio_index_samples` first.",
            "db_path": str(target_db),
        }

    norm_category = _normalize_category(category)
    norm_key = normalize_note(key) if key else None
    if key and norm_key is None:
        raise ValueError(f"Could not parse musical key/note {key!r} (e.g. 'F#', 'C minor', 'Gb')")

    anchor_vec_v1: list[float] | None = None
    anchor_vec_v2: list[float] | None = None
    anchor_resolved: str | None = None
    anchor_path: Path | None = None
    if similar_to:
        anchor_path = Path(similar_to).expanduser().resolve()
        anchor_resolved = str(anchor_path)
        if not anchor_path.is_file():
            raise ValueError(f"similar_to file not found: {anchor_path}")

    # Determine BPM match requirement before SQL query so idx_samples_bpm is activated in SQL WHERE.
    pure_bpm_search = (
        bpm is not None
        and norm_category is None
        and not query.strip()
        and norm_key is None
        and not character
        and similar_to is None
    )
    require_bpm_match = bool(strict_bpm) or norm_category == "loop" or pure_bpm_search

    where: list[str] = []
    params: list[Any] = []
    if norm_category:
        where.append("category = ?")
        params.append(norm_category)
    if norm_key:
        where.append("root_note = ?")
        params.append(norm_key)
    if duration_min is not None:
        where.append("duration_sec >= ?")
        params.append(float(duration_min))
    if duration_max is not None:
        where.append("duration_sec <= ?")
        params.append(float(duration_max))
    if bpm_min is not None:
        where.append("bpm >= ?")
        params.append(float(bpm_min))
    if bpm_max is not None:
        where.append("bpm <= ?")
        params.append(float(bpm_max))
    if bpm is not None:
        eps = 1e-9
        lo1 = bpm - bpm_tolerance - eps
        hi1 = bpm + bpm_tolerance + eps
        if allow_half_double_bpm:
            lo_half = (bpm - bpm_tolerance) * 0.5 - eps
            hi_half = (bpm + bpm_tolerance) * 0.5 + eps
            lo_dbl = (bpm - bpm_tolerance) * 2.0 - eps
            hi_dbl = (bpm + bpm_tolerance) * 2.0 + eps
            bpm_cond = "((bpm BETWEEN ? AND ?) OR (bpm BETWEEN ? AND ?) OR (bpm BETWEEN ? AND ?))"
            bpm_params = [lo1, hi1, lo_half, hi_half, lo_dbl, hi_dbl]
        else:
            bpm_cond = "(bpm BETWEEN ? AND ?)"
            bpm_params = [lo1, hi1]
        if require_bpm_match:
            where.append(bpm_cond)
            params.extend(bpm_params)
        else:
            where.append(f"((bpm IS NULL AND LOWER(category) != 'loop') OR {bpm_cond})")
            params.extend(bpm_params)
    if anchor_resolved:
        where.append("path != ?")
        params.append(anchor_resolved)

    raw_words, sem_tokens, lit_tokens = _tokenize_query(query)
    q_words = [w for w in query.strip().casefold().split() if w]

    # Optional CLAP query text embedding (graceful fallback if unavailable).
    clap_query_vec: list[float] | None = None
    clap_rows: dict[str, bytes | memoryview] = {}
    want_clap = bool(query.strip()) and semantic_mode in {"auto", "clap"} and (clap_provider is not None or clap_backend != "none")

    base_cols = (
        "path, filename, folder, category, duration_sec, root_note, key_scale, bpm, "
        "centroid_hz, crest_db, sub_ratio, low_mid_ratio, mid_ratio, high_ratio, "
        "attack_ms, tonality, rms_dbfs"
    )
    has_v2_cols = False
    has_vec_v2 = False
    has_vec_v2_blob = False
    has_vec_blob = False

    def _inspect_and_fetch(ro_conn: sqlite3.Connection) -> tuple[bool, set[str], list[tuple[Any, ...]]]:
        nonlocal has_v2_cols, has_vec_v2, has_vec_v2_blob, has_vec_blob, clap_query_vec, clap_rows
        col_rows = ro_conn.execute("PRAGMA table_info(samples)").fetchall()
        if not col_rows:
            return False, set(), []
        cnames = {r["name"] for r in col_rows}
        has_v2_cols = {"rolloff_hz", "flatness", "decay_ms"}.issubset(cnames)
        has_vec_v2 = "feature_vec_v2" in cnames
        has_vec_v2_blob = "feature_vec_v2_blob" in cnames
        has_vec_blob = "feature_vec_blob" in cnames
        return True, cnames, []

    conn = _open_db(target_db, read_only=True)
    try:
        has_tbl, col_names, _ = _inspect_and_fetch(conn)
        if not has_tbl:
            return {
                "ok": False,
                "error": (
                    "Sample library index is empty or uninitialized (missing `samples` table). "
                    "Run `audio_index_samples` first."
                ),
                "db_path": str(target_db),
            }

        # Resolve anchor vectors from index cache when unchanged on disk (avoids redundant WAV decode).
        if anchor_path is not None and anchor_resolved is not None:
            try:
                st_a = anchor_path.stat()
                a_cols = ["mtime_ns", "size_bytes", "feature_vec"]
                if has_vec_v2:
                    a_cols.append("feature_vec_v2")
                if has_vec_blob:
                    a_cols.append("feature_vec_blob")
                if has_vec_v2_blob:
                    a_cols.append("feature_vec_v2_blob")
                a_row = conn.execute(
                    f"SELECT {', '.join(a_cols)} FROM samples WHERE path = ?",
                    (anchor_resolved,),
                ).fetchone()
                if a_row is not None and a_row["mtime_ns"] == st_a.st_mtime_ns and a_row["size_bytes"] == st_a.st_size:
                    if has_vec_blob and a_row["feature_vec_blob"]:
                        v1_c = _decode_vec_blob(a_row["feature_vec_blob"])
                        if len(v1_c) == 8:
                            anchor_vec_v1 = v1_c
                    if anchor_vec_v1 is None and a_row["feature_vec"]:
                        v1_j = json.loads(a_row["feature_vec"])
                        if isinstance(v1_j, list) and len(v1_j) == 8:
                            anchor_vec_v1 = [float(x) for x in v1_j]
                    if has_vec_v2_blob and a_row["feature_vec_v2_blob"]:
                        v2_c = _decode_vec_blob(a_row["feature_vec_v2_blob"])
                        if len(v2_c) == FEATURE_VEC_V2_DIM:
                            anchor_vec_v2 = v2_c
                    if anchor_vec_v2 is None and has_vec_v2 and a_row["feature_vec_v2"]:
                        v2_j = json.loads(a_row["feature_vec_v2"])
                        if isinstance(v2_j, list) and len(v2_j) == FEATURE_VEC_V2_DIM:
                            anchor_vec_v2 = [float(x) for x in v2_j]
            except (OSError, sqlite3.Error, ValueError, TypeError):
                anchor_vec_v1 = None
                anchor_vec_v2 = None
            if anchor_vec_v1 is None or anchor_vec_v2 is None:
                anchor_feat = _extract_features(anchor_path)
                anchor_vec_v1 = anchor_feat["feature_vec"]
                anchor_vec_v2 = anchor_feat["feature_vec_v2"]

        # Lazy schema migration + BLOB backfill on read when similar_to runs on an older DB without blob columns.
        backfill_attempted = False
        if anchor_vec_v1 is not None and ((not has_vec_v2_blob) or (not has_vec_blob)):
            backfill_attempted = True
            conn.close()
            _backfill_vec_blobs_best_effort(target_db)
            conn = _open_db(target_db, read_only=True)
            _inspect_and_fetch(conn)

        # Check quickly whether CLAP embeddings actually exist before deciding fast-path eligibility.
        has_clap_rows = False
        if want_clap:
            try:
                has_clap_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='clap_embeddings'"
                ).fetchone()
                if has_clap_tbl:
                    has_clap_rows = conn.execute("SELECT 1 FROM clap_embeddings LIMIT 1").fetchone() is not None
            except sqlite3.Error:
                has_clap_rows = False

        # Narrow fast-path for `similar_to` (pure or combined with acoustic semantic `query`):
        # fetches ONLY 3 tiny columns (rowid + float32 BLOBs), computes batch M @ q, then uses
        # mathematically exact upper-bound pruning to hydrate full metadata solely for top-K
        # candidates (avoiding scanning 20k TEXT/metadata columns on combined queries!).
        narrow_sem_query = (
            bool(q_words)
            and semantic_mode in {"auto", "acoustic"}
            and not lit_tokens
            and bool(sem_tokens)
            and not has_clap_rows
        )
        if (
            anchor_vec_v1 is not None
            and anchor_vec_v2 is not None
            and has_vec_v2_blob
            and has_vec_blob
            and (not q_words or narrow_sem_query)
            and not character
        ):
            expected_v2_bytes = FEATURE_VEC_V2_DIM * 4
            expected_v1_bytes = len(anchor_vec_v1) * 4
            narrow_cols = (
                "rowid, feature_vec_v2_blob, feature_vec_blob, bpm, category"
                if bpm is not None
                else "rowid, feature_vec_v2_blob, feature_vec_blob"
            )
            narrow_sql = f"SELECT {narrow_cols} FROM samples"
            if where:
                narrow_sql += " WHERE " + " AND ".join(where)
            raw_cur = conn.cursor()
            raw_cur.row_factory = None
            narrow_rows = raw_cur.execute(narrow_sql, params).fetchall()

            def _extract_narrow_blobs(
                n_rows: list[tuple[Any, ...]],
            ) -> tuple[
                bool,
                bool,
                list[int],
                list[bytes | bytearray | memoryview],
                list[bytes | bytearray | memoryview],
                list[float],
            ]:
                rowids_out: list[int] = []
                v2_out: list[bytes | bytearray | memoryview] = []
                v1_out: list[bytes | bytearray | memoryview] = []
                bpm_b_out: list[float] = []
                for r in n_rows:
                    b2 = r[1]
                    b1 = r[2]
                    if b2 is None or b1 is None:
                        return True, False, [], [], [], []
                    if (
                        not isinstance(b2, (bytes, bytearray, memoryview))
                        or len(b2) != expected_v2_bytes
                        or not isinstance(b1, (bytes, bytearray, memoryview))
                        or len(b1) != expected_v1_bytes
                    ):
                        return False, False, [], [], [], []
                    if bpm is not None:
                        rbpm = r[3]
                        if rbpm is None:
                            if require_bpm_match or str(r[4]).lower() == "loop":
                                continue
                            bpm_b_out.append(0.0)
                        else:
                            best_diff = abs(rbpm - bpm)
                            if allow_half_double_bpm:
                                d2 = abs(rbpm * 2.0 - bpm)
                                d05 = abs(rbpm * 0.5 - bpm)
                                if d2 < best_diff:
                                    best_diff = d2
                                if d05 < best_diff:
                                    best_diff = d05
                            if best_diff > bpm_tolerance:
                                continue
                            bpm_b_out.append(0.5 + max(0.0, 1.0 - best_diff / max(1.0, bpm_tolerance)))
                    rowids_out.append(r[0])
                    v2_out.append(b2)
                    v1_out.append(b1)
                return False, True, rowids_out, v2_out, v1_out, bpm_b_out

            has_null_blob, all_valid_blobs, filt_rowids, v2_blobs_n, v1_blobs_n, bpm_bonuses = (
                _extract_narrow_blobs(narrow_rows)
            )
            if has_null_blob and not backfill_attempted:
                backfill_attempted = True
                conn.close()
                if _backfill_vec_blobs_best_effort(target_db):
                    conn = _open_db(target_db, read_only=True)
                    _inspect_and_fetch(conn)
                    raw_cur = conn.cursor()
                    raw_cur.row_factory = None
                    narrow_rows = raw_cur.execute(narrow_sql, params).fetchall()
                    has_null_blob, all_valid_blobs, filt_rowids, v2_blobs_n, v1_blobs_n, bpm_bonuses = (
                        _extract_narrow_blobs(narrow_rows)
                    )
                else:
                    conn = _open_db(target_db, read_only=True)
                    _inspect_and_fetch(conn)

            if all_valid_blobs:
                total_m = len(filt_rowids)
                fast_mode = "acoustic" if narrow_sem_query else semantic_mode
                if total_m == 0:
                    return {
                        "ok": True,
                        "db_path": str(target_db),
                        "search_mode": fast_mode,
                        "total_matches": 0,
                        "returned": 0,
                        "results": [],
                    }

                dots2_n = _batch_dot_float32_blobs(v2_blobs_n, anchor_vec_v2, FEATURE_VEC_V2_DIM)
                dots1_n = _batch_dot_float32_blobs(v1_blobs_n, anchor_vec_v1, len(anchor_vec_v1))
                narrow_compiled_sem = _compile_semantic_weights_indexed(sem_tokens) if narrow_sem_query else ()
                hydrate_cols = base_cols + (", rolloff_hz, flatness, decay_ms" if has_v2_cols else "")

                def _hydrate_by_rowids(rids: list[int]) -> dict[int, tuple[Any, ...]]:
                    out_h: dict[int, tuple[Any, ...]] = {}
                    # Stay well under SQLite's 999 host-parameter limit per IN clause.
                    for off in range(0, len(rids), 800):
                        chunk = rids[off : off + 800]
                        ph_c = ",".join("?" * len(chunk))
                        for hr in raw_cur.execute(
                            f"SELECT rowid, {hydrate_cols} FROM samples WHERE rowid IN ({ph_c})",
                            chunk,
                        ).fetchall():
                            out_h[hr[0]] = hr[1:]
                    return out_h

                cand_scored: list[tuple[float, int, float]]
                hydrated: dict[int, tuple[Any, ...]]
                if narrow_compiled_sem:
                    # Exact upper-bound pruning: every perceptual feature is in [0, 1] (category
                    # cues 22..27 in [0, 1.2]), so `base + max_sem_bonus` strictly upper-bounds
                    # every row's exact score. Hydrate top seed, compute exact K-th threshold,
                    # then hydrate ONLY survivors whose upper bound can reach or tie K-th!
                    max_sem_bonus = sum(
                        w * (1.2 if idx >= 22 else 1.0) for idx, w in narrow_compiled_sem if w > 0.0
                    ) * 0.6
                    try:
                        import numpy as np

                        d2_arr = np.asarray(dots2_n, dtype=np.float64)
                        d1_arr = np.asarray(dots1_n, dtype=np.float64)
                        sim_arr = np.round(0.85 * d2_arr + 0.15 * d1_arr, 4)
                        base_arr = sim_arr * 2.0
                        if bpm_bonuses:
                            base_arr = base_arr + np.asarray(bpm_bonuses, dtype=np.float64) * 0.3

                        k_seed = min(total_m, max(limit * 8, 256))
                        if total_m > k_seed:
                            seed_idx = np.argpartition(-base_arr, k_seed - 1)[:k_seed].tolist()
                        else:
                            seed_idx = list(range(total_m))

                        seed_rids = [filt_rowids[i] for i in seed_idx]
                        hydrated = _hydrate_by_rowids(seed_rids)
                        seed_valid_idx = [i for i in seed_idx if filt_rowids[i] in hydrated]
                        seed_hrows = [hydrated[filt_rowids[i]] for i in seed_valid_idx]
                        seed_sem = _batch_sem_scores_hydrated_np(seed_hrows, narrow_compiled_sem, has_v2_cols)
                        seed_scores = np.asarray([base_arr[i] for i in seed_valid_idx], dtype=np.float64) + seed_sem * 0.6

                        cand_scored = [
                            (float(seed_scores[pos]), filt_rowids[i], float(sim_arr[i]))
                            for pos, i in enumerate(seed_valid_idx)
                        ]
                        if total_m > k_seed and len(seed_scores) >= limit:
                            kth_exact = -float(np.partition(-seed_scores, limit - 1)[limit - 1])
                            seed_set = set(seed_idx)
                            surv_all = np.flatnonzero(base_arr + max_sem_bonus >= kth_exact - 1e-9).tolist()
                            extra_idx = [i for i in surv_all if i not in seed_set]
                            if extra_idx:
                                extra_rids = [filt_rowids[i] for i in extra_idx]
                                extra_hyd = _hydrate_by_rowids(extra_rids)
                                hydrated.update(extra_hyd)
                                extra_valid_idx = [i for i in extra_idx if filt_rowids[i] in hydrated]
                                if extra_valid_idx:
                                    extra_hrows = [hydrated[filt_rowids[i]] for i in extra_valid_idx]
                                    extra_sem = _batch_sem_scores_hydrated_np(
                                        extra_hrows, narrow_compiled_sem, has_v2_cols
                                    )
                                    for pos, i in enumerate(extra_valid_idx):
                                        cand_scored.append(
                                            (
                                                float(base_arr[i] + float(extra_sem[pos]) * 0.6),
                                                filt_rowids[i],
                                                float(sim_arr[i]),
                                            )
                                        )
                    except ImportError:
                        # Pure-stdlib exact branch-and-bound fallback.
                        base_list = [
                            (
                                round(0.85 * dots2_n[i] + 0.15 * dots1_n[i], 4),
                                bpm_bonuses[i] if bpm_bonuses else 0.0,
                                i,
                            )
                            for i in range(total_m)
                        ]
                        base_list.sort(key=lambda t: -(t[0] * 2.0 + t[1] * 0.3))
                        hydrated = {}
                        cand_scored = []
                        k_seed = min(total_m, max(limit * 8, 256))
                        seed_slice = base_list[:k_seed]
                        hydrated.update(_hydrate_by_rowids([filt_rowids[t[2]] for t in seed_slice]))

                        def _score_py(sv: float, bb: float, rid_x: int) -> float:
                            hr = hydrated[rid_x]
                            prof_n = _perceptual_profile_tuple(
                                hr[4], hr[8], hr[10], hr[11], hr[12], hr[13], hr[9], hr[14], hr[15], str(hr[3]).lower(),
                                hr[17] if has_v2_cols else None,
                                hr[18] if has_v2_cols else None,
                                hr[19] if has_v2_cols else None,
                            )
                            sem_b = sum(w * prof_n[fi] for fi, w in narrow_compiled_sem) * 0.6
                            return sv * 2.0 + bb * 0.3 + sem_b

                        for sv, bb, idx_i in seed_slice:
                            rid_i = filt_rowids[idx_i]
                            if rid_i in hydrated:
                                cand_scored.append((_score_py(sv, bb, rid_i), rid_i, sv))
                        if total_m > k_seed and len(cand_scored) >= limit:
                            kth_exact = heapq.nsmallest(limit, cand_scored, key=lambda e: -e[0])[-1][0]
                            extra_slice = [
                                t for t in base_list[k_seed:] if (t[0] * 2.0 + t[1] * 0.3 + max_sem_bonus) >= kth_exact - 1e-9
                            ]
                            if extra_slice:
                                hydrated.update(_hydrate_by_rowids([filt_rowids[t[2]] for t in extra_slice]))
                                for sv, bb, idx_i in extra_slice:
                                    rid_i = filt_rowids[idx_i]
                                    if rid_i in hydrated:
                                        cand_scored.append((_score_py(sv, bb, rid_i), rid_i, sv))
                else:
                    # Pure `similar_to` (no semantic query): O(N) argpartition directly on similarity!
                    try:
                        import numpy as np

                        d2_arr = np.asarray(dots2_n, dtype=np.float64)
                        d1_arr = np.asarray(dots1_n, dtype=np.float64)
                        sim_arr = np.round(0.85 * d2_arr + 0.15 * d1_arr, 4)
                        sc_arr = sim_arr * 2.0
                        if bpm_bonuses:
                            sc_arr = sc_arr + np.asarray(bpm_bonuses, dtype=np.float64) * 0.3
                        k_cand = min(total_m, max(limit * 4, 64))
                        if total_m > k_cand:
                            part = np.argpartition(-sc_arr, k_cand - 1)[:k_cand]
                            kth_score = float(np.partition(-sc_arr, min(limit, total_m) - 1)[min(limit, total_m) - 1])
                            tie_idx = np.flatnonzero(sc_arr >= -kth_score - 1e-9)
                            if len(tie_idx) <= max(limit * 8, 256):
                                cand_indices = tie_idx.tolist()
                            else:
                                cand_indices = part.tolist()
                        else:
                            cand_indices = list(range(total_m))
                        cand_scored = [
                            (float(sc_arr[i]), filt_rowids[i], float(sim_arr[i]))
                            for i in cand_indices
                        ]
                    except ImportError:
                        cand_scored = []
                        for i, rid in enumerate(filt_rowids):
                            sv = round(0.85 * dots2_n[i] + 0.15 * dots1_n[i], 4)
                            bb = bpm_bonuses[i] if bpm_bonuses else 0.0
                            cand_scored.append((sv * 2.0 + bb * 0.3, rid, sv))
                        k_cand = min(total_m, max(limit * 4, 64))
                        if total_m > k_cand:
                            cand_scored = heapq.nsmallest(k_cand, cand_scored, key=lambda e: -e[0])
                    hydrated = _hydrate_by_rowids([c[1] for c in cand_scored])

                ranked_cands = [
                    (sc_val, hydrated[rid][1], rid, sim_val)
                    for sc_val, rid, sim_val in cand_scored
                    if rid in hydrated
                ]
                top_cands = heapq.nsmallest(limit, ranked_cands, key=lambda e: (-e[0], e[1]))
                fast_results: list[dict[str, Any]] = []
                for sc_val, _fn, rid, sim_val in top_cands:
                    hrow = hydrated[rid]
                    item_f: dict[str, Any] = {
                        "path": hrow[0],
                        "filename": hrow[1],
                        "folder": hrow[2],
                        "category": hrow[3],
                        "duration_sec": hrow[4],
                        "root_note": hrow[5],
                        "key_scale": hrow[6],
                        "bpm": hrow[7],
                        "centroid_hz": hrow[8],
                        "crest_db": hrow[9],
                        "sub_ratio": hrow[10],
                        "rms_dbfs": hrow[16],
                        "score": round(sc_val, 4),
                        "similarity": sim_val,
                    }
                    if has_v2_cols:
                        if hrow[17] is not None:
                            item_f["rolloff_hz"] = hrow[17]
                        if hrow[18] is not None:
                            item_f["flatness"] = hrow[18]
                        if hrow[19] is not None:
                            item_f["decay_ms"] = hrow[19]
                    fast_results.append(item_f)
                return {
                    "ok": True,
                    "db_path": str(target_db),
                    "search_mode": fast_mode,
                    "total_matches": total_m,
                    "returned": len(fast_results),
                    "results": fast_results,
                }

        omit_json_vecs = False
        if anchor_vec_v1 is not None and not backfill_attempted and has_vec_v2_blob and has_vec_blob:
            exp_v2_len = FEATURE_VEC_V2_DIM * 4
            exp_v1_len = len(anchor_vec_v1) * 4
            probe_sql = (
                "SELECT 1 FROM samples WHERE "
                "(feature_vec_v2 IS NOT NULL AND (feature_vec_v2_blob IS NULL OR length(feature_vec_v2_blob) != ?)) "
                "OR (feature_vec IS NOT NULL AND (feature_vec_blob IS NULL OR length(feature_vec_blob) != ?)) "
                "LIMIT 1"
            )
            probe_null = conn.execute(probe_sql, (exp_v2_len, exp_v1_len)).fetchone()
            if probe_null is not None:
                conn.close()
                backfilled = _backfill_vec_blobs_best_effort(target_db)
                conn = _open_db(target_db, read_only=True)
                _inspect_and_fetch(conn)
                if backfilled:
                    probe_null = conn.execute(probe_sql, (exp_v2_len, exp_v1_len)).fetchone()
            # When zero NULL/mismatched BLOBs exist, omit redundant TEXT JSON columns
            # (feature_vec, feature_vec_v2) so combined similar_to + query avoids allocating
            # tens of thousands of unused JSON strings.
            omit_json_vecs = probe_null is None

        select_cols = base_cols
        if has_v2_cols:
            select_cols += ", rolloff_hz, flatness, decay_ms"
        col_cursor = 20 if has_v2_cols else 17
        vec_v1_idx: int | None = None
        vec_v2_idx: int | None = None
        vec_v1_blob_idx: int | None = None
        vec_v2_blob_idx: int | None = None
        if anchor_vec_v1 is not None:
            if not omit_json_vecs:
                vec_v1_idx = col_cursor
                select_cols += ", feature_vec"
                col_cursor += 1
                if has_vec_v2:
                    vec_v2_idx = col_cursor
                    select_cols += ", feature_vec_v2"
                    col_cursor += 1
            if has_vec_v2_blob:
                vec_v2_blob_idx = col_cursor
                select_cols += ", feature_vec_v2_blob"
                col_cursor += 1
            if has_vec_blob:
                vec_v1_blob_idx = col_cursor
                select_cols += ", feature_vec_blob"
                col_cursor += 1

        sql = f"SELECT {select_cols} FROM samples"
        if where:
            sql += " WHERE " + " AND ".join(where)
        raw_cur = conn.cursor()
        raw_cur.row_factory = None
        rows = raw_cur.execute(sql, params).fetchall()
        if want_clap and rows:
            try:
                has_clap_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='clap_embeddings'"
                ).fetchone()
                if has_clap_tbl:
                    clap_raw = conn.execute("SELECT path, vec FROM clap_embeddings").fetchall()
                    if clap_raw:
                        provider, _backend_used = _resolve_clap_provider(clap_backend, clap_provider)
                        if provider is not None:
                            try:
                                clap_query_vec = _l2_normalize([float(x) for x in provider.embed_text(query.strip())])
                                clap_rows = {r["path"]: r["vec"] for r in clap_raw}
                            except Exception as exc:  # noqa: BLE001
                                log.info("CLAP text query failed (%s); falling back to 40-D acoustic search", exc)
            except sqlite3.Error:
                pass
    finally:
        conn.close()

    need_haystack = bool(q_words) and (semantic_mode == "literal" or bool(lit_tokens) or not sem_tokens)
    need_fn_hay = bool(q_words) and (need_haystack or anchor_vec_v1 is None)

    eligible: list[tuple[tuple[Any, ...], float, str, str]] = []
    if bpm is None and not need_haystack and not need_fn_hay:
        eligible = [(row, 0.0, "", "") for row in rows]
    else:
        for row in rows:
            if anchor_resolved and row[0] == anchor_resolved:
                continue
            bpm_bonus = 0.0
            if bpm is not None:
                rbpm = row[7]
                if rbpm is None:
                    if require_bpm_match or str(row[3]).lower() == "loop":
                        continue
                    bpm_bonus = 0.0
                else:
                    best_diff = abs(rbpm - bpm)
                    if allow_half_double_bpm:
                        d2 = abs(rbpm * 2.0 - bpm)
                        d05 = abs(rbpm * 0.5 - bpm)
                        if d2 < best_diff:
                            best_diff = d2
                        if d05 < best_diff:
                            best_diff = d05
                    if best_diff > bpm_tolerance:
                        continue
                    bpm_bonus = 0.5 + max(0.0, 1.0 - best_diff / max(1.0, bpm_tolerance))
            fn_hay = f"{row[1]} {row[2]}".casefold() if need_fn_hay else ""
            haystack = f"{fn_hay} {row[3]} {row[5] or ''}".casefold() if need_haystack else ""
            eligible.append((row, bpm_bonus, haystack, fn_hay))

    # Decide effective search strategy while preserving 100% literal precision on named packs.
    effective_mode = semantic_mode
    active_rows = eligible
    if q_words:
        if semantic_mode == "literal":
            active_rows = [item for item in eligible if all(w in item[2] for w in q_words)]
        elif semantic_mode == "auto":
            if lit_tokens:
                lit_matched = [item for item in eligible if all(w in item[2] for w in lit_tokens)]
                if lit_matched:
                    active_rows = lit_matched
                    effective_mode = "hybrid" if sem_tokens else "literal"
                elif clap_query_vec is not None:
                    active_rows = eligible
                    effective_mode = "clap"
                else:
                    active_rows = []
                    effective_mode = "hybrid" if sem_tokens else "literal"
            elif sem_tokens:
                active_rows = eligible
                effective_mode = "clap" if clap_query_vec is not None else "acoustic"
            elif clap_query_vec is not None:
                active_rows = eligible
                effective_mode = "clap"
            else:
                active_rows = [item for item in eligible if all(w in item[2] for w in q_words)]
                effective_mode = "literal"
        elif semantic_mode == "clap":
            effective_mode = "clap" if clap_query_vec is not None else "acoustic"
        else:
            effective_mode = "acoustic"

    compiled_sem_idx = _compile_semantic_weights_indexed(sem_tokens) if sem_tokens else ()
    raw_cat_syns = frozenset(
        c
        for w in raw_words
        for c in (_TOKEN_SYNONYMS.get(w, w), _normalize_category(w) or w)
    )
    query_implied_cat: str | None = None
    if (
        norm_category is None
        and len(raw_words) == 1
        and effective_mode != "literal"
        and similar_to is None
        and clap_query_vec is None
    ):
        cand_cat = _normalize_category(raw_words[0])
        if cand_cat in _CANONICAL_CATEGORIES:
            query_implied_cat = cand_cat
    has_implied_cat_matches = bool(
        query_implied_cat
        and any(
            str(r[3]).lower() == query_implied_cat or raw_words[0] in fn_h
            for r, _bb, _h, fn_h in active_rows
        )
    )
    inv_raw_len = 1.0 / max(1, len(raw_words))
    inv_q_len = 1.0 / max(1, len(q_words))
    clap_weight = 2.6 if semantic_mode == "clap" else 1.8
    clap_dim = len(clap_query_vec) if clap_query_vec is not None else 0
    char_key = character.strip().lower() if character else ""
    char_compiled_idx: tuple[tuple[int, float], ...] = ()
    if char_key and char_key not in ("dark", "bright", "punchy", "subby", "short", "long", "tonal"):
        c_canon = _TOKEN_SYNONYMS.get(char_key, char_key)
        if c_canon in SEMANTIC_DESCRIPTOR_WEIGHTS:
            char_compiled_idx = _compile_semantic_weights_indexed([c_canon])

    n_active = len(active_rows)

    # Batch vectorized perceptual scoring for large result sets (>= 64 rows) when NumPy is installed.
    batch_sem_scores: list[float] | None = None
    batch_char_scores: list[float] | None = None
    if n_active >= 64 and ((q_words and effective_mode != "literal" and compiled_sem_idx) or char_compiled_idx):
        try:
            batch_sem_scores, batch_char_scores = _batch_perceptual_scores_np(
                active_rows,
                compiled_sem_idx if (q_words and effective_mode != "literal") else (),
                char_compiled_idx,
                has_v2_cols,
            )
        except ImportError:
            batch_sem_scores = None
            batch_char_scores = None

    # Batch float32 matrix dot-product M @ q for vector similarity (`similar_to`)!
    batch_v2_sim: list[float | None] | None = None
    batch_v1_sim: list[float | None] | None = None
    all_v2_blob_hit = False
    all_v1_blob_hit = False
    if anchor_vec_v1 is not None and n_active > 0:
        expected_v2_bytes = FEATURE_VEC_V2_DIM * 4
        expected_v1_bytes = len(anchor_vec_v1) * 4

        if vec_v2_blob_idx is not None and anchor_vec_v2 is not None:
            v2_blobs: list[bytes | bytearray | memoryview] = []
            v2_pos: list[int] = []
            for idx_a, item in enumerate(active_rows):
                raw_b = item[0][vec_v2_blob_idx]
                if isinstance(raw_b, (bytes, bytearray, memoryview)) and len(raw_b) == expected_v2_bytes:
                    v2_blobs.append(raw_b)
                    v2_pos.append(idx_a)
            if v2_blobs:
                dots2 = _batch_dot_float32_blobs(v2_blobs, anchor_vec_v2, FEATURE_VEC_V2_DIM)
                if len(v2_blobs) == n_active:
                    batch_v2_sim = dots2  # type: ignore[assignment]
                    all_v2_blob_hit = True
                else:
                    batch_v2_sim = [None] * n_active
                    for pos_i, dot_val in zip(v2_pos, dots2):
                        batch_v2_sim[pos_i] = dot_val

        if vec_v1_blob_idx is not None:
            v1_blobs: list[bytes | bytearray | memoryview] = []
            v1_pos: list[int] = []
            for idx_a, item in enumerate(active_rows):
                raw_b1 = item[0][vec_v1_blob_idx]
                if isinstance(raw_b1, (bytes, bytearray, memoryview)) and len(raw_b1) == expected_v1_bytes:
                    v1_blobs.append(raw_b1)
                    v1_pos.append(idx_a)
            if v1_blobs:
                dots1 = _batch_dot_float32_blobs(v1_blobs, anchor_vec_v1, len(anchor_vec_v1))
                if len(v1_blobs) == n_active:
                    batch_v1_sim = dots1  # type: ignore[assignment]
                    all_v1_blob_hit = True
                else:
                    batch_v1_sim = [None] * n_active
                    for pos_i, dot_val in zip(v1_pos, dots1):
                        batch_v1_sim[pos_i] = dot_val

    # Batch CLAP float32 BLOB dot-product when CLAP query vector is active.
    batch_clap_sim: dict[str, float] = {}
    if clap_query_vec is not None and clap_rows:
        expected_clap_bytes = clap_dim * 4
        c_blobs: list[bytes | bytearray | memoryview] = []
        c_paths: list[str] = []
        for cp, raw_cb in clap_rows.items():
            if isinstance(raw_cb, (bytes, bytearray, memoryview)) and len(raw_cb) == expected_clap_bytes:
                c_blobs.append(raw_cb)
                c_paths.append(cp)
            else:
                decoded = _decode_vec_blob(raw_cb)
                if len(decoded) == clap_dim:
                    batch_clap_sim[cp] = round(_cosine(clap_query_vec, decoded), 4)
        if c_blobs:
            c_dots = _batch_dot_float32_blobs(c_blobs, clap_query_vec, clap_dim)
            for cp, cd in zip(c_paths, c_dots):
                batch_clap_sim[cp] = round(cd, 4)

    # Fast-path top-K selection when similar_to runs over rows with v2 BLOBs but missing v1 BLOBs (e.g. read-only DB):
    # upper-bound pruning avoids decoding 20k legacy JSON `feature_vec` strings while staying 100% mathematically exact!
    defer_v1_json = (
        anchor_vec_v1 is not None
        and vec_v1_idx is not None
        and batch_v2_sim is not None
        and batch_v1_sim is None
        and n_active > max(limit * 4, 256)
    )

    ranked: list[tuple[float, str, tuple[Any, ...], float | None, float | None]] = []
    deferred_candidates: list[tuple[float, str, tuple[Any, ...], float, float, float | None]] = []
    vectorized_sim_done = False

    # Vectorized NumPy top-K fast path for combined `similar_to + query` when all BLOBs are valid.
    if (
        anchor_vec_v1 is not None
        and all_v2_blob_hit
        and all_v1_blob_hit
        and batch_v2_sim is not None
        and batch_v1_sim is not None
        and clap_query_vec is None
        and (not char_key or batch_char_scores is not None)
        and (not (q_words and effective_mode != "literal" and compiled_sem_idx) or batch_sem_scores is not None)
        and n_active >= 64
    ):
        try:
            import numpy as np

            d2_arr = np.asarray(batch_v2_sim, dtype=np.float64)
            d1_arr = np.asarray(batch_v1_sim, dtype=np.float64)
            sim_arr = np.round(0.85 * d2_arr + 0.15 * d1_arr, 4)
            sc_arr = sim_arr * 2.0
            if bpm is not None:
                sc_arr = sc_arr + np.fromiter((it[1] for it in active_rows), dtype=np.float64, count=n_active) * 0.3
            if batch_sem_scores is not None:
                sc_arr = sc_arr + np.asarray(batch_sem_scores, dtype=np.float64) * 0.6
            if batch_char_scores is not None:
                sc_arr = sc_arr + np.asarray(batch_char_scores, dtype=np.float64) * 1.5
            k_cand = min(n_active, max(limit * 4, 64))
            if n_active > k_cand:
                part = np.argpartition(-sc_arr, k_cand - 1)[:k_cand]
                kth_neg = float(np.partition(-sc_arr, min(limit, n_active) - 1)[min(limit, n_active) - 1])
                tie_idx = np.flatnonzero(sc_arr >= -kth_neg - 1e-9)
                cand_indices = tie_idx.tolist() if len(tie_idx) <= max(limit * 8, 256) else part.tolist()
            else:
                cand_indices = list(range(n_active))
            ranked = [
                (float(sc_arr[ci]), active_rows[ci][0][1], active_rows[ci][0], float(sim_arr[ci]), None)
                for ci in cand_indices
            ]
            total_matches = n_active
            vectorized_sim_done = True
        except ImportError:
            vectorized_sim_done = False

    if not vectorized_sim_done:
        for idx_a, (row, bpm_bonus, _haystack, fn_hay) in enumerate(active_rows):
            score = 1.0 + bpm_bonus
            cat_lo = str(row[3]).lower()
            prof_t: tuple[float, ...] | None = None

            # Hybrid acoustic-semantic + literal filename bonus + optional CLAP cosine similarity.
            sem_score: float | None = None
            clap_sim: float | None = None
            if q_words and effective_mode != "literal":
                literal_hits = sum(1 for w in raw_words if w in fn_hay)
                cat_hit = 1 if cat_lo in raw_cat_syns else 0
                cat_bonus = 0.60 if (query_implied_cat and cat_lo == query_implied_cat) else (0.18 * cat_hit)
                filename_bonus = (0.55 * literal_hits * inv_raw_len) + cat_bonus
                if compiled_sem_idx:
                    if batch_sem_scores is not None:
                        sem_score = batch_sem_scores[idx_a]
                    else:
                        prof_t = _perceptual_profile_tuple(
                            row[4], row[8], row[10], row[11], row[12], row[13], row[9], row[14], row[15], cat_lo,
                            row[17] if has_v2_cols else None,
                            row[18] if has_v2_cols else None,
                            row[19] if has_v2_cols else None,
                        )
                        sem_score = sum(w * prof_t[fi] for fi, w in compiled_sem_idx)
                    # Relevance floor: exclude clearly unrelated samples from polluting query tails.
                    if similar_to is None and clap_query_vec is None:
                        if query_implied_cat is not None:
                            if cat_lo != query_implied_cat and literal_hits == 0:
                                floor = 0.50 if has_implied_cat_matches else 0.32
                                if sem_score < floor:
                                    continue
                        elif effective_mode in ("acoustic", "hybrid") and literal_hits == 0 and cat_hit == 0:
                            if sem_score < 0.18:
                                continue
                    score += sem_score * 2.4 + filename_bonus
                else:
                    if (
                        query_implied_cat is not None
                        and similar_to is None
                        and clap_query_vec is None
                        and cat_lo != query_implied_cat
                        and literal_hits == 0
                    ):
                        continue
                    score += filename_bonus
                if clap_query_vec is not None:
                    cs = batch_clap_sim.get(row[0])
                    if cs is not None:
                        clap_sim = cs
                        score += clap_sim * clap_weight
            elif q_words:
                exact_hits = sum(1 for w in q_words if w in fn_hay)
                score += 0.35 * (exact_hits * inv_q_len)

            char_bonus = 0.0
            if char_key:
                if char_key == "dark":
                    c_sc = max(0.0, 1.0 - row[8] / 3500.0)
                elif char_key == "bright":
                    c_sc = min(1.0, row[8] / 5000.0)
                elif char_key == "punchy":
                    c_sc = min(1.0, row[9] / 16.0) * (1.0 if row[14] < 35.0 else 0.5)
                elif char_key == "subby":
                    c_sc = min(1.0, row[10] * 2.2)
                elif char_key == "short":
                    c_sc = max(0.0, 1.0 - row[4] / 1.0)
                elif char_key == "long":
                    c_sc = min(1.0, row[4] / 4.0)
                elif char_key == "tonal":
                    c_sc = float(row[15])
                elif char_compiled_idx:
                    if batch_char_scores is not None:
                        c_sc = batch_char_scores[idx_a]
                    else:
                        if prof_t is None:
                            prof_t = _perceptual_profile_tuple(
                                row[4], row[8], row[10], row[11], row[12], row[13], row[9], row[14], row[15], cat_lo,
                                row[17] if has_v2_cols else None,
                                row[18] if has_v2_cols else None,
                                row[19] if has_v2_cols else None,
                            )
                        c_sc = max(0.0, sum(w * prof_t[fi] for fi, w in char_compiled_idx))
                else:
                    c_sc = 0.0
                char_bonus = c_sc * 1.5

            sim: float | None = None
            if anchor_vec_v1 is not None:
                v2_sim = batch_v2_sim[idx_a] if batch_v2_sim is not None else None
                v1_sim = batch_v1_sim[idx_a] if batch_v1_sim is not None else None
                base_extra = bpm_bonus * 0.3 + (sem_score * 0.6 if sem_score is not None else 0.0) + char_bonus

                if defer_v1_json and v2_sim is not None and v1_sim is None:
                    upper_score = (0.85 * v2_sim + 0.15) * 2.0 + base_extra
                    deferred_candidates.append((upper_score, row[1], row, v2_sim, base_extra, clap_sim))
                    continue

                if v1_sim is None:
                    if vec_v1_idx is not None and row[vec_v1_idx]:
                        v1_sim = _cosine(anchor_vec_v1, json.loads(row[vec_v1_idx]))
                    else:
                        v1_sim = 0.0
                if v2_sim is None and vec_v2_idx is not None and anchor_vec_v2 is not None:
                    raw_v2 = row[vec_v2_idx]
                    if raw_v2:
                        v2_vec = json.loads(raw_v2) if isinstance(raw_v2, str) else list(raw_v2)
                        if len(v2_vec) == len(anchor_vec_v2):
                            v2_sim = _cosine(anchor_vec_v2, v2_vec)
                if v2_sim is not None:
                    sim = round(0.85 * v2_sim + 0.15 * v1_sim, 4)
                else:
                    sim = round(v1_sim, 4)
                score = sim * 2.0 + base_extra
            else:
                score += char_bonus

            ranked.append((score, row[1], row, sim, clap_sim))

        total_matches = len(ranked) + len(deferred_candidates)
    if deferred_candidates:
        assert anchor_vec_v1 is not None and vec_v1_idx is not None
        deferred_candidates.sort(key=lambda e: (-e[0], e[1]))
        # Exact top-K evaluation: stop once upper_score cannot beat the K-th exact score.
        exact_heap: list[tuple[float, str, tuple[Any, ...], float | None, float | None]] = list(ranked)
        threshold = -math.inf
        if len(exact_heap) >= limit:
            exact_heap = heapq.nsmallest(limit, exact_heap, key=lambda e: (-e[0], e[1]))
            threshold = exact_heap[-1][0]
        for upper_s, fname, row, v2_sim, base_extra, clap_sim in deferred_candidates:
            if len(exact_heap) >= limit and upper_s < threshold - 1e-6:
                break
            v1_sim = _cosine(anchor_vec_v1, json.loads(row[vec_v1_idx]))
            sim_val = round(0.85 * v2_sim + 0.15 * v1_sim, 4)
            exact_s = sim_val * 2.0 + base_extra
            exact_heap.append((exact_s, fname, row, sim_val, clap_sim))
            if len(exact_heap) > limit * 2:
                exact_heap = heapq.nsmallest(limit, exact_heap, key=lambda e: (-e[0], e[1]))
                threshold = exact_heap[-1][0]
            elif len(exact_heap) == limit:
                exact_heap.sort(key=lambda e: (-e[0], e[1]))
                threshold = exact_heap[-1][0]
        top_rows = heapq.nsmallest(limit, exact_heap, key=lambda entry: (-entry[0], entry[1]))
    else:
        top_rows = heapq.nsmallest(limit, ranked, key=lambda entry: (-entry[0], entry[1]))
    results: list[dict[str, Any]] = []
    for score, _fname, row, sim, clap_sim in top_rows:
        item: dict[str, Any] = {
            "path": row[0],
            "filename": row[1],
            "folder": row[2],
            "category": row[3],
            "duration_sec": row[4],
            "root_note": row[5],
            "key_scale": row[6],
            "bpm": row[7],
            "centroid_hz": row[8],
            "crest_db": row[9],
            "sub_ratio": row[10],
            "rms_dbfs": row[16],
            "score": round(score, 4),
        }
        if has_v2_cols:
            if row[17] is not None:
                item["rolloff_hz"] = row[17]
            if row[18] is not None:
                item["flatness"] = row[18]
            if row[19] is not None:
                item["decay_ms"] = row[19]
        if sim is not None:
            item["similarity"] = sim
        if clap_sim is not None:
            item["clap_similarity"] = clap_sim
        results.append(item)
    return {
        "ok": True,
        "db_path": str(target_db),
        "search_mode": effective_mode,
        "total_matches": total_matches,
        "returned": len(results),
        "results": results,
    }
