"""Local semantic sample library indexer & acoustic similarity search ("AI Crate Digger").

Scans FL Studio's sample folders (or user-specified sample packs), extracts
musical & acoustic metadata (category, duration, root pitch/key, BPM, spectral
centroid, sub/low-mid/mid/high band ratios, crest factor, attack time, LUFS/RMS,
and an 8-D acoustic similarity vector), and persists an incremental SQLite index.

Pure-stdlib WAV decoding + DSP works with zero optional packages; `numpy` and
`soundfile` are imported lazily when available for accelerated FFT and FLAC/OGG/MP3.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import sqlite3
import struct
import wave
from pathlib import Path
from typing import Any

from . import paths

AUDIO_EXTENSIONS = frozenset({".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff"})

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_ENHARMONIC: dict[str, str] = {
    "DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#",
    "CB": "B", "FB": "E", "E#": "F", "B#": "C",
}

_CATEGORY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("808", ("808", "sub_bass", "subbass", "reese")),
    ("kick", ("kick", "bd", "bassdrum", "kik")),
    ("snare", ("snare", "snr", "sd", "rimshot", "rim")),
    ("clap", ("clap", "clp", "snap")),
    ("hat", ("hihat", "hi-hat", "hi_hat", "hat", "hh", "chh", "ohh", "cymbal", "ride", "crash", "shaker")),
    ("perc", ("perc", "tom", "conga", "bongo", "cowbell", "clave", "woodblock", "tamb")),
    ("loop", ("loop", "break", "brk", "top_loop", "drumloop", "groove", "amen")),
    ("vox", ("vox", "vocal", "acapella", "chant", "choir", "voice")),
    ("pad", ("pad", "atmo", "ambient", "texture", "drone", "strings")),
    ("bass", ("bass", "sub")),
    ("synth", ("synth", "lead", "pluck", "arp", "keys", "piano", "chord", "stab", "bell", "mallet", "guitar", "brass", "rhodes")),
    ("fx", ("fx", "riser", "sweep", "impact", "downlifter", "uplifter", "foley", "noise", "transition", "whoosh")),
)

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
    tokens = re.findall(r"[a-z0-9#]+", f"{parent} {stem}".lower())
    token_set = set(tokens)
    joined = f"{parent} {stem}".lower()

    category: str | None = None
    for cat, words in _CATEGORY_RULES:
        if any(w in token_set or (len(w) >= 4 and w in joined) for w in words):
            category = cat
            break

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

    return {"category": category, "bpm": bpm, "root_note": root_note, "key_scale": key_scale}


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
        mono = arr.mean(axis=1) if arr.size else np.empty(0, dtype=np.float32)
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
                mono = arr.mean(axis=1) if arr.size else np.empty(0, dtype=np.float32)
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


def _estimate_pitch_autocorr(samples: list[float], sr: int, fmin: float = 30.0, fmax: float = 500.0) -> tuple[float | None, float]:
    """Estimate fundamental pitch (Hz) and periodicity confidence (0..1) via autocorrelation."""
    if len(samples) < 256 or sr < 4000:
        return None, 0.0
    # Use an active 0.15 s slice near peak energy.
    win = min(len(samples), max(512, int(sr * 0.12)))
    peak_i = max(range(len(samples)), key=lambda i: abs(samples[i]))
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

    best_lag = 0
    best_corr = 0.0
    n = len(seg)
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
        denom = math.sqrt(den1 * den2)
        corr = num / denom if denom > 1e-12 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    if best_lag <= 0 or best_corr < 0.55:
        return None, round(best_corr, 3)
    return sr / best_lag, round(best_corr, 3)


def _freq_to_note(freq_hz: float) -> tuple[str, int]:
    midi = int(round(69.0 + 12.0 * math.log2(freq_hz / 440.0)))
    midi = max(0, min(127, midi))
    return _NOTE_NAMES[midi % 12], midi


def _extract_features(path: Path) -> dict[str, Any]:
    """Compute acoustic + filename features for a single audio file."""
    hints = _parse_filename_hints(path)
    samples, orig_sr, sr, ch, duration, is_np = _load_audio_mono(path)

    if is_np:
        import numpy as np

        n = int(len(samples))
        if n == 0:
            raise ValueError("Audio file contains zero frames")
        if not np.isfinite(samples).all():
            raise ValueError("Audio contains non-finite (NaN/Inf) samples")
        abs_s = np.abs(samples)
        peak = float(abs_s.max())
        rms = float(math.sqrt(float(np.mean(samples * samples))))
        peak_idx = int(np.argmax(abs_s))
        attack_ms = round((peak_idx / sr) * 1000.0, 2) if sr > 0 else 0.0

        # FFT spectral features on up to 65536 samples centered near peak energy.
        fft_len = min(65536, 1 << (n - 1).bit_length()) if n >= 256 else max(256, n)
        seg_start = max(0, min(n - fft_len, peak_idx - fft_len // 4)) if n > fft_len else 0
        seg = samples[seg_start : seg_start + fft_len]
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

        # Autocorrelation pitch on downsampled window centered around peak energy (handles fade-ins!).
        step = max(1, sr // 8000)
        ds_all = samples[::step]
        ds_peak = min(len(ds_all) - 1, peak_idx // step) if len(ds_all) else 0
        w_start = max(0, min(max(0, len(ds_all) - 1600), ds_peak - 200))
        ds = ds_all[w_start : w_start + 1600].tolist()
        f0_hz, tonality = _estimate_pitch_autocorr(ds, max(1, sr // step))
    else:
        n = len(samples)
        if n == 0:
            raise ValueError("Audio file contains zero frames")
        if not all(math.isfinite(x) for x in samples):
            raise ValueError("Audio contains non-finite (NaN/Inf) samples")
        peak = max(abs(x) for x in samples)
        rms = math.sqrt(sum(x * x for x in samples) / n)
        peak_idx = max(range(n), key=lambda i: abs(samples[i]))
        attack_ms = round((peak_idx / sr) * 1000.0, 2) if sr > 0 else 0.0

        # Probe representative frequencies across bands with Goertzel.
        probe_start = max(0, min(max(0, n - 4096), peak_idx - 512))
        probe = samples[probe_start : probe_start + min(n, 4096)]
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

        step = max(1, sr // 8000)
        ds_all = samples[::step]
        ds_peak = min(len(ds_all) - 1, peak_idx // step) if ds_all else 0
        w_start = max(0, min(max(0, len(ds_all) - 1600), ds_peak - 200))
        ds = ds_all[w_start : w_start + 1600]
        f0_hz, tonality = _estimate_pitch_autocorr(ds, max(1, sr // step))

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
    category = hints["category"]
    if category is None:
        if duration >= 2.2:
            category = "pad" if attack_ms > 120.0 else "loop"
        elif sub_ratio >= 0.45 and duration >= 0.45 and tonality >= 0.6:
            category = "808"
        elif sub_ratio + low_mid_ratio >= 0.65 and attack_ms < 45.0 and duration < 0.8:
            category = "kick"
        elif high_ratio >= 0.50 and duration < 0.6:
            category = "hat"
        elif crest_db >= 10.0 and duration < 0.7:
            category = "snare"
        elif tonality >= 0.68:
            category = "synth"
        else:
            category = "perc"

    # Build unit-normalized 8-D acoustic similarity vector.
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
    norm = math.sqrt(sum(v * v for v in raw_vec)) or 1.0
    vec = [round(v / norm, 5) for v in raw_vec]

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
    }


def _open_db(db_path: Path | None = None, *, read_only: bool = False) -> sqlite3.Connection:
    target = db_path or paths.sample_index_db_path()
    if read_only:
        conn = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 10000")
        return conn
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=10.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 10000")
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
                feature_vec TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_cat ON samples(category)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_root ON samples(root_note)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_samples_bpm ON samples(bpm)")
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
) -> dict[str, Any]:
    """Incrementally scan sample folders into the local SQLite semantic sample index."""
    if max_files < 1:
        raise ValueError("max_files must be >= 1")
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

    target_db = db_path or paths.sample_index_db_path()
    conn = _open_db(target_db)
    indexed = updated = skipped = errors = removed = 0
    seen_paths: set[str] = set()
    sample_errors: list[dict[str, str]] = []

    try:
        existing = {
            row["path"]: (row["mtime_ns"], row["size_bytes"])
            for row in conn.execute("SELECT path, mtime_ns, size_bytes FROM samples")
        }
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
                    if prev is not None and prev == (st.st_mtime_ns, st.st_size):
                        skipped += 1
                        continue
                    analyzed += 1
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
                            key_scale, bpm, feature_vec
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            feat["path"], st.st_mtime_ns, st.st_size, feat["filename"], feat["folder"],
                            feat["category"], feat["duration_sec"], feat["sample_rate"], feat["channels"],
                            feat["rms_dbfs"], feat["peak_dbfs"], feat["crest_db"], feat["centroid_hz"],
                            feat["sub_ratio"], feat["low_mid_ratio"], feat["mid_ratio"], feat["high_ratio"],
                            feat["attack_ms"], feat["tonality"], feat["root_note"], feat["root_midi"],
                            feat["key_scale"], feat["bpm"], json.dumps(feat["feature_vec"], allow_nan=False),
                        ),
                    )
                    if prev is None:
                        indexed += 1
                    else:
                        updated += 1
                if analyzed >= max_files:
                    break

        if prune_missing and folders is None:
            for old_path in list(existing):
                if old_path not in seen_paths and not Path(old_path).exists():
                    conn.execute("DELETE FROM samples WHERE path = ?", (old_path,))
                    removed += 1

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
    }


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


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
    return 0.0


def search_samples(
    *,
    query: str = "",
    category: str | None = None,
    key: str | None = None,
    bpm: float | None = None,
    bpm_tolerance: float = 6.0,
    allow_half_double_bpm: bool = True,
    character: str | None = None,
    duration_min: float | None = None,
    duration_max: float | None = None,
    similar_to: str | None = None,
    limit: int = 20,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Search the local semantic sample index by text, category, pitch/key, BPM, character, or audio similarity."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    if not math.isfinite(bpm_tolerance) or bpm_tolerance < 0:
        raise ValueError("bpm_tolerance must be finite and >= 0")
    target_db = db_path or paths.sample_index_db_path()
    if not target_db.is_file():
        return {
            "ok": False,
            "error": "Sample library index has not been built yet. Run `audio_index_samples` first.",
            "db_path": str(target_db),
        }

    norm_key = normalize_note(key) if key else None
    if key and norm_key is None:
        raise ValueError(f"Could not parse musical key/note {key!r} (e.g. 'F#', 'C minor', 'Gb')")

    anchor_vec: list[float] | None = None
    anchor_resolved: str | None = None
    if similar_to:
        anchor_path = Path(similar_to).expanduser().resolve()
        anchor_resolved = str(anchor_path)
        if not anchor_path.is_file():
            raise ValueError(f"similar_to file not found: {anchor_path}")
        anchor_feat = _extract_features(anchor_path)
        anchor_vec = anchor_feat["feature_vec"]

    where: list[str] = []
    params: list[Any] = []
    if category:
        where.append("category = ?")
        params.append(category.strip().lower())
    if norm_key:
        where.append("root_note = ?")
        params.append(norm_key)
    if duration_min is not None:
        where.append("duration_sec >= ?")
        params.append(float(duration_min))
    if duration_max is not None:
        where.append("duration_sec <= ?")
        params.append(float(duration_max))

    sql = "SELECT * FROM samples"
    if where:
        sql += " WHERE " + " AND ".join(where)

    q_words = [w for w in query.strip().casefold().split() if w]
    conn = _open_db(target_db, read_only=True)
    try:
        rows = conn.execute(sql, params).fetchall()
    finally:
        conn.close()

    scored: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        if anchor_resolved and row["path"] == anchor_resolved:
            continue
        haystack = f"{row['filename']} {row['folder']} {row['category']} {row['root_note'] or ''}".casefold()
        if q_words and not all(w in haystack for w in q_words):
            continue

        # BPM match (supporting exact, half-time, and double-time).
        bpm_bonus = 0.0
        if bpm is not None:
            rbpm = row["bpm"]
            if rbpm is None:
                continue
            candidates = [rbpm]
            if allow_half_double_bpm:
                candidates.extend([rbpm * 2.0, rbpm * 0.5])
            best_diff = min(abs(c - bpm) for c in candidates)
            if best_diff > bpm_tolerance:
                continue
            bpm_bonus = max(0.0, 1.0 - best_diff / max(1.0, bpm_tolerance))

        score = 1.0 + bpm_bonus
        sim: float | None = None
        if anchor_vec is not None:
            vec = json.loads(row["feature_vec"])
            sim = round(_cosine(anchor_vec, vec), 4)
            score = sim * 2.0 + bpm_bonus * 0.3
        if character:
            score += _character_score(row, character) * 1.5

        item: dict[str, Any] = {
            "path": row["path"],
            "filename": row["filename"],
            "folder": row["folder"],
            "category": row["category"],
            "duration_sec": row["duration_sec"],
            "root_note": row["root_note"],
            "key_scale": row["key_scale"],
            "bpm": row["bpm"],
            "centroid_hz": row["centroid_hz"],
            "crest_db": row["crest_db"],
            "sub_ratio": row["sub_ratio"],
            "rms_dbfs": row["rms_dbfs"],
            "score": round(score, 4),
        }
        if sim is not None:
            item["similarity"] = sim
        scored.append((score, item))

    scored.sort(key=lambda pair: (-pair[0], pair[1]["filename"]))
    results = [item for _, item in scored[:limit]]
    return {
        "ok": True,
        "db_path": str(target_db),
        "total_matches": len(scored),
        "returned": len(results),
        "results": results,
    }
