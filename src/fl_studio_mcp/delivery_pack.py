"""1-Call "Release / Beat-Lease Delivery Pack" & Pure-Stdlib FLP-to-SMF Type 1 MIDI Pack Exporter.

Turns any saved FL Studio ``.flp`` project into a release-ready delivery bundle:

* ``export_flp_midi_pack(flp_path, output_dir, *, overwrite=False)`` — Pure-stdlib
  Standard MIDI File (SMF Type 1) exporter writing ``<stem>_full_arrangement.mid``
  (conductor tempo + time signature + one MIDI track per active channel across
  playlist placements, or sequential pattern fallback when no placements exist)
  plus per-channel ``<NN>_<safe_channel_name>.mid`` files.
* ``export_delivery_pack(flp_path, output_dir, ...)`` — Dry-run-first delivery
  pack builder producing Master WAV (via offline streaming ``flp_preview`` or
  FL Studio CLI ``fl_render``), optional 320 kbps MP3, per-track stems +
  zip-slip-safe ``<stem>_stems.zip``, MIDI pack in ``midi/``, BS.1770 loudness &
  multi-platform compliance check (Spotify, Apple Music, YouTube, Club, Broadcast,
  SoundCloud), atomic ``DELIVERY_REPORT.json`` (``allow_nan=False``), and a
  human-readable ``DELIVERY_CERTIFICATE.md``.

Pure standard library (+ ``path_guard`` / ``flp_parser``) at import time so
``tests/test_lazy_imports.py`` stays green. Never prints to stdout.
"""

from __future__ import annotations

import errno
import json
import logging
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import zipfile
from collections import defaultdict, deque
from pathlib import Path, PurePosixPath
from typing import Any

from ._bounded_io import read_bounded

from . import flp_parser, path_guard

log = logging.getLogger(__name__)

VALID_RENDERERS: tuple[str, ...] = ("auto", "preview", "fl")
_RENDERER_ALIASES: dict[str, str] = {
    "fl_studio": "fl",
    "fl64": "fl",
    "osxfl": "fl",
}
VALID_PLATFORMS: tuple[str, ...] = (
    "spotify",
    "apple_music",
    "youtube",
    "club",
    "broadcast",
    "soundcloud",
)
CORE_REPORT_PLATFORMS: tuple[str, ...] = (
    "spotify",
    "apple_music",
    "youtube",
    "club",
    "broadcast",
)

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
    "apple_music": {"label": "Apple Music", "target_lufs": -16.0, "max_true_peak_dbtp": -1.0},
    "youtube": {"label": "YouTube", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
    "club": {"label": "Club / DJ Master", "target_lufs": -8.0, "max_true_peak_dbtp": -0.5},
    "broadcast": {"label": "Broadcast / TV Sync", "target_lufs": -24.0, "max_true_peak_dbtp": -2.0},
    "soundcloud": {"label": "SoundCloud", "target_lufs": -14.0, "max_true_peak_dbtp": -1.0},
}

_MIDI_PPQ = 480
_MAX_EXPORT_MIDI_NOTES = 200_000
_MAX_EXPORT_MIDI_CHANNELS = 128
_MAX_RENDER_SECONDS = 300.0
_MAX_FL_STEM_TRACKS = 24
_DEFAULT_FL_STEM_TIMEOUT_SEC = 90.0
_MAX_FL_STEMS_TOTAL_TIMEOUT_SEC = 600.0
_PREVIEW_SAMPLE_RATE = 44100
_VALID_MIDI_DENOMINATORS: frozenset[int] = frozenset({1, 2, 4, 8, 16, 32, 64, 128})
_LOG_DRUM_RE = re.compile(r"(?<![a-z0-9])log[\s_-]*drum\w*", re.IGNORECASE)
_DRUM_CHANNEL_RE = re.compile(
    r"\b(?:(?<!\blog)(?<!\blog[\s_-])drum\w*|fpc|kick|kik|snare|snr|clap|clp|hi[\s_-]?hat|hat|hh|perc\w*|cymbal|crash|ride|tom|shaker|rim(?:shot)?)\b",
    re.IGNORECASE,
)
_WIN_RESERVED_DEVICE_RE = re.compile(
    r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9])$",
    re.IGNORECASE,
)
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------------------
# Pure-stdlib sanitization, atomic I/O, and zip-slip guards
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


def _sanitize_json(obj: Any) -> Any:
    """Recursively scrub non-finite floats (NaN/Inf) to None for ``json.dumps(..., allow_nan=False)``."""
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


def _safe_filename(raw: str | None, *, fallback: str = "item", max_len: int = 64) -> str:
    """Return a strictly safe single filename component free of traversal, control chars, or Windows devices."""
    text = str(raw or "").strip()
    text = text.replace("\x00", "_")
    text = "".join(ch if ord(ch) >= 0x20 else "_" for ch in text)
    # Strip any path/drive separators and collapse runs of unsafe characters.
    text = _UNSAFE_FILENAME_RE.sub("_", text)
    # Collapse repeated dots so '..' can never appear anywhere.
    while ".." in text:
        text = text.replace("..", "_")
    text = text.strip("._- ")
    if not text:
        text = fallback
    if len(text) > max_len:
        text = text[:max_len].rstrip("._- ") or fallback
    stem_check = text.split(".", 1)[0]
    if _WIN_RESERVED_DEVICE_RE.fullmatch(stem_check):
        text = f"f_{text}"
    return text


def _safe_zip_arcname(folder: str, filename: str) -> str:
    """Construct and verify a zip-slip-proof relative POSIX arcname ``<folder>/<filename>``."""
    safe_dir = _safe_filename(folder, fallback="stems", max_len=32)
    # Preserve extension while sanitizing stem cleanly.
    p = Path(filename)
    ext = _safe_filename(p.suffix.lstrip("."), fallback="wav", max_len=12).lower()
    stem = _safe_filename(p.stem, fallback="stem", max_len=64)
    arcname = f"{safe_dir}/{stem}.{ext}"

    # Defense-in-depth assertions against zip-slip / absolute / drive-letter entries.
    if (
        arcname.startswith("/")
        or "\\" in arcname
        or ":" in arcname
        or ".." in arcname
    ):
        raise ValueError(f"Unsafe ZIP arcname rejected: {arcname!r}")
    parts = PurePosixPath(arcname).parts
    if len(parts) != 2 or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Unsafe ZIP arcname structure rejected: {arcname!r}")
    return arcname


_FSYNC_IGNORABLE_ERRNOS: frozenset[int] = frozenset(
    e
    for name in ("EINVAL", "EBADF", "ENOTSUP", "EOPNOTSUPP", "EROFS")
    if (e := getattr(errno, name, None)) is not None
)
_LINK_UNSUPPORTED_ERRNOS: frozenset[int] = frozenset(
    e
    for name in ("EXDEV", "EPERM", "EACCES", "EINVAL", "ENOSYS", "ENOTSUP", "EOPNOTSUPP", "EMLINK")
    if (e := getattr(errno, name, None)) is not None
)
_WIN_LINK_UNSUPPORTED: frozenset[int] = frozenset({1, 5, 17, 50, 87})


def _fsync(fd: int) -> None:
    """Flush fd to storage; ignore unsupported-FS errnos, always propagate ENOSPC/EIO/EDQUOT."""
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno in _FSYNC_IGNORABLE_ERRNOS:
            return
        raise


def _publish_file(src_path: Path, dst_path: Path, *, overwrite: bool) -> None:
    """Publish a fully written temp/staged file to ``dst_path`` atomically.

    When ``overwrite=False``, uses atomic exclusive creation (``os.link`` + ``os.unlink``,
    falling back to ``O_CREAT | O_EXCL | O_WRONLY`` when hard-linking is unsupported).
    """
    if overwrite:
        os.replace(src_path, dst_path)
        return
    try:
        os.link(src_path, dst_path)
    except FileExistsError:
        raise FileExistsError(f"Output file already exists: {dst_path}") from None
    except OSError as exc:
        if (
            exc.errno not in _LINK_UNSUPPORTED_ERRNOS
            and getattr(exc, "winerror", None) not in _WIN_LINK_UNSUPPORTED
        ):
            raise
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
        out_fd = os.open(str(dst_path), flags, 0o666)
        try:
            with os.fdopen(out_fd, "wb") as out_fh:
                with src_path.open("rb") as in_fh:
                    shutil.copyfileobj(in_fh, out_fh, length=1024 * 1024)
                out_fh.flush()
                _fsync(out_fh.fileno())
        except Exception:
            try:
                dst_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    try:
        src_path.unlink(missing_ok=True)
    except OSError:
        pass


def _staging_parent_for(target_dir: Path) -> Path:
    """Pick a sibling staging parent next to ``target_dir`` (falling back to ``target_dir`` if confined)."""
    parent = target_dir.parent
    if parent != target_dir:
        allowed = path_guard.allowed_roots()
        if not allowed or any(path_guard._is_within(parent, root) for root in allowed):
            parent.mkdir(parents=True, exist_ok=True)
            return parent
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def _publish_generation(
    file_pairs: list[tuple[Path, Path]],
    *,
    backup_dir: Path,
    overwrite: bool,
) -> None:
    """Publish staged ``(src, dst)`` pairs as one generation with best-effort rollback on failure."""
    if not file_pairs:
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    created_dirs: list[Path] = []
    backups: list[tuple[Path, Path]] = []
    published_new: list[Path] = []

    def _ensure_dir(directory: Path) -> None:
        missing: list[Path] = []
        cur = directory
        while not cur.exists():
            missing.append(cur)
            parent = cur.parent
            if parent == cur:
                break
            cur = parent
        for d in reversed(missing):
            d.mkdir(exist_ok=True)
            created_dirs.append(d)

    try:
        for idx, (staged_src, final_dst) in enumerate(file_pairs):
            _ensure_dir(final_dst.parent)
            if overwrite:
                had_existing = final_dst.exists()
                if had_existing:
                    bak = backup_dir / f"bak_{idx:04d}_{final_dst.name}"
                    os.replace(final_dst, bak)
                    backups.append((bak, final_dst))
                os.replace(staged_src, final_dst)
                if not had_existing:
                    published_new.append(final_dst)
            else:
                _publish_file(staged_src, final_dst, overwrite=False)
                published_new.append(final_dst)
    except Exception:
        for p in reversed(published_new):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        for bak, orig_dst in reversed(backups):
            try:
                if bak.exists():
                    os.replace(bak, orig_dst)
            except OSError:
                pass
        for d in reversed(created_dirs):
            try:
                d.rmdir()
            except OSError:
                pass
        raise


def _write_bytes_atomic(target: Path, data: bytes, *, overwrite: bool = True) -> None:
    """Write ``data`` to ``target`` atomically via a same-directory temp file and atomic publish."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-tmp-", suffix=".part", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            _fsync(fh.fileno())
        _publish_file(tmp_path, target, overwrite=overwrite)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _write_text_atomic(target: Path, text: str, *, overwrite: bool = True) -> None:
    _write_bytes_atomic(target, text.encode("utf-8"), overwrite=overwrite)


def _format_bytes(num_bytes: int) -> str:
    val = float(max(0, int(num_bytes)))
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{int(val)} {unit}" if unit == "B" else f"{val:.2f} {unit}"
        val /= 1024.0
    return f"{int(num_bytes)} B"


def _check_flp_file(flp_path: str | Path) -> Path:
    """Guard ``flp_path`` for reading and enforce ``flp_parser._MAX_BYTES`` before any read."""
    guarded = path_guard.guard_path(flp_path, mode="read", purpose="project", allow_missing=False)
    if not guarded.is_file() or guarded.suffix.lower() != ".flp":
        raise ValueError(f"flp_path must be an existing .flp file: {guarded}")
    size = guarded.stat().st_size
    if size > flp_parser._MAX_BYTES:
        raise ValueError(
            f"FLP file ({size:,} bytes) exceeds the {flp_parser._MAX_BYTES:,} byte inspection limit"
        )
    return guarded


# ---------------------------------------------------------------------------
# Pure-stdlib Standard MIDI File (SMF Type 1) Encoder
# ---------------------------------------------------------------------------

def _encode_vlq(value: int) -> bytes:
    """Encode a non-negative integer as a Standard MIDI Variable-Length Quantity."""
    v = max(0, int(value))
    if v > 0x0FFF_FFFF:
        raise ValueError(f"MIDI delta tick {v} exceeds 28-bit VLQ limit")
    out = bytearray([v & 0x7F])
    v >>= 7
    while v:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    return bytes(reversed(out))


def _encode_meta_event(meta_type: int, payload: bytes) -> bytes:
    return bytes((0xFF, meta_type)) + _encode_vlq(len(payload)) + payload


def _encode_tempo_payload(bpm: float) -> bytes:
    clamped_bpm = max(10.0, min(999.0, float(bpm)))
    us_per_quarter = max(1, min(0xFF_FFFF, int(round(60_000_000.0 / clamped_bpm))))
    return us_per_quarter.to_bytes(3, "big")


def _encode_timesig_payload(num: int, den: int) -> bytes:
    n = max(1, min(255, int(num)))
    d = int(den) if int(den) in _VALID_MIDI_DENOMINATORS else 4
    den_pow = d.bit_length() - 1
    return bytes((n, den_pow, 24, 8))


def _encode_mtrk(timed_events: list[tuple[int, int, bytes]]) -> bytes:
    """Encode sorted ``(abs_tick, tie_order, raw_event_bytes)`` into one ``MTrk`` chunk."""
    body = bytearray()
    prev_tick = 0
    for tick, _order, payload in sorted(timed_events, key=lambda item: (item[0], item[1])):
        cur_tick = max(prev_tick, int(tick))
        body.extend(_encode_vlq(cur_tick - prev_tick))
        body.extend(payload)
        prev_tick = cur_tick
    # End of Track meta event (0xFF 0x2F 0x00).
    body.extend(b"\x00\xff\x2f\x00")
    return struct.pack(">4sI", b"MTrk", len(body)) + bytes(body)


def _build_conductor_track(
    *,
    name: str,
    bpm: float,
    time_sig: tuple[int, int],
    extra_meters: list[tuple[int, int, int]] | None = None,
    extra_tempos: list[tuple[int, float]] | None = None,
) -> bytes:
    events: list[tuple[int, int, bytes]] = [
        (0, 0, _encode_meta_event(0x03, name.encode("utf-8", "replace")[:200])),
        (0, 1, _encode_meta_event(0x51, _encode_tempo_payload(bpm))),
        (0, 2, _encode_meta_event(0x58, _encode_timesig_payload(time_sig[0], time_sig[1]))),
    ]
    order_idx = 3
    if extra_tempos:
        for t_tick, t_bpm in sorted(extra_tempos):
            if t_tick <= 0:
                continue
            events.append((t_tick, order_idx, _encode_meta_event(0x51, _encode_tempo_payload(t_bpm))))
            order_idx += 1
    if extra_meters:
        for m_tick, m_num, m_den in sorted(extra_meters):
            if m_tick <= 0:
                continue
            events.append((m_tick, order_idx, _encode_meta_event(0x58, _encode_timesig_payload(m_num, m_den))))
            order_idx += 1
    return _encode_mtrk(events)


def _build_note_track(
    *,
    name: str,
    notes: list[dict[str, Any]],
    midi_channel: int,
    include_header_meta: tuple[float, tuple[int, int]] | None = None,
) -> bytes:
    ch = max(0, min(15, int(midi_channel)))
    events: list[tuple[int, int, bytes]] = [
        (0, 0, _encode_meta_event(0x03, name.encode("utf-8", "replace")[:200])),
    ]
    if include_header_meta is not None:
        bpm, (ts_num, ts_den) = include_header_meta
        events.append((0, 1, _encode_meta_event(0x51, _encode_tempo_payload(bpm))))
        events.append((0, 2, _encode_meta_event(0x58, _encode_timesig_payload(ts_num, ts_den))))

    # Tie-order: Note Off (10) BEFORE Note On (20) at the same tick so legato notes never clip.
    for note in notes:
        start = max(0, int(note["start_tick"]))
        dur = max(1, int(note["duration_ticks"]))
        pitch = max(0, min(127, int(note["midi"])))
        vel = max(1, min(127, int(note["velocity"])))
        events.append((start, 20, bytes((0x90 | ch, pitch, vel))))
        events.append((start + dur, 10, bytes((0x80 | ch, pitch, 0))))

    return _encode_mtrk(events)


def _encode_smf_type1(tracks: list[bytes], *, ppq: int = _MIDI_PPQ) -> bytes:
    """Wrap one or more ``MTrk`` chunks in a Standard MIDI File Format 1 (``MThd``) binary."""
    if not tracks:
        raise ValueError("SMF Type 1 requires at least one track")
    header = struct.pack(">4sIHHH", b"MThd", 6, 1, len(tracks), int(ppq))
    return header + b"".join(tracks)


def _extract_flp_midi_tracks(
    guarded_flp: Path,
    info: dict[str, Any],
    *,
    midi_ppq: int = _MIDI_PPQ,
) -> dict[str, Any]:
    """Expand FLP notes across playlist placements (or sequential pattern fallback) into per-channel MIDI tracks."""
    from . import flp_builder

    malformed_notes = info.get("malformed_note_blocks") or []
    if malformed_notes:
        raise ValueError(
            f"Cannot export MIDI: source .flp contains {len(malformed_notes)} malformed/undecodable "
            f"note block(s): {malformed_notes}"
        )
    malformed_playlist = info.get("malformed_playlist_blocks") or []
    if malformed_playlist:
        raise ValueError(
            f"Cannot export MIDI: source .flp contains {len(malformed_playlist)} malformed/unrecognized "
            f"playlist block(s): {malformed_playlist}"
        )

    # Compute exact FL ticks-per-quarter (accounts for FL's /8 and /16 clock multiplier).
    with guarded_flp.open("rb") as fh:
        raw_flp = read_bounded(fh, flp_parser._MAX_BYTES, guarded_flp.stat().st_size)
    if len(raw_flp) > flp_parser._MAX_BYTES:
        raise ValueError(f"FLP exceeds {flp_parser._MAX_BYTES:,} byte limit")

    fl_tpq = flp_builder.effective_quarter_ppq(raw_flp)
    if not math.isfinite(fl_tpq) or fl_tpq <= 0.0:
        fl_tpq = float(info.get("ppq") or 96)
    tick_scale = float(midi_ppq) / fl_tpq

    bpm = _finite_float(info.get("tempo"))
    if bpm is None or not (10.0 <= bpm <= 999.0):
        bpm = 120.0

    eff_ts = flp_builder.effective_time_signature(info)
    if eff_ts is not None:
        ts_num, ts_den = int(eff_ts[0]), int(eff_ts[1])
        if ts_den not in _VALID_MIDI_DENOMINATORS:
            ts_den = 4
        ts_num = max(1, min(255, ts_num))
    else:
        ts_num, ts_den = 4, 4

    beats_per_bar = float(ts_num) * 4.0 / float(ts_den)
    fl_ticks_per_bar = max(1.0, fl_tpq * beats_per_bar)

    channels_meta: dict[int, dict[str, Any]] = {}
    for ch in info.get("channels") or []:
        if isinstance(ch, dict) and ch.get("index") is not None:
            channels_meta[int(ch["index"])] = ch

    patterns_by_idx: dict[int, dict[str, Any]] = {}
    for pat in info.get("patterns") or []:
        if isinstance(pat, dict) and pat.get("index") is not None:
            patterns_by_idx[int(pat["index"])] = pat

    # Align arrangement selection with flp_preview: pick first arrangement that holds clips, else arrangement 0.
    arrangements = info.get("arrangements") or []
    primary_arr: dict[str, Any] = {}
    for arr in arrangements:
        if isinstance(arr, dict) and arr.get("clips"):
            primary_arr = arr
            break
    if not primary_arr and arrangements and isinstance(arrangements[0], dict):
        primary_arr = arrangements[0]

    muted_playlist_tracks: set[int] = {
        int(tr["index"])
        for tr in (primary_arr.get("tracks") or [])
        if isinstance(tr, dict) and tr.get("index") is not None and tr.get("muted")
    }
    pattern_clips = [
        c for c in (primary_arr.get("clips") or [])
        if isinstance(c, dict) and c.get("kind") == "pattern" and c.get("pattern") is not None
    ]

    # Mid-song time-signature markers from primary arrangement.
    extra_meters: list[tuple[int, int, int]] = []
    for mk in primary_arr.get("markers") or []:
        if not isinstance(mk, dict):
            continue
        m_num = mk.get("numerator")
        m_den = mk.get("denominator")
        m_pos = mk.get("position_ticks")
        if (
            isinstance(m_num, int)
            and isinstance(m_den, int)
            and isinstance(m_pos, int)
            and m_pos > 0
            and 1 <= m_num <= 255
            and m_den in _VALID_MIDI_DENOMINATORS
        ):
            extra_meters.append((int(round(m_pos * tick_scale)), m_num, m_den))

    # Mid-song tempo changes from linked ev 227/ev 234 tempo automation clips placed in primary arrangement.
    extra_tempos: list[tuple[int, float]] = []
    try:
        from . import flp_automation

        tempo_links = [
            lk for lk in flp_automation.decode_automation_links(raw_flp)
            if lk.get("kind") == "tempo" and lk.get("source_kind") == "automation_clip"
        ]
        if tempo_links:
            tempo_ch_ids = {
                int(lk["channel_index"])
                for lk in tempo_links
                if lk.get("channel_index") is not None
            }
            env_by_ch: dict[int, dict[str, Any]] = {}
            for env in flp_automation.iter_automation_envelopes(raw_flp):
                ch_i = int(env["channel"])
                if ch_i in tempo_ch_ids:
                    try:
                        env_by_ch[ch_i] = flp_automation.decode_automation_envelope(env["raw"])
                    except ValueError:
                        pass
            ev234_tpb = float(info.get("ppq") or 96)
            tempo_by_tick: dict[int, float] = {}
            for clip in primary_arr.get("clips") or []:
                if not isinstance(clip, dict) or clip.get("kind") != "channel":
                    continue
                if clip.get("muted") or int(clip.get("track") or 0) in muted_playlist_tracks:
                    continue
                ch_i = clip.get("channel")
                if ch_i is None or int(ch_i) not in env_by_ch:
                    continue
                dec_env = env_by_ch[int(ch_i)]
                c_pos = int(clip.get("position_ticks") or 0)
                c_len = int(clip.get("length_ticks") or 0)
                s_off_beats = float(clip.get("start_offset") or 0.0)
                for pt in dec_env.get("points") or []:
                    rel_fl_ticks = (float(pt["position_beats"]) - s_off_beats) * ev234_tpb
                    if rel_fl_ticks < -1e-6:
                        continue
                    if c_len > 0 and rel_fl_ticks >= c_len - 1e-6:
                        continue
                    abs_midi_tick = max(0, int(round((c_pos + rel_fl_ticks) * tick_scale)))
                    pt_bpm = max(10.0, min(999.0, 10.0 + float(pt["value"]) * 512.0))
                    tempo_by_tick[abs_midi_tick] = pt_bpm
            if 0 in tempo_by_tick:
                bpm = tempo_by_tick.pop(0)
            last_bpm = bpm
            for t_tick in sorted(tempo_by_tick):
                cand_bpm = tempo_by_tick[t_tick]
                if abs(cand_bpm - last_bpm) >= 1e-3:
                    extra_tempos.append((t_tick, cand_bpm))
                    last_bpm = cand_bpm
    except Exception:
        pass

    notes_by_channel: dict[int, list[dict[str, Any]]] = {}
    expanded_notes = 0

    if pattern_clips:
        source_mode = "playlist"
        for clip in pattern_clips:
            if clip.get("muted") or int(clip.get("track") or 0) in muted_playlist_tracks:
                continue
            pat_idx = int(clip["pattern"])
            pat = patterns_by_idx.get(pat_idx)
            if not pat:
                continue
            c_pos = int(clip.get("position_ticks") or 0)
            c_len = int(clip.get("length_ticks") or 0)
            s_off = int(clip.get("start_offset") or 0)
            for note in pat.get("notes") or []:
                if note.get("muted") or note.get("slide"):
                    continue
                rel_pos = int(note.get("position_ticks") or 0) - s_off
                if rel_pos < 0 or (c_len > 0 and rel_pos >= c_len):
                    continue
                ch_idx = int(note.get("channel") or 0)
                if ch_idx not in notes_by_channel and len(notes_by_channel) >= _MAX_EXPORT_MIDI_CHANNELS:
                    raise ValueError(
                        f"MIDI export exceeds maximum channel count ({_MAX_EXPORT_MIDI_CHANNELS})"
                    )
                expanded_notes += 1
                if expanded_notes > _MAX_EXPORT_MIDI_NOTES:
                    raise ValueError(
                        f"MIDI export exceeds maximum expanded note limit ({_MAX_EXPORT_MIDI_NOTES:,}); "
                        "reduce playlist clip repetitions or pattern note density"
                    )
                abs_fl_tick = max(0, c_pos + rel_pos)
                raw_len = int(note.get("length_ticks") or 0)
                if raw_len <= 0:
                    eff_len = max(1, int(round(fl_tpq / 4.0)))
                elif c_len > 0:
                    eff_len = max(1, min(raw_len, (c_pos + c_len) - abs_fl_tick))
                else:
                    eff_len = raw_len
                vel_f = _finite_float(note.get("velocity"))
                vel_midi = max(1, min(127, int(round((vel_f if vel_f is not None else 0.78) * 127.0))))
                raw_pitch = note.get("midi")
                midi_pitch = 60 if raw_pitch is None else max(0, min(127, int(raw_pitch)))
                notes_by_channel.setdefault(ch_idx, []).append({
                    "start_tick": max(0, int(round(abs_fl_tick * tick_scale))),
                    "duration_ticks": max(1, int(round(eff_len * tick_scale))),
                    "midi": midi_pitch,
                    "velocity": vel_midi,
                })
    else:
        source_mode = "pattern_fallback"
        offset_fl_ticks = 0
        for pat_idx in sorted(patterns_by_idx):
            pat = patterns_by_idx[pat_idx]
            pat_notes = [n for n in (pat.get("notes") or []) if not n.get("muted") and not n.get("slide")]
            if not pat_notes:
                continue
            max_end = 0
            for note in pat_notes:
                ch_idx = int(note.get("channel") or 0)
                if ch_idx not in notes_by_channel and len(notes_by_channel) >= _MAX_EXPORT_MIDI_CHANNELS:
                    raise ValueError(
                        f"MIDI export exceeds maximum channel count ({_MAX_EXPORT_MIDI_CHANNELS})"
                    )
                expanded_notes += 1
                if expanded_notes > _MAX_EXPORT_MIDI_NOTES:
                    raise ValueError(
                        f"MIDI export exceeds maximum expanded note limit ({_MAX_EXPORT_MIDI_NOTES:,}); "
                        "reduce pattern note density"
                    )
                rel_pos = max(0, int(note.get("position_ticks") or 0))
                raw_len = int(note.get("length_ticks") or 0)
                eff_len = raw_len if raw_len > 0 else max(1, int(round(fl_tpq / 4.0)))
                abs_fl_tick = offset_fl_ticks + rel_pos
                if rel_pos + eff_len > max_end:
                    max_end = rel_pos + eff_len
                vel_f = _finite_float(note.get("velocity"))
                vel_midi = max(1, min(127, int(round((vel_f if vel_f is not None else 0.78) * 127.0))))
                raw_pitch = note.get("midi")
                midi_pitch = 60 if raw_pitch is None else max(0, min(127, int(raw_pitch)))
                notes_by_channel.setdefault(ch_idx, []).append({
                    "start_tick": max(0, int(round(abs_fl_tick * tick_scale))),
                    "duration_ticks": max(1, int(round(eff_len * tick_scale))),
                    "midi": midi_pitch,
                    "velocity": vel_midi,
                })
            bars_used = max(1, int(math.ceil(max_end / fl_ticks_per_bar)))
            offset_fl_ticks += int(round(bars_used * fl_ticks_per_bar))

    # Build ordered channel track descriptors.
    tracks_meta: list[dict[str, Any]] = []
    melodic_ch_cycle = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    melodic_cursor = 0

    for ch_idx in sorted(notes_by_channel):
        ch_notes = sorted(
            notes_by_channel[ch_idx],
            key=lambda n: (n["start_tick"], n["midi"], n["duration_ticks"]),
        )
        if not ch_notes:
            continue
        ch_info = channels_meta.get(ch_idx) or {}
        ch_name = str(ch_info.get("name") or ch_info.get("plugin") or f"Channel {ch_idx + 1}").strip()
        haystack = _LOG_DRUM_RE.sub(" ", f"{ch_name} {ch_info.get('plugin') or ''}")
        is_drum = bool(_DRUM_CHANNEL_RE.search(haystack))
        if is_drum:
            midi_ch = 9
        else:
            midi_ch = melodic_ch_cycle[melodic_cursor % len(melodic_ch_cycle)]
            melodic_cursor += 1
        tracks_meta.append({
            "channel_index": ch_idx,
            "channel_name": ch_name,
            "midi_channel": midi_ch,
            "is_drum": is_drum,
            "notes": ch_notes,
        })

    return {
        "bpm": bpm,
        "time_signature": (ts_num, ts_den),
        "ppq": midi_ppq,
        "extra_meters": extra_meters,
        "extra_tempos": extra_tempos,
        "source_mode": source_mode,
        "tracks": tracks_meta,
    }


# ---------------------------------------------------------------------------
# 1. Public FLP-to-MIDI Pack Exporter
# ---------------------------------------------------------------------------

def export_flp_midi_pack(
    flp_path: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export a saved ``.flp`` into a Standard MIDI File (Type 1) full arrangement + per-channel MIDI pack.

    Pure stdlib (zero external MIDI library required). Writes:
    * ``<stem>_full_arrangement.mid`` (SMF Type 1 with tempo/time-signature conductor + one track per active channel)
    * ``<NN>_<safe_channel_name>.mid`` for every active channel with notes

    Enforces ``path_guard.guard_path``, ``flp_parser._MAX_BYTES``, and ``overwrite=False``
    before creating or replacing any file.
    """
    if not isinstance(overwrite, bool):
        raise ValueError(f"overwrite must be a bool, got {overwrite!r}")

    guarded_flp = _check_flp_file(flp_path)
    guarded_out = path_guard.guard_path(
        output_dir, mode="write", purpose="MIDI export directory", allow_missing=True
    )
    if guarded_out.exists() and guarded_out.is_file():
        raise ValueError(f"output_dir must be a directory path, not an existing file: {guarded_out}")

    info = flp_parser.inspect_flp(guarded_flp)
    if not info.get("ok"):
        raise ValueError(f"Failed to parse .flp project: {info.get('error', 'unknown error')}")

    extracted = _extract_flp_midi_tracks(guarded_flp, info, midi_ppq=_MIDI_PPQ)
    bpm: float = extracted["bpm"]
    time_sig: tuple[int, int] = extracted["time_signature"]
    extra_meters: list[tuple[int, int, int]] = extracted["extra_meters"]
    extra_tempos: list[tuple[int, float]] = extracted["extra_tempos"]
    tracks_meta: list[dict[str, Any]] = extracted["tracks"]

    safe_stem = _safe_filename(guarded_flp.stem, fallback="project")
    full_midi_path = path_guard.guard_path(
        guarded_out / f"{safe_stem}_full_arrangement.mid",
        mode="write",
        purpose="full arrangement MIDI output",
        allow_missing=True,
    )

    # Plan deterministic unique per-channel MIDI paths BEFORE writing anything.
    planned_channel_files: list[tuple[dict[str, Any], Path]] = []
    used_names: dict[str, int] = defaultdict(int)
    for seq_idx, tmeta in enumerate(tracks_meta, start=1):
        base_safe = _safe_filename(tmeta["channel_name"], fallback=f"channel_{tmeta['channel_index'] + 1}")
        key = base_safe.casefold()
        used_names[key] += 1
        uniq = base_safe if used_names[key] == 1 else f"{base_safe}_{used_names[key]}"
        ch_path = path_guard.guard_path(
            guarded_out / f"{seq_idx:02d}_{uniq}.mid",
            mode="write",
            purpose="channel MIDI output",
            allow_missing=True,
        )
        planned_channel_files.append((tmeta, ch_path))

    # Enforce overwrite=False BEFORE touching the filesystem.
    if not overwrite:
        existing = [p for p in [full_midi_path, *(p for _, p in planned_channel_files)] if p.exists()]
        if existing:
            raise FileExistsError(
                f"MIDI output file already exists: {existing[0]}; pass overwrite=True to replace it"
            )

    # Encode full arrangement SMF Type 1 (Conductor Track 0 + Tracks 1..K).
    conductor = _build_conductor_track(
        name=str(info.get("title") or guarded_flp.stem),
        bpm=bpm,
        time_sig=time_sig,
        extra_meters=extra_meters,
        extra_tempos=extra_tempos,
    )
    full_tracks = [conductor]
    for tmeta in tracks_meta:
        full_tracks.append(
            _build_note_track(
                name=tmeta["channel_name"],
                notes=tmeta["notes"],
                midi_channel=tmeta["midi_channel"],
            )
        )
    full_smf_bytes = _encode_smf_type1(full_tracks, ppq=_MIDI_PPQ)

    # Stage all generated MIDI files in a sibling staging directory and publish atomically as one generation.
    staging_parent = _staging_parent_for(guarded_out)
    staging_dir = tempfile.TemporaryDirectory(prefix=".flmcp-midi-", dir=str(staging_parent))
    channel_midis_out: list[dict[str, Any]] = []
    total_notes = 0
    try:
        stage_root = Path(staging_dir.name)
        stage_files = stage_root / "publish"
        stage_files.mkdir(parents=True, exist_ok=True)
        publish_pairs: list[tuple[Path, Path]] = []

        staged_full = stage_files / full_midi_path.name
        _write_bytes_atomic(staged_full, full_smf_bytes, overwrite=True)
        publish_pairs.append((staged_full, full_midi_path))

        for tmeta, ch_path in planned_channel_files:
            # Include the complete conductor tempo + time-signature event map in every per-channel .mid!
            ch_conductor = _build_conductor_track(
                name=tmeta["channel_name"],
                bpm=bpm,
                time_sig=time_sig,
                extra_meters=extra_meters,
                extra_tempos=extra_tempos,
            )
            ch_track = _build_note_track(
                name=tmeta["channel_name"],
                notes=tmeta["notes"],
                midi_channel=tmeta["midi_channel"],
            )
            ch_smf_bytes = _encode_smf_type1([ch_conductor, ch_track], ppq=_MIDI_PPQ)
            staged_ch = stage_files / ch_path.name
            _write_bytes_atomic(staged_ch, ch_smf_bytes, overwrite=True)
            publish_pairs.append((staged_ch, ch_path))
            n_cnt = len(tmeta["notes"])
            total_notes += n_cnt
            channel_midis_out.append({
                "channel_index": tmeta["channel_index"],
                "channel_name": tmeta["channel_name"],
                "midi_channel": tmeta["midi_channel"],
                "path": str(ch_path),
                "note_count": n_cnt,
                "bytes": len(ch_smf_bytes),
            })

        _publish_generation(publish_pairs, backup_dir=stage_root / "backup", overwrite=overwrite)
    finally:
        staging_dir.cleanup()

    return _sanitize_json({
        "ok": True,
        "flp_path": str(guarded_flp),
        "output_dir": str(guarded_out),
        "full_midi": str(full_midi_path),
        "full_midi_bytes": len(full_smf_bytes),
        "channel_midis": channel_midis_out,
        "note_count": total_notes,
        "track_count": len(tracks_meta),
        "smf_format": 1,
        "smf_track_count": len(full_tracks),
        "ppq": _MIDI_PPQ,
        "tempo": _safe_round(bpm, 3),
        "time_signature": [time_sig[0], time_sig[1]],
        "source_mode": extracted["source_mode"],
    })


# ---------------------------------------------------------------------------
# 2. Delivery Pack Compliance, ZIP Packaging & Certificate Formatting
# ---------------------------------------------------------------------------

def _normalize_renderer_arg(value: Any, *, param_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"Unsupported {param_name} {value!r}; choose from {', '.join(VALID_RENDERERS)}"
        )
    raw = value.strip().lower()
    norm = _RENDERER_ALIASES.get(raw, raw)
    if norm not in VALID_RENDERERS:
        raise ValueError(
            f"Unsupported {param_name} {value!r}; choose from {', '.join(VALID_RENDERERS)}"
        )
    return norm


def _select_renderer(renderer: str) -> tuple[str, str]:
    """Resolve effective renderer ('preview' | 'fl') and selection reason."""
    if renderer == "preview":
        return "preview", "explicitly requested preview renderer"
    from . import fl_render

    fl_bin = fl_render.executable()
    fl_running = int(fl_render._check_fl_instance_count(fresh=True)) > 0

    if renderer == "fl":
        if fl_bin is None:
            return "fl", "explicitly requested fl renderer (executable not found)"
        if fl_running:
            return "fl", "explicitly requested fl renderer (interactive FL is currently running)"
        return "fl", f"FL Studio CLI available ({fl_bin.name})"

    # renderer == "auto"
    if fl_bin is None:
        return "preview", "FL Studio executable not found; using offline streaming preview renderer"
    if fl_running:
        return "preview", "Interactive FL Studio is running; using offline streaming preview renderer"
    return "fl", f"FL Studio CLI available and idle ({fl_bin.name})"


def _select_stems_renderer(stems_renderer: str, *, include_stems: bool) -> tuple[str | None, str]:
    """Resolve effective stems renderer ('preview' | 'fl' | None) and selection reason."""
    if not include_stems:
        return None, "stems export disabled (include_stems=False)"
    if stems_renderer == "auto":
        return (
            "preview",
            "auto uses fast offline preview stems (pass stems_renderer='fl' for 1:1 FL Studio trackout stems)",
        )
    if stems_renderer == "preview":
        return "preview", "explicitly requested preview stems renderer"
    from . import fl_render

    fl_bin = fl_render.executable()
    fl_running = int(fl_render._check_fl_instance_count(fresh=True)) > 0
    if fl_bin is None:
        return "fl", "explicitly requested fl stems renderer (executable not found)"
    if fl_running:
        return "fl", "explicitly requested fl stems renderer (interactive FL is currently running)"
    return "fl", f"FL Studio CLI available for 1:1 trackout stems ({fl_bin.name})"


def _plan_active_stem_tracks(
    guarded_flp: Path,
    *,
    max_tracks: int | None = None,
) -> dict[str, Any]:
    """Inspect active non-Master insert tracks, bus chains, and mute sets without touching disk.

    Pure stdlib (delegates to ``flp_preview.inspect_flp_render_graph``). Keeps
    downstream non-sidechain bus chains unmuted for each track so routed buses
    and FX sends print authentically during FL Studio trackout stem renders.
    """
    from . import flp_preview

    graph = flp_preview.inspect_flp_render_graph(guarded_flp)
    mixer_tracks = graph.get("mixer_tracks") or []
    routing = graph.get("mixer_routing") or {}
    track_count = int(routing.get("track_count") or len(mixer_tracks))
    has_current = track_count >= 3
    max_insert = (track_count - 2) if has_current else max(0, track_count - 1)
    mt_by_idx: dict[int, dict[str, Any]] = {
        int(mt["index"]): mt
        for mt in mixer_tracks
        if isinstance(mt, dict) and mt.get("index") is not None
    }

    channels_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    master_routed_channels: list[str] = []
    for ch in graph.get("channels") or []:
        if not isinstance(ch, dict):
            continue
        if ch.get("kind") == "automation_clip":
            continue
        if ch.get("enabled") is False:
            continue
        t_idx = int(ch.get("mixer_track") or 0)
        ch_label = str(ch.get("name") or ch.get("plugin") or f"Channel {int(ch.get('index', 0)) + 1}")
        if t_idx == 0:
            master_routed_channels.append(ch_label)
        elif 1 <= t_idx <= max_insert:
            channels_by_track[t_idx].append(ch)

    all_active_tracks: list[int] = [
        t_idx
        for t_idx in sorted(channels_by_track)
        if not bool((mt_by_idx.get(t_idx) or {}).get("muted", False))
    ]

    # Collect non-sidechain audible mixer routing edges so bus chains stay unmuted.
    by_track = routing.get("by_track") or {}
    audible_out: dict[int, list[int]] = defaultdict(list)
    all_bus_targets: set[int] = set()
    for src_raw, routes in by_track.items():
        try:
            src_i = int(src_raw)
        except (TypeError, ValueError):
            continue
        if not (1 <= src_i <= max_insert):
            continue
        for route in routes or ():
            if not isinstance(route, dict) or not route.get("enabled", True):
                continue
            if route.get("sidechain"):
                continue
            lvl = _finite_float(route.get("level"))
            if lvl is not None and lvl <= 0.0:
                continue
            dst_i = int(route["dst"])
            if 0 <= dst_i <= max_insert and dst_i != src_i:
                audible_out[src_i].append(dst_i)
                if dst_i >= 1:
                    all_bus_targets.add(dst_i)

    def _downstream_buses(start_track: int) -> list[int]:
        seen: set[int] = {0, start_track}
        queue: deque[int] = deque([start_track])
        buses: list[int] = []
        while queue:
            cur = queue.popleft()
            for dst in audible_out.get(cur, ()):
                if dst in seen:
                    continue
                seen.add(dst)
                if dst >= 1 and not bool((mt_by_idx.get(dst) or {}).get("muted", False)):
                    buses.append(dst)
                    queue.append(dst)
        return sorted(buses)

    unmuted_buses = {
        b for b in all_bus_targets
        if not bool((mt_by_idx.get(b) or {}).get("muted", False))
    }
    mute_universe = set(all_active_tracks) | unmuted_buses

    if max_tracks is not None and len(all_active_tracks) > max_tracks:
        selected_tracks = all_active_tracks[:max_tracks]
        skipped_indices = all_active_tracks[max_tracks:]
    else:
        selected_tracks = all_active_tracks
        skipped_indices = []

    used_stem_names: dict[str, int] = defaultdict(int)
    planned_tracks: list[dict[str, Any]] = []
    for t_idx in selected_tracks:
        mt = mt_by_idx.get(t_idx) or {}
        t_name = str(mt.get("name") or f"Insert {t_idx}")
        safe_track_name = _safe_filename(t_name, fallback=f"track_{t_idx:02d}")
        base_fname = f"track_{t_idx:02d}_{safe_track_name}"
        fkey = base_fname.casefold()
        used_stem_names[fkey] += 1
        final_fname = (
            f"{base_fname}.wav"
            if used_stem_names[fkey] == 1
            else f"{base_fname}_{used_stem_names[fkey]}.wav"
        )
        bus_chain = _downstream_buses(t_idx)
        keep_unmuted = {0, t_idx, *bus_chain}
        mute_tracks = sorted(idx for idx in mute_universe if idx not in keep_unmuted)
        ch_names = [
            str(c.get("name") or c.get("plugin") or f"Channel {int(c.get('index', 0)) + 1}")
            for c in channels_by_track[t_idx]
        ]
        planned_tracks.append({
            "track": t_idx,
            "name": t_name,
            "filename": final_fname,
            "relative_path": f"stems/{final_fname}",
            "channels": ch_names,
            "bus_chain": bus_chain,
            "mute_tracks": mute_tracks,
        })

    return {
        "track_count": track_count,
        "max_insert": max_insert,
        "has_ev236": any(mt.get("flags") is not None for mt in mixer_tracks),
        "all_active_track_indices": all_active_tracks,
        "planned_tracks": planned_tracks,
        "skipped_tracks": [
            {
                "track": t_idx,
                "name": str((mt_by_idx.get(t_idx) or {}).get("name") or f"Insert {t_idx}"),
            }
            for t_idx in skipped_indices
        ],
        "capped": bool(skipped_indices),
        "master_routed_channels": master_routed_channels,
    }


def _measure_stem_audio(wav_path: Path) -> dict[str, Any]:
    """Measure exact stem duration (seconds), RMS dBFS, sample peak dBFS, and true peak dBTP."""
    try:
        from . import loudness

        m = loudness.measure(str(wav_path))
        return {
            "duration_sec": _safe_round(m.get("seconds"), 3),
            "rms_dbfs": _safe_round(m.get("rms_dbfs"), 2),
            "peak_dbfs": _safe_round(m.get("sample_peak_dbfs"), 2),
            "true_peak_dbtp": _safe_round(m.get("true_peak_dbtp"), 2),
        }
    except Exception:  # noqa: BLE001 - fall back to stdlib wave header metrics
        pass

    import wave

    duration_sec: float | None = None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            if sr > 0:
                duration_sec = _safe_round(wf.getnframes() / float(sr), 3)
    except (wave.Error, EOFError, OSError):
        duration_sec = None
    return {
        "duration_sec": duration_sec,
        "rms_dbfs": None,
        "peak_dbfs": None,
        "true_peak_dbtp": None,
    }


def _wav_frame_spec(wav_path: Path) -> tuple[int, int] | None:
    """Return ``(frames, sample_rate)`` for a WAV file, or None if unreadable."""
    try:
        import soundfile as sf

        info = sf.info(str(wav_path))
        if info.frames > 0 and info.samplerate > 0:
            return int(info.frames), int(info.samplerate)
    except Exception:  # noqa: BLE001 - fall back to stdlib wave header
        pass
    import wave

    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = int(wf.getnframes())
            sr = int(wf.getframerate())
            if frames > 0 and sr > 0:
                return frames, sr
    except (wave.Error, EOFError, OSError):
        pass
    return None


def _pad_stem_to_frames(wav_path: Path, target_frames: int, expected_sr: int) -> bool:
    """Losslessly zero-pad a shorter FL stem WAV to ``target_frames`` for 1:1 Master trackout alignment.

    FL Studio renders individual dry tracks shorter than tracks with long reverb/delay
    tails in 'Leave remainder' mode. Trailing zero-padding gives every trackout stem
    exact sample-accurate duration parity with the Master WAV without altering any audio.
    """
    if target_frames <= 0 or expected_sr <= 0:
        return False
    try:
        import numpy as np
        import soundfile as sf

        info = sf.info(str(wav_path))
        if info.samplerate != expected_sr or info.frames <= 0 or info.frames >= target_frames:
            return False
        pad_frames = target_frames - int(info.frames)
        # Guard against unreasonable allocation/writes (> 10 minutes at 96 kHz).
        if pad_frames <= 0 or pad_frames > 96_000 * 600:
            return False
        fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-pad-", suffix=".wav", dir=str(wav_path.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with sf.SoundFile(str(wav_path), "r") as rfh, sf.SoundFile(
                str(tmp_path),
                "w",
                samplerate=info.samplerate,
                channels=info.channels,
                subtype=info.subtype,
                format=info.format,
            ) as wfh:
                block = 65536
                while True:
                    chunk = rfh.read(block, dtype="float64", always_2d=True)
                    if len(chunk) == 0:
                        break
                    wfh.write(chunk)
                zeros = np.zeros((min(block, pad_frames), info.channels), dtype=np.float64)
                rem = pad_frames
                while rem > 0:
                    n = min(len(zeros), rem)
                    wfh.write(zeros[:n])
                    rem -= n
            os.replace(tmp_path, wav_path)
            return True
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    except Exception:  # noqa: BLE001 - never fail export if tail padding cannot run
        log.debug("Could not zero-pad stem %s to %d frames", wav_path, target_frames, exc_info=True)
        return False


def _render_fl_trackout_stems(
    guarded_flp: Path,
    stem_plan: dict[str, Any],
    *,
    stage_root: Path,
    stems_dir: Path,
    overwrite: bool,
    timeout_sec: float,
    warnings: list[str],
    align_frames: tuple[int, int] | None = None,
    final_stems_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Render true 1:1 per-track stems sequentially through real FL Studio CLI (`fl_render.render`).

    For each active non-Master insert track, writes a temporary muted sibling `.flp`
    in ``stage_root`` toggling FL64/OsxFL-verified ``ev 236`` bit ``0x08`` via
    ``flp_builder.build_flp(..., mixer_tracks=...)`` while preserving Master ``0``,
    the target track, and its downstream bus chain unmuted.
    """
    from . import fl_render, flp_builder

    if stem_plan.get("capped"):
        skipped = stem_plan.get("skipped_tracks") or []
        skipped_desc = ", ".join(f"{s['track']} ({s['name']})" for s in skipped[:6])
        if len(skipped) > 6:
            skipped_desc += f", ... (+{len(skipped) - 6} more)"
        warnings.append(
            f"FL trackout stems capped at {_MAX_FL_STEM_TRACKS} active insert tracks "
            f"(project has {len(stem_plan.get('all_active_track_indices') or [])}; "
            f"skipped: {skipped_desc})."
        )

    master_chs = stem_plan.get("master_routed_channels") or []
    if master_chs:
        ch_desc = ", ".join(master_chs[:8])
        if len(master_chs) > 8:
            ch_desc += f", ... (+{len(master_chs) - 8} more)"
        warnings.append(
            "Channel(s) routed directly to Master (track 0) cannot be isolated via mixer track muting "
            f"and may bleed into FL trackout stems: {ch_desc}."
        )

    planned_tracks = list(stem_plan.get("planned_tracks") or [])
    if not planned_tracks:
        return [], []
    if not stem_plan.get("has_ev236"):
        raise RuntimeError(
            "Source .flp has no mixer track definitions (ev 236) required for FL Studio trackout stem soloing."
        )

    eff_final_dir = final_stems_dir if final_stems_dir is not None else stems_dir
    staged_mode = final_stems_dir is not None

    # Pre-validate final destination stem paths & overwrite policy BEFORE launching any FL processes.
    guarded_targets: list[tuple[dict[str, Any], Path, Path]] = []
    for item in planned_tracks:
        final_stem = path_guard.guard_path(
            eff_final_dir / item["filename"],
            mode="write",
            purpose="track stem WAV",
            allow_missing=True,
        )
        if not overwrite and final_stem.exists():
            raise FileExistsError(
                f"Track stem file already exists: {final_stem}; pass overwrite=True to replace it"
            )
        write_stem = (stems_dir / item["filename"]) if staged_mode else final_stem
        guarded_targets.append((item, write_stem, final_stem))

    per_track_timeout = min(90.0, max(20.0, float(timeout_sec)))
    total_budget = min(
        _MAX_FL_STEMS_TOTAL_TIMEOUT_SEC,
        per_track_timeout * len(guarded_targets),
    )
    deadline = time.monotonic() + total_budget

    solo_flp_dir = stage_root / "fl_stems_flps"
    solo_wav_dir = stage_root / "fl_stems_wavs"
    solo_flp_dir.mkdir(parents=True, exist_ok=True)
    solo_wav_dir.mkdir(parents=True, exist_ok=True)

    staged_results: list[tuple[dict[str, Any], Path, Path, Path]] = []
    for item, write_stem, final_stem in guarded_targets:
        t_num = int(item["track"])
        t_name = str(item["name"])
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise RuntimeError(
                f"FL Studio CLI trackout stem render exceeded total timeout budget "
                f"({total_budget:.0f}s) before track {t_num} ({t_name})."
            )
        step_timeout = min(per_track_timeout, remaining)

        mixer_tracks_spec: dict[str, dict[str, bool]] = {
            "0": {"mute": False},
            str(t_num): {"mute": False},
        }
        for bus_idx in item.get("bus_chain") or ():
            mixer_tracks_spec[str(int(bus_idx))] = {"mute": False}
        for mute_idx in item.get("mute_tracks") or ():
            mixer_tracks_spec[str(int(mute_idx))] = {"mute": True}

        solo_flp_path = solo_flp_dir / f"stem_{t_num:02d}_solo.flp"
        built = flp_builder.build_flp(
            solo_flp_path,
            source_path=guarded_flp,
            mixer_tracks=mixer_tracks_spec,
            overwrite=True,
            dry_run=False,
        )
        if not isinstance(built, dict) or not built.get("ok"):
            raise RuntimeError(
                f"Failed to prepare solo FLP for mixer track {t_num} ({t_name}): "
                f"{(built or {}).get('error', 'unknown error') if isinstance(built, dict) else built!r}"
            )

        solo_out_base = solo_wav_dir / f"stem_{t_num:02d}_out"
        try:
            fl_res = fl_render.render(
                str(solo_flp_path),
                output_path=str(solo_out_base),
                formats=("wav",),
                timeout_sec=step_timeout,
            )
        finally:
            try:
                solo_flp_path.unlink(missing_ok=True)
            except OSError:
                pass

        if not isinstance(fl_res, dict) or not fl_res.get("ok"):
            err_msg = str((fl_res or {}).get("error") or "FL Studio CLI render failed")
            hint = str((fl_res or {}).get("hint") or "")
            raise RuntimeError(
                f"FL Studio CLI stem render failed for track {t_num} ({t_name}): {err_msg}"
                + (f" ({hint})" if hint else "")
            )

        outputs_map = fl_res.get("outputs") or {}
        wav_src = Path(
            (outputs_map.get("wav") or {}).get("path")
            or fl_res.get("output_path")
            or solo_out_base.with_suffix(".wav")
        )
        if not wav_src.is_file() or wav_src.stat().st_size <= 0:
            raise RuntimeError(
                f"FL Studio CLI reported success for track {t_num} ({t_name}) but did not produce {wav_src}"
            )
        staged_results.append((item, wav_src, write_stem, final_stem))

    # Determine common alignment target (Master frame count when Master is FL-rendered,
    # otherwise the longest FL-rendered stem) so dry tracks match reverbed tracks 1:1.
    target_frames: int | None = None
    target_sr: int | None = None
    if align_frames is not None:
        target_frames, target_sr = align_frames
    else:
        for _, wav_src, _, _ in staged_results:
            spec = _wav_frame_spec(wav_src)
            if spec is not None:
                if target_sr is None:
                    target_sr = spec[1]
                if spec[1] == target_sr and (target_frames is None or spec[0] > target_frames):
                    target_frames = spec[0]

    stems_dir.mkdir(parents=True, exist_ok=True)
    exported_stems: list[dict[str, Any]] = []
    stem_paths_written: list[Path] = []
    for item, wav_src, write_stem, final_stem in staged_results:
        if staged_mode:
            os.replace(wav_src, write_stem)
        else:
            _publish_file(wav_src, write_stem, overwrite=overwrite)
        raw_spec = _wav_frame_spec(write_stem)
        raw_dur = (
            _safe_round(raw_spec[0] / float(raw_spec[1]), 3)
            if raw_spec is not None and raw_spec[1] > 0
            else None
        )
        tail_padded = False
        if target_frames is not None and target_sr is not None:
            tail_padded = _pad_stem_to_frames(write_stem, target_frames, target_sr)
        stem_paths_written.append(write_stem)
        metrics = _measure_stem_audio(write_stem)
        stem_entry: dict[str, Any] = {
            "track": int(item["track"]),
            "name": str(item["name"]),
            "path": str(final_stem),
            "relative_path": f"stems/{final_stem.name}",
            "rms_dbfs": metrics["rms_dbfs"],
            "peak_dbfs": metrics["peak_dbfs"],
            "true_peak_dbtp": metrics["true_peak_dbtp"],
            "duration_sec": metrics["duration_sec"],
            "bytes": write_stem.stat().st_size,
            "renderer": "fl",
            "bus_chain": list(item.get("bus_chain") or []),
            "channels": list(item.get("channels") or []),
        }
        if tail_padded and raw_dur is not None:
            stem_entry["raw_duration_sec"] = raw_dur
            stem_entry["tail_padded_to_master"] = True
        exported_stems.append(stem_entry)
    return exported_stems, stem_paths_written


def _evaluate_delivery_compliance(master_wav: Path, platform: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run BS.1770 loudness measurement and multi-platform delivery compliance evaluation."""
    from . import loudness

    loud = loudness.measure(str(master_wav))
    raw_comp = loudness.delivery_compliance_check(loud)
    raw_platforms = raw_comp.get("platforms") or {}

    platforms_out: dict[str, dict[str, Any]] = {}
    for plat in VALID_PLATFORMS:
        mapped = _PLATFORM_LOUDNESS_MAP[plat]
        src = dict(raw_platforms.get(mapped) or {})
        spec = _PLATFORM_SPECS[plat]
        src["label"] = spec["label"]
        src["target_lufs"] = spec["target_lufs"]
        src["max_true_peak_dbtp"] = spec["max_true_peak_dbtp"]
        platforms_out[plat] = src

    target_summary = platforms_out[platform]
    ready_core = [p for p in CORE_REPORT_PLATFORMS if platforms_out[p].get("status") == "pass"]
    ready_all = [p for p in VALID_PLATFORMS if platforms_out[p].get("status") == "pass"]

    audio_metrics = {
        "integrated_lufs": _safe_round(loud.get("integrated_lufs"), 2),
        "momentary_max_lufs": _safe_round(loud.get("momentary_max_lufs"), 2),
        "short_term_max_lufs": _safe_round(loud.get("short_term_max_lufs"), 2),
        "lra_lu": _safe_round(loud.get("lra_lu"), 2),
        "true_peak_dbtp": _safe_round(loud.get("true_peak_dbtp"), 2),
        "sample_peak_dbfs": _safe_round(loud.get("sample_peak_dbfs"), 2),
        "rms_dbfs": _safe_round(loud.get("rms_dbfs"), 2),
        "crest_db": _safe_round(loud.get("crest_db"), 2),
        "dc_offset": _safe_round(loud.get("dc_offset"), 6),
        "correlation": _safe_round(loud.get("correlation"), 4),
        "low_end_correlation": _safe_round(loud.get("low_end_correlation"), 4),
        "mono_loss_db": _safe_round(loud.get("mono_loss_db"), 3),
        "low_end_mono_loss_db": _safe_round(loud.get("low_end_mono_loss_db"), 3),
        "seconds": _safe_round(loud.get("seconds"), 3),
        "sample_rate": int(loud.get("sample_rate") or 0),
        "channels": int(loud.get("channels") or 0),
    }

    compliance = {
        "target_platform": platform,
        "target_status": target_summary.get("status", "fail"),
        "target_label": target_summary.get("label"),
        "target_lufs": target_summary.get("target_lufs"),
        "max_true_peak_dbtp": target_summary.get("max_true_peak_dbtp"),
        "loudness_penalty_db": target_summary.get("loudness_penalty_db"),
        "true_peak_ok": bool(target_summary.get("true_peak_ok")),
        "lra_ok": bool(target_summary.get("lra_ok")),
        "notes": list(target_summary.get("notes") or []),
        "overall_ready_for": ready_all,
        "core_platforms_ready": ready_core,
        "issues": list(raw_comp.get("issues") or []),
        "platforms": platforms_out,
    }
    return _sanitize_json(audio_metrics), _sanitize_json(compliance)


def _package_stems_zip(stem_files: list[Path], zip_target: Path, *, overwrite: bool = True) -> list[str]:
    """Atomically zip ``stem_files`` into ``zip_target`` using verified zip-slip-safe ``stems/<name>.wav`` arcnames."""
    zip_target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-zip-", suffix=".zip.part", dir=str(zip_target.parent))
    tmp_zip = Path(tmp_name)
    arcnames: list[str] = []
    used_arcs: dict[str, int] = defaultdict(int)
    emitted_arcs: set[str] = set()
    try:
        with os.fdopen(fd, "wb") as zfh:
            with zipfile.ZipFile(zfh, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for src in stem_files:
                    base_arc = _safe_zip_arcname("stems", src.name)
                    key = base_arc.casefold()
                    used_arcs[key] += 1
                    if used_arcs[key] == 1 and key not in emitted_arcs:
                        arc = base_arc
                    else:
                        p = PurePosixPath(base_arc)
                        while True:
                            if used_arcs[key] < 2:
                                used_arcs[key] = 2
                            tag = f"_{used_arcs[key]}"
                            max_prefix = max(1, 64 - len(tag))
                            prefix = p.stem[:max_prefix].rstrip("._- ") or "stem"
                            arc = _safe_zip_arcname("stems", f"{prefix}{tag}{p.suffix}")
                            if arc.casefold() not in emitted_arcs:
                                break
                            used_arcs[key] += 1
                    emitted_arcs.add(arc.casefold())
                    zf.write(str(src), arcname=arc)
                    arcnames.append(arc)
            zfh.flush()
            _fsync(zfh.fileno())
        _publish_file(tmp_zip, zip_target, overwrite=overwrite)
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass
    return arcnames


def _encode_mp3_ffmpeg(
    master_wav: Path,
    mp3_target: Path,
    warnings: list[str],
    *,
    overwrite: bool = True,
) -> bool:
    """Optionally encode 320 kbps MP3 from ``master_wav`` via ``ffmpeg``; never crashes when unavailable."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        warnings.append("MP3 export skipped: 'ffmpeg' was not found on PATH. Master WAV was still exported.")
        return False
    mp3_target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".flmcp-mp3-", suffix=".mp3", dir=str(mp3_target.parent))
    os.close(fd)
    tmp_mp3 = Path(tmp_name)
    try:
        res = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-i",
                str(master_wav),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(tmp_mp3),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
        if res.returncode == 0 and tmp_mp3.is_file() and tmp_mp3.stat().st_size > 0:
            _publish_file(tmp_mp3, mp3_target, overwrite=overwrite)
            return True
        err_snip = (res.stderr or res.stdout or "").strip()[:200]
        warnings.append(
            f"MP3 encoding via ffmpeg failed (exit {res.returncode}): {err_snip or 'no output'}. "
            "Master WAV was still exported."
        )
        return False
    except (OSError, subprocess.TimeoutExpired) as exc:
        warnings.append(f"MP3 encoding via ffmpeg failed ({exc}). Master WAV was still exported.")
        return False
    finally:
        if tmp_mp3.exists():
            try:
                tmp_mp3.unlink()
            except OSError:
                pass


def _render_delivery_certificate_md(report: dict[str, Any]) -> str:
    """Render a clean, human-readable ``DELIVERY_CERTIFICATE.md`` from a delivery report dict."""
    proj = report.get("project") or {}
    audio = report.get("audio_metrics") or {}
    comp = report.get("delivery_compliance") or {}
    artifacts = report.get("artifacts") or []
    warnings = report.get("warnings") or []

    def _fmt(val: Any, suffix: str = "") -> str:
        if val is None:
            return "N/A"
        if isinstance(val, float):
            return f"{val:+.2f}{suffix}" if suffix in (" LUFS", " dBTP", " dBFS", " dB") else f"{val:.2f}{suffix}"
        return f"{val}{suffix}"

    ts = proj.get("time_signature") or [4, 4]
    ts_str = f"{ts[0]}/{ts[1]}" if isinstance(ts, (list, tuple)) and len(ts) == 2 else "4/4"
    title = proj.get("title") or Path(str(report.get("flp_path") or "Project")).stem
    author = proj.get("author") or "Unspecified"
    genre = proj.get("genre") or "Unspecified"

    lines: list[str] = [
        f"# Release / Beat-Lease Delivery Certificate — {title}",
        "",
        "## Project Metadata",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| **Title** | {title} |",
        f"| **Author** | {author} |",
        f"| **Genre** | {genre} |",
        f"| **Tempo** | {proj.get('tempo', 'N/A')} BPM |",
        f"| **Time Signature** | {ts_str} |",
        f"| **FL Version** | {proj.get('fl_version') or 'Unknown'} |",
        f"| **Channels / Mixer Tracks / Patterns** | {proj.get('channel_count', 0)} / {proj.get('mixer_track_count', 0)} / {proj.get('pattern_count', 0)} |",
        f"| **Renderer Used** | `{report.get('renderer_used', 'preview')}` |",
        f"| **Stems Renderer Used** | `{report.get('stems_renderer_used') or 'none'}` |",
        f"| **Stems Match Master Engine** | {'N/A (stems disabled)' if report.get('stems_match_master') is None else ('Yes' if report.get('stems_match_master') else 'No (fast offline preview stems — pass stems_renderer=fl for 1:1 FL stems)')} |",
        f"| **Target Platform** | `{report.get('platform', 'spotify')}` ({str(comp.get('target_status', 'unknown')).upper()}) |",
        "",
        "## Master Audio Measurements (BS.1770-4)",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| **Integrated Loudness** | {_fmt(audio.get('integrated_lufs'), ' LUFS')} |",
        f"| **True Peak (4x oversampled)** | {_fmt(audio.get('true_peak_dbtp'), ' dBTP')} |",
        f"| **Loudness Range (LRA)** | {_fmt(audio.get('lra_lu'), ' LU')} |",
        f"| **Sample Peak** | {_fmt(audio.get('sample_peak_dbfs'), ' dBFS')} |",
        f"| **RMS Level** | {_fmt(audio.get('rms_dbfs'), ' dBFS')} |",
        f"| **Dynamic Crest Factor** | {_fmt(audio.get('crest_db'), ' dB')} |",
        f"| **DC Offset** | {audio.get('dc_offset') if audio.get('dc_offset') is not None else 'N/A'} |",
        f"| **Stereo Correlation** | {audio.get('correlation') if audio.get('correlation') is not None else 'N/A'} |",
        f"| **Low-End (<200 Hz) Correlation** | {audio.get('low_end_correlation') if audio.get('low_end_correlation') is not None else 'N/A'} |",
        f"| **Low-End Mono Loss** | {_fmt(audio.get('low_end_mono_loss_db'), ' dB')} |",
        f"| **Duration / Sample Rate** | {audio.get('seconds', 'N/A')} s @ {audio.get('sample_rate', 'N/A')} Hz |",
        "",
        "## Platform Delivery Compliance",
        "",
        "| Platform | Target LUFS | Max True Peak | Loudness Penalty | True Peak OK | Status |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    platforms_map = comp.get("platforms") or {}
    for plat_key in (*CORE_REPORT_PLATFORMS, "soundcloud"):
        pinfo = platforms_map.get(plat_key) or {}
        label = pinfo.get("label") or plat_key
        tgt_lufs = _fmt(pinfo.get("target_lufs"), " LUFS")
        max_tp = _fmt(pinfo.get("max_true_peak_dbtp"), " dBTP")
        pen = _fmt(pinfo.get("loudness_penalty_db"), " dB")
        tp_ok = "YES" if pinfo.get("true_peak_ok") else "NO"
        status = str(pinfo.get("status", "fail")).upper()
        lines.append(f"| {label} (`{plat_key}`) | {tgt_lufs} | {max_tp} | {pen} | {tp_ok} | **{status}** |")

    issues = comp.get("issues") or []
    if issues:
        lines.extend(["", "### Compliance Issues", ""])
        for iss in issues:
            lines.append(f"- {iss}")

    lines.extend([
        "",
        "## Exported Artifact Inventory",
        "",
        "| Artifact | Kind | Size |",
        "| --- | --- | --- |",
    ])
    for art in artifacts:
        rel = art.get("relative_path") or Path(str(art.get("path") or "")).name
        kind = art.get("kind") or "file"
        size_str = _format_bytes(int(art.get("bytes") or 0))
        lines.append(f"| `{rel}` | {kind} | {size_str} ({int(art.get('bytes') or 0):,} B) |")

    if warnings:
        lines.extend(["", "## Warnings & Notes", ""])
        for w in warnings:
            lines.append(f"- {w}")

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Public Release / Beat-Lease Delivery Pack Exporter
# ---------------------------------------------------------------------------

def export_delivery_pack(
    flp_path: str | Path,
    output_dir: str | Path,
    *,
    renderer: str = "auto",
    stems_renderer: str = "auto",
    platform: str = "spotify",
    include_stems: bool = True,
    include_midi: bool = True,
    include_mp3: bool = False,
    zip_stems: bool = True,
    max_seconds: float | None = None,
    timeout_sec: float = _DEFAULT_FL_STEM_TIMEOUT_SEC,
    overwrite: bool = False,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Build a complete release / beat-lease delivery pack from a saved ``.flp`` project.

    When ``dry_run=True`` (default), inspects project metadata and returns the full
    planned manifest (``planned_files``, ``renderer_selected``, ``stems_renderer_selected``,
    ``planned_stem_tracks``, ``platform``, ``would_overwrite``) WITHOUT creating
    directories or writing any files.

    When ``dry_run=False``, renders Master WAV (+ optional MP3 & per-track stems +
    zip-slip-safe ``<stem>_stems.zip``), exports SMF Type 1 MIDI files into ``midi/``,
    measures BS.1770 loudness and multi-platform delivery compliance, and atomically
    writes ``DELIVERY_REPORT.json`` (``allow_nan=False``) and ``DELIVERY_CERTIFICATE.md``.

    ``stems_renderer`` controls how per-track stems are rendered:
    * ``"auto"`` (default): uses the fast ``< 500 ms`` offline streaming preview stems.
    * ``"preview"``: forces headless ``flp_preview`` stems.
    * ``"fl"`` (aliases ``"fl_studio"``, ``"fl64"``, ``"osxfl"``): renders true 1:1
      per-track stems via real FL Studio CLI (``fl_render.render``) using temporary
      muted sibling ``.flp`` files (up to ``_MAX_FL_STEM_TRACKS = 24`` active tracks).
    """
    t0 = time.perf_counter()

    # 1. Strict parameter validation BEFORE touching disk.
    eff_renderer_req = _normalize_renderer_arg(renderer, param_name="renderer")
    eff_stems_renderer_req = _normalize_renderer_arg(stems_renderer, param_name="stems_renderer")

    if not isinstance(platform, str) or platform.strip().lower() not in VALID_PLATFORMS:
        raise ValueError(
            f"Unsupported platform {platform!r}; choose from {', '.join(VALID_PLATFORMS)}"
        )
    eff_platform = platform.strip().lower()

    for name, val in (
        ("include_stems", include_stems),
        ("include_midi", include_midi),
        ("include_mp3", include_mp3),
        ("zip_stems", zip_stems),
        ("overwrite", overwrite),
        ("dry_run", dry_run),
    ):
        if not isinstance(val, bool):
            raise ValueError(f"{name} must be a bool, got {val!r}")

    eff_max_sec: float | None = None
    if max_seconds is not None:
        ms = _finite_float(max_seconds)
        if ms is None or not (0.0 < ms <= _MAX_RENDER_SECONDS):
            raise ValueError(
                f"max_seconds must be a finite number in (0, {_MAX_RENDER_SECONDS}], got {max_seconds!r}"
            )
        eff_max_sec = ms

    eff_timeout_sec = _finite_float(timeout_sec)
    if eff_timeout_sec is None or eff_timeout_sec <= 0.0:
        raise ValueError(f"timeout_sec must be a positive finite number, got {timeout_sec!r}")

    # 2. Path security guards + .flp size ceiling.
    guarded_flp = _check_flp_file(flp_path)
    guarded_out = path_guard.guard_path(
        output_dir, mode="write", purpose="delivery pack output directory", allow_missing=True
    )
    if guarded_out.exists() and guarded_out.is_file():
        raise ValueError(f"output_dir must be a directory path, not an existing file: {guarded_out}")

    # 3. Read-only project metadata inspection.
    from . import flp_builder

    info = flp_parser.inspect_flp(guarded_flp)
    if not info.get("ok"):
        raise ValueError(f"Failed to parse .flp project: {info.get('error', 'unknown error')}")

    eff_ts = flp_builder.effective_time_signature(info) or (4, 4)
    project_meta: dict[str, Any] = {
        "title": info.get("title") or guarded_flp.stem,
        "author": info.get("author"),
        "genre": info.get("genre"),
        "tempo": _safe_round(info.get("tempo") or 120.0, 3),
        "time_signature": [int(eff_ts[0]), int(eff_ts[1])],
        "ppq": int(info.get("ppq") or 96),
        "fl_version": info.get("fl_version"),
        "channel_count": len(info.get("channels") or []),
        "mixer_track_count": len(info.get("mixer_tracks") or []),
        "pattern_count": len(info.get("patterns") or []),
        "channels": [
            {
                "index": ch.get("index"),
                "name": ch.get("name") or ch.get("plugin") or f"Channel {int(ch.get('index', 0)) + 1}",
                "plugin": ch.get("plugin"),
                "mixer_track": ch.get("mixer_track"),
            }
            for ch in (info.get("channels") or [])
            if isinstance(ch, dict)
        ],
    }

    renderer_selected, renderer_reason = _select_renderer(eff_renderer_req)
    stems_renderer_selected, stems_renderer_reason = _select_stems_renderer(
        eff_stems_renderer_req,
        include_stems=include_stems,
    )
    stem_plan: dict[str, Any] | None = (
        _plan_active_stem_tracks(
            guarded_flp,
            max_tracks=_MAX_FL_STEM_TRACKS if stems_renderer_selected == "fl" else None,
        )
        if include_stems
        else None
    )
    safe_stem = _safe_filename(guarded_flp.stem, fallback="project")

    # 4. Build planned manifest (used for dry_run and pre-flight overwrite checks).
    master_wav_path = path_guard.guard_path(
        guarded_out / f"{safe_stem}_master.wav",
        mode="write",
        purpose="master WAV output",
        allow_missing=True,
    )
    master_mp3_path = path_guard.guard_path(
        guarded_out / f"{safe_stem}_master.mp3",
        mode="write",
        purpose="master MP3 output",
        allow_missing=True,
    )
    stems_dir = path_guard.guard_path(
        guarded_out / "stems",
        mode="write",
        purpose="stems output directory",
        allow_missing=True,
    )
    stems_zip_path = path_guard.guard_path(
        guarded_out / f"{safe_stem}_stems.zip",
        mode="write",
        purpose="stems ZIP archive",
        allow_missing=True,
    )
    midi_dir = path_guard.guard_path(
        guarded_out / "midi",
        mode="write",
        purpose="MIDI export directory",
        allow_missing=True,
    )
    if include_stems and stems_dir.exists() and not stems_dir.is_dir():
        raise ValueError(f"stems output path exists and is not a directory: {stems_dir}")
    if include_midi and midi_dir.exists() and not midi_dir.is_dir():
        raise ValueError(f"MIDI output path exists and is not a directory: {midi_dir}")
    full_midi_path = midi_dir / f"{safe_stem}_full_arrangement.mid"
    report_json_path = path_guard.guard_path(
        guarded_out / "DELIVERY_REPORT.json",
        mode="write",
        purpose="delivery report JSON",
        allow_missing=True,
    )
    cert_md_path = path_guard.guard_path(
        guarded_out / "DELIVERY_CERTIFICATE.md",
        mode="write",
        purpose="delivery certificate Markdown",
        allow_missing=True,
    )

    planned_entries: list[dict[str, Any]] = [
        {"kind": "master_wav", "relative_path": master_wav_path.name, "path": str(master_wav_path)},
    ]
    core_target_paths: list[Path] = [master_wav_path, report_json_path, cert_md_path]

    if include_mp3:
        planned_entries.append({"kind": "master_mp3", "relative_path": master_mp3_path.name, "path": str(master_mp3_path)})
        core_target_paths.append(master_mp3_path)
    if include_stems:
        planned_entries.append({"kind": "stems_dir", "relative_path": "stems/", "path": str(stems_dir)})
        if zip_stems:
            planned_entries.append({"kind": "stems_zip", "relative_path": stems_zip_path.name, "path": str(stems_zip_path)})
            core_target_paths.append(stems_zip_path)
    if include_midi:
        planned_entries.append({
            "kind": "midi_full",
            "relative_path": f"midi/{full_midi_path.name}",
            "path": str(full_midi_path),
        })
        core_target_paths.append(full_midi_path)
    planned_entries.extend([
        {"kind": "report_json", "relative_path": report_json_path.name, "path": str(report_json_path)},
        {"kind": "certificate_md", "relative_path": cert_md_path.name, "path": str(cert_md_path)},
    ])

    would_overwrite = [str(p) for p in core_target_paths if p.exists()]
    if include_stems and stems_dir.is_dir():
        for existing_wav in sorted(stems_dir.glob("*.wav")):
            would_overwrite.append(str(existing_wav))
    if include_midi and midi_dir.is_dir():
        for existing_mid in sorted(midi_dir.glob("*.mid")):
            s_mid = str(existing_mid)
            if s_mid not in would_overwrite:
                would_overwrite.append(s_mid)

    if dry_run:
        planned_stem_tracks = [
            {
                "track": item["track"],
                "name": item["name"],
                "channels": item["channels"],
                "bus_chain": item["bus_chain"],
                "relative_path": item["relative_path"],
            }
            for item in ((stem_plan or {}).get("planned_tracks") or [])
        ]
        dry_payload: dict[str, Any] = {
            "ok": True,
            "dry_run": True,
            "flp_path": str(guarded_flp),
            "output_dir": str(guarded_out),
            "renderer_requested": eff_renderer_req,
            "renderer_selected": renderer_selected,
            "renderer_reason": renderer_reason,
            "stems_renderer_requested": eff_stems_renderer_req,
            "stems_renderer_selected": stems_renderer_selected,
            "stems_renderer_reason": stems_renderer_reason,
            "platform": eff_platform,
            "include_stems": include_stems,
            "include_midi": include_midi,
            "include_mp3": include_mp3,
            "zip_stems": zip_stems,
            "max_seconds": eff_max_sec,
            "project": project_meta,
            "planned_files": planned_entries,
            "planned_stem_tracks": planned_stem_tracks,
            "stems_capped": bool(stem_plan and stem_plan.get("capped")),
            "max_fl_stem_tracks": _MAX_FL_STEM_TRACKS,
            "would_overwrite": would_overwrite,
        }
        if stem_plan and stem_plan.get("skipped_tracks"):
            dry_payload["skipped_stem_tracks"] = stem_plan["skipped_tracks"]
        return _sanitize_json(dry_payload)

    # 5. Enforce overwrite=False and malformed note/playlist block guards BEFORE creating any directory.
    if include_midi:
        if info.get("malformed_note_blocks"):
            raise ValueError(
                f"Cannot export delivery pack MIDI: source .flp contains malformed/undecodable "
                f"note block(s): {info['malformed_note_blocks']}"
            )
        if info.get("malformed_playlist_blocks"):
            raise ValueError(
                f"Cannot export delivery pack MIDI: source .flp contains malformed/unrecognized "
                f"playlist block(s): {info['malformed_playlist_blocks']}"
            )
    if not overwrite and would_overwrite:
        raise FileExistsError(
            f"Delivery pack target already exists: {would_overwrite[0]}; pass overwrite=True to replace existing files"
        )

    # 6. Stage ALL generated files in a sibling staging directory and publish cleanly as one generation.
    warnings: list[str] = []
    if info.get("malformed_note_blocks"):
        warnings.append(
            f"Source .flp contains malformed/undecodable note block(s): {info['malformed_note_blocks']}"
        )
    guarded_out.mkdir(parents=True, exist_ok=True)
    staging_parent = _staging_parent_for(guarded_out)
    staging_dir = tempfile.TemporaryDirectory(prefix=".flmcp-pack-", dir=str(staging_parent))
    renderer_used = renderer_selected
    stems_renderer_used: str | None = stems_renderer_selected if include_stems else None
    preview_audit: dict[str, Any] | None = None
    mp3_exported = False
    exported_stems: list[dict[str, Any]] = []
    staged_stem_paths: list[Path] = []
    stems_zip_entries: list[str] = []

    try:
        stage_root = Path(staging_dir.name)
        stage_work = stage_root / "work"
        stage_out = stage_root / "publish"
        stage_work.mkdir(parents=True, exist_ok=True)
        stage_out.mkdir(parents=True, exist_ok=True)

        stage_master_wav = stage_out / master_wav_path.name
        stage_master_mp3 = stage_out / master_mp3_path.name
        stage_stems_dir = stage_out / "stems"
        stage_stems_zip = stage_out / stems_zip_path.name
        stage_midi_dir = stage_out / "midi"
        stage_cert_md = stage_out / cert_md_path.name
        stage_report_json = stage_out / report_json_path.name
        publish_pairs: list[tuple[Path, Path]] = []

        preview_max_sec = eff_max_sec if eff_max_sec is not None else _MAX_RENDER_SECONDS

        def _run_preview_render(*, stems: bool, keep_master: bool) -> dict[str, Any]:
            from . import flp_preview

            prev_wav = stage_master_wav if keep_master else (stage_work / f"{safe_stem}_stems_tmp.wav")
            return flp_preview.render_flp_preview(
                guarded_flp,
                output_path=prev_wav,
                sample_rate=_PREVIEW_SAMPLE_RATE,
                max_seconds=preview_max_sec,
                include_track_stems=stems,
                overwrite=True,
            )

        raw_stems_map: dict[str, dict[str, Any]] = {}
        need_preview_stems = include_stems and stems_renderer_selected == "preview"
        need_fl_stems = include_stems and stems_renderer_selected == "fl"
        staged_master_src: Path | None = None
        staged_mp3_src: Path | None = None

        if renderer_selected == "fl":
            from . import fl_render

            fl_formats = ["wav", "mp3"] if include_mp3 else ["wav"]
            fl_base = stage_work / f"{safe_stem}_master"
            fl_res = fl_render.render(
                str(guarded_flp),
                output_path=str(fl_base),
                formats=fl_formats,
            )
            if fl_res.get("ok"):
                renderer_used = "fl"
                outputs_map = fl_res.get("outputs") or {}
                wav_src = Path((outputs_map.get("wav") or {}).get("path") or fl_res.get("output_path") or fl_base.with_suffix(".wav"))
                if not wav_src.is_file():
                    raise RuntimeError(f"FL Studio CLI reported success but did not produce {wav_src}")
                staged_master_src = wav_src
                if include_mp3:
                    mp3_info = outputs_map.get("mp3") or {}
                    mp3_src = Path(mp3_info["path"]) if mp3_info.get("path") else fl_base.with_suffix(".mp3")
                    if mp3_src.is_file() and mp3_src.stat().st_size > 0:
                        staged_mp3_src = mp3_src
                    else:
                        warnings.append("FL Studio CLI did not produce an MP3 file; Master WAV was exported.")
                if need_preview_stems:
                    warnings.append(
                        "Master WAV was rendered via FL Studio CLI while per-track stems used the fast offline "
                        "preview engine by default (`stems_renderer='auto'`). Pass `stems_renderer='fl'` for "
                        "1:1 FL Studio trackout stems matching the Master synth/FX engine."
                    )
                    stem_res = _run_preview_render(stems=True, keep_master=False)
                    raw_stems_map = dict(stem_res.get("stems") or {})
                    preview_audit = dict(stem_res.get("audit") or {})
                    stems_renderer_used = "preview"
            else:
                err_msg = str(fl_res.get("error") or "FL Studio CLI render failed")
                hint = str(fl_res.get("hint") or "")
                if eff_renderer_req == "fl":
                    raise RuntimeError(f"FL Studio CLI render failed: {err_msg}" + (f" ({hint})" if hint else ""))
                warnings.append(
                    f"FL Studio CLI render unavailable ({err_msg}); fell back to offline streaming preview renderer."
                )
                renderer_used = "preview"
                prev_res = _run_preview_render(stems=need_preview_stems, keep_master=True)
                staged_master_src = Path(prev_res["output_path"])
                raw_stems_map = dict(prev_res.get("stems") or {})
                preview_audit = dict(prev_res.get("audit") or {})
                if need_preview_stems:
                    stems_renderer_used = "preview"
        else:
            renderer_used = "preview"
            prev_res = _run_preview_render(stems=need_preview_stems, keep_master=True)
            staged_master_src = Path(prev_res["output_path"])
            raw_stems_map = dict(prev_res.get("stems") or {})
            preview_audit = dict(prev_res.get("audit") or {})
            if need_preview_stems:
                stems_renderer_used = "preview"

        # Render 1:1 real FL Studio trackout stems into stage_out/stems when explicitly requested.
        if need_fl_stems:
            if renderer_used == "preview":
                warnings.append(
                    "Master WAV was rendered via offline preview while stems were rendered via FL Studio CLI "
                    "(pass renderer='fl' so Master and stems both come from FL Studio)."
                )
            assert stem_plan is not None
            align_spec = (
                _wav_frame_spec(staged_master_src)
                if (renderer_used == "fl" and staged_master_src is not None)
                else None
            )
            exported_stems, staged_stem_paths = _render_fl_trackout_stems(
                guarded_flp,
                stem_plan,
                stage_root=stage_work,
                stems_dir=stage_stems_dir,
                final_stems_dir=stems_dir,
                overwrite=overwrite,
                timeout_sec=eff_timeout_sec,
                warnings=warnings,
                align_frames=align_spec,
            )
            for staged_s, stem_meta in zip(staged_stem_paths, exported_stems):
                publish_pairs.append((staged_s, Path(stem_meta["path"])))
            stems_renderer_used = "fl"
            if not exported_stems:
                warnings.append("No audible non-Master insert track stems were produced for this project.")

        # Place Master WAV (and FL-rendered MP3 if present) in stage_out before packaging late steps.
        assert staged_master_src is not None
        if staged_master_src.resolve() != stage_master_wav.resolve():
            os.replace(staged_master_src, stage_master_wav)
        publish_pairs.insert(0, (stage_master_wav, master_wav_path))
        if staged_mp3_src is not None:
            if staged_mp3_src.resolve() != stage_master_mp3.resolve():
                os.replace(staged_mp3_src, stage_master_mp3)
            mp3_exported = True
            publish_pairs.append((stage_master_mp3, master_mp3_path))

        # Stage preview-rendered track stems into stage_out/stems/ with strictly sanitized filenames.
        if need_preview_stems and raw_stems_map:
            stage_stems_dir.mkdir(parents=True, exist_ok=True)
            used_stem_names: dict[str, int] = defaultdict(int)
            for track_key in sorted(raw_stems_map, key=lambda k: int(k)):
                s_info = raw_stems_map[track_key]
                src_stem = Path(s_info["path"])
                if not src_stem.is_file():
                    continue
                t_num = int(s_info.get("track", int(track_key)))
                safe_track_name = _safe_filename(s_info.get("name"), fallback=f"track_{t_num:02d}")
                base_fname = f"track_{t_num:02d}_{safe_track_name}"
                fkey = base_fname.casefold()
                used_stem_names[fkey] += 1
                final_fname = f"{base_fname}.wav" if used_stem_names[fkey] == 1 else f"{base_fname}_{used_stem_names[fkey]}.wav"
                dst_stem = path_guard.guard_path(
                    stems_dir / final_fname,
                    mode="write",
                    purpose="track stem WAV",
                    allow_missing=True,
                )
                if not overwrite and dst_stem.exists():
                    raise FileExistsError(
                        f"Track stem file already exists: {dst_stem}; pass overwrite=True to replace it"
                    )
                staged_stem = stage_stems_dir / final_fname
                os.replace(src_stem, staged_stem)
                staged_stem_paths.append(staged_stem)
                publish_pairs.append((staged_stem, dst_stem))
                exported_stems.append({
                    "track": t_num,
                    "name": str(s_info.get("name") or f"Insert {t_num}"),
                    "path": str(dst_stem),
                    "relative_path": f"stems/{dst_stem.name}",
                    "rms_dbfs": _safe_round(s_info.get("rms_dbfs"), 2),
                    "peak_dbfs": _safe_round(s_info.get("peak_dbfs"), 2),
                    "bytes": staged_stem.stat().st_size,
                    "renderer": "preview",
                })
        elif need_preview_stems:
            warnings.append("No audible non-Master insert track stems were produced for this project.")

        # Zip stems inside stage_out with zip-slip-proof relative arcnames.
        if include_stems and zip_stems and staged_stem_paths:
            stems_zip_entries = _package_stems_zip(staged_stem_paths, stage_stems_zip, overwrite=True)
            publish_pairs.append((stage_stems_zip, stems_zip_path))

        # Optional MP3 encoding inside stage_out for preview renderer.
        if include_mp3 and renderer_used == "preview":
            mp3_exported = _encode_mp3_ffmpeg(stage_master_wav, stage_master_mp3, warnings, overwrite=True)
            if mp3_exported:
                publish_pairs.append((stage_master_mp3, master_mp3_path))

        # Export MIDI pack into stage_out/midi/, then map final paths into guarded_out/midi/.
        midi_pack: dict[str, Any] | None = None
        staged_midi_files: list[tuple[Path, Path]] = []
        if include_midi:
            staged_midi_pack = export_flp_midi_pack(guarded_flp, stage_midi_dir, overwrite=True)
            staged_full_mid = Path(staged_midi_pack["full_midi"])
            final_full_mid = path_guard.guard_path(
                midi_dir / staged_full_mid.name,
                mode="write",
                purpose="full arrangement MIDI output",
                allow_missing=True,
            )
            if not overwrite and final_full_mid.exists():
                raise FileExistsError(
                    f"MIDI output file already exists: {final_full_mid}; pass overwrite=True to replace it"
                )
            staged_midi_files.append((staged_full_mid, final_full_mid))
            remapped_channels: list[dict[str, Any]] = []
            for cm in staged_midi_pack.get("channel_midis") or []:
                staged_cm = Path(cm["path"])
                final_cm = path_guard.guard_path(
                    midi_dir / staged_cm.name,
                    mode="write",
                    purpose="channel MIDI output",
                    allow_missing=True,
                )
                if not overwrite and final_cm.exists():
                    raise FileExistsError(
                        f"MIDI output file already exists: {final_cm}; pass overwrite=True to replace it"
                    )
                staged_midi_files.append((staged_cm, final_cm))
                remapped_channels.append({**cm, "path": str(final_cm)})
            publish_pairs.extend(staged_midi_files)
            midi_pack = {
                **staged_midi_pack,
                "output_dir": str(midi_dir),
                "full_midi": str(final_full_mid),
                "channel_midis": remapped_channels,
            }

        # BS.1770 loudness & multi-platform compliance check on staged Master WAV.
        audio_metrics, delivery_compliance = _evaluate_delivery_compliance(stage_master_wav, eff_platform)

        # Build complete artifact inventory with exact staged byte sizes and final paths.
        artifacts: list[dict[str, Any]] = [
            {
                "kind": "master_wav",
                "relative_path": master_wav_path.name,
                "path": str(master_wav_path),
                "bytes": stage_master_wav.stat().st_size,
            }
        ]
        if mp3_exported and stage_master_mp3.is_file():
            artifacts.append({
                "kind": "master_mp3",
                "relative_path": master_mp3_path.name,
                "path": str(master_mp3_path),
                "bytes": stage_master_mp3.stat().st_size,
            })
        if stems_zip_entries and stage_stems_zip.is_file():
            artifacts.append({
                "kind": "stems_zip",
                "relative_path": stems_zip_path.name,
                "path": str(stems_zip_path),
                "bytes": stage_stems_zip.stat().st_size,
                "entries": len(stems_zip_entries),
            })
        for st in exported_stems:
            artifacts.append({
                "kind": "stem_wav",
                "relative_path": st["relative_path"],
                "path": st["path"],
                "bytes": st["bytes"],
            })
        if midi_pack is not None:
            for idx_m, (staged_m, final_m) in enumerate(staged_midi_files):
                if staged_m.is_file():
                    artifacts.append({
                        "kind": "midi_full" if idx_m == 0 else "midi_channel",
                        "relative_path": f"midi/{final_m.name}",
                        "path": str(final_m),
                        "bytes": staged_m.stat().st_size,
                    })

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        report_payload: dict[str, Any] = _sanitize_json({
            "ok": True,
            "dry_run": False,
            "flp_path": str(guarded_flp),
            "output_dir": str(guarded_out),
            "renderer_requested": eff_renderer_req,
            "renderer_selected": renderer_selected,
            "renderer_used": renderer_used,
            "renderer_reason": renderer_reason,
            "stems_renderer_requested": eff_stems_renderer_req,
            "stems_renderer_selected": stems_renderer_selected,
            "stems_renderer_used": stems_renderer_used,
            "stems_renderer_reason": stems_renderer_reason,
            "stems_match_master": (
                None
                if (not include_stems or stems_renderer_used is None)
                else (renderer_used == stems_renderer_used)
            ),
            "platform": eff_platform,
            "project": project_meta,
            "master_wav": str(master_wav_path),
            "master_mp3": str(master_mp3_path) if mp3_exported else None,
            "stems": exported_stems,
            "stems_zip": str(stems_zip_path) if stems_zip_entries else None,
            "stems_zip_entries": stems_zip_entries,
            "midi_pack": midi_pack,
            "audio_metrics": audio_metrics,
            "delivery_compliance": delivery_compliance,
            "preview_audit": preview_audit,
            "artifacts": artifacts,
            "report_json": str(report_json_path),
            "certificate_md": str(cert_md_path),
            "warnings": warnings,
            "elapsed_ms": _safe_round(elapsed_ms, 2),
        })

        # Stage certificate and JSON report atomically inside stage_out, keeping final inventory in sync.
        final_artifacts = report_payload["artifacts"]
        cert_entry = {
            "kind": "certificate_md",
            "relative_path": cert_md_path.name,
            "path": str(cert_md_path),
            "bytes": 0,
        }
        report_entry = {
            "kind": "report_json",
            "relative_path": report_json_path.name,
            "path": str(report_json_path),
            "bytes": 0,
        }
        final_artifacts.append(cert_entry)
        final_artifacts.append(report_entry)

        # Measure exact certificate and JSON byte sizes, write both into stage_out with strict fsync.
        draft_json = json.dumps(report_payload, indent=2, allow_nan=False) + "\n"
        report_entry["bytes"] = len(draft_json.encode("utf-8"))
        cert_text = _render_delivery_certificate_md(report_payload)
        cert_entry["bytes"] = len(cert_text.encode("utf-8"))
        cert_text = _render_delivery_certificate_md(report_payload)
        _write_text_atomic(stage_cert_md, cert_text, overwrite=True)
        cert_entry["bytes"] = stage_cert_md.stat().st_size

        final_json = json.dumps(report_payload, indent=2, allow_nan=False) + "\n"
        report_entry["bytes"] = len(final_json.encode("utf-8"))
        final_json = json.dumps(report_payload, indent=2, allow_nan=False) + "\n"
        _write_text_atomic(stage_report_json, final_json, overwrite=True)
        report_entry["bytes"] = stage_report_json.stat().st_size

        publish_pairs.append((stage_cert_md, cert_md_path))
        publish_pairs.append((stage_report_json, report_json_path))

        # Publish the complete generation atomically (with rollback of any replaced files on failure).
        _publish_generation(publish_pairs, backup_dir=stage_root / "backup", overwrite=overwrite)

        return report_payload
    finally:
        staging_dir.cleanup()


__all__ = [
    "CORE_REPORT_PLATFORMS",
    "VALID_PLATFORMS",
    "VALID_RENDERERS",
    "export_delivery_pack",
    "export_flp_midi_pack",
]
