"""Shared helper primitives for the `fl_studio_mcp.tools.mixer` package.

All mutable or monkeypatchable dependencies (`get_client`, `time`, `mcp_ux`,
`live_audio`, `ears_pro`, `METER_SETTLE`, `PEAK_SAMPLE_INTERVAL`, etc.) are
resolved dynamically through the parent package module
(`fl_studio_mcp.tools.mixer`) so monkeypatching attributes on
``fl_studio_mcp.tools.mixer`` works identically to the former monolithic module.
"""

from __future__ import annotations

import array
import asyncio
from contextlib import ExitStack, contextmanager
import functools
import logging
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

from ... import path_guard

log = logging.getLogger(__name__)

PEAK_SAMPLE_INTERVAL = 0.05
METER_SETTLE = 0.3  # after a start, the meters still hold the last level heard
AUDIO_EXTRA_HINT = 'pip install "flmcp-studio[audio]"'
_AUDIO_PREVIEW_MAX_FILES = 24


def _pkg() -> Any:
    """Return the parent ``fl_studio_mcp.tools.mixer`` package module."""
    return sys.modules["fl_studio_mcp.tools.mixer"]


def _get_live_audio() -> Any:
    """Resolve ``live_audio`` via the package facade, falling back to the real module."""
    mod = getattr(_pkg(), "live_audio", None)
    if mod is not None:
        return mod
    from ... import live_audio

    return live_audio


def _get_ears_pro() -> Any:
    """Resolve ``ears_pro`` via the package facade, falling back to the real module."""
    mod = getattr(_pkg(), "ears_pro", None)
    if mod is not None:
        return mod
    from ... import ears_pro

    return ears_pro


def _guard_optional_path(
    raw: str | os.PathLike[str] | None,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
) -> str | None:
    """Validate an optional path argument via `path_guard.guard_path`.

    Normalizes `None` and exact `""` to `None`. Every other value — including
    whitespace-only strings (`"   "`, `"\\t"`, `"\\n"`) — is validated via
    `path_guard.guard_path(..., allow_missing=True)` and returned normalized.
    """
    if raw is None or (isinstance(raw, str) and raw == ""):
        return None
    guarded = path_guard.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)
    return str(guarded)


def _fl_preset_roots() -> list[Path]:
    """Resolved FL Studio plugin-database and preset root directories."""
    from ... import paths, plugin_database

    candidates: list[Path] = [paths.plugin_database_dir()]
    candidates.extend(plugin_database._factory_plugin_db_dirs())
    candidates.extend(root for _src, root in paths.plugin_preset_dirs())
    candidates.extend(root for _src, root in paths.mixer_preset_dirs())
    roots: list[Path] = []
    seen: set[Path] = set()
    for raw in candidates:
        try:
            resolved = path_guard._resolve_path(raw, purpose="FL preset root")
        except ValueError:
            continue
        key = path_guard._path_key(resolved)
        if key not in seen:
            seen.add(key)
            roots.append(resolved)
    return roots


def _is_within_fl_preset_roots(resolved: Path) -> bool:
    """True when `resolved` lies inside FL's own preset/database trees and is not sensitive."""
    if path_guard.is_sensitive_path(resolved) is not None:
        return False
    return any(path_guard._is_within(resolved, root) for root in _fl_preset_roots())


def _guard_network_preset_path(text: str, *, purpose: str) -> Path | None:
    """Guard a UNC/NT-namespace path lexically, before any resolve()/is_file() can reach SMB.

    Returns None for every other path. Raises `ValueError` unless the share is allow-listed.
    """
    if sys.platform == "win32" and text.replace("/", "\\").startswith("\\??\\"):
        raise ValueError(f"Refusing read access to sensitive {purpose} path (Windows device namespace): {text!r}.")
    if path_guard._parse_win_unc(text) is None:
        return None
    return path_guard.guard_path(text, mode="read", purpose=purpose, allow_missing=True)


def _guard_resolved_preset_path(raw: str | os.PathLike[str], *, purpose: str = "effect preset") -> Path:
    """Enforce `path_guard` on any resolved `.fst` path outside FL's own preset/database trees."""
    network_path = _guard_network_preset_path(os.fspath(raw), purpose=purpose)
    if network_path is not None:
        return network_path
    resolved = path_guard._resolve_path(raw, purpose=purpose)
    if _is_within_fl_preset_roots(resolved):
        return resolved
    return path_guard.guard_path(resolved, mode="read", purpose=purpose, allow_missing=True)


def _guard_preset_arg_if_path_like(
    value: str | None,
    *,
    purpose: str = "effect preset",
) -> str | None:
    """Guard `plugin`/`effect`/`preset` arguments whenever they look like filesystem paths.

    Plain plugin or preset names (e.g. ``"Fruity Parametric EQ 2"``, ``"Default"``)
    pass through untouched. Explicit filesystem paths, ``.fst`` paths, traversals
    (``..``), drive/ADS colons, home prefixes (``~``), and control/whitespace-only
    strings are validated via ``path_guard.guard_path`` unless they resolve cleanly
    inside FL Studio's own plugin-database or preset roots without traversal.
    """
    if value is None or (isinstance(value, str) and value == ""):
        return None
    if not isinstance(value, str):
        return str(path_guard.guard_path(value, mode="read", purpose=purpose, allow_missing=True))
    if "\x00" in value or any(ord(ch) < 0x20 for ch in value) or not value.strip():
        path_guard.guard_path(value, mode="read", purpose=purpose, allow_missing=True)
        return None  # unreachable

    stripped = value.strip()
    parts = [p for p in re.split(r"[/\\]+", stripped) if p]
    has_sep = ("/" in stripped) or ("\\" in stripped)
    has_colon = ":" in stripped
    has_traversal = ".." in parts
    starts_tilde = stripped.startswith("~")
    is_fst = stripped.lower().endswith(".fst")
    is_abs = Path(stripped).is_absolute() or stripped.startswith(("/", "\\"))

    if not (has_sep or has_colon or has_traversal or starts_tilde or is_fst or is_abs):
        return value

    if path_guard._is_win_device_namespace(stripped):
        path_guard.guard_path(value, mode="read", purpose=purpose, allow_missing=True)
    if _guard_network_preset_path(stripped, purpose=purpose) is not None:
        return value

    has_drive_prefix = bool(re.match(r"^[A-Za-z]:[/\\]", stripped))
    has_non_drive_colon = ":" in (stripped[2:] if has_drive_prefix else stripped)

    if not has_traversal and not has_non_drive_colon and not starts_tilde:
        if is_abs:
            resolved = path_guard._resolve_path(stripped, purpose=purpose)
            if _is_within_fl_preset_roots(resolved):
                return value
        elif is_fst:
            # Allow a relative `.fst` only when it resolves inside FL's own preset/database
            # roots and NOT to a local file in CWD outside the sandbox.
            cwd_candidate = path_guard._resolve_path(stripped, purpose=purpose)
            if not cwd_candidate.is_file():
                for root in _fl_preset_roots():
                    cand = path_guard._resolve_path(root / stripped, purpose=purpose)
                    if (
                        path_guard._is_within(cand, root)
                        and cand.is_file()
                        and path_guard.is_sensitive_path(cand) is None
                    ):
                        return value

    path_guard.guard_path(value, mode="read", purpose=purpose, allow_missing=True)
    return value


class _DeferredRegistrar:
    """Collect decorated tool functions so submodules stay cohesive while
    ``mixer.register`` emits all 50 tools in their exact canonical order."""

    def __init__(self, refs: dict[str, Callable[..., Any]] | None = None) -> None:
        self.entries: dict[str, tuple[str, tuple[Any, ...], dict[str, Any], Callable[..., Any]]] = {}
        self.refs: dict[str, Callable[..., Any]] = refs if refs is not None else {}

    def read(self, title: str, **kwargs: Any) -> Callable[[Any], Any]:
        def _dec(fn: Any) -> Any:
            self.entries[fn.__name__] = ("read", (title,), kwargs, fn)
            self.refs[fn.__name__] = fn
            return fn

        return _dec

    def write(self, title: str, **kwargs: Any) -> Callable[[Any], Any]:
        def _dec(fn: Any) -> Any:
            self.entries[fn.__name__] = ("write", (title,), kwargs, fn)
            self.refs[fn.__name__] = fn
            return fn

        return _dec


def _watch_peaks(
    seconds: float,
    play: bool,
    ctx: Any = None,
) -> tuple[dict[int, float], dict[int, str], int, bool]:
    """Sample mixer.peaks for `seconds`, holding each track's loudest linear peak."""
    pkg = _pkg()
    seconds = min(120.0, max(1.0, float(seconds)))
    client = pkg.get_client()
    started = False
    if play and not client.call("transport.status").get("is_playing"):
        client.call("transport.start")
        started = True
    held: dict[int, float] = {}
    names: dict[int, str] = {}
    samples = 0
    begin = pkg.time.monotonic()
    last_report = -1.0
    try:
        while True:
            elapsed = pkg.time.monotonic() - begin
            if elapsed >= seconds:
                break
            result = client.call("mixer.peaks", include_silent=False)
            if not started or elapsed >= pkg.METER_SETTLE:
                samples += 1
                for t in result.get("tracks", []):
                    level = max(float(t.get("left") or 0), float(t.get("right") or 0))
                    held[t["track"]] = max(held.get(t["track"], 0.0), level)
                    names[t["track"]] = t.get("name")
            if ctx is not None and (last_report < 0.0 or elapsed - last_report >= 0.25):
                last_report = elapsed
                pkg.mcp_ux.report_progress_sync(
                    ctx,
                    min(0.99, max(0.0, elapsed / seconds)),
                    1.0,
                    f"Watching mixer peaks ({elapsed:.1f}s / {seconds:.1f}s)",
                )
            pkg.time.sleep(pkg.PEAK_SAMPLE_INTERVAL)
    finally:
        if started:
            client.call("transport.stop")
    if ctx is not None:
        pkg.mcp_ux.report_progress_sync(ctx, 1.0, 1.0, f"Peak watch complete ({samples} samples)")
    return held, names, samples, started


def _validate_section_bars(start_bar: Any, end_bar: Any) -> tuple[float | None, float | None]:
    """Validate optional 1-based Playlist `start_bar`/`end_bar`, rejecting booleans and non-finite values."""
    if start_bar is None and end_bar is None:
        return None, None
    for label, raw in (("start_bar", start_bar), ("end_bar", end_bar)):
        if raw is None:
            continue
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            raise ValueError(f"{label} must be a finite number >= 1 (not bool), got {raw!r}")
    start = 1.0 if start_bar is None else float(start_bar)
    if start < 1.0:
        raise ValueError("Use 1-based bars with end_bar greater than start_bar")
    if end_bar is not None:
        end = float(end_bar)
        if end <= start:
            raise ValueError("Use 1-based bars with end_bar greater than start_bar")
        return start, end
    return start, None


@contextmanager
def _section(start_bar, end_bar):
    if start_bar is None and end_bar is None:
        yield {}, False
        return
    _validate_section_bars(start_bar, end_bar)
    start = 1 if start_bar is None else start_bar
    client = _pkg().get_client()
    status = client.call("transport.status")
    if status["is_recording"]:
        raise ValueError("Stop recording before auditioning a section")
    selection = client.call("arrangement.selectionStatus")
    was_playing = status["is_playing"]
    info = {"start_bar": start, "end_bar": end_bar, "looped": False}
    with ExitStack() as cleanup:
        if was_playing:
            client.call("transport.stop")
            cleanup.callback(client.call, "transport.start")
        cleanup.callback(client.call, "transport.setPosition", unit="ticks", position=status["position_ticks"])
        if status["loop_mode"] != "song":
            cleanup.callback(client.call, "transport.setLoopMode", mode=status["loop_mode"])
            client.call("transport.setLoopMode", mode="song")
        if selection["can_set"]:
            if selection["active"]:
                cleanup.callback(client.call, "arrangement.setSelection", start_tick=selection["start_tick"],
                                 end_tick=selection["end_tick"])
            else:
                cleanup.callback(client.call, "arrangement.clearSelection")
            if end_bar is None:
                client.call("arrangement.clearSelection")
            else:
                result = client.call("arrangement.setSelection", start_bar=start, end_bar=end_bar)
                if not result.get("active"):
                    raise ValueError("FL did not activate the requested playlist selection")
                info["looped"] = True
        elif end_bar is not None:
            info["note"] = "This FL build supports seeking only. The end bar is not looped."
        client.call("transport.setPosition", unit="ticks", position=round((start-1)*selection["ticks_per_bar"]))
        yield info, was_playing


def _stage_preset(preset: Path, data_system: str) -> Path | None:
    """Copy a preset to the temp folder when that is on FL's drive: FL loads presets only
    through a path relative to its Data/System folder, and none reaches another drive."""
    staging = Path(tempfile.gettempdir()) / "fLMCP presets"
    if not data_system or Path(data_system).drive.lower() != staging.drive.lower():
        return None
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / preset.name
    shutil.copyfile(preset, target)
    return target


def _audio_deps_error() -> dict[str, Any] | None:
    """A structured error when the `[audio]` extra (numpy, scipy, soundfile) is missing, else None."""
    import importlib.util

    missing = [pkg for pkg in ("numpy", "scipy", "soundfile") if importlib.util.find_spec(pkg) is None]
    if not missing:
        return None
    return {"ok": False, "error": f"missing optional audio dependencies ({', '.join(missing)})",
            "hint": _pkg().AUDIO_EXTRA_HINT}


def _audio_preview_dir() -> Path:
    d = Path(tempfile.gettempdir()) / "flmcp_audio_previews"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prune_audio_previews(preview_dir: Path, keep: int = _AUDIO_PREVIEW_MAX_FILES) -> None:
    try:
        files = sorted(
            (p for p in preview_dir.glob("*.wav") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in files[keep:]:
            stale.unlink(missing_ok=True)
    except OSError:
        pass


def _write_pcm16_wav_bytes(
    samples_f32: list[float] | Any,
    sample_rate: int,
    channels: int,
    *,
    max_bytes: int = 700_000,
) -> bytes | None:
    """Encode normalized [-1, 1] audio samples to a bounded 16-bit PCM WAV byte string."""
    import io

    if sample_rate <= 0 or channels < 1:
        return None
    if hasattr(samples_f32, "ndim"):  # numpy array (frames, ch)
        import numpy as np

        arr = np.asarray(samples_f32, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.size == 0:
            return None
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = np.clip(arr, -1.0, 1.0)
        out_ch = int(arr.shape[1])
        out_rate = int(sample_rate)
        if 44 + arr.shape[0] * out_ch * 2 > max_bytes:
            mono = arr.mean(axis=1)
            out_ch = 1
            if out_rate > 22050:
                step = max(1, int(round(out_rate / 22050)))
                n_out = len(mono) // step
                if n_out > 0:
                    mono = mono[: n_out * step].reshape(n_out, step).mean(axis=1)
                    out_rate = max(8000, out_rate // step)
            max_frames = max(1, (max_bytes - 44) // 2)
            mono = mono[:max_frames]
            pcm = np.round(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
        else:
            pcm = np.round(arr * 32767.0).astype("<i2")
        raw = pcm.tobytes()
    else:
        n_frames = len(samples_f32) // channels
        if n_frames <= 0:
            return None
        out_ch = channels
        out_rate = int(sample_rate)
        if 44 + n_frames * out_ch * 2 > max_bytes:
            mono_list = [
                sum(float(samples_f32[f * channels + c]) for c in range(channels)) / channels
                for f in range(n_frames)
            ]
            out_ch = 1
            if out_rate > 22050:
                step = max(1, int(round(out_rate / 22050)))
                mono_list = [
                    sum(mono_list[i : i + step]) / step
                    for i in range(0, (len(mono_list) // step) * step, step)
                ]
                out_rate = max(8000, out_rate // step)
            max_frames = max(1, (max_bytes - 44) // 2)
            mono_list = mono_list[:max_frames]
            vals = array.array("h", (max(-32767, min(32767, int(round(v * 32767.0)))) for v in mono_list))
        else:
            vals = array.array(
                "h",
                (
                    max(-32767, min(32767, int(round(max(-1.0, min(1.0, float(v))) * 32767.0))))
                    for v in samples_f32[: n_frames * channels]
                ),
            )
        if sys.byteorder == "big":
            vals.byteswap()
        raw = vals.tobytes()

    if 44 + len(raw) > max_bytes:
        return None
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(out_ch)
        wf.setsampwidth(2)
        wf.setframerate(out_rate)
        wf.writeframes(raw)
    return buf.getvalue()


def _decode_float32_wav_stdlib(path: Path, max_sec: float) -> tuple[list[float], int, int] | None:
    """Pure-stdlib IEEE float32 WAV reader fallback for preview encoding."""
    try:
        raw_file = path.read_bytes()
    except OSError:
        return None
    if len(raw_file) < 44 or raw_file[:4] != b"RIFF" or raw_file[8:12] != b"WAVE":
        return None
    fmt_tag: int | None = None
    channels = 0
    sample_rate = 0
    bits = 0
    data_bytes: bytes | None = None
    pos = 12
    total = len(raw_file)
    while pos + 8 <= total:
        chunk_id = raw_file[pos : pos + 4]
        (chunk_size,) = struct.unpack_from("<I", raw_file, pos + 4)
        body_start = pos + 8
        body_end = min(total, body_start + chunk_size)
        if chunk_id == b"fmt " and body_end - body_start >= 16:
            fmt_tag, channels, sample_rate, _avg, _align, bits = struct.unpack_from(
                "<HHIIHH", raw_file, body_start,
            )
        elif chunk_id == b"data":
            data_bytes = raw_file[body_start:body_end]
        pos = body_start + chunk_size + (chunk_size & 1)
    if fmt_tag != 3 or bits != 32 or channels < 1 or sample_rate <= 0 or not data_bytes:
        return None
    frame_bytes = channels * 4
    n_frames = len(data_bytes) // frame_bytes
    if max_sec > 0:
        n_frames = min(n_frames, max(1, int(max_sec * sample_rate)))
    if n_frames <= 0:
        return None
    vals = array.array("f")
    vals.frombytes(data_bytes[: n_frames * frame_bytes])
    if sys.byteorder != "little":
        vals.byteswap()
    return [v if math.isfinite(v) else 0.0 for v in vals], sample_rate, channels


def _wav_bytes_sampwidth(data: bytes) -> int | None:
    """Sample width in bytes of an in-memory WAV, or None when it can't be read."""
    import io

    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            return int(wf.getsampwidth())
    except Exception:
        return None


def _is_pcm16_wav(path: Path) -> bool:
    """True for a stdlib-readable 16-bit PCM WAV file."""
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getsampwidth() == 2
    except Exception:
        return False


def _retain_audio_preview(
    source: str | Path | None,
    slug: str,
    *,
    max_sec: float = 15.0,
    max_bytes: int = 700_000,
) -> Path | None:
    """Create a retained, stdlib-readable PCM16 WAV preview in tempdir and prune older previews.

    Handles both PCM WAVs (via stdlib `mcp_ux.encode_audio_clip_wav`) and IEEE float32 WAVs
    written by `live_audio.capture_live` (or FLAC/OGG when `soundfile` is installed).
    Returns None gracefully on missing, empty (0-byte), or unreadable files.
    """
    pkg = _pkg()
    if source is None:
        return None
    p = Path(source).expanduser()
    try:
        if not p.is_file() or p.stat().st_size <= 0:
            return None
    except OSError:
        return None

    wav_bytes: bytes | None = None
    encoded = pkg.mcp_ux.encode_audio_clip_wav(p, max_sec=max_sec, max_bytes=max_bytes)
    if encoded is not None and pkg._wav_bytes_sampwidth(encoded[0]) == 2:
        wav_bytes = encoded[0]
    else:
        # Float, 24/32-bit PCM (e.g. PCM_24 stems) or compressed audio: convert to PCM16.
        try:
            import soundfile as sf

            with sf.SoundFile(str(p)) as fh:
                sr = int(fh.samplerate)
                ch = int(fh.channels)
                frames = fh.frames if max_sec <= 0 else min(fh.frames, max(1, int(max_sec * sr)))
                data = fh.read(frames=frames, dtype="float32", always_2d=True)
            wav_bytes = pkg._write_pcm16_wav_bytes(data, sr, ch, max_bytes=max_bytes)
        except Exception:
            decoded = pkg._decode_float32_wav_stdlib(p, max_sec=max_sec)
            if decoded is not None:
                samples, sr, ch = decoded
                wav_bytes = pkg._write_pcm16_wav_bytes(samples, sr, ch, max_bytes=max_bytes)

    if not wav_bytes:
        return None
    try:
        preview_dir = pkg._audio_preview_dir()
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(slug or "preview")).strip("-") or "preview"
        dest = preview_dir / f"{safe_slug[:32]}-{uuid4().hex[:8]}.wav"
        dest.write_bytes(wav_bytes)
        pkg._prune_audio_previews(preview_dir)
        return dest
    except OSError as exc:
        log.debug("Could not write audio preview for %s: %s", p, exc)
        return None


def _retain_mixed_audio_preview(
    path_a: str | Path | None,
    path_b: str | Path | None,
    slug: str,
    *,
    max_sec: float = 15.0,
) -> Path | None:
    """Sum two solo captures 50/50 into a retained PCM16 A/B preview (falls back to path_b)."""
    pkg = _pkg()
    if path_a is not None and path_b is not None:
        pa, pb = Path(path_a), Path(path_b)
        try:
            if pa.is_file() and pb.is_file() and pa.stat().st_size > 0 and pb.stat().st_size > 0:
                import numpy as np
                import soundfile as sf

                with sf.SoundFile(str(pa)) as fa, sf.SoundFile(str(pb)) as fb:
                    if fa.samplerate == fb.samplerate and fa.samplerate > 0:
                        sr = int(fa.samplerate)
                        max_frames = int(max_sec * sr) if max_sec > 0 else max(fa.frames, fb.frames)
                        n = min(fa.frames, fb.frames, max_frames)
                        if n > 0:
                            a = fa.read(frames=n, dtype="float32", always_2d=True)
                            b = fb.read(frames=n, dtype="float32", always_2d=True)
                            ch = max(a.shape[1], b.shape[1])
                            if a.shape[1] < ch:
                                a = np.repeat(a, ch, axis=1)
                            if b.shape[1] < ch:
                                b = np.repeat(b, ch, axis=1)
                            mixed = 0.5 * (a[:, :ch] + b[:, :ch])
                            wav_bytes = pkg._write_pcm16_wav_bytes(mixed, sr, ch)
                            if wav_bytes:
                                preview_dir = pkg._audio_preview_dir()
                                safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(slug or "ab")).strip("-") or "ab"
                                dest = preview_dir / f"{safe_slug[:32]}-{uuid4().hex[:8]}.wav"
                                dest.write_bytes(wav_bytes)
                                pkg._prune_audio_previews(preview_dir)
                                return dest
        except Exception:
            log.debug("Could not mix A/B preview; falling back to secondary clip", exc_info=True)
    return pkg._retain_audio_preview(path_b or path_a, slug, max_sec=max_sec)


def _make_balance_progress_cb(
    ctx: Any,
) -> tuple[Callable[[dict[str, Any]], None] | None, Any]:
    """Bridge `mix_balance` event-dict progress callbacks to `mcp_ux.make_progress_forwarder(ctx)`."""
    forwarder = _pkg().mcp_ux.make_progress_forwarder(ctx)
    if forwarder is None:
        return None, None

    def _on_event(ev: dict[str, Any]) -> None:
        if not isinstance(ev, dict):
            return
        phase = str(ev.get("phase") or "working")
        step = ev.get("step")
        total = ev.get("total")
        name = str(ev.get("name") or "")
        role = str(ev.get("role") or "")
        if phase == "measuring" and total:
            frac = min(0.85, max(0.0, (float(step or 0) / max(1.0, float(total))) * 0.85))
            label = f"{name} ({role})" if name and role else (name or role or "track")
            msg = f"Measuring {label} [{step}/{total}]"
        elif phase == "applying":
            frac = 0.90
            msg = f"Applying {total or 0} mix adjustment(s)"
        elif phase == "bouncing" and total:
            frac = min(0.95, max(0.0, float(step or 0) / max(1.0, float(total))))
            msg = f"Bouncing {name or 'stem'} [{step}/{total}]"
        else:
            frac = 0.5
            msg = phase
        forwarder(frac, msg)

    return _on_event, forwarder


def _confirm_destructive_action(
    ctx: Any,
    *,
    message: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Invoke `mcp_ux.confirm_or_elicit(..., fallback_approve=True)` safely from a sync tool."""
    coro_fn = functools.partial(
        _pkg().mcp_ux.confirm_or_elicit,
        ctx,
        message=message,
        summary=summary,
        dry_run=False,
        fallback_approve=True,
    )
    try:
        from anyio import from_thread

        return from_thread.run(coro_fn)
    except RuntimeError:
        pass
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_fn())
    # Called directly on the event-loop thread: we can neither await the elicitation nor
    # block on it without deadlocking, so refuse instead of silently approving.
    log.warning("Destructive-action confirmation invoked on the event-loop thread; refusing")
    return {
        "approved": False,
        "mode": "unavailable_on_event_loop",
        "reason": "Confirmation could not be requested from the event-loop thread; nothing was changed.",
        "summary": summary,
    }


def _load_live_memory_roles(client: Any) -> dict[str, Any] | None:
    """Best-effort load of per-project mixer/channel roles from project_memory."""
    try:
        from ... import project_memory

        project_path: str | None = None
        project_name: str | None = None
        try:
            meta = client.call("project.metadata")
            if isinstance(meta, dict):
                raw_title = meta.get("title") or meta.get("project_name")
                if isinstance(raw_title, str) and raw_title.strip():
                    project_name = raw_title.strip()
                raw_path = meta.get("path") or meta.get("flp_path")
                if isinstance(raw_path, str) and raw_path.strip():
                    project_path = raw_path.strip()
        except Exception:
            pass
        if project_path is None:
            try:
                from ... import fl_windows, flp_transaction

                title_fn = getattr(fl_windows, "fl_main_window_title", None)
                title = title_fn() if callable(title_fn) else None
                if title:
                    resolved = flp_transaction.resolve_live_project_path(window_title=str(title))
                    if resolved.get("ok"):
                        project_path = resolved["path"]
            except Exception:
                pass
        memory = project_memory.load_memory(project_path, project_name=project_name)
        if not isinstance(memory, dict):
            return None
        mx = memory.get("mixer_roles") or {}
        ch = memory.get("channel_roles") or {}
        if mx or ch:
            return {"mixer_roles": mx, "channel_roles": ch}
    except Exception:
        log.debug("Could not load project memory roles", exc_info=True)
    return None


def _capture_live_section(
    client: Any,
    seconds: float,
    *,
    start_bar: float | None = None,
    end_bar: float | None = None,
    output_path: str | None = None,
    backend: str = "auto",
    device: str | None = None,
    strict_fl_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Start FL transport if stopped, audition optional bar range, capture live audio, restore transport."""
    pkg = _pkg()
    live_audio = _get_live_audio()

    started = False
    with pkg._section(start_bar, end_bar) as (section, _was_playing):
        if not client.call("transport.status").get("is_playing"):
            client.call("transport.start")
            started = True
            pkg.time.sleep(0.08)
        try:
            cap = live_audio.capture_live(
                seconds,
                output_path=output_path,
                backend=backend,
                device=device,
                strict_fl_only=strict_fl_only,
            )
        finally:
            if started:
                client.call("transport.stop")
    prov = cap.get("capture_provenance")
    if strict_fl_only and isinstance(prov, dict) and prov.get("isolated_to_fl") is False:
        if cap.get("temporary") and cap.get("path"):
            Path(cap["path"]).unlink(missing_ok=True)
        raise RuntimeError(
            "Live capture was not isolated to FL Studio (capture_provenance.isolated_to_fl=False) "
            "while strict_fl_only=True. Refusing unisolated desktop/browser audio."
        )
    return cap, section, started


def _call_batch_checked(client: Any, edits: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """Run `edits` in batches of 16 and return one message per failed edit.

    Inspects every batch item's ``ok`` field (the bridge reports a failed action as
    ``{"ok": False, "error": ...}`` without raising) and keeps going after a failure.
    """
    failures: list[str] = []
    for offset in range(0, len(edits), 16):
        chunk = edits[offset : offset + 16]
        try:
            results = client.call_batch(chunk)
        except Exception as exc:  # noqa: BLE001 - surfaced as a warning
            failures.extend(f"{action}({params}) failed: {exc}" for action, params in chunk)
            continue
        if not isinstance(results, list):
            continue
        for (action, params), item in zip(chunk, results):
            if isinstance(item, dict) and item.get("ok") is False:
                failures.append(f"{action}({params}) failed: {item.get('error') or 'unknown error'}")
    return failures


def _restore_solo_mute(
    client: Any,
    orig_states: dict[int, tuple[bool, bool]],
    last_soloed: int | None,
) -> list[str]:
    """Unconditionally clear temporary solo and restore original mixer mute/solo flags.

    Each step runs on its own, so a failed un-solo never skips the mute/solo restore.
    Returns one warning per failed step (empty when everything was restored).
    """
    warnings: list[str] = []
    if last_soloed is not None:
        try:
            res = client.call("mixer.solo", track=last_soloed, solo=False)
            if isinstance(res, dict) and res.get("ok") is False:
                warnings.append(f"mixer.solo(track={last_soloed}, solo=False) failed: {res.get('error')}")
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed clearing temporary solo on track %s", last_soloed, exc_info=True)
            warnings.append(f"mixer.solo(track={last_soloed}, solo=False) failed: {exc}")
    restore_edits: list[tuple[str, dict[str, Any]]] = [
        ("mixer.solo", {"track": idx, "solo": True})
        for idx, (_muted, soloed) in sorted(orig_states.items())
        if soloed
    ]
    restore_edits.extend(
        ("mixer.mute", {"track": idx, "muted": muted})
        for idx, (muted, _soloed) in sorted(orig_states.items())
    )
    warnings.extend(_pkg()._call_batch_checked(client, restore_edits))
    if warnings:
        log.warning("Mixer solo/mute restore had %d failure(s): %s", len(warnings), warnings)
    return warnings
