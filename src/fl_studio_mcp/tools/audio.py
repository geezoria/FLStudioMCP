"""Audio file analysis + DnB workflow tools.

- Analyze any audio file (MP3/WAV/FLAC/OGG): tempo, key, onsets, melody.
- Slice audio at onsets into separate WAVs (samples).
- Extract dominant melody from a song and push into FL piano roll.
- Generate Drum & Bass drum patterns (amen/think/modern) at 174 BPM.
- One-shot: `song_to_dnb_flip` — MP3 in → FL piano roll out with DnB drums
  + melody from the track, matched to detected key + target BPM.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context
from pydantic import Field

from ..audio_analysis import (
    analyze_audio,
    slice_at_onsets,
)
from .. import path_guard, session_console
from ..file_bridge import stage_and_run
from ..voice_to_midi import (
    SCALE_INTERVALS,
    drop_low_confidence,
    ensure_audio_deps,
    ensure_polyphonic_deps,
    notes_as_piano_roll,
    snap_to_scale,
    transpose,
)
from ._meta import ToolRegistrar

log = logging.getLogger(__name__)


def _guard_optional_path(
    raw: str | os.PathLike[str] | None,
    *,
    mode: Literal["read", "write"] = "read",
    purpose: str = "file",
) -> str | None:
    if raw is None or (isinstance(raw, str) and raw == ""):
        return None
    guarded = path_guard.guard_path(raw, mode=mode, purpose=purpose, allow_missing=True)
    return str(guarded)


def _validate_max_notes(max_notes: int) -> int:
    """Validate and clamp `max_notes` to 1..2048, rejecting booleans and non-integers."""
    if isinstance(max_notes, bool) or not isinstance(max_notes, int):
        raise ValueError(f"max_notes must be an integer between 1 and 2048, got {max_notes!r}")
    return max(1, min(2048, max_notes))


def _check_audio_deps(polyphonic: bool = False) -> str | None:
    """Audio tools always need the audio extra (librosa); polyphonic also needs
    Basic Pitch. Returns a dep-missing message or None."""
    err = ensure_audio_deps()
    if err:
        return err
    return ensure_polyphonic_deps() if polyphonic else None


# -------- DnB drum patterns (MIDI drum-map, 32-step per 2 bars) ---------
# 32 steps = 8 beats = 2 bars at 4/4. Positions 0..31 = 16th-note grid.
# Classic amen break at 174 BPM sounds double-time, so 1 "bar" at 174 BPM
# contains 16 16ths, and most DnB loops are 2 bars long.

KICK, SNARE, CLHAT, OPHAT, CLAP, RIDE, CRASH = 36, 38, 42, 46, 39, 51, 49

_AMEN_2BAR: dict[int, list[int]] = {
    KICK:  [1,0,0,0, 0,0,1,0, 0,0,1,0, 0,0,0,0,  0,0,0,0, 0,0,1,0, 0,0,1,0, 0,0,0,0],
    SNARE: [0,0,0,0, 1,0,0,1, 0,1,0,0, 1,0,0,0,  0,0,0,0, 1,0,0,1, 0,1,0,0, 1,0,1,0],
    CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0,  1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
    RIDE:  [0,0,0,1, 0,0,0,0, 0,0,0,1, 0,0,0,0,  0,0,0,1, 0,0,0,0, 0,0,0,1, 0,0,0,0],
}

_THINK_2BAR: dict[int, list[int]] = {
    KICK:  [1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0,  1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0],
    SNARE: [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,1,0,  0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
    CLHAT: [1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1,  1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1],
    OPHAT: [0,0,0,0, 0,0,0,1, 0,0,0,0, 0,0,0,1,  0,0,0,0, 0,0,0,1, 0,0,0,0, 0,0,0,1],
}

_MODERN_2BAR: dict[int, list[int]] = {
    KICK:  [1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0,  1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0],
    SNARE: [0,0,0,0, 1,0,0,1, 0,1,0,0, 1,0,0,1,  0,0,0,0, 1,0,0,1, 0,1,0,0, 1,0,0,0],
    CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0,  1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
    OPHAT: [0,0,0,0, 0,0,0,0, 0,0,0,1, 0,0,0,0,  0,0,0,0, 0,0,0,0, 0,0,0,1, 0,0,0,0],
    RIDE:  [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,1,  0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,1],
}

_HALFTIME_2BAR: dict[int, list[int]] = {
    # Modern halftime DnB: heavy beat-3 backbeat, syncopated kick pickups, ghost-snare shuffles & dynamic 16th hat pockets
    KICK:  [1,0,0,0, 0,0,1,0, 0,0,0,0, 0,0,1,0,  1,0,0,0, 0,0,0,0, 0,0,0,1, 0,0,1,0],
    SNARE: [0,0,0,0, 0,0,0,1, 1,0,0,1, 0,0,0,1,  0,0,0,0, 0,1,0,1, 1,0,0,0, 0,1,0,1],
    CLHAT: [1,1,1,0, 1,0,1,1, 1,1,1,0, 1,1,1,1,  1,1,1,1, 1,0,1,1, 1,1,1,0, 1,1,1,1],
    OPHAT: [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,1,0,  0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,1],
    RIDE:  [0,0,1,0, 0,0,0,0, 0,0,1,0, 0,0,0,0,  0,0,1,0, 0,0,0,0, 0,0,1,0, 0,0,1,0],
}

_NEURO_2BAR: dict[int, list[int]] = {
    # Neurofunk: tight 2-step with syncopated bar-2 kick pickup and rolling ghost snare chatter
    KICK:  [1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0,  1,0,0,0, 0,0,0,1, 0,0,1,0, 0,0,0,0],
    SNARE: [0,0,0,0, 1,0,0,1, 0,1,0,0, 1,0,0,1,  0,0,1,0, 1,0,0,1, 0,1,0,0, 1,0,1,0],
    CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,1, 1,0,1,0,  1,0,1,0, 1,0,1,0, 1,0,1,1, 1,0,1,0],
    OPHAT: [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,1,0,  0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,1],
    RIDE:  [0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0,  0,0,1,0, 0,0,1,0, 0,0,1,0, 0,0,1,0],
}

_LIQUID_2BAR: dict[int, list[int]] = {
    # Liquid DnB: flowing 16th hat/shaker drive, warm 2-step kicks, soft ghost-snare pocket
    KICK:  [1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0,  1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,0,0],
    SNARE: [0,0,0,0, 1,0,0,1, 0,1,0,0, 1,0,0,1,  0,0,0,0, 1,0,0,1, 0,1,0,0, 1,0,0,1],
    CLHAT: [1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1,  1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1],
    OPHAT: [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,1,0,  0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,1,0],
    RIDE:  [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0,  1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
}

_JUMP_UP_2BAR: dict[int, list[int]] = {
    # Jump-up DnB: heavy stomping kicks, clap-layered backbeats, driving offbeat open hats
    KICK:  [1,0,0,0, 0,0,1,0, 0,0,1,0, 0,0,0,0,  1,0,0,0, 0,0,0,0, 0,0,1,0, 0,0,1,0],
    SNARE: [0,0,0,0, 1,0,0,0, 0,1,0,0, 1,0,0,0,  0,0,0,0, 1,0,0,1, 0,0,0,0, 1,0,0,1],
    CLAP:  [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0,  0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0],
    CLHAT: [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0,  1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,0],
    OPHAT: [0,0,1,0, 0,0,0,0, 0,0,1,0, 0,0,1,0,  0,0,1,0, 0,0,0,0, 0,0,1,0, 0,0,1,0],
}

DNB_STYLES: dict[str, dict[int, list[int]]] = {
    "amen":     _AMEN_2BAR,
    "think":    _THINK_2BAR,
    "modern":   _MODERN_2BAR,
    "halftime": _HALFTIME_2BAR,
    "neuro":    _NEURO_2BAR,
    "liquid":   _LIQUID_2BAR,
    "jump_up":  _JUMP_UP_2BAR,
}

_DNB_STYLE_ALIASES: dict[str, str] = {
    "two_step": "modern",
    "2step": "modern",
    "2_step": "modern",
}


def _resolve_dnb_style(style: str) -> str:
    norm = str(style or "").strip().lower().replace("-", "_").replace(" ", "_")
    return _DNB_STYLE_ALIASES.get(norm, norm)

_DNB_MAIN_SNARE_VEL: dict[int, float] = {
    4: 0.97,
    8: 0.97,
    12: 0.94,
    20: 0.96,
    24: 0.95,
    28: 0.93,
}
_DNB_GHOST_SNARE_VEL: dict[int, float] = {
    7: 0.34,
    9: 0.40,
    11: 0.36,
    14: 0.38,
    15: 0.32,
    18: 0.36,
    21: 0.35,
    23: 0.34,
    25: 0.42,
    29: 0.38,
    30: 0.38,
    31: 0.33,
}
_DNB_GHOST_SWING_BARS = 0.008


def _dnb_hit_velocity_and_swing(
    style: str,
    midi_num: int,
    step_idx: int,
) -> tuple[float, float]:
    """Return `(velocity, micro_swing_bars)` for authentic DnB pocket and snare ghost dynamics."""
    main_snare_steps = (8, 24) if style == "halftime" else (4, 12, 20, 28)
    if midi_num == SNARE:
        if step_idx in main_snare_steps:
            return _DNB_MAIN_SNARE_VEL.get(step_idx, 0.95), 0.0
        vel = _DNB_GHOST_SNARE_VEL.get(step_idx, 0.36)
        swing = _DNB_GHOST_SWING_BARS if (step_idx % 2 == 1) else 0.0
        return vel, swing
    if midi_num == KICK:
        if step_idx in (0, 16):
            return 0.96, 0.0
        if step_idx in (10, 26):
            return 0.88, 0.0
        return 0.82, 0.0
    if midi_num == CLAP:
        return (0.90 if step_idx in main_snare_steps else 0.78), 0.0
    if midi_num == CLHAT:
        if step_idx % 4 == 0:
            return 0.72, 0.0
        if step_idx % 4 == 2:
            return 0.58, 0.0
        return 0.42, 0.0
    if midi_num == OPHAT:
        return 0.74, 0.0
    if midi_num == RIDE:
        return (0.64 if step_idx % 4 == 0 else 0.54), 0.0
    return 0.65, 0.0


def _dnb_drum_notes(style: str,
                    repeats: int,
                    step_bars: float = 0.0625) -> list[dict]:
    """Convert a 32-step DnB grid into piano-roll notes (2 bars per loop) with dynamic velocities & ghost micro-swing."""
    canonical = _resolve_dnb_style(style)
    grid = DNB_STYLES.get(canonical)
    if grid is None:
        raise ValueError(
            f"unknown DnB style: {style}; pick from {list(DNB_STYLES)} (aliases: {list(_DNB_STYLE_ALIASES)})"
        )
    notes: list[dict] = []
    rep = max(1, int(repeats))
    dur_q = round(step_bars * 4 * 0.95, 6)
    for r in range(rep):
        base_bar = r * 2  # each loop is 2 bars
        for midi_num, hits in grid.items():
            for step_idx, bit in enumerate(hits):
                if not bit:
                    continue
                vel, swing_bars = _dnb_hit_velocity_and_swing(canonical, midi_num, step_idx)
                t_bars = base_bar + step_idx * step_bars + swing_bars
                notes.append({
                    "midi": midi_num,
                    "time": round(t_bars * 4, 6),  # pyscript expects quarter notes
                    "duration": dur_q,
                    "velocity": vel,
                })
    return notes


def _guard_patch_mine_spec(raw: str | int | None) -> str | int | None:
    """Validate optional `patch_mine_808` accepting a path, `'path:channel_index'`, or integer `patch_id`."""
    import re

    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"patch_mine_808 must be a file path, 'path:channel_index', or patch_id, got {raw!r}")
    if isinstance(raw, int):
        if raw < 1:
            raise ValueError(f"patch_mine_808 patch_id must be >= 1, got {raw}")
        return raw
    if not isinstance(raw, str):
        raise ValueError(f"patch_mine_808 must be a string or int, got {type(raw).__name__}")
    if raw == "":
        return None
    # Preserve path_guard's strict whitespace/control-char rejection before parsing.
    if not raw.strip() or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        path_guard.guard_path(raw, mode="read", purpose="808 patch", allow_missing=True)
    stripped = raw.strip()
    m_id = re.fullmatch(r"(?:patch:|id:|#)?(\d+)", stripped, flags=re.IGNORECASE)
    if m_id:
        pid = int(m_id.group(1))
        if pid < 1:
            raise ValueError(f"patch_mine_808 patch_id must be >= 1, got {pid}")
        return stripped
    m_col = re.fullmatch(r"(.+):(\d+)", stripped)
    if m_col and len(m_col.group(1)) >= 2:
        guarded = path_guard.guard_path(m_col.group(1), mode="read", purpose="808 patch", allow_missing=True)
        return f"{guarded}:{m_col.group(2)}"
    guarded = path_guard.guard_path(raw, mode="read", purpose="808 patch", allow_missing=True)
    return str(guarded)


def _reese_bass(
    key_root_midi: int,
    length_bars: float,
    step_bars: float = 0.25,
    *,
    chord_roots: list[int] | None = None,
) -> list[dict]:
    """DnB Reese/sub-bass pattern following per-bar `chord_roots` when supplied, else `key_root_midi`."""
    notes: list[dict] = []
    total = max(1, int(length_bars / step_bars))
    roots = [int(r) for r in chord_roots] if chord_roots else []
    for i in range(total):
        t_bars = i * step_bars
        bar_idx = int(t_bars)
        if roots:
            raw_r = roots[bar_idx % len(roots)]
            if 0 <= raw_r < 12:
                midi_note = 24 + raw_r
                if midi_note < 28:
                    midi_note += 12
            else:
                midi_note = max(24, min(48, raw_r))
            vel = 0.88 if (i % 4 == 0) else 0.80
        else:
            midi_note = key_root_midi
            vel = 0.88
        notes.append({
            "midi": midi_note,
            "time": round(t_bars * 4, 6),
            "duration": round(step_bars * 4 * 0.9, 6),
            "velocity": vel,
        })
    return notes


def _check_loudness_deps() -> str | None:
    """Loudness tools need numpy, scipy and soundfile (part of the `audio` extra)."""
    import importlib.util

    missing = [pkg for pkg in ("numpy", "scipy", "soundfile") if importlib.util.find_spec(pkg) is None]
    if missing:
        return (
            f"missing optional audio dependencies ({', '.join(missing)}). "
            "Install with: pip install \"flmcp-studio[audio]\""
        )
    return None


def _run_maybe_background(
    *,
    background: bool,
    ctx: Context | None,
    kind: str,
    label: str,
    start_msg: str,
    done_msg: str,
    work_fn: Callable[[Callable[[], None]], dict[str, Any]],
    conflict_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Run a long audio operation synchronously (with MCP progress) or submit it to `job_manager`.

    `work_fn(check_cancelled)` receives a callable that raises
    `job_manager.JobCancelledError` once a background job is cancelled (a no-op
    in the synchronous path); call it between expensive steps, and pass it on as
    `cancel_check` to helpers that accept one (`_call_cancellable`).

    A background job gets no request-scoped progress forwarder: the MCP request
    ends as soon as the job is queued, so progress is read with `fl_job_status`.
    """
    from .. import mcp_ux

    if background:
        from .. import job_manager

        def _job(job: job_manager.JobContext) -> dict[str, Any]:
            job.check_cancelled()
            job.report_progress(0.05, start_msg)
            res = work_fn(job.check_cancelled)
            job.check_cancelled()
            job.report_progress(1.0, done_msg)
            return res

        snap = job_manager.get_job_manager().submit(
            kind,
            _job,
            label=label,
            conflict_paths=conflict_paths,
            progress_callback=None,
        )
        return {
            "ok": True,
            "background": True,
            "job_id": snap["job_id"],
            "status": snap["status"],
            "kind": snap["kind"],
            "label": snap["label"],
            "hint": "Poll progress or fetch results with `fl_job_status` / `fl_job_result`, or cancel with `fl_job_cancel`.",
        }

    # Synchronous path: progress goes straight to this request's ctx, so no
    # forwarder outlives the call.
    mcp_ux.report_progress_sync(ctx, 0.0, 1.0, start_msg)
    result = work_fn(_never_cancelled)
    mcp_ux.report_progress_sync(ctx, 1.0, 1.0, done_msg)
    return result


def _never_cancelled() -> None:
    """Cancel check for synchronous work: a tool call can't be cancelled midway."""


def _call_cancellable(fn: Callable[..., dict[str, Any]], check_cancelled: Callable[[], None],
                      *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Call `fn`, checking for cancellation before and after it.

    When `fn` accepts a `cancel_check` keyword, the check is passed through so the
    helper can stop between its own steps; otherwise the job stops at the next
    boundary.
    """
    check_cancelled()
    try:
        accepts = "cancel_check" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        accepts = False
    if accepts:
        kwargs["cancel_check"] = check_cancelled
    result = fn(*args, **kwargs)
    check_cancelled()
    return result


def _record_structure_energy(result: Any) -> None:
    """Show an `extract_audio_structure` result in the Session Console energy chart (best-effort).

    The section spans go on the console's bar axis and the per-bar loudness of the
    reference song becomes the `reference` curve. The gauges are left alone: they
    describe the project, not the reference song.
    """
    if not isinstance(result, dict) or not result.get("ok", True):
        return
    try:
        bpm = float(result.get("bpm") or 0.0)
        beats = float(result.get("beats_per_bar") or 4.0)
        if bpm <= 0 or beats <= 0:
            return
        sec_per_bar = beats * 60.0 / bpm
        spans = []
        for sec in result.get("sections") or []:
            if not isinstance(sec, dict):
                continue
            start_bar, end_bar = sec.get("start_bar"), sec.get("end_bar")
            if start_bar is None or end_bar is None:
                continue
            # extract_audio_structure bars are 1-based; the console axis starts at bar 0.
            spans.append({
                "label": sec.get("name") or sec.get("label"),
                "start_sec": (float(start_bar) - 1.0) * sec_per_bar,
                "end_sec": (float(end_bar) - 1.0) * sec_per_bar,
            })
        curve = result.get("energy_curve") if isinstance(result.get("energy_curve"), dict) else {}
        points = [pt for pt in curve.get("reference") or [] if isinstance(pt, dict)]
        reference = []
        for a, b in zip(points, points[1:]):
            if a.get("bar") is None or b.get("bar") is None or a.get("lufs") is None:
                continue
            reference.append({
                "start_sec": float(a["bar"]) * sec_per_bar,
                "end_sec": float(b["bar"]) * sec_per_bar,
                "integrated_lufs": float(a["lufs"]),
            })
        session_console.record_sections(
            {"sections": spans, "reference": {"sections": reference}},
            bpm=bpm,
            beats_per_bar=beats,
        )
    except Exception as exc:
        log.debug("Session Console energy curve not recorded: %s", exc)


def _compact_kit_slot(slot: Any) -> Any:
    """Strip bulky nested synth/sample metadata from one kit slot while keeping all actionable fields."""
    if not isinstance(slot, dict):
        return slot
    keep = (
        "slot",
        "label",
        "source",
        "path",
        "mixer_track",
        "channel_index",
        "color",
        "fx_chain",
        "root_note",
        "retune_semitones",
    )
    out: dict[str, Any] = {k: slot[k] for k in keep if k in slot and slot[k] is not None}
    synth = slot.get("synth")
    if isinstance(synth, dict) and synth.get("fundamental_hz") is not None:
        out["fundamental_hz"] = synth["fundamental_hz"]
    cand = slot.get("patch_candidate")
    if isinstance(cand, dict):
        out["patch_candidate"] = {
            k: cand[k]
            for k in ("name", "plugin", "source_kind", "source_path")
            if cand.get(k) is not None
        }
    return out


def _compact_kit_result(res: Any) -> Any:
    """Keep `audio_build_kit` responses compact (< 4 KB) with top-level `tx_id` and `< 1 KB` `transaction_summary`."""
    if not isinstance(res, dict):
        return res
    out = dict(res)
    if isinstance(out.get("slots"), list):
        out["slots"] = [_compact_kit_slot(s) for s in out["slots"]]

    tx = out.pop("transaction", None)
    if isinstance(tx, dict):
        tx_id = tx.get("tx_id") or out.get("tx_id")
        if tx_id is not None:
            out["tx_id"] = tx_id
        preview_info = tx.get("preview") if isinstance(tx.get("preview"), dict) else {}
        commit_info = tx.get("commit") if isinstance(tx.get("commit"), dict) else {}
        ops_raw = preview_info.get("ops")
        if isinstance(preview_info.get("op_count"), int) and not isinstance(preview_info.get("op_count"), bool):
            op_count = int(preview_info["op_count"])
        elif isinstance(ops_raw, list):
            op_count = len(ops_raw)
        elif isinstance(ops_raw, int) and not isinstance(ops_raw, bool):
            op_count = int(ops_raw)
        else:
            op_count = 0
        channels_raw = tx.get("channels")
        diff_summary = preview_info.get("diff_summary") if isinstance(preview_info.get("diff_summary"), dict) else {}
        if isinstance(tx.get("channels_added"), int) and not isinstance(tx.get("channels_added"), bool):
            channels_added = int(tx["channels_added"])
        elif isinstance(channels_raw, list):
            channels_added = len(channels_raw)
        elif isinstance(diff_summary.get("channels_added"), int) and not isinstance(diff_summary.get("channels_added"), bool):
            channels_added = int(diff_summary["channels_added"])
        else:
            channels_added = 0
        summary: dict[str, Any] = {
            "ok": bool(tx.get("ok", False)),
            "tx_id": tx_id,
            "path": tx.get("path"),
            "committed": bool(tx.get("committed", False)),
            "channels_added": channels_added,
            "op_count": op_count,
        }
        pattern_raw = tx.get("pattern")
        if isinstance(pattern_raw, dict):
            summary["pattern"] = {
                k: pattern_raw[k]
                for k in ("index", "name", "note_count")
                if pattern_raw.get(k) is not None
            }
        if "verified" in preview_info:
            ver = preview_info["verified"]
            summary["verified"] = bool(ver.get("ok", True)) if isinstance(ver, dict) else bool(ver)
        if preview_info.get("bytes") is not None:
            summary["bytes"] = preview_info["bytes"]
        if preview_info.get("base_changed_on_disk") is not None:
            summary["base_changed_on_disk"] = bool(preview_info["base_changed_on_disk"])
        if commit_info.get("version_id") is not None:
            summary["version_id"] = commit_info["version_id"]
        if commit_info.get("reloaded") is not None:
            summary["reloaded"] = commit_info["reloaded"]
        tx_err = tx.get("error") or commit_info.get("error")
        tx_hint = tx.get("hint") or commit_info.get("hint")
        if commit_info.get("ok") is False:
            summary["ok"] = False
        if tx_err:
            summary["error"] = str(tx_err)[:240]
        if tx_hint:
            summary["hint"] = str(tx_hint)[:240]
        out["transaction_summary"] = summary
        if not summary["ok"] or out.get("ok") is False:
            out["ok"] = False
            if tx_err and not out.get("error"):
                out["error"] = str(tx_err)[:400]
            if tx_hint and not out.get("hint"):
                out["hint"] = str(tx_hint)[:400]
    return out


def register(tools: ToolRegistrar) -> None:
    @tools.read("Measure Loudness and Stereo Image")
    def audio_loudness_report(
        path: Annotated[
            str,
            Field(description="Path to a rendered mono or stereo audio file (WAV, FLAC, OGG, MP3) to measure."),
        ],
        target_lufs: Annotated[
            float,
            Field(description="Target integrated loudness in LUFS used to flag too-quiet or over-compressed mixes (default -14.0 LUFS for streaming; e.g. -9.0 for club/EDM)."),
        ] = -14.0,
    ) -> dict[str, Any]:
        """Measure ITU-R BS.1770 gated LUFS, LRA, true peak (dBTP), crest factor, 6-band tonal balance, and stereo correlation of an audio file.

        Pair with `project_render` to audit offline bounces, or use `audio_compare_reference`
        to compare your mix directly against a commercial reference track; use `mixer_diagnose`
        for live peak metering inside FL Studio. Runs locally (no FL needed); requires the
        `[audio]` extra (`numpy`, `scipy`, `soundfile`) and returns `ok=False` if missing.
        """
        path_guard.guard_path(path, mode="read", purpose="audio file", allow_missing=True)
        err = _check_loudness_deps()
        if err:
            return {"ok": False, "error": err}
        if not os.path.isfile(path):
            return {"ok": False, "error": f"file not found: {path}"}
        from ..loudness import report
        result = report(path, target_lufs)
        session_console.record_meters(result)  # feeds the Session Console gauges
        return result

    @tools.read("Check Streaming & Club Delivery Compliance")
    def audio_delivery_check(
        path: Annotated[
            str,
            Field(description="Path to a rendered master/mix audio file (WAV, FLAC, OGG, MP3) to check against release delivery specs."),
        ],
    ) -> dict[str, Any]:
        """Audit an audio master against 7 delivery specs (Spotify, Apple Music, YouTube, Tidal/Amazon, Club DJ, Broadcast Sync, Vinyl).

        Measures BS.1770 LUFS, True Peak (dBTP), loudness range (LRA), stereo/low-end
        correlation, mono loss, and DC offset, returning pass/warn/fail verdicts, exact
        streaming normalization gain penalties, and true-peak safety margins for every
        platform. Runs offline without FL Studio; requires the `[audio]` extra.
        """
        guarded = path_guard.guard_path(path, mode="read", purpose="audio file", allow_missing=True)
        err = _check_loudness_deps()
        if err:
            return {"ok": False, "error": err}
        if not guarded.is_file():
            return {"ok": False, "error": f"file not found: {guarded}"}
        from ..loudness import delivery_compliance_check, report

        rep = report(str(guarded), -14.0)
        session_console.record_meters(rep)
        res = delivery_compliance_check(rep)
        if isinstance(res, dict) and res.get("ok"):
            try:
                fn = getattr(session_console, "record_delivery_compliance", None)
                if callable(fn):
                    fn(res)
            except Exception:  # noqa: BLE001 - telemetry must never break delivery check
                pass
        return res

    @tools.read("Compare Mix to Reference")
    def audio_compare_reference(
        mix_path: Annotated[
            str,
            Field(description="Path to your rendered mix audio file (e.g. WAV from `project_render`)."),
        ],
        reference_path: Annotated[
            str,
            Field(description="Path to the commercial or target reference audio file to compare against."),
        ],
    ) -> dict[str, Any]:
        """Compare a rendered mix against a reference track across level-matched 6-band tonal balance, loudness, dynamics, and stereo width.

        Deltas are computed as `mix - reference` with prioritized mixing suggestions. Use
        `audio_loudness_report` when inspecting a single file without a reference. Runs
        locally without FL Studio; requires the `[audio]` extra (`ok=False` if missing or
        either file does not exist).
        """
        path_guard.guard_path(mix_path, mode="read", purpose="mix audio", allow_missing=True)
        path_guard.guard_path(reference_path, mode="read", purpose="reference audio", allow_missing=True)
        err = _check_loudness_deps()
        if err:
            return {"ok": False, "error": err}
        for label, target in (("mix_path", mix_path), ("reference_path", reference_path)):
            if not os.path.isfile(target):
                return {"ok": False, "error": f"{label} not found: {target}"}
        from ..loudness import compare
        return compare(mix_path, reference_path)

    @tools.read("List Live Audio Capture Devices")
    def audio_list_loopback_devices() -> dict[str, Any]:
        """List available live output loopback and audio input devices for `audio_capture_live` and `mixer_listen`.

        On Windows 10 2004+ / 11, reports FL-only WASAPI process loopback availability
        (`wasapi_process_loopback_supported`, isolating FL Studio audio from desktop notifications/browsers)
        plus shared-mode WASAPI render endpoints without extra packages (works with FL Studio ASIO
        and Primary Sound Driver). On macOS 14.2+, reports native CoreAudio Process Tap availability
        (`coreaudio_tap_supported`, zero virtual audio driver required). Also lists PortAudio input
        devices (e.g. BlackHole 2ch or hardware loopback channels) when `sounddevice` is installed.
        Read-only and works with FL Studio open or closed.
        """
        from ..live_audio import list_capture_devices
        return list_capture_devices()

    @tools.write("Capture Live Audio Output", destructive=True)
    def audio_capture_live(
        seconds: Annotated[
            float,
            Field(description="Capture duration in seconds (0.5 to 60.0, default 4.0). Use at least 3.0 s for BS.1770 short-term loudness and LRA."),
        ] = 4.0,
        output_path: Annotated[
            str | None,
            Field(description="Optional destination `.wav` file path to keep the recorded 32-bit float audio; omit/None to analyze a temporary capture and delete it afterward."),
        ] = None,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Capture backend: 'auto' (Windows FL-only WASAPI process loopback -> endpoint loopback, macOS 14.2+ CoreAudio Process Tap, else input device), 'wasapi_process' (Windows 10 2004+/11 FL-only process loopback), 'wasapi' (Windows desktop render loopback), 'coreaudio_tap' (macOS 14.2+ CoreAudio Process Tap), or 'input' (PortAudio virtual/hardware loopback device)."),
        ] = "auto",
        device: Annotated[
            int | str | None,
            Field(description="Optional device. For 'wasapi' and 'input': a case-insensitive device name substring (discover via `audio_list_loopback_devices`), or an integer PortAudio input index for 'input'. For 'wasapi_process': the process ID (PID) to isolate, as a positive integer or a string of digits (e.g. 4321 or \"4321\"); omit it to isolate the running FL Studio (`fl_pid` in `audio_list_loopback_devices`). Omit to use the default render output or first virtual loopback input."),
        ] = None,
        analyze: Annotated[
            bool,
            Field(description="If True (default), run ITU-R BS.1770 loudness, true peak, 6-band tonal balance, and stereo correlation analysis on the captured audio (requires `[audio]` extra)."),
        ] = True,
        target_lufs: Annotated[
            float,
            Field(description="Target integrated loudness in LUFS used when `analyze=True` (default -14.0 LUFS for streaming)."),
        ] = -14.0,
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference audio file (WAV/FLAC/OGG/MP3) to compare level-matched tonal balance, loudness, and stereo width against the live capture."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, refuse any fallback to unisolated desktop/endpoint loopback or PortAudio input when FL Studio cannot be isolated unambiguously (default False)."),
        ] = False,
        include_media: Annotated[
            bool,
            Field(description="If True (default) and a captured `.wav` file remains on disk (e.g. `output_path` was supplied), attach an audio preview / resource link in `_media`."),
        ] = True,
    ) -> dict[str, Any]:
        """Capture live desktop or FL Studio audio output to a WAV file without closing FL Studio, with optional BS.1770 loudness, provenance, media attachment, and reference analysis.

        Use when FL Studio is already playing or when capturing external audio; use `mixer_listen`
        to automatically audition a specific Playlist bar range in FL Studio while capturing, or
        `project_render` for offline bit-exact bounces while FL Studio is closed. Set
        `strict_fl_only=True` to prevent silent fallback to unisolated desktop loopback. Exclusive
        third-party ASIO drivers bypass Windows WASAPI loopback—use FL Studio ASIO or select a
        virtual/hardware loopback device via `backend='input'`.
        """
        from ..live_audio import capture_live

        output_path = _guard_optional_path(output_path, mode="write", purpose="capture output")
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        if seconds < 0.5 or seconds > 60.0:
            raise ValueError("seconds must be between 0.5 and 60.0")
        if reference_path is not None and not os.path.isfile(reference_path):
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}
        need_analysis = analyze or reference_path is not None
        dep_err = _check_loudness_deps() if need_analysis else None
        if need_analysis and dep_err and output_path is None:
            return {"ok": False, "error": dep_err}

        cap_kwargs: dict[str, Any] = {
            "output_path": output_path,
            "backend": backend,
            "device": device,
        }
        cap_params = inspect.signature(capture_live).parameters
        if (
            strict_fl_only
            or "strict_fl_only" in cap_params
            or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in cap_params.values())
        ):
            cap_kwargs["strict_fl_only"] = strict_fl_only

        cap = capture_live(seconds, **cap_kwargs)
        wav_path = Path(cap["path"])
        out: dict[str, Any] = {"ok": True, "capture": cap}
        if cap.get("capture_provenance") is not None:
            out["capture_provenance"] = cap["capture_provenance"]
        try:
            if analyze:
                if dep_err:
                    out["analysis_error"] = dep_err
                else:
                    from ..loudness import report
                    out["loudness"] = report(str(wav_path), target_lufs)
                    session_console.record_meters(out["loudness"])  # feeds the Session Console gauges
            if reference_path is not None:
                if dep_err:
                    out["reference_error"] = dep_err
                else:
                    from ..loudness import compare
                    out["reference_comparison"] = compare(str(wav_path), reference_path)
        finally:
            if cap.get("temporary"):
                wav_path.unlink(missing_ok=True)
                cap["path"] = None

        saved_path = cap.get("path")
        if include_media and saved_path and Path(saved_path).is_file():
            from .. import mcp_ux

            try:
                label = "Live capture"
                if cap.get("backend"):
                    label = f"Live capture ({cap['backend']})"
                out["_media"] = [mcp_ux.make_media_entry("audio", saved_path, label=label)]
            except (OSError, ValueError):
                pass
        return out

    @tools.read("Analyze Audio File")
    def audio_analyze(
        path: Annotated[
            str,
            Field(description="Path to an audio file (WAV, FLAC, MP3, OGG, AIFF) to analyze."),
        ],
        extract_melody: Annotated[
            bool,
            Field(description="If True, also transcribe pitch notes into `melody_notes`; False (default) skips pitch extraction for faster analysis."),
        ] = False,
        polyphonic: Annotated[
            bool,
            Field(description="When `extract_melody=True`, set True to use Spotify Basic Pitch for chords/full mixes (requires `[polyphonic]` extra) instead of monophonic pyin."),
        ] = False,
    ) -> dict[str, Any]:
        """Analyze an audio file offline to detect BPM, musical key, beat/onset timings, loudness, and optional MIDI melody notes.

        Use before `song_to_dnb_flip`, `audio_slice`, or matching FL's project tempo and key
        to a sample; use `audio_loudness_report` for broadcast-grade BS.1770 mastering metrics,
        or `voice_transcribe_file` for standalone note transcription with pitch-range controls.
        Requires the `[audio]` extra (`ok=False` if missing or file not found).
        """
        path_guard.guard_path(path, mode="read", purpose="audio file", allow_missing=True)
        err = _check_audio_deps(polyphonic and extract_melody)
        if err:
            return {"ok": False, "error": err}
        if not os.path.isfile(path):
            return {"ok": False, "error": f"file not found: {path}"}
        a = analyze_audio(path, extract_melody=extract_melody, polyphonic=polyphonic)
        return {"ok": True, **a.as_dict(),
                "melody_notes": [{"midi": n.midi, "start_sec": n.start_sec,
                                  "duration_sec": n.duration_sec,
                                  "velocity": n.velocity,
                                  "confidence": n.confidence}
                                 for n in a.notes] if extract_melody else []}

    @tools.write("Slice Audio File", destructive=True)
    def audio_slice(
        path: Annotated[
            str,
            Field(description="Path to the source audio file (e.g. drum break or vocal loop) to slice at detected transients."),
        ],
        output_dir: Annotated[
            str | None,
            Field(description="Optional destination directory for the exported slice WAVs (use a fresh directory to avoid overwriting earlier slices); omit to write into `<tempdir>/fLMCP_slices`."),
        ] = None,
        max_slices: Annotated[
            int,
            Field(description="Maximum number of onset-chopped WAV files to write to disk (default 32)."),
        ] = 32,
    ) -> dict[str, Any]:
        """Chop an audio file at detected transient onsets and write up to `max_slices` individual WAV samples to disk.

        Use to prepare sample chops from breaks or loops for dragging into FL Studio
        (FPC/Slicex/Channel Rack). Writes files to `output_dir` without modifying the open
        FL Studio project; requires the `[audio]` extra (`ok=False` if missing or file not found).
        """
        path_guard.guard_path(path, mode="read", purpose="audio file", allow_missing=True)
        output_dir = _guard_optional_path(output_dir, mode="write", purpose="slice output directory")
        err = ensure_audio_deps()
        if err:
            return {"ok": False, "error": err}
        if not os.path.isfile(path):
            return {"ok": False, "error": f"file not found: {path}"}
        slices = slice_at_onsets(path, output_dir=output_dir,
                                 max_slices=max_slices)
        return {"ok": True, "slices": slices, "count": len(slices)}

    @tools.write("Transcribe Audio to Piano Roll", destructive=True)
    def audio_melody_to_piano_roll(
        path: Annotated[
            str,
            Field(description="Path to the source audio file (WAV, MP3, FLAC, OGG) whose melody or chords will be transcribed."),
        ],
        bpm: Annotated[
            float | None,
            Field(description="Optional BPM override used to map audio seconds into Piano Roll bars; omit/None to use the file's detected BPM."),
        ] = None,
        snap_to_detected_key: Annotated[
            bool,
            Field(description="If True (default), snap transcribed pitches to the audio file's detected musical scale."),
        ] = True,
        transpose_semitones: Annotated[
            int,
            Field(description="Signed semitone transpose applied to transcribed notes before key snapping (default 0)."),
        ] = 0,
        min_confidence: Annotated[
            float,
            Field(description="Confidence threshold 0.0..1.0 below which uncertain notes are discarded (default 0.3)."),
        ] = 0.3,
        polyphonic: Annotated[
            bool,
            Field(description="If False (default), transcribe the dominant monophonic melody with pyin; if True, transcribe chords/all notes via Basic Pitch (requires `[polyphonic]` extra)."),
        ] = False,
        clear_first: Annotated[
            bool,
            Field(description="If True (default), clear existing notes on the target Piano Roll before writing; False appends."),
        ] = True,
        channel: Annotated[
            int | None,
            Field(description="0-based global Channel Rack index whose Piano Roll will receive the transcribed notes (opens that Piano Roll automatically)."),
        ] = None,
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to select before writing; omit/None to use the current pattern."),
        ] = None,
    ) -> dict[str, Any]:
        """Transcribe melody or chords from an existing audio file directly into a channel's FL Studio Piano Roll.

        Use for audio-file-to-MIDI conversion in one step; use `voice_to_piano_roll` for
        live microphone humming, `voice_transcribe_file` + `voice_notes_to_piano_roll` to
        review notes before writing, or `piano_roll_add_notes` for explicit MIDI note arrays.
        Requires the `[audio]` extra (`[polyphonic]` if `polyphonic=True`) and a valid target
        channel or open Piano Roll.
        """
        path_guard.guard_path(path, mode="read", purpose="audio file", allow_missing=True)
        err = _check_audio_deps(polyphonic)
        if err:
            return {"ok": False, "error": err}
        if not os.path.isfile(path):
            return {"ok": False, "error": f"file not found: {path}"}

        if bpm is not None and (not math.isfinite(bpm) or bpm <= 0):
            raise ValueError("bpm must be a positive finite number")
        a = analyze_audio(path, extract_melody=True, polyphonic=polyphonic)
        effective_bpm = float(bpm) if bpm else max(60.0, a.tempo_bpm or 120.0)

        ns = drop_low_confidence(a.notes, min_conf=min_confidence)
        if transpose_semitones:
            ns = transpose(ns, transpose_semitones)
        if snap_to_detected_key and a.key_root and a.key_scale in SCALE_INTERVALS:
            ns = snap_to_scale(ns, root=a.key_root, scale=a.key_scale)

        pr = notes_as_piano_roll(ns, bpm=effective_bpm)
        if not pr:
            return {"ok": False, "error": "no notes above confidence threshold",
                    "analysis": a.as_dict()}
        qn = [{"midi": n["midi"], "time": n["time_bars"] * 4,
               "duration": n["duration_bars"] * 4, "velocity": n["velocity"]}
              for n in pr]
        actions = ([{"action": "clear"}] if clear_first else []) + \
                  [{"action": "add_notes", "notes": qn}]
        res = stage_and_run(actions, wait_sec=8.0, channel=channel, pattern=pattern, require_target=True)
        return {"ok": res.get("ok", False),
                "error": res.get("error") or res.get("note"),
                "notes_written": len(pr) if res.get("ok") else 0,
                "bpm_used": effective_bpm,
                "detected_key": f"{a.key_root} {a.key_scale}",
                "detected_bpm": round(a.tempo_bpm, 1),
                "piano_roll_state": res.get("state")}

    @tools.read("List Drum & Bass Styles")
    def gen_list_dnb_styles() -> dict[str, Any]:
        """List available 2-bar (32-step) Drum & Bass breakbeat styles (`amen`, `think`, `modern`, `halftime`, `neuro`, `liquid`, `jump_up`).

        Pass a returned style name to `gen_emit_dnb_groove` or `song_to_dnb_flip`; call
        `gen_list_drum_patterns` instead for general 1-bar genre beats (`trap`, `house`,
        `boom_bap`, etc.). Pure Python; runs locally without FL Studio.
        """
        return {"styles": list(DNB_STYLES.keys())}

    @tools.write("Write Drum & Bass Groove", destructive=True)
    def gen_emit_dnb_groove(
        style: Annotated[
            Literal["amen", "think", "modern", "two_step", "halftime", "neuro", "liquid", "jump_up"],
            Field(description="2-bar 32-step DnB breakbeat template: 'amen', 'think', 'modern' (default; alias 'two_step'), 'halftime', 'neuro', 'liquid', or 'jump_up'."),
        ] = "modern",
        repeats: Annotated[
            int,
            Field(description="Number of 2-bar breakbeat loops to emit (>= 1; e.g. 2 writes 4 bars)."),
        ] = 2,
        clear_first: Annotated[
            bool,
            Field(description="If True (default), clear existing notes on the target Piano Roll before writing; False appends."),
        ] = True,
        channel: Annotated[
            int | None,
            Field(description="0-based global Channel Rack index hosting a GM-mapped drum kit (e.g. FPC); omit to target the open Piano Roll."),
        ] = None,
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to select before writing; omit/None to use the current pattern."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True, return the generated DnB notes offline with canonical `time_bars` and `duration_bars` (ready for `piano_roll_add_notes`) without writing to FL Studio; False (default) writes to the target Piano Roll."),
        ] = False,
    ) -> dict[str, Any]:
        """Write a 2-bar 32-step Drum & Bass breakbeat as GM MIDI drum notes into a channel's Piano Roll (or preview offline with `dry_run=True`).

        Distinct from the 1-bar general drum tools: writes authentic 2-bar DnB patterns
        (MIDI 36 kick, 38 snare with main vs soft micro-swung ghost velocities, 39 clap,
        42 closed-hat, 46 open-hat, 51 ride) into one Piano Roll drum channel. Use
        `gen_emit_drum_pattern_step_seq` for multi-channel Channel Rack step-sequencer
        genres (`trap`, `house`, `boom_bap`), `gen_emit_drum_pattern_notes` for 1-bar
        Piano Roll drum grooves, or `song_to_dnb_flip` to combine DnB drums with sub-bass
        and melody extracted from a song.
        """
        canonical = _resolve_dnb_style(style)
        notes = _dnb_drum_notes(canonical, repeats=repeats)
        bars = 2 * max(1, int(repeats))
        if dry_run:
            bar_notes = [
                {
                    "midi": n["midi"],
                    "time_bars": round(n["time"] / 4.0, 6),
                    "duration_bars": round(n["duration"] / 4.0, 6),
                    "velocity": n["velocity"],
                }
                for n in notes
            ]
            return {
                "ok": True,
                "dry_run": True,
                "notes": bar_notes,
                "note_count": len(bar_notes),
                "style": canonical,
                "bars": bars,
            }
        actions = ([{"action": "clear"}] if clear_first else []) + \
                  [{"action": "add_notes", "notes": notes}]
        res = stage_and_run(actions, wait_sec=8.0, channel=channel, pattern=pattern, require_target=True)
        return {"ok": res.get("ok"), "error": res.get("error") or res.get("note"),
                "notes_written": len(notes) if res.get("ok") else 0,
                "style": canonical, "bars": bars,
                "piano_roll_state": res.get("state")}

    @tools.write("Create Drum & Bass Flip", destructive=True)
    def song_to_dnb_flip(
        audio_path: Annotated[
            str,
            Field(description="Path to the source audio file (MP3, WAV, FLAC, OGG) to remix into a DnB sketch."),
        ],
        target_bpm: Annotated[
            float,
            Field(description="Target DnB project tempo in BPM (default 174.0; source melody timings are mapped using the track's detected BPM so notes stay locked 100% on-grid when played at `target_bpm`)."),
        ] = 174.0,
        dnb_style: Annotated[
            Literal["amen", "think", "modern", "two_step", "halftime", "neuro", "liquid", "jump_up"],
            Field(description="2-bar DnB breakbeat style for the drum layer: 'amen' (default), 'think', 'modern' (alias 'two_step'), 'halftime', 'neuro', 'liquid', or 'jump_up'."),
        ] = "amen",
        dnb_bars: Annotated[
            int,
            Field(description="Total sketch length in bars (even values such as 4 or 8 fit 2-bar DnB loops cleanly; default 4)."),
        ] = 4,
        include_melody: Annotated[
            bool,
            Field(description="If True (default), transcribe and scale-snap the source track's melody into the first `dnb_bars` bars."),
        ] = True,
        include_bass: Annotated[
            bool,
            Field(description="If True (default), generate a chord-aware Reese sub-bass pattern following the detected chord progression roots."),
        ] = True,
        polyphonic: Annotated[
            bool,
            Field(description="When `include_melody=True`, set True to capture chords via Spotify Basic Pitch (requires `[polyphonic]` extra) instead of monophonic pyin."),
        ] = False,
        clear_first: Annotated[
            bool,
            Field(description="If True (default), clear each targeted destination Piano Roll once before writing its layer (live FL mode)."),
        ] = True,
        channel: Annotated[
            int | None,
            Field(description="Default 0-based global Channel Rack index used for any layer without a dedicated override (`drum_channel`, `bass_channel`, `melody_channel`)."),
        ] = None,
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to select before writing all layers; omit/None to use the current pattern."),
        ] = None,
        drum_channel: Annotated[
            int | None,
            Field(description="Optional 0-based Channel Rack index specifically for the DnB drum breakbeat layer (overrides `channel`)."),
        ] = None,
        bass_channel: Annotated[
            int | None,
            Field(description="Optional 0-based Channel Rack index specifically for the chord-aware Reese sub-bass layer (overrides `channel`)."),
        ] = None,
        melody_channel: Annotated[
            int | None,
            Field(description="Optional 0-based Channel Rack index specifically for the transcribed melody/chord layer (overrides `channel`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True, generate the DnB drums, chord-aware Reese bass, and on-grid melody layers completely offline without modifying FL Studio or writing files (default False)."),
        ] = False,
        output_flp: Annotated[
            str | None,
            Field(description="Optional destination `.flp` path for offline FLP compilation: builds distinct `DnB Drums`, `Reese Bass`, and `Lead Melody` channels on separate mixer inserts and Playlist lanes at `target_bpm` without needing FL Studio open. Combined with `dry_run=True`, validates the `.flp` in memory without writing to disk."),
        ] = None,
        overwrite: Annotated[
            bool,
            Field(description="When `output_flp` is supplied with `dry_run=False`, allow overwriting an existing `.flp` file (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Analyze a source audio track and build a multi-layer Drum & Bass remix sketch (drums, chord-aware Reese bass, and on-grid key-snapped melody) in FL Studio or offline as an `.flp`.

        Converts source-time melody notes using the track's detected BPM (not `target_bpm`) so
        melody phrasing stays locked on-grid against the DnB breakbeat at `target_bpm`. Pass
        `output_flp` to compile a standalone multi-channel `.flp` (`DnB Drums`, `Reese Bass`,
        `Lead Melody`) offline without FL Studio open, or `dry_run=True` to preview all layers
        offline. In live FL mode, pass `drum_channel`/`bass_channel`/`melody_channel` to route
        each role to its own channel. Requires the `[audio]` extra (`[polyphonic]` if `polyphonic=True`).
        """
        path_guard.guard_path(audio_path, mode="read", purpose="audio file", allow_missing=True)
        guarded_flp = _guard_optional_path(output_flp, mode="write", purpose="output project")
        err = _check_audio_deps(polyphonic and include_melody)
        if err:
            return {"ok": False, "error": err}
        if not math.isfinite(target_bpm) or target_bpm <= 0:
            raise ValueError("target_bpm must be a positive finite number")
        if isinstance(dnb_bars, bool) or not isinstance(dnb_bars, int) or dnb_bars < 1:
            raise ValueError("dnb_bars must be an integer >= 1")
        if guarded_flp is not None and not guarded_flp.lower().endswith(".flp"):
            raise ValueError("output_flp must end with .flp")
        if not os.path.isfile(audio_path):
            return {"ok": False, "error": f"file not found: {audio_path}"}

        a = analyze_audio(audio_path, extract_melody=include_melody, polyphonic=polyphonic)
        detected_bpm_raw = float(a.tempo_bpm) if (a.tempo_bpm and math.isfinite(float(a.tempo_bpm))) else 0.0
        # Prefer drum_transcribe.estimate_tempo (matching remix_audio_to_flp) so exact-tempo
        # loops nail e.g. 124.00 BPM instead of librosa's ~123.05 BPM STFT-frame grid drift.
        try:
            from .. import drum_transcribe

            est_bpm = drum_transcribe.estimate_tempo(audio_path).get("bpm")
            if est_bpm is not None:
                est_f = float(est_bpm)
                if math.isfinite(est_f) and 55.0 <= est_f <= 210.0:
                    detected_bpm_raw = round(est_f, 2)
        except Exception as exc:  # noqa: BLE001 - fall back cleanly to analyze_audio tempo
            log.debug("song_to_dnb_flip drum_transcribe.estimate_tempo fallback: %s", exc)
        source_bpm = detected_bpm_raw if detected_bpm_raw >= 20.0 else float(target_bpm)

        # 1) DnB drums (quarter-note times clamped to dnb_bars).
        raw_drums = _dnb_drum_notes(dnb_style, repeats=max(1, (dnb_bars + 1) // 2))
        drum_notes_q = [n for n in raw_drums if n["time"] < dnb_bars * 4.0]

        # 2) Melody converted with source `detected_bpm` (NOT target_bpm) so notes stay 100% on-grid!
        melody_notes_q: list[dict[str, Any]] = []
        pr_melody: list[dict[str, Any]] = []
        if include_melody and a.notes:
            ns = drop_low_confidence(a.notes, min_conf=0.3)
            ns = snap_to_scale(ns, root=a.key_root, scale=a.key_scale) \
                if a.key_scale in SCALE_INTERVALS else ns
            pr_all = notes_as_piano_roll(ns, bpm=source_bpm)
            for n in pr_all:
                if n["time_bars"] < dnb_bars:
                    dur_b = min(float(n["duration_bars"]), max(0.03125, float(dnb_bars) - float(n["time_bars"])))
                    pr_melody.append({**n, "duration_bars": round(dur_b, 4)})
                    melody_notes_q.append({
                        "midi": n["midi"],
                        "time": round(n["time_bars"] * 4, 6),
                        "duration": round(dur_b * 4, 6),
                        "velocity": n["velocity"],
                    })

        # 3) Chord-aware Reese bass following detected chord progression roots.
        from .generators import NOTE_NAMES

        chord_roots: list[int] | None = None
        detected_progression = ""
        if include_bass:
            try:
                if os.path.getsize(audio_path) >= 1024:
                    from .. import stem_transcription

                    htx = stem_transcription.transcribe_harmonic_stem(
                        audio_path, bpm=source_bpm, extract_melody=False,
                    )
                    chords_found = htx.get("chords") or []
                    if chords_found:
                        detected_progression = str(htx.get("progression_summary") or "")
                        bar_pcs: list[int] = []
                        for b_idx in range(dnb_bars):
                            match = next(
                                (c for c in chords_found if float(c["start_bar"]) <= b_idx + 0.25 < float(c["end_bar"])),
                                chords_found[b_idx % len(chords_found)],
                            )
                            r_name = str(match.get("root") or "")
                            if r_name in NOTE_NAMES:
                                bar_pcs.append(NOTE_NAMES.index(r_name))
                        if bar_pcs:
                            chord_roots = bar_pcs
            except Exception as exc:  # noqa: BLE001 - safe fallback to melody/key root
                log.debug("song_to_dnb_flip chord detection fallback: %s", exc)

            if not chord_roots and len(pr_melody) >= 2:
                try:
                    from .. import compose_context

                    mctx = compose_context.analyze_musical_context(pr_melody, bars=dnb_bars)
                    ctx_chords = mctx.get("chords") or []
                    if ctx_chords:
                        detected_progression = str(mctx.get("progression_summary") or "")
                        chord_roots = [int(c["root_pc"]) for c in ctx_chords[:dnb_bars]]
                except Exception:  # noqa: BLE001
                    pass

        bass_notes_q: list[dict[str, Any]] = []
        if include_bass and a.key_root in NOTE_NAMES:
            root_pc = NOTE_NAMES.index(a.key_root)
            root_midi = root_pc + 24
            bass_notes_q = _reese_bass(root_midi, length_bars=float(dnb_bars), chord_roots=chord_roots)

        def _q_to_bar_notes(q_notes: list[dict[str, Any]], *, channel_idx: int | None = None) -> list[dict[str, Any]]:
            out_list: list[dict[str, Any]] = []
            for n in q_notes:
                row: dict[str, Any] = {
                    "midi": int(n["midi"]),
                    "time_bars": round(float(n["time"]) / 4.0, 6),
                    "duration_bars": round(max(0.015625, float(n["duration"]) / 4.0), 6),
                    "velocity": float(n["velocity"]),
                }
                if channel_idx is not None:
                    row["channel"] = channel_idx
                out_list.append(row)
            return out_list

        # Offline FLP compilation mode: distinct DnB Drums, Reese Bass, and Lead Melody channels!
        if guarded_flp is not None:
            from .. import flp_builder

            ch_specs: list[dict[str, Any]] = []
            pat_specs: list[dict[str, Any]] = []
            placements: list[dict[str, Any]] = []
            track_names: dict[str, str] = {}
            mixer_tracks: dict[str, Any] = {"0": "Master"}
            channel_summary: list[dict[str, Any]] = []

            def _add_role(
                role_name: str,
                plugin: str,
                role_tag: str,
                color: str,
                trim_db: float,
                q_notes: list[dict[str, Any]],
            ) -> None:
                ch_i = len(ch_specs)
                lane = ch_i + 1
                pat_i = len(pat_specs) + 1
                ch_specs.append({
                    "name": role_name,
                    "kind": "generator",
                    "plugin": plugin,
                    "role": role_tag,
                    "mixer_track": lane,
                    "color": color,
                })
                mixer_tracks[str(lane)] = {"name": role_name, "volume_db": trim_db}
                track_names[str(lane)] = role_name
                bar_notes = _q_to_bar_notes(q_notes, channel_idx=ch_i)
                pat_specs.append({
                    "index": pat_i,
                    "name": role_name,
                    "length_bars": dnb_bars,
                    "notes": bar_notes,
                })
                placements.append({
                    "pattern": pat_i,
                    "track": lane,
                    "start_bar": 1.0,
                    "length_bars": float(dnb_bars),
                })
                channel_summary.append({
                    "index": ch_i,
                    "name": role_name,
                    "role": role_tag,
                    "mixer_track": lane,
                    "note_count": len(bar_notes),
                })

            _add_role("DnB Drums", "FPC", "drums", "orange", -5.5, drum_notes_q)
            if include_bass and bass_notes_q:
                _add_role("Reese Bass", "Sytrus", "bass", "purple", -6.0, bass_notes_q)
            if include_melody and melody_notes_q:
                _add_role("Lead Melody", "Sytrus", "lead", "cyan", -6.5, melody_notes_q)

            built = flp_builder.build_flp(
                guarded_flp,
                tempo=float(target_bpm),
                title=f"{Path(audio_path).stem} (DnB Flip)",
                genre="Drum & Bass",
                channels=ch_specs,
                patterns=pat_specs,
                placements=placements,
                track_names=track_names,
                mixer_tracks=mixer_tracks,
                overwrite=overwrite,
                dry_run=dry_run,
            )
            return {
                "ok": True,
                "dry_run": dry_run,
                "mode": "offline_flp",
                "output_flp": str(guarded_flp),
                "channels": channel_summary,
                "notes_written": sum(c["note_count"] for c in channel_summary),
                "detected_bpm": round(detected_bpm_raw, 1),
                "source_bpm_used": round(source_bpm, 2),
                "detected_key": f"{a.key_root} {a.key_scale}",
                "progression": detected_progression or None,
                "target_bpm": target_bpm,
                "dnb_style": _resolve_dnb_style(dnb_style),
                "dnb_bars": dnb_bars,
                "components": {
                    "drums": True,
                    "bass": bool(include_bass and bass_notes_q),
                    "melody": bool(melody_notes_q),
                },
                "flp": built["verified"],
            }

        # Pure offline dry-run preview (never touches FL Studio or bridge_client).
        if dry_run:
            drums_bars = _q_to_bar_notes(drum_notes_q)
            bass_bars = _q_to_bar_notes(bass_notes_q)
            melody_bars = _q_to_bar_notes(melody_notes_q)
            channel_plan = [{"index": 0, "name": "DnB Drums", "role": "drums", "note_count": len(drums_bars)}]
            if include_bass and bass_bars:
                channel_plan.append({"index": len(channel_plan), "name": "Reese Bass", "role": "bass", "note_count": len(bass_bars)})
            if include_melody and melody_bars:
                channel_plan.append({"index": len(channel_plan), "name": "Lead Melody", "role": "lead", "note_count": len(melody_bars)})
            return {
                "ok": True,
                "dry_run": True,
                "mode": "dry_run",
                "notes_written": 0,
                "channel_plan": channel_plan,
                "layers": {
                    "drums": drums_bars,
                    "bass": bass_bars,
                    "melody": melody_bars,
                },
                "note_counts": {
                    "drums": len(drums_bars),
                    "bass": len(bass_bars),
                    "melody": len(melody_bars),
                },
                "detected_bpm": round(detected_bpm_raw, 1),
                "source_bpm_used": round(source_bpm, 2),
                "detected_key": f"{a.key_root} {a.key_scale}",
                "progression": detected_progression or None,
                "target_bpm": target_bpm,
                "dnb_style": _resolve_dnb_style(dnb_style),
                "dnb_bars": dnb_bars,
                "components": {
                    "drums": True,
                    "bass": bool(include_bass and bass_bars),
                    "melody": bool(melody_bars),
                },
                "hint": "Pass `output_flp` to build a multi-channel .flp offline, or `dry_run=False` with `drum_channel`/`bass_channel`/`melody_channel` to write into live FL Studio.",
            }

        # Live FL Studio Piano Roll mode.
        targets: dict[int | None, list[dict]] = {}
        enabled_layers = [drum_channel] + ([bass_channel] if include_bass else []) + (
            [melody_channel] if include_melody else [])
        if channel is None and None in enabled_layers and any(c is not None for c in enabled_layers):
            from ..bridge_client import get_client
            channel = get_client().call("project.metadata").get("selected_channel")
            if channel is None or channel < 0:
                raise ValueError("Specify a default channel when no channel is selected")

        drums = drum_channel if drum_channel is not None else channel
        targets[drums] = drum_notes_q
        if include_bass and bass_notes_q:
            bass = bass_channel if bass_channel is not None else channel
            targets.setdefault(bass, []).extend(bass_notes_q)
        if include_melody and melody_notes_q:
            melody = melody_channel if melody_channel is not None else channel
            targets.setdefault(melody, []).extend(melody_notes_q)

        destinations = []
        res: dict[str, Any] = {}
        for dest, notes in targets.items():
            actions = ([{"action": "clear"}] if clear_first else []) + [{"action": "add_notes", "notes": notes}]
            res = stage_and_run(actions, wait_sec=10.0, channel=dest, pattern=pattern, require_target=True)
            destinations.append({"channel": dest, "ok": res.get("ok"), "notes_written": len(notes) if res.get("ok") else 0,
                                 "error": res.get("error") or res.get("note")})
            if not res.get("ok"):
                break
        hint = f"Set FL project tempo to {target_bpm:g} BPM to audition at the requested speed."
        if len(targets) == 1 and (include_bass or melody_notes_q):
            hint += " Tip: pass distinct `drum_channel`/`bass_channel`/`melody_channel` or `output_flp` to separate Drums, Reese Bass, and Lead Melody onto their own channels."
        return {
            "ok": all(d["ok"] for d in destinations),
            "destinations": destinations,
            "notes_written": sum(d["notes_written"] for d in destinations),
            "detected_bpm": round(detected_bpm_raw, 1),
            "source_bpm_used": round(source_bpm, 2),
            "detected_key": f"{a.key_root} {a.key_scale}",
            "progression": detected_progression or None,
            "target_bpm": target_bpm,
            "dnb_style": dnb_style,
            "dnb_bars": dnb_bars,
            "components": {
                "drums": True,
                "bass": bool(include_bass and bass_notes_q),
                "melody": len(melody_notes_q) > 0,
            },
            "hint": hint,
            "piano_roll_state": res.get("state"),
        }

    @tools.write("Index Local Sample Library", idempotent=True)
    def audio_index_samples(
        folders: Annotated[
            list[str] | None,
            Field(description="Optional list of local sample pack directories to scan recursively. Omit to auto-discover FL Studio's factory Packs, user Audio/Packs, and FL Studio Browser search folders (Windows registry / macOS reg.xml)."),
        ] = None,
        max_files: Annotated[
            int,
            Field(strict=True, description="Maximum audio files to scan in one pass (default 5000, >= 1). Unchanged files are skipped incrementally by mtime/size."),
        ] = 5000,
        prune_missing: Annotated[
            bool,
            Field(description="If True (default) and using default folders, remove deleted files from the SQLite index."),
        ] = True,
        compute_clap: Annotated[
            bool,
            Field(description="If True, also compute optional local CLAP neural embeddings for natural-language semantic search when a local CLAP runtime (`onnxruntime`/`transformers`/`torch`) is available (default False; degrades cleanly to 40-D acoustic vectors)."),
        ] = False,
        background: Annotated[
            bool,
            Field(description="If True, run sample indexing asynchronously in a background job and return `{ok, background, job_id, status}` immediately; poll with `fl_job_status` / `fl_job_result` (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Scan local sample folders into an incremental SQLite acoustic & semantic index for instant sound selection.

        Extracts category (`kick`, `808`, `snare`, `clap`, `hat`, `perc`, `loop`, `vox`, `pad`,
        `synth`, `fx`), duration, root pitch/key, BPM, brightness (centroid Hz), punch (crest dB),
        sub energy ratio, a 40-D multi-scale timbral fingerprint, and optional local CLAP embeddings
        (`compute_clap=True`). WAV files index with pure stdlib; FLAC/OGG/MP3 use optional `[audio]`
        packages. Pass `background=True` for large sample libraries to avoid blocking. Pair with
        `audio_search_samples`, `audio_build_kit`, and `project_flp_build`.
        """
        from .. import paths

        if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
            raise ValueError(f"max_files must be an integer >= 1, got {max_files!r}")
        if folders is not None:
            for folder in folders:
                path_guard.guard_path(folder, mode="read", purpose="sample folder", allow_missing=True)

        def _work(check_cancelled: Callable[[], None]) -> dict[str, Any]:
            from ..sample_library import index_samples

            return _call_cancellable(
                index_samples, check_cancelled,
                folders=folders, max_files=max_files, prune_missing=prune_missing,
                compute_clap=compute_clap,
            )

        return _run_maybe_background(
            background=background,
            ctx=ctx,
            kind="sample_index",
            label="Sample library index",
            start_msg="Indexing local sample library",
            done_msg="Sample library indexing complete",
            work_fn=_work,
            conflict_paths=[str(paths.sample_index_db_path())],
        )

    @tools.read("Search Sample Library by Sound or Similarity")
    def audio_search_samples(
        query: Annotated[
            str,
            Field(description="Optional case-insensitive filename/folder/category keywords (e.g. 'trap dark', 'amen', 'rhodes')."),
        ] = "",
        category: Annotated[
            str | None,
            Field(
                description=(
                    "Optional sound category filter. Canonical categories: 'kick', '808', 'snare', 'clap', "
                    "'hat', 'perc', 'loop', 'vox', 'pad', 'bass', 'synth', 'fx'. Common aliases such as "
                    "'hihat', 'hi-hat', 'hats', 'hh', 'cymbal', 'kicks', 'snares', '808s', 'vocal', 'sfx', "
                    "'breaks', 'keys', 'lead' are normalized automatically."
                ),
            ),
        ] = None,
        key: Annotated[
            str | None,
            Field(description="Optional musical root note or key filter, enharmonic-aware (e.g. 'F#', 'Gb', 'C minor', 'A')."),
        ] = None,
        bpm: Annotated[
            float | None,
            Field(strict=True, description="Optional target tempo in BPM for loops/breaks (matches within `bpm_tolerance`, including half/double-time)."),
        ] = None,
        bpm_tolerance: Annotated[
            float,
            Field(strict=True, description="Allowed +/- BPM window around `bpm` (default 6.0)."),
        ] = 6.0,
        character: Annotated[
            Literal["dark", "bright", "punchy", "subby", "short", "long", "tonal"] | None,
            Field(description="Optional acoustic character ranking boost ('dark', 'bright', 'punchy', 'subby', 'short', 'long', or 'tonal')."),
        ] = None,
        duration_min: Annotated[
            float | None,
            Field(strict=True, description="Optional minimum sample length in seconds."),
        ] = None,
        duration_max: Annotated[
            float | None,
            Field(strict=True, description="Optional maximum sample length in seconds."),
        ] = None,
        similar_to: Annotated[
            str | None,
            Field(description="Optional path to a reference WAV/audio sample; ranks indexed samples by multi-scale acoustic cosine similarity to that sound."),
        ] = None,
        semantic_mode: Annotated[
            Literal["auto", "acoustic", "clap", "literal"],
            Field(description="Natural-language query matching mode: `'auto'` (default: CLAP if indexed, else 40-D acoustic-adjective + literal fusion), `'acoustic'` (40-D timbral descriptor query), `'clap'` (CLAP embeddings with fallback), or `'literal'` (filename/folder token substring matching only)."),
        ] = "auto",
        limit: Annotated[
            int,
            Field(strict=True, description="Maximum matching samples to return (1..200, default 20)."),
        ] = 20,
    ) -> dict[str, Any]:
        """Search the indexed local sample library by category, musical key/root note, BPM, tonal character, natural-language timbre (`semantic_mode`), or acoustic similarity to a reference sample.

        Run `audio_index_samples` once first to populate the local SQLite index. Supports
        AI Crate Digger 2.0 natural-language queries (e.g. `'dusty vintage snare'`,
        `'deep subby 808'`) via 40-D acoustic descriptors or optional CLAP embeddings. Returned
        file paths can be passed directly into `project_flp_build` (`channels[].sample_path`)
        or `audio_slice`. Runs completely offline without FL Studio open.
        """
        from ..sample_library import MAX_SEARCH_LIMIT, _normalize_category, search_samples

        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_SEARCH_LIMIT):
            raise ValueError(f"limit must be an integer between 1 and {MAX_SEARCH_LIMIT}, got {limit!r}")
        similar_to = _guard_optional_path(similar_to, mode="read", purpose="reference sample")
        norm_category = _normalize_category(category)
        return search_samples(
            query=query,
            category=norm_category,
            key=key,
            bpm=bpm,
            bpm_tolerance=bpm_tolerance,
            character=character,
            duration_min=duration_min,
            duration_max=duration_max,
            similar_to=similar_to,
            semantic_mode=semantic_mode,
            limit=limit,
        )

    @tools.write("Separate Audio into 4 Stems", destructive=True)
    def audio_separate_stems(
        path: Annotated[
            str,
            Field(description="Path to the source audio file (WAV, FLAC, OGG, MP3) to split into vocals, drums, bass, and other stems."),
        ],
        output_dir: Annotated[
            str | None,
            Field(description="Optional destination directory where `vocals.wav`, `drums.wav`, `bass.wav`, and `other.wav` will be written (overwrites existing stems in that directory). Omit to write into `<stem>_stems` beside the source file."),
        ] = None,
        backend: Annotated[
            Literal["auto", "bs_roformer", "demucs", "dsp"],
            Field(description="Separation backend: `'auto'` (BS-Roformer -> Demucs MPS/CUDA/CPU -> built-in DSP), `'bs_roformer'` (high-SDR neural separation via `audio-separator`), `'demucs'` (neural 4-stem separation), or `'dsp'` (fast built-in STFT HPSS + Mid/Side + LR4 crossover)."),
        ] = "auto",
        model: Annotated[
            str,
            Field(description="Neural model name when `backend` uses BS-Roformer or Demucs (default `'htdemucs'`; e.g. `'htdemucs_ft'`, `'mdx_extra'`, or a `.ckpt`/`.onnx` BS-Roformer checkpoint). Ignored by `'dsp'`."),
        ] = "htdemucs",
        device: Annotated[
            Literal["auto", "mps", "cuda", "cpu"],
            Field(description="Compute device for Demucs: 'auto' (prefers Apple Silicon 'mps', then 'cuda', then 'cpu'), 'mps', 'cuda', or 'cpu'."),
        ] = "auto",
        background: Annotated[
            bool,
            Field(description="If True, run stem separation asynchronously in a background job and return `{ok, background, job_id, status}` immediately; poll with `fl_job_status` / `fl_job_result` (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Split an audio file into 4 separate WAV stems (`vocals`, `drums`, `bass`, `other`) offline without FL Studio open.

        Automatically uses neural Demucs (accelerated on Apple Silicon MPS or CUDA) when installed,
        or falls back to the built-in zero-download DSP separator (`[audio]` extra: `numpy`, `scipy`,
        `soundfile`). Pass `background=True` for long neural separations. Pair with `audio_remix_to_flp`
        to build a ready-to-open `.flp` remix project from the stems, or load the output WAVs via
        `project_flp_build`.
        """
        from ..stem_separation import validate_stem_model

        guarded_src = path_guard.guard_path(path, mode="read", purpose="audio file", allow_missing=True)
        output_dir = _guard_optional_path(output_dir, mode="write", purpose="stems output directory")
        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else path_guard.guard_path(
                guarded_src.parent / f"{guarded_src.stem}_stems",
                mode="write",
                purpose="stems output directory",
                allow_missing=True,
            )
        )
        validated_model = validate_stem_model(model, backend=backend)

        def _work(check_cancelled: Callable[[], None]) -> dict[str, Any]:
            from ..stem_separation import separate_stems

            return _call_cancellable(
                separate_stems, check_cancelled,
                path, output_dir=output_dir, backend=backend, model=validated_model, device=device,
            )

        return _run_maybe_background(
            background=background,
            ctx=ctx,
            kind="stem_separation",
            label=f"Separate stems: {guarded_src.name}",
            start_msg=f"Separating stems ({backend}) for {guarded_src.name}",
            done_msg=f"Stem separation complete for {guarded_src.name}",
            work_fn=_work,
            conflict_paths=[str(target_dir)],
        )

    @tools.write("Remix Audio into Ready FLP Project", destructive=True)
    def audio_remix_to_flp(
        audio_path: Annotated[
            str,
            Field(description="Path to the source song or loop (WAV, FLAC, OGG, MP3) to stem-separate and turn into an FL Studio `.flp` remix project."),
        ],
        output_flp: Annotated[
            str,
            Field(description="Destination `.flp` path to write (must end in `.flp`; copy-on-write, never overwrites existing files unless `overwrite=True`)."),
        ],
        stems_dir: Annotated[
            str | None,
            Field(description="Optional directory for the 4 exported stem WAV files (`vocals.wav`, `drums.wav`, `bass.wav`, `other.wav`). Omit to write into `<output_flp_stem>_stems` beside `output_flp`."),
        ] = None,
        style: Annotated[
            Literal["trap", "dnb", "house", "boom_bap"],
            Field(description="Remix drum & arrangement style: 'trap' (default), 'dnb', 'house', or 'boom_bap'."),
        ] = "trap",
        target_bpm: Annotated[
            float | None,
            Field(description="Optional project tempo override in BPM; omit to use the detected tempo: the source mix's, else the drum stem's, else the style default (reported as `musical_analysis.bpm_source`: 'source_mix', 'drum_stem' or 'style_default')."),
        ] = None,
        backend: Annotated[
            Literal["auto", "bs_roformer", "demucs", "dsp"],
            Field(description="Stem separation backend: `'auto'` (BS-Roformer -> Demucs MPS/CUDA/CPU -> built-in DSP), `'bs_roformer'`, `'demucs'`, or `'dsp'`."),
        ] = "auto",
        include_bass: Annotated[
            bool,
            Field(description="If True (default), analyze the separated melodic/bass stem and include a bassline/808 pattern with slides."),
        ] = True,
        include_drums: Annotated[
            bool,
            Field(description="If True (default), include a playable drum pattern (transcribed from the separated drum stem when `use_transcribed_drums=True`, otherwise style-matched) routed to synthesized Kick/Snare/Hi-Hat Sampler channels (or FPC when `synthesize_oneshots=False`)."),
        ] = True,
        use_transcribed_drums: Annotated[
            bool,
            Field(description="If True (default), transcribe the separated drum stem's real Kick/Snare/Hi-Hat hits and groove swing instead of using a static style grid (falls back to the style grid when fewer than 2 hits are detected)."),
        ] = True,
        transcribe_bass: Annotated[
            bool,
            Field(description="If True (default), transcribe real bass MIDI notes & pitch-glide slides from the separated `bass` stem via `stem_transcription.transcribe_bass_stem` instead of generating a synthetic root-only bassline."),
        ] = True,
        transcribe_chords: Annotated[
            bool,
            Field(description="If True (default), transcribe voice-led MIDI chords and optional top-voice melody from the separated `other` stem via `stem_transcription.transcribe_harmonic_stem`."),
        ] = True,
        extract_groove: Annotated[
            bool,
            Field(description="If True (default), extract micro-timing groove offsets and swing from the separated `drums` stem and apply them to compiled MIDI patterns."),
        ] = True,
        synthesize_oneshots: Annotated[
            bool,
            Field(description="If True (default), synthesize 24-bit royalty-free WAV one-shots (key-tuned 808 plus style-matched Kick, Snare, and Hi-Hat) into `<stems_dir>/oneshots/` and bind them to playable Sampler channels so the FLP renders real audio immediately."),
        ] = True,
        patch_mine_808: Annotated[
            str | int | None,
            Field(description="Optional 808 generator patch to graft via Patch Mine instead of the synthesized 808 Sampler: accepts a generator `.fst` path, `'path.flp:channel_index'`, an indexed integer `patch_id` (from `plugin_patch_mine_search`), or an `.flp` path (auto-selecting the best 808/bass channel)."),
        ] = None,
        bars: Annotated[
            int,
            Field(description="Total arranged length in bars (2..64, default 8), split into Intro and Drop playlist sections."),
        ] = 8,
        overwrite: Annotated[
            bool,
            Field(description="If True, allow overwriting an existing `output_flp` and the stem / one-shot WAVs in the stems folder (explicit `stems_dir` or the default `<output_flp_stem>_stems`); False (default) refuses to overwrite any of them."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), run stem separation in a temporary folder and validate the compiled FLP in memory without writing `output_flp` or `stems_dir`. Pass `dry_run=False` to write files to disk."),
        ] = True,
        background: Annotated[
            bool,
            Field(description="If True, run the offline remix pipeline asynchronously in a background job and return `{ok, background, job_id, status}` immediately; poll with `fl_job_status` / `fl_job_result` (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """One-shot offline remix pipeline: separate an audio file into 4 WAV stems, detect key/BPM/chords, compose kick-locked 808 + drums, and compile a verified `.flp` project.

        Runs completely offline without FL Studio open (ideal alongside `project_render` to preview
        the finished remix). Defaults to `dry_run=True` for safe preview; pass `dry_run=False` to
        write the stems and `.flp` file to disk, or `background=True` to run asynchronously. Use
        `audio_separate_stems` when you only want the 4 stem WAVs, or `song_to_dnb_flip` to write
        MIDI notes directly into a live FL Studio session.
        """
        path_guard.guard_path(audio_path, mode="read", purpose="audio file", allow_missing=True)
        guarded_flp = path_guard.guard_path(output_flp, mode="write", purpose="output project", allow_missing=True)
        stems_dir = _guard_optional_path(stems_dir, mode="write", purpose="stems output directory")
        guarded_stems_dir = (
            Path(stems_dir)
            if stems_dir is not None
            else path_guard.guard_path(
                guarded_flp.parent / f"{guarded_flp.stem}_stems",
                mode="write",
                purpose="stems output directory",
                allow_missing=True,
            )
        )
        patch_mine_808 = _guard_patch_mine_spec(patch_mine_808)
        conflict: list[str] | None = None
        if not dry_run:
            conflict = [str(guarded_flp), str(guarded_stems_dir)]

        def _work(check_cancelled: Callable[[], None]) -> dict[str, Any]:
            from ..stem_separation import remix_audio_to_flp

            check_cancelled()
            return remix_audio_to_flp(
                audio_path,
                output_flp,
                stems_dir=stems_dir,
                style=style,
                target_bpm=target_bpm,
                backend=backend,
                include_bass=include_bass,
                include_drums=include_drums,
                use_transcribed_drums=use_transcribed_drums,
                transcribe_bass=transcribe_bass,
                transcribe_chords=transcribe_chords,
                extract_groove=extract_groove,
                synthesize_oneshots=synthesize_oneshots,
                patch_mine_808=patch_mine_808,
                bars=bars,
                overwrite=overwrite,
                dry_run=dry_run,
            )

        return _run_maybe_background(
            background=background,
            ctx=ctx,
            kind="remix_to_flp",
            label=f"Remix FLP: {Path(output_flp).name}",
            start_msg=f"Building {style} remix FLP for {Path(audio_path).name}",
            done_msg=f"Remix FLP complete: {Path(output_flp).name}",
            work_fn=_work,
            conflict_paths=conflict,
        )

    @tools.write("Synthesize Audio One-Shot", destructive=False)
    def audio_synthesize_oneshot(
        kind: Annotated[
            Literal["808", "kick", "snare", "clap", "hihat", "open_hat", "crash", "riser", "downlifter", "impact"],
            Field(description="One-shot type to render: '808' (tuned sub bass with glide), 'kick', 'snare', 'clap' (layered handclap), 'hihat' (closed), 'open_hat', 'crash' (stereo crash cymbal), 'riser' (tempo-synced build), 'downlifter' (tempo-synced drop sweep), or 'impact' (sub boom hit)."),
        ],
        output_path: Annotated[
            str,
            Field(description="Destination `.wav` file path (absolute recommended). Parent folders are created; existing files are kept unless `overwrite=True`."),
        ],
        root_note: Annotated[
            str | None,
            Field(description="Pitch as a note name ('C2', 'F2', 'F#1') or MIDI number string. Used by '808' (default C2), 'impact' (default C1), 'kick' (converted to the body pitch in Hz; default 52 Hz), 'riser' (key-locks 'pitch_up'/'sub_swell'/'noise_sweep'), and 'downlifter' (key-locks 'pitch_down'/'sub_drop'). Ignored by other kinds."),
        ] = None,
        duration_sec: Annotated[
            float | None,
            Field(description="Length in seconds. None keeps the kind's default (808 1.2 s, kick 0.35 s, snare 0.25 s, clap 0.28 s, hats auto, crash 2.2 s, impact 2.5 s). Ignored by 'riser' and 'downlifter' (use `duration_bars`)."),
        ] = None,
        punch: Annotated[
            float | None,
            Field(description="Transient punch 0..1 for '808' (default 0.7) and 'kick' (default 0.8); for 'snare' sets the snap amount (default 0.75); for 'clap' tightens the multi-tap hand spread when `spread_ms` is omitted. Ignored by other kinds."),
        ] = None,
        grit: Annotated[
            float,
            Field(description="Saturation/distortion amount 0..1 for '808' only (default 0.35)."),
        ] = 0.35,
        glide_semitones: Annotated[
            float,
            Field(description="Smooth pitch glide after the note lands, in semitones from `root_note` (positive = up, negative = down, 0 = none; default 0). '808' only."),
        ] = 0.0,
        decay_ms: Annotated[
            float,
            Field(description="Time in milliseconds for the 808 body to fall 40 dB (default 800 ms). '808' only."),
        ] = 800.0,
        bpm: Annotated[
            float,
            Field(description="Tempo in BPM used by 'riser' and 'downlifter' to size `duration_bars` (default 128)."),
        ] = 128.0,
        duration_bars: Annotated[
            float | None,
            Field(description="Length in 4/4 bars at `bpm` for 'riser' (default 4.0) and 'downlifter' (default 2.0). Ignored by other kinds."),
        ] = None,
        style: Annotated[
            str | None,
            Field(description="Flavor preset: 'kick'/'snare' accept trap, house, dnb, boom_bap (default trap); 'riser' accepts noise_sweep, pitch_up, sub_swell (default noise_sweep); 'downlifter' accepts noise_sweep, pitch_down, sub_drop (default noise_sweep). Ignored by other kinds."),
        ] = None,
        brightness: Annotated[
            float,
            Field(description="High-frequency brightness 0..1 for 'hihat', 'open_hat', 'clap', and 'crash' (default 0.7)."),
        ] = 0.7,
        spread_ms: Annotated[
            float | None,
            Field(description="Multi-tap handclap flam spread in milliseconds (2..35 ms, default 11 ms) for 'clap' only."),
        ] = None,
        sample_rate: Annotated[
            int,
            Field(description="Output sample rate in Hz (e.g. 44100 default, 48000)."),
        ] = 44100,
        overwrite: Annotated[
            bool,
            Field(description="If True, replace an existing file at `output_path`; False (default) refuses to overwrite."),
        ] = False,
    ) -> dict[str, Any]:
        """Render a royalty-free drum, bass, or transition FX one-shot (`808`, `kick`, `snare`, `clap`, `hihat`, `open_hat`, `crash`, `riser`, `downlifter`, `impact`) to a stereo WAV with offline DSP synthesis.

        Runs without FL Studio; writes only `output_path` (peak-normalized to -1 dBFS). Only the
        parameters that apply to the chosen `kind` are used; the rest are ignored. Drag the result
        into FL's Channel Rack; use `audio_search_samples` to search existing sample libraries
        instead.
        """
        from .. import audio_synth

        guarded_out = path_guard.guard_path(output_path, mode="write", purpose="output audio", allow_missing=True)
        key = kind.strip().lower()
        params: dict[str, Any] = {"sample_rate": sample_rate, "overwrite": overwrite}
        if key not in ("riser", "downlifter") and duration_sec is not None:
            params["duration_sec"] = duration_sec
        if key == "808":
            params.update(grit=grit, glide_semitones=glide_semitones, decay_ms=decay_ms)
            if root_note is not None:
                params["root_note"] = root_note
            if punch is not None:
                params["punch"] = punch
        elif key == "kick":
            if root_note is not None:
                params["pitch_hz"] = audio_synth.note_to_hz(root_note)
            if punch is not None:
                params["punch"] = punch
            if style is not None:
                params["style"] = style
        elif key == "snare":
            if punch is not None:
                params["snap"] = punch
            if style is not None:
                params["style"] = style
        elif key == "clap":
            params["brightness"] = brightness
            if spread_ms is not None:
                params["spread_ms"] = spread_ms
            elif punch is not None:
                snap_unit = audio_synth._unit("punch", punch)
                params["spread_ms"] = round(22.0 - 16.0 * snap_unit, 2)
        elif key in ("hihat", "open_hat", "crash"):
            params["brightness"] = brightness
        elif key == "riser":
            params["bpm"] = bpm
            params["duration_bars"] = 4.0 if duration_bars is None else duration_bars
            if style is not None:
                params["style"] = style
            if root_note is not None:
                params["root_note"] = root_note
        elif key == "downlifter":
            params["bpm"] = bpm
            if duration_bars is not None:
                params["duration_bars"] = duration_bars
            if style is not None:
                params["style"] = style
            if root_note is not None:
                params["root_note"] = root_note
        elif key == "impact":
            if root_note is not None:
                params["root_note"] = root_note
        return audio_synth.synthesize_one_shot(key, guarded_out, **params)

    @tools.read("Transcribe Drum Stem")
    def audio_transcribe_drums(
        audio_path: Annotated[
            str,
            Field(description="Path to a drum stem audio file (WAV/FLAC/OGG; ideally an isolated drum stem from `audio_separate_stems`). The clip is assumed to start on a downbeat."),
        ],
        bpm: Annotated[
            float | None,
            Field(description="Tempo in BPM (40..300). None estimates it from the onset envelope (70..185 BPM range)."),
        ] = None,
        bars: Annotated[
            int | None,
            Field(description="Number of bars to transcribe from the start. None uses the full clip length in bars."),
        ] = None,
        quantize_grid: Annotated[
            Literal[16, 32],
            Field(description="Note resolution: 16 (sixteenth-note grid, default — 16 steps/bar in 4/4, scales with `beats_per_bar`) or 32 (thirty-second-note grid)."),
        ] = 16,
        sensitivity: Annotated[
            float,
            Field(description="Detection sensitivity 0..1 (default 0.5); higher values lower the onset thresholds and catch quieter hits."),
        ] = 0.5,
        beats_per_bar: Annotated[
            float,
            Field(description="Beats (quarter notes) per bar for the time signature (default 4.0)."),
        ] = 4.0,
        max_notes: Annotated[
            int,
            Field(strict=True, description="Maximum transcribed drum notes returned in `notes` (clamped 1..2048, default 256; exact count remains in `total_notes` with `notes_truncated`)."),
        ] = 256,
    ) -> dict[str, Any]:
        """Transcribe a drum stem into kick (MIDI 36), snare (38), closed hat (42) and open hat (46) hits with grid-quantized step patterns.

        Offline and read-only (needs numpy; no FL Studio). Returns `notes` (capped to
        `max_notes`, with `total_notes` and `notes_truncated`) with 0-based
        `time_bars`/`duration_bars`, `micro_offset_ms` and velocity 0.25..1.0, plus
        meter-aware sixteenth-note `step_grids` per class (16 steps/bar in 4/4),
        `hit_counts`, `density_per_bar`, `bpm_candidates` and `estimated_groove_swing`
        (50 = straight). Feed the notes to `piano_roll_add_notes` or `channel_set_step_sequence`.
        """
        from .. import drum_transcribe

        cap = _validate_max_notes(max_notes)
        path_guard.guard_path(audio_path, mode="read", purpose="drum stem audio", allow_missing=True)
        res = drum_transcribe.transcribe_drum_stem(
            audio_path,
            bpm=bpm,
            bars=bars,
            quantize_grid=int(quantize_grid),
            sensitivity=sensitivity,
            beats_per_bar=beats_per_bar,
        )
        if isinstance(res, dict) and isinstance(res.get("notes"), list):
            out = dict(res)
            orig_notes = out["notes"]
            total_notes = len(orig_notes)
            truncated = total_notes > cap
            if truncated:
                out["notes"] = orig_notes[:cap]
            out["total_notes"] = total_notes
            out["notes_truncated"] = truncated
            return out
        return res

    @tools.write("Build Key-Matched Drum and 808 Kit", destructive=True)
    def audio_build_kit(
        style: Annotated[
            str,
            Field(description="Kit style blueprint name or alias: 'trap' (default), 'dark_trap', 'uk_drill', 'lofi', 'house', 'dnb', 'boom_bap', 'rnb', 'pop', or 'techno' (aliases such as 'drill', 'lo_fi', 'chillhop', 'boombap', 'jungle' are normalized)."),
        ] = "trap",
        key: Annotated[
            str | None,
            Field(description="Optional musical key to tune the 808 and check pattern (e.g. 'F#', 'Gb minor', 'Am', 'C major'). Omit to inherit from `project_path` memory or the style default."),
        ] = None,
        scale: Annotated[
            str,
            Field(description="Musical scale name used for the 808 check pattern when not encoded in `key` (default 'minor'; e.g. 'major', 'dorian', 'phrygian')."),
        ] = "minor",
        bpm: Annotated[
            float | None,
            Field(description="Optional tempo in BPM (20..400) for the kit preview and riser synthesis; omit to inherit from `project_path` or the style default."),
        ] = None,
        project_path: Annotated[
            str | None,
            Field(description="Optional path to an existing saved `.flp` project — OR a NEW (non-existent) `.flp` path, which automatically creates a brand-new starter `.flp` in 1 call — to stage the kit channels, mixer routing, and kit-check pattern into via an FLP transaction."),
        ] = None,
        output_dir: Annotated[
            str | None,
            Field(description="Optional directory to write synthesized one-shots and the audition preview WAV; omit to create a timestamped folder in `fLMCP Kits`."),
        ] = None,
        include_808: Annotated[
            bool,
            Field(description="If True (default), include a key-matched 808 slot alongside the drum slots."),
        ] = True,
        prefer_local_samples: Annotated[
            bool,
            Field(description="If True (default), search the indexed local sample library first before synthesizing missing slots."),
        ] = True,
        synthesize_missing: Annotated[
            bool,
            Field(description="If True (default), synthesize royalty-free 24-bit WAV one-shots (requires `[audio]` extra) for any slot not filled from the sample library."),
        ] = True,
        use_patch_mine: Annotated[
            bool,
            Field(description="If True (default), search the local Patch Mine index for an 808 generator preset candidate."),
        ] = True,
        include_fx_slots: Annotated[
            bool,
            Field(description="If True, also build transition `riser` and `impact` FX slots (default False)."),
        ] = False,
        graft_808_patch: Annotated[
            bool,
            Field(description="If True, graft the discovered Patch Mine 808 generator preset into `project_path` instead of using a Sampler 808 one-shot (default False)."),
        ] = False,
        preview_wav: Annotated[
            bool,
            Field(description="If True (default), mix a 1-bar audition WAV of the assembled kit and attach it as inline audio in `_media`."),
        ] = True,
        commit: Annotated[
            bool,
            Field(description="When `project_path` is given: False (default) previews and leaves the staged FLP transaction pending; True commits the edit (archiving a backup version first)."),
        ] = False,
        reopen: Annotated[
            bool,
            Field(description="When `commit=True` and `project_path` is given, True asks FL Studio to reopen the updated `.flp` (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Assemble a complete style- and key-matched drum + 808 kit from local samples, Patch Mine presets, or DSP synthesis, with an inline audition WAV preview.

        Fills core drum slots (`kick`, `snare`, `clap`, `hihat_closed`, `hihat_open`, `perc`, plus
        key-tuned `808` and optional `riser`/`impact` FX slots), mixes a short 1-bar kit preview WAV
        attached via `_media`, and returns a `live_fx_plan` of `mixer_apply_chain` calls. When
        `project_path` is provided, stages channels, mixer routing, and a kit-check pattern in a safe
        `flp_transaction` (previewed by default; pass `commit=True` to write). Passing a NEW
        (non-existent) `project_path` creates a brand-new starter `.flp` automatically in 1 call.
        """
        from .. import kit_builder

        project_path = _guard_optional_path(
            project_path, mode="write" if commit else "read", purpose="project"
        )
        if project_path is not None and not commit and not Path(project_path).exists():
            project_path = _guard_optional_path(project_path, mode="write", purpose="project")
        output_dir = _guard_optional_path(output_dir, mode="write", purpose="kit output directory")
        res = kit_builder.build_kit(
            style=style,
            key=key,
            scale=scale,
            bpm=bpm,
            project_path=project_path,
            output_dir=output_dir,
            include_808=include_808,
            prefer_local_samples=prefer_local_samples,
            synthesize_missing=synthesize_missing,
            use_patch_mine=use_patch_mine,
            include_fx_slots=include_fx_slots,
            graft_808_patch=graft_808_patch,
            preview_wav=preview_wav,
            commit=commit,
            reopen=reopen,
        )
        return _compact_kit_result(res)

    @tools.read("Extract Song Section Structure")
    def audio_extract_structure(
        audio_path: Annotated[
            str,
            Field(description="Path to a reference song audio file (WAV, FLAC, OGG, MP3) to segment into musical sections."),
        ],
        bpm: Annotated[
            float | None,
            Field(description="Optional tempo override in BPM (20..300); omit to detect tempo automatically from the audio file."),
        ] = None,
        min_section_bars: Annotated[
            int,
            Field(description="Minimum section length and structural grid resolution in bars (>= 1, default 4)."),
        ] = 4,
        max_sections: Annotated[
            int,
            Field(description="Maximum number of detected song sections (>= 1, default 16)."),
        ] = 16,
        beats_per_bar: Annotated[
            float,
            Field(description="Beats (quarter notes) per bar for meter alignment (0.25..32.0, default 4.0)."),
        ] = 4.0,
    ) -> dict[str, Any]:
        """Segment a reference audio track into labeled musical sections (`Intro`, `Verse`, `Build`, `Drop`/`Chorus`, `Breakdown`, `Outro`) with bar boundaries and an energy curve.

        Computes bar-aligned RMS loudness, spectral brightness, and spectral-flux onset density to
        identify structural novelty cuts and produce an arrangement blueprint compatible with
        `project_flp_arrange` / song arrangement workflows and the Session Console energy chart.
        Runs offline without FL Studio; requires `numpy` (from the `[audio]` extra).
        """
        from .. import song_arranger

        path_guard.guard_path(audio_path, mode="read", purpose="audio file", allow_missing=True)
        result = song_arranger.extract_audio_structure(
            audio_path,
            bpm=bpm,
            min_section_bars=min_section_bars,
            max_sections=max_sections,
            beats_per_bar=beats_per_bar,
        )
        _record_structure_energy(result)  # feeds the Session Console energy chart
        return result

    @tools.read("Match Acapella Key and BPM to Beat")
    def audio_acapella_match(
        acapella_path: Annotated[
            str,
            Field(description="Path to the vocal acapella audio file (WAV, MP3, FLAC, OGG) to analyze and align."),
        ],
        project_bpm: Annotated[
            float | None,
            Field(description="Optional current FL Studio project tempo in BPM (10..522) to compare against detected, half-time, and double-time acapella BPM candidates."),
        ] = None,
        project_key: Annotated[
            str | None,
            Field(description="Optional current beat musical key root (e.g. 'A', 'F#', 'Bb', or 'A minor') used to compute the shortest `-6..+6` semitone transpose."),
        ] = None,
        project_scale: Annotated[
            str | None,
            Field(description="Optional current beat scale ('minor', 'major', 'dorian', etc.) used for relative major/minor alignment when not included in `project_key`."),
        ] = None,
    ) -> dict[str, Any]:
        """Detect an acapella's BPM and musical key and compute exact tempo candidates, shortest semitone transposition, and ready-to-run FL Studio MCP tool calls.

        Evaluates detected, half-time, and double-time BPM candidates with stretch ratios relative
        to `project_bpm`, aligns major/minor and relative keys within `-6..+6` semitones, and returns
        recommended `transport_set_tempo` and `piano_roll_transpose` calls. Runs offline without FL
        Studio; requires the `[audio]` extra (`librosa`/`soundfile`/`numpy`).
        """
        from .. import vocal_engine

        path_guard.guard_path(acapella_path, mode="read", purpose="acapella audio", allow_missing=True)
        return vocal_engine.plan_acapella_match(
            acapella_path,
            project_bpm=project_bpm,
            project_key=project_key,
            project_scale=project_scale,
        )

    @tools.read("Musical & Rhythmic Mix Critique")
    def audio_musical_critique(
        path: Annotated[
            str,
            Field(description="Path to an audio file (WAV, FLAC, OGG) to analyze for sub phase, groove pocket, tonal clashes, and arrangement dynamics."),
        ],
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference audio file (WAV, FLAC, OGG) for comparative musical and rhythmic critique."),
        ] = None,
        bpm: Annotated[
            float | None,
            Field(description="Optional tempo override in BPM (20..400) for bar/16th-note pocket alignment; omit to estimate from audio."),
        ] = None,
        expected_key: Annotated[
            str | None,
            Field(description="Optional expected musical key (e.g. 'C major', 'F# minor', 'Am') to audit out-of-key tonal clashes against; omit to infer."),
        ] = None,
        genre: Annotated[
            str | None,
            Field(description="Optional target genre profile (e.g. 'modern_trap', 'dnb', 'house_club', 'streaming_pop') for low-end phase and mastering context."),
        ] = None,
    ) -> dict[str, Any]:
        """Critique an audio file offline for sub-bass mono phase cancellation, rhythmic groove pocket & swing, out-of-key tonal clashes, and arrangement impact.

        Runs locally without FL Studio open and returns a 0–100 musical score, sub-scores
        (`low_end_phase`, `groove_pocket`, `tonal_clarity`, `arrangement_dynamics`),
        bar/timestamped `issues`, and actionable fLMCP tool `recommendations`. Pair with
        `audio_loudness_report` for broadcast BS.1770 metering or `mixer_critique_mix` for
        live FL Studio loopback capture. Requires the `[audio]` extra (`numpy`, `scipy`, `soundfile`).
        """
        path = str(path_guard.guard_path(path, mode="read", purpose="audio file", allow_missing=True))
        reference_path = _guard_optional_path(reference_path, mode="read", purpose="reference audio")
        err = _check_loudness_deps()
        if err:
            return {"ok": False, "error": err}
        from .. import musical_critique

        musical_critique._validate_bpm(bpm)
        if expected_key is not None:
            musical_critique._parse_key(expected_key)
        if not os.path.isfile(path):
            return {"ok": False, "error": f"file not found: {path}"}
        if reference_path is not None and not os.path.isfile(reference_path):
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}

        return musical_critique.critique_audio(
            path,
            reference_path=reference_path,
            bpm=bpm,
            expected_key=expected_key,
            genre=genre,
        )

    @tools.read("Transcribe Bass Stem to MIDI")
    def audio_transcribe_bass(
        audio_path: Annotated[
            str,
            Field(description="Path to an isolated bass or 808 stem audio file (WAV, FLAC, OGG, MP3; e.g. `bass.wav` from `audio_separate_stems`)."),
        ],
        bpm: Annotated[
            float | None,
            Field(description="Optional tempo override in BPM (20..350) used to map note times into project bars; omit to estimate from audio."),
        ] = None,
        key: Annotated[
            str | None,
            Field(description="Optional musical key hint (e.g. `'C minor'`, `'F#m'`, `'G major'`) used to break half-semitone pitch rounding ties into the scale."),
        ] = None,
        include_slides: Annotated[
            bool,
            Field(description="If True (default), detect sustained pitch glides (>= 1.5 semitones) and emit native FL Studio Piano Roll `slide=True` notes."),
        ] = True,
        min_note_sec: Annotated[
            float,
            Field(description="Minimum note duration in seconds (0.02..2.0, default 0.08) to suppress short tracking blips."),
        ] = 0.08,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for meter alignment (1.0..16.0, default 4.0)."),
        ] = 4.0,
        max_notes: Annotated[
            int,
            Field(strict=True, description="Maximum transcribed bass notes returned in `notes` (clamped 1..2048, default 256; exact count remains in `total_notes`)."),
        ] = 256,
    ) -> dict[str, Any]:
        """Transcribe an isolated bass or 808 audio stem into FL-ready MIDI notes (MIDI 21..64) with automatic pitch-glide slide note detection.

        Band-limits the signal below 320 Hz, tracks fundamental pitch via YIN (28–260 Hz) with
        median smoothing and octave-jump sanity checks, segments legato transitions and RMS
        re-articulations, and emits native `slide=True` notes on sustained glides. Runs offline
        without FL Studio; requires `[audio]` (`numpy`, `scipy`). Feed returned `notes` directly
        to `piano_roll_add_notes` or `project_flp_build`.
        """
        from .. import stem_transcription

        cap = _validate_max_notes(max_notes)
        guarded = path_guard.guard_path(audio_path, mode="read", purpose="bass stem audio", allow_missing=True)
        res = stem_transcription.transcribe_bass_stem(
            guarded,
            bpm=bpm,
            key=key,
            include_slides=include_slides,
            min_note_sec=min_note_sec,
            beats_per_bar=beats_per_bar,
        )
        if isinstance(res, dict) and isinstance(res.get("notes"), list):
            out = dict(res)
            orig_notes = out["notes"]
            total_notes = len(orig_notes)
            truncated = total_notes > cap
            if truncated:
                out["notes"] = orig_notes[:cap]
            out["total_notes"] = total_notes
            out["truncated"] = truncated
            return out
        return res

    @tools.read("Transcribe Chords & Lead Melody")
    def audio_transcribe_chords(
        audio_path: Annotated[
            str,
            Field(description="Path to a harmonic audio stem (`other.wav`, keys, pads, guitar, or synth audio file: WAV/FLAC/OGG/MP3)."),
        ],
        bpm: Annotated[
            float | None,
            Field(description="Optional tempo override in BPM (20..350) used for bar/beat chord windowing; omit to estimate from audio."),
        ] = None,
        beats_per_chord: Annotated[
            float,
            Field(description="Analysis window length per chord slot in beats (0.5..32.0, default 4.0 = 1 chord per bar in 4/4)."),
        ] = 4.0,
        extract_melody: Annotated[
            bool,
            Field(description="If True (default), also extract top-voice lead melody MIDI notes (`melody_notes`) alongside `chord_notes`."),
        ] = True,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for meter alignment (1.0..16.0, default 4.0)."),
        ] = 4.0,
        max_notes: Annotated[
            int,
            Field(strict=True, description="Maximum entries returned per array (`chords`, `chord_notes`, `melody_notes`; clamped 1..2048, default 256; exact counts remain in `total_notes`)."),
        ] = 256,
    ) -> dict[str, Any]:
        """Recognize chords (`major`, `minor`, `maj7`, `min7`, `dom7`, `sus2`, `sus4`, `dim`), voice-led MIDI `chord_notes`, and optional top-voice `melody_notes` from a harmonic stem.

        Uses stereo-incoherent 12-bin chromagrams (55–2200 Hz) so wide stereo pads never phase-cancel,
        merges consecutive identical chords, applies minimal voice leading, and tracks optional top-voice
        melodies (using Basic Pitch if installed, else harmonic salience). Runs offline without FL Studio;
        requires `[audio]` (`numpy`, `scipy`). Feed `chord_notes`/`melody_notes` to `piano_roll_add_notes`.
        """
        from .. import stem_transcription

        cap = _validate_max_notes(max_notes)
        guarded = path_guard.guard_path(audio_path, mode="read", purpose="harmonic stem audio", allow_missing=True)
        res = stem_transcription.transcribe_harmonic_stem(
            guarded,
            bpm=bpm,
            beats_per_chord=beats_per_chord,
            extract_melody=extract_melody,
            beats_per_bar=beats_per_bar,
        )
        if isinstance(res, dict):
            out = dict(res)
            orig_chords = out.get("chords") if isinstance(out.get("chords"), list) else []
            orig_chord_notes = out.get("chord_notes") if isinstance(out.get("chord_notes"), list) else []
            orig_melody_notes = out.get("melody_notes") if isinstance(out.get("melody_notes"), list) else []
            total_chords = len(orig_chords)
            total_chord_notes = len(orig_chord_notes)
            total_melody_notes = len(orig_melody_notes)
            truncated = (
                total_chords > cap
                or total_chord_notes > cap
                or total_melody_notes > cap
            )
            if total_chords > cap:
                out["chords"] = orig_chords[:cap]
            if total_chord_notes > cap:
                out["chord_notes"] = orig_chord_notes[:cap]
            if total_melody_notes > cap:
                out["melody_notes"] = orig_melody_notes[:cap]
            out["total_chords"] = total_chords
            out["total_chord_notes"] = total_chord_notes
            out["total_melody_notes"] = total_melody_notes
            out["total_notes"] = total_chord_notes + total_melody_notes
            out["truncated"] = truncated
            return out
        return res

    @tools.read("Extract Micro-Timing Groove")
    def audio_extract_groove(
        audio_path: Annotated[
            str,
            Field(description="Path to a drum, breakbeat, or percussion audio file (WAV, FLAC, OGG, MP3) to extract micro-timing groove from."),
        ],
        bpm: Annotated[
            float | None,
            Field(description="Optional tempo override in BPM (20..350) for grid alignment; omit to estimate from audio."),
        ] = None,
        grid_steps: Annotated[
            Literal[8, 12, 16, 24, 32],
            Field(description="Quantization groove grid steps per bar: `8`, `12` (triplets), `16` (16th notes, default), `24`, or `32`."),
        ] = 16,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar for meter alignment (1.0..16.0, default 4.0)."),
        ] = 4.0,
    ) -> dict[str, Any]:
        """Extract per-step micro-timing offsets (`offset_ms`, `offset_fraction`), velocity profile, and swing percentage (`swing_pct`) from a drum or percussion audio file.

        Detects broadband transient onsets, refines leading edges to 1 ms, maps hits to `grid_steps`,
        and returns a `groove_template` (including `source_notes`) ready to feed directly into
        `gen_transfer_groove` / `compose_context.transfer_groove` so MIDI basslines and chords lock
        to a live breakbeat's pocket. Runs offline without FL Studio; requires `[audio]` (`numpy`, `scipy`).
        """
        from .. import stem_transcription

        guarded = path_guard.guard_path(audio_path, mode="read", purpose="drum/percussion audio", allow_missing=True)
        return stem_transcription.extract_audio_groove(
            guarded,
            bpm=bpm,
            grid_steps=int(grid_steps),
            beats_per_bar=beats_per_bar,
        )
