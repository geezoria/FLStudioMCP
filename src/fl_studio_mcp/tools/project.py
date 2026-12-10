"""Project-level: new / open / save / render / undo / metadata."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from .. import flp_transaction
from ..bridge_client import get_client
from ..protocol import RPCError
from ._meta import ToolRegistrar

# One manager per server process: pending transactions live in memory between tool calls.
_TX_MANAGER = flp_transaction.FlpTransactionManager()


def get_tx_manager() -> flp_transaction.FlpTransactionManager:
    """The process-wide FLP transaction manager used by the `project_tx_*` tools."""
    return _TX_MANAGER


# How long a reopen waits for FL's OnProjectLoad before reporting `reloaded=None`.
REOPEN_CONFIRM_SEC = 15.0


def _bridge_unavailable(exc: BaseException) -> bool:
    return isinstance(exc, RPCError) and "bridge unavailable" in str(exc).casefold()


def _fl_closed() -> bool:
    from .. import fl_render

    return fl_render.fl_instance_count() == 0


def _changed_flag_check() -> Any:
    """A `check_changed_fn` for commits/rollbacks: FL's project changed-flag, asked every time.

    The heartbeat can't decide whether FL is there: FL 2026 has no background tick, so
    the heartbeat goes stale 5 s after the last call while FL (and its unsaved work) is
    still open. The check therefore always asks the bridge. Only an unreachable bridge
    *and* no running FL process count as "nothing unsaved" (`False`). If FL is running
    but its bridge can't answer, the check raises and the commit/rollback aborts.
    """

    def check() -> Any:
        try:
            client = get_client()
        except Exception as exc:  # noqa: BLE001 - a broken bridge folder only matters while FL runs
            if _fl_closed():
                return False
            raise RuntimeError(f"FL Studio is running but its bridge can't be used: {exc}") from exc
        try:
            res = client.call("project.changedFlag")
            if isinstance(res, dict) and (res.get("ok") is not False or "changed" in res):
                return res
        except Exception as exc:  # noqa: BLE001 - classify, then fall back or re-raise
            if _bridge_unavailable(exc):
                if _fl_closed():
                    return False  # no FL process, so no in-memory work to lose
                raise
            if "unknown action" not in str(exc).casefold():
                raise
        # Older bridges lack project.changedFlag.
        meta = client.call("project.metadata")
        if not isinstance(meta, dict):
            raise ValueError("project.metadata returned no object")
        if meta.get("ok") is False:
            return meta
        return {"changed": meta.get("has_unsaved_changes")}

    return check


def _resolve_project_path(project_path: str | None) -> tuple[str | None, dict[str, Any] | None]:
    """`(path, None)` for an explicit path or the project open in FL, else `(None, error)`.

    The error is `flp_transaction.resolve_live_project_path`'s structured answer
    (`error='unsaved_project'` plus a hint), ready to return from a tool.
    """
    if project_path is not None:
        return project_path, None
    from .. import fl_windows

    title_fn = getattr(fl_windows, "fl_main_window_title", None)
    try:
        title = title_fn() if callable(title_fn) else None
    except Exception:  # noqa: BLE001 - title lookup is best effort
        title = None
    resolved = flp_transaction.resolve_live_project_path(window_title=str(title or ""))
    if not resolved.get("ok"):
        if title_fn is None:
            resolved["hint"] = "Pass `project_path` explicitly (path to the saved .flp)."
        return None, resolved
    return resolved["path"], None


def _reopen_fn(reopen: bool) -> Any:
    if not reopen:
        return None
    from .. import fl_windows

    reopen_fn = getattr(fl_windows, "reopen_project_in_fl", None)
    if reopen_fn is None:
        return None

    def reopen_and_confirm(path: str) -> Any:
        # `reloaded` is only reported True once FL's OnProjectLoad confirms the load.
        return reopen_fn(path, confirm_load_sec=REOPEN_CONFIRM_SEC)

    return reopen_and_confirm


def _add_automation_clip(
    source_path: str,
    output_path: str,
    *,
    name: str,
    points: list[dict[str, Any]],
    start_bar: float,
    track: int,
    beats_per_bar: float,
    overwrite: bool,
    dry_run: bool,
) -> dict[str, Any]:
    """Copy-on-write: append an Automation Clip channel plus its Playlist clip to a saved `.flp`."""
    import os
    import re
    import struct
    import tempfile
    from pathlib import Path

    from .. import flp_automation, flp_parser, flp_writer

    src = Path(source_path).expanduser().resolve()
    if src.suffix.lower() != ".flp" or not src.is_file():
        raise ValueError(f"Source .flp file not found: {src}")
    dst = Path(output_path).expanduser().resolve()
    if dst.suffix.lower() != ".flp":
        raise ValueError("output_path must end with .flp")
    if dst == src:
        raise ValueError("output_path must differ from source_path (copy-on-write safety)")
    if not dry_run and dst.exists() and not overwrite:
        raise FileExistsError(f"Output file already exists: {dst}. Pass overwrite=True or pick a new output_path.")
    if isinstance(track, bool) or int(track) < 1:
        raise ValueError("track must be a 1-based Playlist track number (>= 1)")
    if not points:
        raise ValueError("points must contain at least one {bar|position_beats, value} entry")

    data = src.read_bytes()
    before = flp_parser._inspect(data)
    ppq = int(before["ppq"])
    version = tuple(int(v) for v in re.findall(r"\d+", before.get("fl_version") or "")[:3])
    unicode = version >= (11, 5)
    index = max((int(c["index"]) for c in before["channels"]), default=-1) + 1
    block = flp_automation.build_automation_channel_events(
        index, name, points, beats_per_bar=beats_per_bar, unicode=unicode,
    )
    length_ticks = max(flp_automation.automation_length_ticks(points, ppq=ppq, beats_per_bar=beats_per_bar), ppq)

    events = list(flp_parser._iter_raw_events(memoryview(data)[22:]))
    insert_at = next((i for i, (k, _, _) in enumerate(events) if k in (99, 236, 204)), len(events))
    body = bytearray()
    for i, (_key, _payload, raw) in enumerate(events):
        if i == insert_at:
            body += block
        body += bytes(raw)
    if insert_at == len(events):
        body += block
    size, fmt, old_count, hdr_ppq = struct.unpack_from("<IHHH", data, 4)
    staged = (b"FLhd" + struct.pack("<IHHH", size, fmt, max(old_count, index + 1), hdr_ppq)
              + b"FLdt" + struct.pack("<I", len(body)) + bytes(body))

    placement = {"channel": index, "track": int(track), "start_bar": float(start_bar), "length_ticks": length_ticks}
    with tempfile.TemporaryDirectory(prefix="flmcp-automation-") as td:
        stage = Path(td) / "stage.flp"
        arranged = Path(td) / "arranged.flp"
        stage.write_bytes(staged)
        arranged_res = flp_writer.arrange_flp(
            stage, arranged, placements=[placement], beats_per_bar=beats_per_bar, overwrite=True, dry_run=False,
        )
        if not arranged_res.get("ok"):
            raise ValueError(arranged_res.get("error") or "Playlist clip placement failed")
        final = arranged.read_bytes()

    after = flp_parser._inspect(final)
    new_warnings = [w for w in after.get("warnings") or [] if w not in (before.get("warnings") or [])]
    built_env = [p for k, p in flp_parser._events(memoryview(block)) if k == 234]
    envelopes = [e for e in flp_automation.iter_automation_envelopes(final) if e["channel"] == index]
    clips = [c for a in after.get("arrangements") or [] for c in a.get("clips") or []
             if c.get("kind") == "channel" and c.get("channel") == index]
    checks = {
        "parses": bool(after.get("ok", True)) and not new_warnings,
        "channel_added": any(int(c["index"]) == index for c in after["channels"]),
        "envelope_round_trip": len(envelopes) == 1 and bytes(built_env[0]) == envelopes[0]["raw"],
        "clip_placed": any(int(c.get("length_ticks") or 0) == length_ticks for c in clips),
        "untouched_channels": len(after["channels"]) == len(before["channels"]) + 1,
    }
    verified = all(checks.values())
    result: dict[str, Any] = {
        "ok": verified,
        "dry_run": dry_run,
        "source_path": str(src),
        "output_path": str(dst),
        "channel_index": index,
        "name": name,
        "track": int(track),
        "start_bar": float(start_bar),
        "length_ticks": length_ticks,
        "ppq": ppq,
        "point_count": len(points),
        "verification": checks,
        "new_warnings": new_warnings,
        "bytes": len(final),
    }
    if not verified:
        result["error"] = "Round-trip verification failed; nothing was written."
        return result
    if not dry_run:
        tmp = dst.with_name(f".{dst.stem}.flmcp-tmp.flp")
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(final)
        os.replace(tmp, dst)
        result["written"] = True
    return result


def register(tools: ToolRegistrar) -> None:
    @tools.read("Inspect Saved FL Studio Project")
    def project_inspect_flp(
        path: Annotated[
            str,
            Field(description="Absolute or relative filesystem path to an existing saved `.flp` project file."),
        ],
    ) -> dict[str, Any]:
        """Parse a saved `.flp` project file offline without requiring FL Studio to be open.

        Returns PPQ, tempo, channels and sample paths, patterns, mixer track names,
        arrangements, numbered Playlist tracks, clip placements, and marker tick positions—
        filling gaps that FL's live scripting API cannot expose (such as Playlist clips and
        marker coordinates). Use `project_snapshot` instead for live unsaved FL Studio state.
        Raises a tool error if `path` does not exist or is not a valid FLP file.
        """
        from ..flp_parser import inspect_flp
        return inspect_flp(path)

    @tools.read("Audit Saved FLP Project Assets")
    def project_audit_flp(
        path: Annotated[
            str,
            Field(description="Absolute or relative path to a saved `.flp` project file to audit offline."),
        ],
        search_dirs: Annotated[
            list[str] | None,
            Field(description="Optional list of extra sample/plugin library directories to check when resolving stored paths by filename."),
        ] = None,
    ) -> dict[str, Any]:
        """Audit a saved `.flp` project offline for missing sample WAVs, missing wrapped VST paths, unrouted channels, and unused patterns.

        Expands FL Studio path macros (`%FLStudioFactoryData%`, `%FLStudioUserData%`, `%Data%`)
        and searches the project folder plus optional `search_dirs`. Useful before sharing,
        archiving, or running `project_render`. Runs locally without FL Studio open.
        """
        from ..flp_writer import audit_flp
        return audit_flp(path, search_dirs=search_dirs)

    @tools.read("Diff Two Saved FLP Projects")
    def project_diff_flp(
        path_a: Annotated[
            str,
            Field(description="Baseline saved `.flp` project file path (`before`)."),
        ],
        path_b: Annotated[
            str,
            Field(description="Comparison saved `.flp` project file path (`after`)."),
        ],
    ) -> dict[str, Any]:
        """Compare metadata, tempo, channels, sample/plugin paths, mixer track names, patterns, and Playlist arrangements between two saved `.flp` files.

        Use to review structural differences between project revisions or to verify changes
        produced by `project_flp_arrange`. Runs offline without opening FL Studio.
        """
        from ..flp_writer import diff_flp
        return diff_flp(path_a, path_b)

    @tools.write("Arrange Playlist in Saved FLP", destructive=True)
    def project_flp_arrange(
        source_path: Annotated[
            str,
            Field(description="Path to an existing saved `.flp` project file (read-only input; never overwritten in place)."),
        ],
        output_path: Annotated[
            str | None,
            Field(description="Destination `.flp` path for the patched copy (must differ from `source_path`). Omit to write `<stem>_arranged.flp` beside the source."),
        ] = None,
        placements: Annotated[
            list[dict[str, Any]] | None,
            Field(description="List of pattern clip objects: `pattern` (1-based int), `track` (1-based Playlist lane, default 1), `start_bar` (1-based float) or `position_ticks`, `length_bars` or `length_ticks`, plus optional `repeat` (1–512) and `step_bars`/`step_ticks`."),
        ] = None,
        markers: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional list of timeline markers: `name` (str), `bar` (1-based float) or `position_ticks`, plus optional time-signature `numerator` (1–32) and `denominator` (power of 2)."),
        ] = None,
        track_names: Annotated[
            dict[str, str] | None,
            Field(description="Optional mapping of 1-based Playlist track index string (e.g. `'1'`) to replacement track label."),
        ] = None,
        arrangement_index: Annotated[
            int,
            Field(description="0-based arrangement index to patch inside the `.flp` (default 0, the primary arrangement)."),
        ] = 0,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar used when converting `start_bar`/`length_bars`/`bar` into project ticks (default 4.0 for 4/4)."),
        ] = 4.0,
        replace_clips: Annotated[
            bool,
            Field(description="If True, replace existing clips in the target arrangement with `placements`; False (default) appends to existing clips."),
        ] = False,
        overwrite: Annotated[
            bool,
            Field(description="If True, allow replacing an existing `output_path` file (still refuses overwriting `source_path`). Default False."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), validate and round-trip verify the patched `.flp` in memory without writing to disk; set False to publish atomically."),
        ] = True,
    ) -> dict[str, Any]:
        """Place pattern clips, timeline markers, and Playlist track names offline in a copy of a saved `.flp` project (copy-on-write).

        Workaround for FL Studio's live scripting API inability to place Playlist clips.
        Preserves every untouched FL event (including plugin wrapper states and FL 26 extended
        events) byte-for-byte, clones existing pattern clip metadata when available, and
        re-parses the rebuilt binary before saving atomically. Always preview with `dry_run=True`
        first, then open the generated `.flp` in FL Studio.
        """
        from ..flp_writer import arrange_flp
        return arrange_flp(
            source_path,
            output_path,
            placements=placements,
            markers=markers,
            track_names=track_names,
            arrangement_index=arrangement_index,
            beats_per_bar=beats_per_bar,
            replace_clips=replace_clips,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    @tools.write("Compile or Enrich FLP Project Offline", destructive=True)
    def project_flp_build(
        output_path: Annotated[
            str,
            Field(description="Destination `.flp` file path to write (must end with `.flp` and differ from `source_path` if supplied)."),
        ],
        source_path: Annotated[
            str | None,
            Field(description="Optional existing `.flp` project to enrich copy-on-write (preserving untouched chunks verbatim). Omit to compile a brand-new standalone FL Studio 26 `.flp` from scratch."),
        ] = None,
        tempo: Annotated[
            float | None,
            Field(description="Project tempo in BPM (10–999; default 128.0 when compiling from scratch, or preserve source tempo when enriching)."),
        ] = None,
        title: Annotated[
            str | None,
            Field(description="Optional project title metadata written into the `.flp`."),
        ] = None,
        author: Annotated[
            str | None,
            Field(description="Optional project author metadata written into the `.flp`."),
        ] = None,
        genre: Annotated[
            str | None,
            Field(description="Optional project genre metadata written into the `.flp`."),
        ] = None,
        channels: Annotated[
            list[dict[str, Any]] | None,
            Field(description="List of Channel Rack channel specs to add: `name`, `kind` ('sampler'|'generator'|'audio_clip'|'automation_clip'), optional `sample_path` (local WAV path), `plugin` (e.g. '3x Osc', 'FLEX', 'Sytrus', 'FPC'), Patch Mine `patch_path` / `patch_graft` (real `.fst`/`.flp` binary state), `points` (for `automation_clip`), `mixer_track` (0..500), and `color` ('#RRGGBB' or named color)."),
        ] = None,
        patterns: Annotated[
            list[dict[str, Any]] | None,
            Field(description="List of pattern specs with real binary notes: `index` (1-based), optional `name`, and `notes` list (`channel` 0-based, `midi` 0..127, `start_bar`/`position_ticks`, `length_bars`/`length_ticks`, optional `velocity`, `pan`, `color`, `slide`, `porta`, `muted`)."),
        ] = None,
        sections: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional high-level song arrangement sections (e.g. `[{'name': 'Intro', 'bars': 8, 'patterns': [1, 2]}, {'name': 'Drop', 'bars': 16, 'patterns': [1, 2, 3]}]`) automatically expanded into stacked Playlist clips and timeline markers."),
        ] = None,
        placements: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit Playlist pattern clip placements (`pattern`, `track`, `start_bar`/`position_ticks`, `length_bars`/`length_ticks`, optional `repeat`, `step_bars`)."),
        ] = None,
        markers: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional explicit Playlist timeline markers (`name`, `bar`/`position_ticks`, optional `numerator`/`denominator`)."),
        ] = None,
        track_names: Annotated[
            dict[str, str] | None,
            Field(description="Optional mapping of 1-based Playlist lane index strings (e.g. `'1'`) to labels."),
        ] = None,
        mixer_tracks: Annotated[
            dict[str, str] | None,
            Field(description="Optional mapping of 0-based Mixer track index strings (e.g. `'1': 'Kick'`, `'2': '808'`) to track names (used when compiling a new `.flp`)."),
        ] = None,
        mixer_chains: Annotated[
            dict[str, Any] | None,
            Field(description="Optional mapping of 0-based Mixer track index strings (e.g. `'0'` for Master, `'1'` for Insert 1) to a mixer preset `.fst`/`.flp` path, a Patch Mine `extract_mixer_chain_graft` dict, or `{patch_path, source_mixer_track?, allow_newer?}` to graft full FX chains and `ev 225` plugin states."),
        ] = None,
        beats_per_bar: Annotated[
            float,
            Field(description="Quarter-note beats per bar used to convert bar coordinates into ticks (default 4.0 for 4/4)."),
        ] = 4.0,
        replace_clips: Annotated[
            bool,
            Field(description="When enriching `source_path`, set True to replace existing Playlist clips instead of appending (default False)."),
        ] = False,
        overwrite: Annotated[
            bool,
            Field(description="If True, allow replacing an existing `output_path` (still refuses overwriting `source_path`). Default False."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), compile and round-trip verify the `.flp` in memory without writing to disk; set False to write atomically."),
        ] = True,
    ) -> dict[str, Any]:
        """Compile a complete FL Studio `.flp` project from scratch or enrich an existing `.flp` copy-on-write with channels, local WAV samples, binary pattern notes, mixer routing, and multi-section Playlist arrangements.

        Breaks past FL Studio's two biggest live scripting API limits (no live instrument/sample
        loading and no live Playlist clip placement). Encodes exact 24-byte `FL_PatternNotes`
        (event 224) records, Sampler/Generator channels, and tiled song `sections` into a
        round-trip verified `.flp` binary. Use `project_flp_arrange` when only patching clips/
        markers in an existing file. Always preview with `dry_run=True` first, then open the
        generated `.flp` in FL Studio or render offline via `project_render`.
        """
        from ..flp_builder import build_flp
        return build_flp(
            output_path,
            source_path=source_path,
            tempo=tempo,
            title=title,
            author=author,
            genre=genre,
            channels=channels,
            patterns=patterns,
            sections=sections,
            placements=placements,
            markers=markers,
            track_names=track_names,
            mixer_tracks=mixer_tracks,
            mixer_chains=mixer_chains,
            beats_per_bar=beats_per_bar,
            replace_clips=replace_clips,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    @tools.read("Read Project Snapshot")
    def project_snapshot() -> dict[str, Any]:
        """Read project metadata, transport state, patterns, channel routing, and active mixer tracks in one call.

        Best first read-only call after `fl_ping` to orient on a live project without
        issuing four separate calls; use `project_metadata` for a lighter summary or
        `project_inspect_flp` to inspect Playlist clips and markers in a saved `.flp` offline.
        """
        return get_client().call("project.snapshot")

    @tools.read("Read Project Overview")
    def project_metadata() -> dict[str, Any]:
        """Read project title/author/genre (FL 2026+), tempo, PPQ, counts, selection, and transport state.

        Lighter alternative to `project_snapshot` when you only need top-level project
        counters, tempo, and time signature without listing every channel, pattern, and
        mixer track. Read-only.
        """
        return get_client().call("project.metadata")

    @tools.write("Create New Project", destructive=True)
    def project_new(
        template: Annotated[
            Optional[str],
            Field(description="Optional template name (FL's live scripting API requires using File > New in the UI)."),
        ] = None,
    ) -> dict[str, Any]:
        """Request creating a new FL Studio project (unsupported by FL's public live scripting API).

        Hidden from default toolsets (`unsupported` preset only); returns a limitation note
        instructing the user to use File > New in FL Studio.
        """
        return get_client().call("project.new", template=template)

    @tools.write("Open Project File", destructive=True)
    def project_open(
        path: Annotated[
            str,
            Field(description="Path to an `.flp` file (FL's live scripting API requires using File > Open in the UI)."),
        ],
    ) -> dict[str, Any]:
        """Request opening an existing `.flp` file (unsupported by FL's public live scripting API).

        Hidden from default toolsets (`unsupported` preset only); returns a limitation note
        instructing the user to open the project via File > Open in FL Studio.
        """
        return get_client().call("project.open", path=path)

    @tools.write("Save Current Project", destructive=True, idempotent=True)
    def project_save() -> dict[str, Any]:
        """Trigger FL Studio's Save command for the currently open project file.

        Overwrites the current `.flp` on disk (if the project is untitled, FL Studio opens
        a Save As dialog that pauses the bridge until the user responds). Use
        `project_save_as` to prompt for a new filename, or `mix_checkpoint_save` for a
        reversible in-session mixer snapshot.
        """
        return get_client().call("project.save")

    @tools.write("Save Project As", destructive=True)
    def project_save_as(
        path: Annotated[
            str,
            Field(description="Suggested destination `.flp` path; FL Studio displays its Save As dialog for the user to confirm."),
        ],
    ) -> dict[str, Any]:
        """Open FL Studio's Save As dialog so the user can save the project to a new `.flp` path.

        Use `project_save` to save in place without prompting. Because FL Studio's modal
        Save As dialog blocks bridge callbacks until dismissed, tell the user to confirm
        the filename in FL Studio before sending further tool calls.
        """
        return get_client().call("project.saveAs", path=path)

    @tools.write("Undo Project Edit", destructive=True)
    def project_undo() -> dict[str, Any]:
        """Step backward one entry on FL Studio's project undo stack.

        Use to revert a recent tempo, volume, piano-roll, or pattern edit; use
        `project_redo` to re-apply an undone step, `project_undo_history` to inspect stack
        depth, or `mix_checkpoint_restore` to roll back a multi-step mixing session cleanly.
        """
        return get_client().call("project.undo")

    @tools.write("Redo Project Edit", destructive=True)
    def project_redo() -> dict[str, Any]:
        """Step forward one entry on FL Studio's project undo stack to re-apply an undone edit.

        Pair with `project_undo` and `project_undo_history`. Has no effect when already at
        the top of the undo history.
        """
        return get_client().call("project.redo")

    @tools.read("Read Project Undo History")
    def project_undo_history() -> dict[str, Any]:
        """Read FL Studio's undo stack count, current position, and latest undo entry description.

        Use before calling `project_undo` or `project_redo` to verify what edit will be
        reverted, or after `project_save_undo` to confirm a checkpoint was recorded. Read-only.
        """
        return get_client().call("project.undoHistory")

    @tools.write("Create Undo Checkpoint")
    def project_save_undo(
        name: Annotated[
            str,
            Field(description="Descriptive label for the undo history entry shown in FL Studio (e.g. 'Before drum edits')."),
        ],
        flags: Annotated[
            int,
            Field(description="Optional FL Studio undo bitmask flags passed to `general.saveUndo` (0 = default general checkpoint)."),
        ] = 0,
    ) -> dict[str, Any]:
        """Push a named checkpoint onto FL Studio's native undo stack before a multi-step edit.

        Use before bulk channel, pattern, or automation changes so the user can undo back
        to a labeled state via `project_undo`; for mixer-specific snapshots with diffing
        and verified readback rollback, prefer `mix_checkpoint_save`.
        """
        return get_client().call("project.saveUndo", name=name, flags=flags)

    @tools.write("Render Project Audio", destructive=True)
    def project_render(
        flp_path: Annotated[
            str | None,
            Field(description="Path to the saved `.flp` project to render via FL Studio's CLI (required unless passed via legacy `path` ending in `.flp`)."),
        ] = None,
        format: Annotated[
            Literal["wav", "mp3", "flac", "ogg"],
            Field(description="Output audio file format: 'wav' (default, lossless PCM—best for `audio_loudness_report`), 'mp3', 'flac', or 'ogg'."),
        ] = "wav",
        mode: Annotated[
            Literal["song", "pattern"],
            Field(description="Render scope: 'song' (default, uses FL's saved project export context). Note: FL's CLI cannot force pattern-only mode—use FL's Export dialog for pattern-only bounces."),
        ] = "song",
        output_path: Annotated[
            str | None,
            Field(description="Optional destination audio file path; omit to write a sibling file next to `flp_path` using the chosen `format` extension."),
        ] = None,
        split_mixer_tracks: Annotated[
            bool,
            Field(description="Request separate mixer stems (unsupported by FL Studio's CLI; returns a structured error directing to FL's Export dialog if True)."),
        ] = False,
        timeout_sec: Annotated[
            float,
            Field(description="Maximum wait time in seconds for FL Studio's headless CLI render process before aborting (default 180.0)."),
        ] = 180.0,
        path: Annotated[
            str | None,
            Field(description="Legacy alias for `output_path` (or for `flp_path` if `flp_path` is omitted and `path` ends with `.flp`). Prefer explicit `flp_path` and `output_path`."),
        ] = None,
    ) -> dict[str, Any]:
        """Render a saved `.flp` project to WAV, MP3, FLAC, or OGG using FL Studio's CLI while interactive FL is closed.

        Use to bounce audio offline for `audio_loudness_report` or `audio_compare_reference`.
        Interactive FL Studio must be closed first (otherwise FL exits silently without
        writing audio—this tool detects a running FL process and reports it clearly). Forced
        pattern-only bounces and split mixer stems require FL Studio's GUI Export dialog.
        """
        from ..fl_render import render
        if path and flp_path is None and path.lower().endswith(".flp"):
            flp_path, path = path, None
        if path and output_path and path != output_path:
            raise ValueError("Specify only one output path")
        return render(flp_path, output_path or path, format, mode, split_mixer_tracks, timeout_sec)

    @tools.read("Get FL Studio Version")
    def project_version() -> dict[str, Any]:
        """Return the running FL Studio application version string and scripting API version number.

        Use to check FL 2024 vs 2025 vs 2026 compatibility (API 45+ enables pattern length/
        clear/move, float tempo, channel swing, and plugin mute); use `fl_introspect` to
        check individual FL scripting functions or `fl_bridge_info` for bridge diagnostics.
        """
        return get_client().call("project.version")

    @tools.read("Read Last Project Load Status")
    def project_load_status() -> dict[str, Any]:
        """Return the most recent `OnProjectLoad` callback event observed by the live bridge (`start`, `loaded`, `error`, status code, and timestamp).

        Use after calling `project_tx_commit(reopen=True)` or `project_version_rollback(reopen=True)`
        to verify whether FL Studio finished loading the reopened `.flp` (`state == 'loaded'`,
        `ok == True`). Returns `last_project_load: null` before any load has occurred in this FL session.
        """
        return get_client().call("project.loadStatus")

    @tools.read("Check Unsaved Project Changes")
    def project_changed_flag() -> dict[str, Any]:
        """Read FL Studio's `general.getChangedFlag()` status to see whether the open project has unsaved changes.

        Returns `changed` (bool) and raw `flag` (`0` = clean/saved, `1` = unsaved edits, `2` = changed
        but auto-saved). Check before offline `.flp` commits or rollbacks so in-memory edits in FL
        Studio are never silently overwritten. Read-only.
        """
        return get_client().call("project.changedFlag")

    @tools.write("Begin FLP Transaction", destructive=False)
    def project_tx_begin(
        project_path: Annotated[
            Optional[str],
            Field(description="Saved `.flp` to edit offline. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'` (save with Ctrl+S first)."),
        ] = None,
        label: Annotated[
            str,
            Field(description="Short human label stored with the resulting version (e.g. 'add drop markers')."),
        ] = "",
        beats_per_bar: Annotated[
            float,
            Field(description="Beats per bar used to convert bar positions in queued ops to ticks (default 4.0)."),
        ] = 4.0,
    ) -> dict[str, Any]:
        """Start an offline, versioned edit transaction on a saved `.flp` and return its `tx_id`.

        Queue edits with `project_tx_queue`, check them with `project_tx_preview`, then write them
        with `project_tx_commit`, which archives every version under a hidden `.flmcp` folder so
        `project_version_rollback` can restore it. Does not modify the file yet.
        """
        path, error = _resolve_project_path(project_path)
        if error:
            return error
        return _TX_MANAGER.begin(path, label=label, beats_per_bar=beats_per_bar)

    @tools.write("Queue FLP Transaction Op", destructive=False)
    def project_tx_queue(
        tx_id: Annotated[
            str,
            Field(description="Transaction id returned by `project_tx_begin`."),
        ],
        op: Annotated[
            Literal[
                "set_tempo",
                "set_metadata",
                "add_channels",
                "add_patterns",
                "add_placements",
                "replace_clips",
                "add_markers",
                "set_track_names",
                "graft_channel",
                "graft_mixer_chain",
                "add_automation_clip",
            ],
            Field(description="Edit to queue: set_tempo {tempo BPM 10..999}; set_metadata {title, author, genre}; add_channels {channels}; add_patterns {patterns, 1-based index}; add_placements / replace_clips {placements}; add_markers {markers}; set_track_names {track_names}; graft_channel {patch_path|patch_graft, name?, mixer_track?, color?}; graft_mixer_chain {mixer_track, patch_path|patch_graft, source_mixer_track?}; add_automation_clip {points, name?, track?, start_bar?}."),
        ],
        payload: Annotated[
            dict[str, Any],
            Field(description="Fields for `op`, using the same shapes as `project_flp_build` / `project_flp_arrange` (e.g. {'tempo': 140} or {'placements': [{'pattern': 1, 'track': 1, 'start_bar': 1, 'length_bars': 4}]})."),
        ],
    ) -> dict[str, Any]:
        """Validate and queue one edit in an open FLP transaction (nothing is written until `project_tx_commit`).

        Unknown fields are rejected with the allowed list. Bars are 1-based for placements and
        Playlist tracks are 1-based. Returns `{ok, tx_id, op, queued}` with the running op count.
        """
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object of op fields")
        return _TX_MANAGER.queue(tx_id, op, **payload)

    @tools.read("Preview FLP Transaction")
    def project_tx_preview(
        tx_id: Annotated[
            str,
            Field(description="Transaction id returned by `project_tx_begin`."),
        ],
    ) -> dict[str, Any]:
        """Compile the queued ops of an FLP transaction in a temporary folder and return a structural diff against the current file.

        Read-only: the project file and its version history are untouched. Use it before
        `project_tx_commit` to confirm added channels, patterns, clips, markers and tempo.
        """
        return _TX_MANAGER.preview(tx_id)

    @tools.write("Commit FLP Transaction", destructive=True)
    def project_tx_commit(
        tx_id: Annotated[
            str,
            Field(description="Transaction id returned by `project_tx_begin`."),
        ],
        allow_inplace_update: Annotated[
            bool,
            Field(description="If True (default), replace the `.flp` in place after archiving the previous version; False archives the new version, writes a versioned sibling copy `<stem> (fLMCP vXXXX).flp`, and leaves the original project file untouched."),
        ] = True,
        reopen: Annotated[
            bool,
            Field(description="If True, ask FL Studio to reload the committed file when that helper is available and wait up to 15 s for FL to confirm the load; otherwise the result tells you to reopen it manually."),
        ] = False,
    ) -> dict[str, Any]:
        """Write an FLP transaction's queued ops to disk as a new archived version (copy-on-write; previous versions stay restorable).

        Refuses with `error='concurrent_edit'` when a running FL Studio reports unsaved changes
        (or its changed-flag is unknown or its bridge can't answer), so FL's in-memory edits are
        never silently lost. FL keeps the old project in memory until the file is reopened.
        `reloaded` is True only when FL confirmed loading the file, None when a reload was only
        requested (`reload_requested`) and False when none happened; `reload_note` says what to do.
        """
        return _TX_MANAGER.commit(
            tx_id,
            check_changed_fn=_changed_flag_check(),
            reopen_fn=_reopen_fn(reopen),
            allow_inplace_update=allow_inplace_update,
        )

    @tools.write("Abort FLP Transaction", destructive=False)
    def project_tx_abort(
        tx_id: Annotated[
            str,
            Field(description="Open transaction id returned by `project_tx_begin` to discard."),
        ],
    ) -> dict[str, Any]:
        """Discard an uncommitted FLP transaction and release its queued ops without modifying any project or version files.

        Use when `project_tx_preview` looks wrong or when you want to cancel a pending batch cleanly
        instead of committing. Raises a tool error if `tx_id` is unknown or already closed.
        """
        return _TX_MANAGER.abort(tx_id)

    @tools.read("List Project Versions")
    def project_versions(
        project_path: Annotated[
            Optional[str],
            Field(description="Path to the saved `.flp` whose archived version history (hidden `.flmcp` folder next to it) to list. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'`."),
        ] = None,
    ) -> dict[str, Any]:
        """List archived versions of a `.flp` created by FLP transactions and rollbacks (ids like 'v0002', labels, kinds, timestamps, archive paths) plus the current head.

        Read-only. Use the ids with `project_version_diff` and `project_version_rollback`.
        """
        path, error = _resolve_project_path(project_path)
        if error:
            return error
        return _TX_MANAGER.list_versions(path)

    @tools.read("Diff Project Versions")
    def project_version_diff(
        project_path: Annotated[
            Optional[str],
            Field(description="Path to the saved `.flp` whose version history to compare. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'`."),
        ] = None,
        *,
        version_a: Annotated[
            str,
            Field(description="Baseline version: an id like 'v0002' or '2', 'head' (latest archived) or 'current' (the file on disk)."),
        ],
        version_b: Annotated[
            str,
            Field(description="Comparison version, same forms as `version_a`."),
        ],
    ) -> dict[str, Any]:
        """Structurally diff two archived versions of a `.flp` (tempo, channels, patterns, clips, markers, track names).

        Read-only; archived files are integrity-checked before diffing.
        """
        path, error = _resolve_project_path(project_path)
        if error:
            return error
        return _TX_MANAGER.diff_versions(path, version_a, version_b)

    @tools.write("Rollback Project Version", destructive=True)
    def project_version_rollback(
        project_path: Annotated[
            Optional[str],
            Field(description="Path to the saved `.flp` to restore. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'`."),
        ] = None,
        *,
        version_id: Annotated[
            str,
            Field(description="Version to restore: an id like 'v0002' or '2' from `project_versions`."),
        ],
        reopen: Annotated[
            bool,
            Field(description="If True, ask FL Studio to reload the restored file when that helper is available and wait up to 15 s for FL to confirm the load."),
        ] = False,
    ) -> dict[str, Any]:
        """Restore an archived `.flp` version over the project file; the current file is archived first, so the rollback itself can be undone.

        Refuses with `error='concurrent_edit'` when a running FL Studio reports unsaved changes or
        can't be asked. Reopen the project in FL afterwards (or pass `reopen=True`; `reloaded` is
        True only once FL confirms the load).
        """
        path, error = _resolve_project_path(project_path)
        if error:
            return error
        return _TX_MANAGER.rollback(
            path,
            version_id,
            check_changed_fn=_changed_flag_check(),
            reopen_fn=_reopen_fn(reopen),
        )

    @tools.read("Get Project Memory")
    def project_memory_get(
        flp_path: Annotated[
            Optional[str],
            Field(description="Saved `.flp` path; its memory lives next to it as `<name>.flmcp.json`. Takes precedence over `project_name`."),
        ] = None,
        project_name: Annotated[
            Optional[str],
            Field(description="Project name for unsaved projects; memory lives in the bridge folder under `project_memory/`. None with no `flp_path` uses 'untitled'."),
        ] = None,
    ) -> dict[str, Any]:
        """Read the persistent per-project memory: channel and mixer roles, producer preferences (target LUFS, ceiling), musical context (key, BPM) and recent decisions.

        Read-only; returns a fresh default memory when none exists yet. Use
        `project_memory_update` to record roles, preferences and decisions.
        """
        from .. import project_memory

        memory = project_memory.load_memory(flp_path, project_name=project_name)
        path = project_memory.memory_path(flp_path, project_name=project_name)
        return {"ok": True, "path": str(path), "exists": path.is_file(), "memory": memory}

    @tools.write("Update Project Memory", destructive=False)
    def project_memory_update(
        flp_path: Annotated[
            Optional[str],
            Field(description="Saved `.flp` path whose sidecar memory to update. Takes precedence over `project_name`."),
        ] = None,
        project_name: Annotated[
            Optional[str],
            Field(description="Project name for unsaved projects (memory stored in the bridge folder)."),
        ] = None,
        channel_roles: Annotated[
            Optional[dict[str, Any]],
            Field(description="Map of 0-based channel index (or name) to a role ('kick', 'bass', 'lead'...) or a dict {role, mixer_track, name, notes, locked}; null removes an entry. User entries are locked."),
        ] = None,
        mixer_roles: Annotated[
            Optional[dict[str, Any]],
            Field(description="Map of mixer track (0 = Master) to a role or role dict, same shape as `channel_roles`."),
        ] = None,
        preferences: Annotated[
            Optional[dict[str, Any]],
            Field(description="Producer preferences to merge: target_lufs (-30..-3), ceiling_dbtp (-6..0), favorite_plugins, favorite_patches, genre, style_notes."),
        ] = None,
        musical_context: Annotated[
            Optional[dict[str, Any]],
            Field(description="Musical context to merge: key, scale, bpm (10..522), time_signature ('4/4'), sections."),
        ] = None,
        decision: Annotated[
            Optional[dict[str, Any]],
            Field(description="Optional decision to log: {kind: 'mix'|'composition'|..., summary: str, details?: object}. The last 200 are kept."),
        ] = None,
    ) -> dict[str, Any]:
        """Merge roles, preferences, musical context and a logged decision into the persistent per-project memory and save it atomically.

        Writes only the memory sidecar file (never the `.flp`). Read it back with
        `project_memory_get`; future sessions use it to remember what each channel is.
        """
        from .. import project_memory

        memory = project_memory.load_memory(flp_path, project_name=project_name)
        if memory.get("_read_error"):
            # Saving now would replace the unreadable (but maybe intact) file with a fresh memory.
            return {
                "ok": False,
                "error": "memory_read_failed",
                "path": str(project_memory.memory_path(flp_path, project_name=project_name)),
                "detail": memory["_read_error"],
                "hint": "Project memory could not be read due to a transient I/O error; existing file was "
                        "left untouched. Retry when accessible.",
            }
        if channel_roles:
            project_memory.update_roles(memory, channel_roles, kind="channel")
        if mixer_roles:
            project_memory.update_roles(memory, mixer_roles, kind="mixer")
        if preferences:
            project_memory.set_preferences(memory, **preferences)
        if musical_context:
            project_memory.set_musical_context(memory, **musical_context)
        if decision:
            if not isinstance(decision, dict):
                raise ValueError("decision must be an object with kind and summary")
            project_memory.record_decision(
                memory, str(decision.get("kind") or ""), str(decision.get("summary") or ""),
                details=decision.get("details"),
            )
        path = project_memory.save_memory(memory, flp_path=flp_path, project_name=project_name)
        return {"ok": True, "path": str(path), "memory": memory}

    @tools.write("Add FLP Automation Clip", destructive=True)
    def project_flp_add_automation(
        source_path: Annotated[
            str,
            Field(description="Existing saved `.flp` to copy from (never modified)."),
        ],
        output_path: Annotated[
            str,
            Field(description="Destination `.flp` path; must differ from `source_path`."),
        ],
        name: Annotated[
            str,
            Field(description="Automation Clip channel name shown in the Channel Rack and Playlist (e.g. 'Filter Sweep')."),
        ],
        points: Annotated[
            list[dict[str, Any]],
            Field(description="Envelope points in time order: {value 0..1, bar (0-based bars from clip start) or position_beats, tension -1..1 optional, mode optional e.g. 'single_curve', 'hold', 'smooth'}. The last point sets the clip length."),
        ],
        start_bar: Annotated[
            float,
            Field(description="1-based Playlist bar where the clip starts (default 1.0)."),
        ] = 1.0,
        track: Annotated[
            int,
            Field(description="1-based Playlist track for the clip (default 1)."),
        ] = 1,
        beats_per_bar: Annotated[
            float,
            Field(description="Beats per bar for bar-to-tick conversion (default 4.0)."),
        ] = 4.0,
        overwrite: Annotated[
            bool,
            Field(description="If True, replace an existing `output_path`; False (default) refuses."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), build and round-trip verify in memory without writing; set False to write `output_path`."),
        ] = True,
    ) -> dict[str, Any]:
        """Add a native FL Automation Clip (channel with an `ev 234` envelope) plus its Playlist clip to a copy of a saved `.flp`, verified by re-parsing.

        Offline copy-on-write; FL Studio need not run. The new clip is not yet linked to a
        parameter: in FL, right-click the target knob > 'Link to controller' or use the clip's
        target menu. Returns `channel_index` (0-based), `length_ticks` and `verification`.
        """
        return _add_automation_clip(
            source_path,
            output_path,
            name=name,
            points=points,
            start_bar=start_bar,
            track=track,
            beats_per_bar=beats_per_bar,
            overwrite=overwrite,
            dry_run=dry_run,
        )
