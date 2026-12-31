"""Live FL Studio project tools (`project_snapshot`, `project_metadata`,
`project_new`, `project_open`, `project_save`, `project_save_as`, `project_undo`,
`project_redo`, `project_undo_history`, `project_save_undo`, `project_render`,
`project_version`, `project_load_status`, `project_changed_flag`)."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import Context
from pydantic import Field

from ...undo_history import step_undo_history
from ._helpers import _mod, _pkg

# FL's CLI renders one project at a time: two headless FL processes racing for the
# same install (and its temp/export folders) corrupt each other's output.
_CLI_RENDER_LOCK = threading.Lock()
_RENDER_LOCK_POLL_SEC = 0.5


def _plan_background_render(
    project: Any,
    destination: Any,
    *,
    format: str,
    formats: list[str] | None,
    mode: str,
    split_mixer_tracks: bool,
    timeout_sec: float,
    wait_for_fl_close_sec: float,
    export_zip: bool,
) -> dict[str, Any]:
    """Check a background render's arguments the way `fl_render.render` will.

    Returns `{"formats": [...], "conflict_paths": [...]}` (every output file, the
    zip when asked, and the project) or the structured error `render` would give.
    Raises `ValueError` for arguments `render` would raise on.
    """
    fl_render = _mod("fl_render")

    if mode != "song" or split_mixer_tracks:
        return {
            "ok": False,
            "error": "The FL CLI has no documented pattern or split-track switch.",
            "hint": "Use FL's export dialog for pattern-only audio or separate mixer stems.",
        }
    try:
        timeout = float(timeout_sec)
        wait = float(wait_for_fl_close_sec)
    except (TypeError, ValueError):
        raise ValueError("timeout_sec and wait_for_fl_close_sec must be numbers") from None
    if (formats is None and format not in fl_render.RENDER_FORMATS) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Choose wav, mp3, flac or ogg and a positive finite timeout_sec")
    if not math.isfinite(wait) or wait < 0:
        raise ValueError("wait_for_fl_close_sec must be a finite number >= 0")
    fmts = fl_render._normalize_formats(format, formats)
    if len(fmts) > 1 or export_zip:
        base = fl_render._output_base(project, destination, fmts)
        outputs = [base.with_name(base.name + "." + f) for f in fmts]
        if export_zip:
            outputs.append(base.with_name(base.name + ".zip"))
    else:
        target = Path(destination).expanduser().resolve() if destination else project.with_suffix("." + fmts[0])
        if target.suffix.lower() != "." + fmts[0]:
            raise ValueError("output_path extension must match format")
        outputs = [target]
    return {"formats": fmts, "conflict_paths": [*(str(p) for p in outputs), str(project)]}


def register(tools: Any) -> None:
    """Register the 14 live FL Studio project & render tools."""

    @tools.read("Read Project Snapshot")
    def project_snapshot() -> dict[str, Any]:
        """Read project metadata, transport state, patterns, channel routing, and active mixer tracks in one call.

        Best first read-only call after `fl_ping` to orient on a live project without
        issuing four separate calls; use `project_metadata` for a lighter summary or
        `project_inspect_flp` to inspect Playlist clips and markers in a saved `.flp` offline.
        """
        return _pkg().get_client().call("project.snapshot")

    @tools.read("Read Project Overview")
    def project_metadata() -> dict[str, Any]:
        """Read project title/author/genre (FL 2026+), tempo, PPQ, counts, selection, and transport state.

        Lighter alternative to `project_snapshot` when you only need top-level project
        counters, tempo, and time signature without listing every channel, pattern, and
        mixer track. Read-only.
        """
        return _pkg().get_client().call("project.metadata")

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
        return _pkg().get_client().call("project.new", template=template)

    @tools.write("Open Project File", destructive=True)
    def project_open(
        path: Annotated[
            str,
            Field(description="Path to an `.flp` file (FL's live scripting API requires using File > Open in the UI)."),
        ],
    ) -> dict[str, Any]:
        """Request opening an existing `.flp` file (unsupported by FL's public live scripting API).

        Hidden from default toolsets (`unsupported` preset only); returns a limitation note
        instructing the user to open the project via File > Open in FL Studio. Use
        `project_sync_handoff(mode='reload_after_edit')` to open a saved project.
        """
        pkg = _pkg()
        pkg.path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        return pkg.get_client().call("project.open", path=path)

    @tools.write("Save Current Project", destructive=True, idempotent=True)
    def project_save() -> dict[str, Any]:
        """Trigger FL Studio's Save command for the currently open project file.

        Overwrites the current `.flp` on disk (if the project is untitled, FL Studio opens
        a Save As dialog that pauses the bridge until the user responds). Use
        `project_save_as` to prompt for a new filename, or `mix_checkpoint_save` for a
        reversible in-session mixer snapshot.
        """
        pkg = _pkg()
        res = pkg.get_client().call("project.save")
        if isinstance(res, dict) and res.get("ok") is not False:
            saved_path = res.get("path") or res.get("project_path")
            if not saved_path:
                try:
                    saved_path, _err = pkg._resolve_project_path(None)
                except Exception:  # noqa: BLE001 - best-effort sync baseline update
                    saved_path = None
            if saved_path and str(saved_path).lower().endswith(".flp"):
                pkg._safe_record_live_baseline(saved_path, source="project_save")
        return res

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
        the filename in FL Studio before sending further tool calls. `awaiting_user` means
        nothing is saved yet: the user can still pick another name or cancel.
        """
        pkg = _pkg()
        pkg.path_guard.guard_path(path, mode="write", purpose="project", allow_missing=True)
        res = pkg.get_client().call("project.saveAs", path=path)
        if isinstance(res, dict) and res.get("ok") is not False:
            saved_path = res.get("path") or res.get("project_path")
            if not saved_path:
                return {**res, "saved": False, "awaiting_user": True, "suggested_path": path}
            if str(saved_path).lower().endswith(".flp"):
                pkg._safe_record_live_baseline(saved_path, source="project_save_as")
        return res

    @tools.write("Undo Project Edit", destructive=True)
    def project_undo() -> dict[str, Any]:
        """Step backward one entry on FL Studio's project undo stack.

        Use to revert a recent tempo, volume, piano-roll, or pattern edit; use
        `project_redo` to re-apply an undone step, `project_undo_history` to inspect stack
        depth, or `mix_checkpoint_restore` to roll back a multi-step mixing session cleanly.
        `history_moved=False` means FL undid nothing: usually because nothing is left, or
        because a plugin was still opening right after a redo (then call it again).
        """
        return step_undo_history(_pkg().get_client(), "project.undo")

    @tools.write("Redo Project Edit", destructive=True)
    def project_redo() -> dict[str, Any]:
        """Step forward one entry on FL Studio's project undo stack to re-apply an undone edit.

        Pair with `project_undo` and `project_undo_history`. Has no effect when already at
        the top of the undo history (`history_moved=False`).
        """
        return step_undo_history(_pkg().get_client(), "project.redo")

    @tools.read("Read Project Undo History")
    def project_undo_history() -> dict[str, Any]:
        """Read FL Studio's undo stack count, current position, and latest undo entry description.

        Use before calling `project_undo` or `project_redo` to verify what edit will be
        reverted, or after `project_save_undo` to confirm a checkpoint was recorded. Read-only.
        """
        return _pkg().get_client().call("project.undoHistory")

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
        return _pkg().get_client().call("project.saveUndo", name=name, flags=flags)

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
        formats: Annotated[
            list[Literal["wav", "mp3", "flac", "ogg"]] | None,
            Field(description="Render several formats in one FL run (e.g. `['wav', 'mp3']`); overrides `format`. `output_path` is then a base path, a file with one of those extensions or a folder, and each output is `<base>.<fmt>`."),
        ] = None,
        export_zip: Annotated[
            bool,
            Field(description="Also export the project with its media as `<base>.zip` (FL's `/Z` export). Default False."),
        ] = False,
        analyze_loudness: Annotated[
            bool,
            Field(description="Attach an integrated-LUFS / true-peak report of the rendered file (needs the `[audio]` extra). Default False."),
        ] = False,
        wait_for_fl_close_sec: Annotated[
            float,
            Field(description="Seconds (>= 0) to wait for an open interactive FL Studio to close before rendering; 0 (default) fails at once when FL is running. Combine with `background=True` to queue a render until the user closes FL."),
        ] = 0.0,
        background: Annotated[
            bool,
            Field(description="Run as a background job and return a `job_id` at once; poll with `fl_job_status`/`fl_job_result`, cancel with `fl_job_cancel` (stops FL's render process). Default False (wait for the render)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Render a saved `.flp` project to WAV, MP3, FLAC, or OGG using FL Studio's CLI while interactive FL is closed.

        Use to bounce audio offline for `audio_loudness_report` or `audio_compare_reference`.
        Interactive FL Studio must be closed first (otherwise FL exits silently without
        writing audio—this tool detects a running FL process and reports it clearly), unless
        `wait_for_fl_close_sec` queues the render until it closes. Forced pattern-only bounces
        and split mixer stems require FL Studio's GUI Export dialog. `formats` and
        `export_zip` produce several files in one run; nothing at the destination changes
        unless every requested file was produced. `background=True` returns
        `{ok, background, job_id, status}` immediately and reports progress on the job.
        """
        pkg = _pkg()
        fl_render = _mod("fl_render")
        render_fn = fl_render.render
        if path and flp_path is None and path.lower().endswith(".flp"):
            flp_path, path = path, None
        if path and output_path and path != output_path:
            raise ValueError("Specify only one output path")
        destination = output_path if output_path is not None and output_path != "" else path
        flp_path = pkg._guard_optional_path(flp_path, mode="read", purpose="project")
        destination = pkg._guard_optional_path(destination, mode="write", purpose="render output")
        options: dict[str, Any] = {
            "formats": list(formats) if formats else None,
            "export_zip": bool(export_zip),
            "analyze_loudness": bool(analyze_loudness),
            "wait_for_fl_close_sec": float(wait_for_fl_close_sec),
        }
        render_lock = pkg._CLI_RENDER_LOCK
        if not background:
            mcp_ux = _mod("mcp_ux")

            # The forwarder lives only as long as this call: progress after the
            # response means nothing to the client.
            forwarder = mcp_ux.make_progress_forwarder(ctx)
            if not render_lock.acquire(blocking=False):
                if forwarder is not None:
                    forwarder.close()
                return {
                    "ok": False,
                    "error": "Another FL Studio CLI render is running",
                    "hint": "FL renders one project at a time. Wait for it (fl_job_list / fl_job_result) "
                            "or cancel it with fl_job_cancel, then retry.",
                }
            try:
                return render_fn(
                    flp_path, destination, format, mode, split_mixer_tracks, timeout_sec,
                    progress_cb=forwarder, **options,
                )
            finally:
                render_lock.release()
                if forwarder is not None:
                    forwarder.close()

        job_manager = _mod("job_manager")

        project = Path(flp_path).expanduser().resolve() if flp_path else None
        if project is None or project.suffix.lower() != ".flp" or not project.is_file():
            return {"ok": False, "error": "Saved .flp project not found", "hint": "Save the project and pass its flp_path."}
        # Validate everything a render would reject before queueing, so a bad call
        # fails now instead of as a job, and the job locks every file it writes.
        planned = pkg._plan_background_render(
            project, destination, format=format, formats=options["formats"], mode=mode,
            split_mixer_tracks=split_mixer_tracks, timeout_sec=timeout_sec,
            wait_for_fl_close_sec=options["wait_for_fl_close_sec"], export_zip=options["export_zip"],
        )
        if planned.get("ok") is False:
            return planned

        def work(job_ctx: Any) -> dict[str, Any]:
            cancel_event = threading.Event()
            unregister = job_ctx.register_cancel_hook(cancel_event.set)
            try:
                waiting_reported = False
                while not render_lock.acquire(timeout=pkg._RENDER_LOCK_POLL_SEC):
                    job_ctx.check_cancelled()  # a queued render gives up its place at once
                    if not waiting_reported:
                        job_ctx.report_progress(0.0, "waiting for another FL render to finish")
                        waiting_reported = True
                try:
                    job_ctx.check_cancelled()
                    return render_fn(
                        str(project), destination, format, mode, split_mixer_tracks, timeout_sec,
                        cancel_event=cancel_event, progress_cb=job_ctx.report_progress, **options,
                    )
                finally:
                    render_lock.release()
            finally:
                unregister()

        kinds = ", ".join(planned["formats"])
        # No progress_callback: the call returns at once, so client progress would
        # outlive it. Progress stays on the job (fl_job_status).
        snapshot = job_manager.get_job_manager().submit(
            "render", work,
            label=f"Render {project.name} ({kinds})",
            conflict_paths=planned["conflict_paths"],
            progress_callback=None,
        )
        return {
            "ok": True,
            "background": True,
            "job_id": snapshot.get("job_id"),
            "status": snapshot.get("status"),
            "flp_path": str(project),
            "hint": "Poll fl_job_status / fl_job_result with this job_id; cancel with fl_job_cancel.",
        }

    @tools.read("Get FL Studio Version")
    def project_version() -> dict[str, Any]:
        """Return the running FL Studio application version string and scripting API version number.

        Use to check FL 2024 vs 2025 vs 2026 compatibility (API 45+ enables pattern length/
        clear/move, float tempo, channel swing, and plugin mute); use `fl_introspect` to
        check individual FL scripting functions or `fl_bridge_info` for bridge diagnostics.
        """
        return _pkg().get_client().call("project.version")

    @tools.read("Read Last Project Load Status")
    def project_load_status() -> dict[str, Any]:
        """Return the most recent `OnProjectLoad` callback event observed by the live bridge (`start`, `loaded`, `error`, status code, and timestamp).

        Use after calling `project_tx_commit(reopen=True)` or `project_version_rollback(reopen=True)`
        to verify whether FL Studio finished loading the reopened `.flp` (`state == 'loaded'`,
        `ok == True`). Returns `last_project_load: null` before any load has occurred in this FL session.
        """
        return _pkg().get_client().call("project.loadStatus")

    @tools.read("Check Unsaved Project Changes")
    def project_changed_flag() -> dict[str, Any]:
        """Read FL Studio's `general.getChangedFlag()` status to see whether the open project has unsaved changes.

        Returns `changed` (bool) and raw `flag` (`0` = clean/saved, `1` = unsaved edits, `2` = changed
        but auto-saved). Check before offline `.flp` commits or rollbacks so in-memory edits in FL
        Studio are never silently overwritten. Read-only.
        """
        return _pkg().get_client().call("project.changedFlag")
