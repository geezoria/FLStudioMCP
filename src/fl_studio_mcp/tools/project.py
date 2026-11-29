"""Project-level: new / open / save / render / undo / metadata."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from ..bridge_client import get_client
from ._meta import ToolRegistrar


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
