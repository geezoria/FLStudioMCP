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
            Field(description="List of Channel Rack channel specs to add: `name`, `kind` ('sampler'|'generator'|'audio_clip'), optional `sample_path` (local WAV path), `plugin` (e.g. '3x Osc', 'FLEX', 'Sytrus', 'FPC'), `mixer_track` (0..500), and `color` ('#RRGGBB' or named color)."),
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
