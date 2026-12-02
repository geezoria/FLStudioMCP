"""Playlist: track CRUD, clip placement, markers, live mode."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from ..bridge_client import get_client
from ._meta import ToolRegistrar


def register(tools: ToolRegistrar) -> None:
    @tools.write("Select Playlist Editing Tool", idempotent=True)
    def playlist_select_tool(
        tool: Annotated[
            Literal["pencil", "brush", "delete", "paint_drum", "select", "zoom",
                    "slice", "playback", "slip", "mute", "step"],
            Field(description="Playlist toolbar tool to activate: pencil, brush, delete, paint_drum, select, zoom, slice, playback, slip, mute, or step."),
        ],
    ) -> dict[str, Any]:
        """Activate an editing tool in the FL Studio Playlist toolbar for subsequent manual editing.

        Use `arrangement_set_selection` to select a playback range or
        `playlist_mute_track` to mute a lane directly. Requires FL Studio's native
        Playlist tool selector, available from FL Studio 2025.2.4.
        """
        return get_client().call("playlist.selectTool", tool=tool)

    @tools.read("Count Playlist Tracks")
    def playlist_track_count() -> dict[str, Any]:
        """Return the total number of Playlist track lanes in the current FL Studio project.

        Use for bounds checks on 1-based Playlist track indices; use `playlist_all_tracks`
        to list named/active tracks with mute, solo, and color metadata. Read-only.
        """
        return get_client().call("playlist.trackCount")

    @tools.read("Get Playlist Track Details")
    def playlist_track_info(
        track: Annotated[
            int,
            Field(description="1-based Playlist track lane index (discover active indices via `playlist_all_tracks`)."),
        ],
    ) -> dict[str, Any]:
        """Read name, color, mute/solo state, and display height for one 1-based Playlist track.

        Use for a single Playlist lane lookup; use `playlist_all_tracks` to fetch all active
        lanes at once, or `mixer_track_info` for Mixer audio tracks. Raises a tool error if
        `track` is out of range (must be >= 1).
        """
        return get_client().call("playlist.trackInfo", track=track)

    @tools.read("List Playlist Tracks")
    def playlist_all_tracks(
        include_empty: Annotated[
            bool,
            Field(description="If False (default), omit unnamed default tracks; set True to return every Playlist track slot."),
        ] = False,
    ) -> dict[str, Any]:
        """List FL Studio Playlist track lanes with 1-based indices, names, colors, and mute/solo states.

        Omits unnamed tracks by default to keep responses compact; pass `include_empty=True`
        to inspect blank lanes. Note: FL's live scripting API cannot enumerate or edit
        Playlist clips—use `project_inspect_flp` on a saved `.flp` to read clip placements offline.
        """
        return get_client().call("playlist.allTracks", include_empty=include_empty)

    @tools.write("Rename Playlist Track", idempotent=True)
    def playlist_set_track_name(
        track: Annotated[
            int,
            Field(description="1-based Playlist track lane index to rename."),
        ],
        name: Annotated[
            str,
            Field(description="New display label for the Playlist lane (e.g. 'Drums', 'Hook Vocals')."),
        ],
    ) -> dict[str, Any]:
        """Rename a 1-based Playlist track lane in FL Studio.

        Use `channel_set_name` for Channel Rack instruments, `mixer_set_name` for Mixer
        insert tracks, or `pattern_rename` for Patterns. Raises a tool error if `track` is
        out of range (< 1).
        """
        return get_client().call("playlist.setTrackName", track=track, name=name)

    @tools.write("Set Playlist Track Color", idempotent=True)
    def playlist_set_track_color(
        track: Annotated[
            int,
            Field(description="1-based Playlist track lane index to color."),
        ],
        color: Annotated[
            str,
            Field(description="Target color as '#RRGGBB' hex (e.g. '#06D6A0') or 'rgb(r,g,b)'."),
        ],
    ) -> dict[str, Any]:
        """Set the display color of a 1-based Playlist track lane in FL Studio.

        Use `channel_set_color`, `mixer_set_color`, or `pattern_set_color` for other FL
        Studio surfaces. Raises a tool error on invalid `track` index or unparseable color.
        """
        return get_client().call("playlist.setTrackColor", track=track, color=color)

    @tools.write("Mute or Unmute Playlist Track")
    def playlist_mute_track(
        track: Annotated[
            int,
            Field(description="1-based Playlist track lane index (resolve via `playlist_all_tracks`)."),
        ],
        muted: Annotated[
            Optional[bool],
            Field(description="True to mute the lane, False to unmute, or None/omit to toggle its mute state."),
        ] = None,
    ) -> dict[str, Any]:
        """Mute, unmute, or toggle a 1-based Playlist track lane in FL Studio.

        Mutes clips placed on that Playlist lane during Song-mode playback. Use `mixer_mute`
        to mute a Mixer audio track or `channel_mute` to mute a Channel Rack instrument;
        use `playlist_solo_track` to isolate one lane. Raises if `track` is out of range.
        """
        return get_client().call("playlist.muteTrack", track=track, muted=muted)

    @tools.write("Solo or Unsolo Playlist Track")
    def playlist_solo_track(
        track: Annotated[
            int,
            Field(description="1-based Playlist track lane index (resolve via `playlist_all_tracks`)."),
        ],
        solo: Annotated[
            Optional[bool],
            Field(description="True to solo this lane, False to unsolo, or None/omit to toggle its solo state."),
        ] = None,
    ) -> dict[str, Any]:
        """Solo, unsolo, or toggle solo on a 1-based Playlist track lane in FL Studio.

        Soloing mutes all other Playlist lanes during Song-mode playback. Use `mixer_solo`
        to solo a Mixer track or `channel_solo` to solo a Channel Rack instrument. Raises a
        tool error if `track` is out of range.
        """
        return get_client().call("playlist.soloTrack", track=track, solo=solo)

    @tools.read("Check Playlist Clip Availability")
    def playlist_list_clips(
        track: Annotated[
            int | None,
            Field(description="Optional 1-based Playlist track index (FL's live scripting API cannot enumerate Playlist clips)."),
        ] = None,
    ) -> dict[str, Any]:
        """Check live Playlist clip enumeration availability (unsupported by FL's public scripting API).

        Hidden from default toolsets (`unsupported` preset only); returns a limitation note.
        Use `project_inspect_flp` on a saved `.flp` file to read every Playlist clip's
        track, position, and length offline.
        """
        return get_client().call("playlist.listClips", track=track)

    @tools.write("Place Pattern Clip")
    def playlist_place_pattern(
        track: Annotated[
            int,
            Field(description="1-based Playlist track index (unsupported by FL's public live API)."),
        ],
        pattern: Annotated[
            int,
            Field(description="1-based pattern index to place."),
        ],
        position_bars: Annotated[
            float,
            Field(description="Bar offset from the start of the Playlist timeline."),
        ],
        length_bars: Annotated[
            float | None,
            Field(description="Optional clip length in bars."),
        ] = None,
    ) -> dict[str, Any]:
        """Request placing a pattern clip on the Playlist (unsupported by FL's public live API).

        Hidden from default toolsets (`unsupported` preset only); returns a structured
        limitation notice because FL Studio's controller scripting API does not expose clip placement.
        """
        return get_client().call("playlist.placePattern",
                                 track=track, pattern=pattern,
                                 position_bars=position_bars, length_bars=length_bars)

    @tools.write("Delete Playlist Clip", destructive=True)
    def playlist_delete_clip(
        track: Annotated[
            int,
            Field(description="1-based Playlist track index (unsupported by FL's public live API)."),
        ],
        position_bars: Annotated[
            float,
            Field(description="Bar offset of the clip to delete."),
        ],
    ) -> dict[str, Any]:
        """Request deleting a Playlist clip at a bar offset (unsupported by FL's public live API).

        Hidden from default toolsets (`unsupported` preset only); returns a structured
        limitation notice because FL Studio's controller scripting API does not expose clip deletion.
        """
        return get_client().call("playlist.deleteClip", track=track, position_bars=position_bars)

    @tools.write("Refresh Playlist Display", idempotent=True)
    def playlist_refresh() -> dict[str, Any]:
        """Force FL Studio to repaint the Playlist window after bulk track or marker updates.

        Call after renaming/coloring multiple Playlist lanes if FL's UI lags visually.
        Idempotent and does not alter project audio or undo history.
        """
        return get_client().call("playlist.refresh")

    @tools.read("Check Timeline Marker Availability")
    def playlist_list_markers() -> dict[str, Any]:
        """List all Playlist timeline marker names in chronological order starting at index 0.

        FL Studio's live scripting API exposes marker names in order but not their bar
        positions—use `arrangement_jump_marker` to navigate between them live, or
        `project_inspect_flp` on a saved `.flp` to read exact marker tick positions offline.
        """
        return get_client().call("playlist.listMarkers")

    @tools.write("Add Timeline Marker")
    def playlist_add_marker(
        position_bars: Annotated[
            float,
            Field(description="0-based bar offset from the start of the Playlist timeline (4 quarter notes per bar; e.g. 0.0 = bar 1, 8.0 = bar 9)."),
        ],
        name: Annotated[
            str,
            Field(description="Display label for the new timeline marker (e.g. 'Chorus', 'Drop', 'Bridge')."),
        ] = "",
    ) -> dict[str, Any]:
        """Insert a named time marker on FL Studio's Playlist timeline at a bar offset.

        Use to label arrangement sections for navigation with `arrangement_jump_marker` and
        `playlist_list_markers`. Note: FL's public API cannot delete markers once added
        (undo with `project_undo` or remove in FL's Playlist header).
        """
        return get_client().call("playlist.addMarker", position_bars=position_bars, name=name)

    @tools.write("Delete Timeline Marker", destructive=True)
    def playlist_delete_marker(
        index: Annotated[
            int,
            Field(description="0-based timeline marker index (unsupported by FL's public live API)."),
        ],
    ) -> dict[str, Any]:
        """Request deleting a timeline marker by index (unsupported by FL's public live API).

        Hidden from default toolsets (`unsupported` preset only); returns a structured
        limitation notice because FL Studio requires removing markers manually or via `project_undo`.
        """
        return get_client().call("playlist.deleteMarker", index=index)
