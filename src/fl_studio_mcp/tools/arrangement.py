"""Arrangement management (multi-arrangement projects)."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from ..bridge_client import get_client
from ._meta import ToolRegistrar


def register(tools: ToolRegistrar) -> None:
    @tools.write("Select Playlist Section", idempotent=True)
    def arrangement_set_selection(
        start_bar: Annotated[
            float,
            Field(description="1-based inclusive start bar on the Playlist timeline (e.g. 1.0 = beginning of bar 1, 9.0 = bar 9)."),
        ],
        end_bar: Annotated[
            float,
            Field(description="1-based exclusive end bar on the Playlist timeline (must be greater than `start_bar`, e.g. 17.0 selects bars 9–16)."),
        ],
    ) -> dict[str, Any]:
        """Select a 1-based bar range `[start_bar, end_bar)` on FL Studio's Playlist timeline.

        Use to loop a specific chorus/verse for playback, `mixer_diagnose`, or
        `mixer_peak_watch`; call `arrangement_clear_selection` afterward to remove the
        timeline selection. Converts bars using the project's current time signature; raises
        if `end_bar <= start_bar`.
        """
        return get_client().call("arrangement.setSelection", start_bar=start_bar, end_bar=end_bar)

    @tools.write("Clear Playlist Selection", idempotent=True)
    def arrangement_clear_selection() -> dict[str, Any]:
        """Remove the active Playlist timeline loop selection in FL Studio.

        Use after auditioning or diagnosing a bar range set with `arrangement_set_selection`
        so playback returns to the full song. Idempotent and safe when no selection is active.
        """
        return get_client().call("arrangement.clearSelection")

    @tools.read("Current Arrangement")
    def arrangement_current() -> dict[str, Any]:
        """Read the active Playlist arrangement index and display name in FL Studio.

        Use in multi-arrangement projects to verify which arrangement is open before
        diagnosing, marking, or seeking; FL Studio's public scripting API cannot enumerate
        or switch inactive arrangements (use `project_inspect_flp` offline on a saved `.flp`
        to list all arrangements). Read-only.
        """
        return get_client().call("arrangement.current")

    @tools.read("List Arrangements")
    def arrangement_list() -> dict[str, Any]:
        """Return the current arrangement status placeholder (FL's live scripting API cannot enumerate arrangements).

        Hidden from default toolsets (`unsupported` preset only); use `arrangement_current`
        for live state or `project_inspect_flp` on a saved `.flp` file to inspect all
        arrangements offline.
        """
        return get_client().call("arrangement.list")

    @tools.write("Select Arrangement", idempotent=True)
    def arrangement_select(
        index: Annotated[
            int,
            Field(description="0-based arrangement index requested (FL's public scripting API requires switching arrangements manually in the UI)."),
        ],
    ) -> dict[str, Any]:
        """Request switching the active Playlist arrangement (unsupported by FL's public live API).

        Hidden from default toolsets (`unsupported` preset only); returns a structured
        limitation notice instructing the user to switch arrangements in FL Studio's Playlist header.
        """
        return get_client().call("arrangement.select", index=index)

    @tools.write("Jump to Timeline Marker")
    def arrangement_jump_marker(
        direction: Annotated[
            int,
            Field(description="Marker navigation direction: +1 jumps to the next timeline marker, -1 jumps to the previous marker."),
        ] = 1,
    ) -> dict[str, Any]:
        """Move FL Studio's playhead to the next (+1) or previous (-1) Playlist timeline marker.

        Use with `playlist_list_markers` (FL exposes marker names in order but not their
        bar positions); use `transport_set_position` to jump to an exact bar or second, or
        `transport_jog` for 16th-note nudges.
        """
        return get_client().call("arrangement.jumpMarker", direction=direction)

    @tools.read("Read Arrangement Playback Time")
    def arrangement_play_time() -> dict[str, Any]:
        """Read the active arrangement's current playhead time in ticks, bars, and seconds.

        Use when inspecting timeline position relative to arrangements and markers; use
        `transport_status` if you also need playing/recording state, loop mode, and BPM.
        Read-only.
        """
        return get_client().call("arrangement.playTime")
