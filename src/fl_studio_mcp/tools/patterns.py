"""Pattern create / rename / select / clone / delete / length / color."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from ..bridge_client import get_client
from ..protocol import RPCError
from ._meta import ToolRegistrar


def register(tools: ToolRegistrar) -> None:
    @tools.read("Count Patterns")
    def pattern_count() -> dict[str, Any]:
        """Count non-empty or named FL Studio patterns and report the highest populated index.

        Use for a lightweight count check; use `pattern_list` when you need each pattern's
        1-based index, name, color, and step length, or `pattern_current` for the active
        selection. Read-only; raises a tool error if the bridge is offline.
        """
        return get_client().call("patterns.count")

    @tools.read("Get Current Pattern")
    def pattern_current() -> dict[str, Any]:
        """Return the 1-based index and name of the currently selected FL Studio pattern.

        Use before editing steps or piano-roll notes to confirm which pattern is active;
        use `pattern_list` to see all populated patterns or `pattern_select` to switch.
        Read-only.
        """
        return get_client().call("patterns.current")

    @tools.read("List Patterns")
    def pattern_list() -> dict[str, Any]:
        """List all populated FL Studio patterns plus the active pattern with indices, names, colors, and lengths.

        Pattern indices are 1-based and lengths are reported in 16th-note steps (16 steps =
        one 4/4 bar). Use this or `project_snapshot` to resolve pattern names to indices, or
        `pattern_find_by_name` for an exact single-name lookup. Read-only.
        """
        return get_client().call("patterns.list")

    @tools.write("Select Pattern", idempotent=True)
    def pattern_select(
        index: Annotated[
            int,
            Field(description="1-based pattern number to select (1..999; check `pattern_list` for active patterns)."),
        ],
    ) -> dict[str, Any]:
        """Switch FL Studio's active pattern selection to a 1-based pattern index.

        Use before step-sequencer edits or to focus an existing pattern; use `pattern_create`
        to allocate a fresh empty pattern or `pattern_jump_to_next`/`pattern_jump_to_previous`
        for relative stepping. Raises a tool error if `index` is out of range (must be >= 1).
        """
        return get_client().call("patterns.select", index=index)

    @tools.write("Create Pattern")
    def pattern_create(
        name: Annotated[
            str,
            Field(description="Optional label for the new empty pattern; leave empty to keep FL's default 'Pattern N' name."),
        ] = "",
    ) -> dict[str, Any]:
        """Allocate and select the next empty FL Studio pattern slot, optionally naming it.

        Use to start a fresh musical part without overwriting existing patterns; use
        `pattern_clone` to duplicate an existing pattern's notes and steps instead. Returns
        the new 1-based `index` and `name`.
        """
        return get_client().call("patterns.create", name=name)

    @tools.write("Rename Pattern", idempotent=True)
    def pattern_rename(
        index: Annotated[
            int,
            Field(description="1-based pattern number to rename (e.g. 1 for Pattern 1)."),
        ],
        name: Annotated[
            str,
            Field(description="New display name for the pattern (e.g. 'Chorus Chords')."),
        ],
    ) -> dict[str, Any]:
        """Rename an existing FL Studio pattern by its 1-based index.

        Use to organize patterns cleanly in the Picker Panel; use `channel_set_name` for
        Channel Rack instruments, `mixer_set_name` for Mixer tracks, or
        `playlist_set_track_name` for Playlist lanes. Raises a tool error if `index` is invalid.
        """
        return get_client().call("patterns.rename", index=index, name=name)

    @tools.write("Set Pattern Color", idempotent=True)
    def pattern_set_color(
        index: Annotated[
            int,
            Field(description="1-based pattern number whose color will be updated."),
        ],
        color: Annotated[
            str,
            Field(description="Target color as '#RRGGBB' hex (e.g. '#3A86FF') or 'rgb(r,g,b)'."),
        ],
    ) -> dict[str, Any]:
        """Set the display color of an FL Studio pattern by its 1-based index.

        Use for visual grouping in the Pattern Picker and Playlist; use `channel_set_color`,
        `mixer_set_color`, or `playlist_set_track_color` for other surfaces. Raises a tool
        error on invalid pattern index or unparseable color string.
        """
        return get_client().call("patterns.setColor", index=index, color=color)

    @tools.write("Clone Pattern", destructive=True)
    def pattern_clone(
        index: Annotated[
            int,
            Field(description="1-based source pattern index to copy (notes and step sequencer grid)."),
        ],
        new_name: Annotated[
            str,
            Field(description="Optional display name for the cloned pattern; empty keeps FL's cloned label."),
        ] = "",
        dest_index: Annotated[
            int | None,
            Field(description="Optional 1-based destination pattern index (FL 2026.1.1+, overwrites that slot). Omit to clone into the next free pattern."),
        ] = None,
    ) -> dict[str, Any]:
        """Copy a 1-based FL Studio pattern's notes and step grid into another pattern and select the copy.

        Use to create variations (e.g. Verse B from Verse A) without altering the original;
        use `pattern_duplicate_data` to double the musical length inside the same pattern,
        or `pattern_create` for a blank pattern. Providing `dest_index` overwrites that slot
        on FL 2026.1.1+ (revert with `project_undo`); returns `{source_index, new_index, name}`.
        """
        params: dict[str, Any] = {"index": index, "new_name": new_name}
        if dest_index is not None:
            params["dest_index"] = dest_index
        return get_client().call("patterns.clone", **params)

    @tools.write("Delete Pattern", destructive=True)
    def pattern_delete(
        index: Annotated[
            int,
            Field(description="1-based pattern index whose custom name will be cleared."),
        ],
    ) -> dict[str, Any]:
        """Clear a 1-based pattern's custom name (FL's scripting API cannot remove pattern slots).

        Because FL Studio's public API cannot delete pattern objects or unlink clips, this
        resets the pattern name while leaving notes in place. Use `pattern_clear` (FL 2026+)
        to erase all notes and steps inside the pattern, or `piano_roll_clear` for one channel.
        """
        return get_client().call("patterns.delete", index=index)

    @tools.write("Set Pattern Length", idempotent=True)
    def pattern_set_length(
        index: Annotated[
            int,
            Field(description="1-based pattern index whose length will be set."),
        ],
        bars: Annotated[
            float | None,
            Field(description="Target length in bars using the project time signature. Provide exactly one of `bars`, `beats`, or `steps`."),
        ] = None,
        beats: Annotated[
            float | None,
            Field(description="Target length in beats (quarter notes in 4/4). Provide exactly one of `bars`, `beats`, or `steps`."),
        ] = None,
        steps: Annotated[
            int | None,
            Field(description="Target length in 16th-note steps (4 per beat, 16 per 4/4 bar). Provide exactly one of `bars`, `beats`, or `steps`."),
        ] = None,
    ) -> dict[str, Any]:
        """Set a 1-based pattern's loop length in bars, beats, or 16th-note steps (FL Studio 2026+).

        Supply exactly one of `bars`, `beats`, or `steps` (passing zero or multiple raises a
        tool error). Returns the resulting length in steps, beats, and bars. On FL 2024/2025
        where this API is unavailable, returns `ok=False` with a hint—extend notes or the
        step grid instead.
        """
        given = {k: v for k, v in (("bars", bars), ("beats", beats), ("steps", steps)) if v is not None}
        if len(given) != 1:
            raise ValueError("give exactly one of bars, beats or steps")
        return get_client().call("patterns.setLength", index=index, **given)

    @tools.write("Clear Pattern", destructive=True)
    def pattern_clear(
        index: Annotated[
            int,
            Field(description="1-based pattern index to wipe clean of all notes and step-sequencer hits."),
        ],
    ) -> dict[str, Any]:
        """Remove all notes and step-sequencer hits from a 1-based pattern while keeping the pattern slot (FL Studio 2026+).

        Use to empty an entire pattern across all channels; use `piano_roll_clear` or
        `channel_clear_step_sequence` to erase only one channel. Undoable via `project_undo`.
        Older FL builds return `ok=False`; builds that show a modal confirmation dialog
        return `pending_confirmation=True` until the user responds in FL Studio.
        """
        try:
            return get_client().call("patterns.clear", index=index)
        except RPCError as e:
            if "execution status unknown" not in str(e):
                raise
            return {"ok": False, "pending_confirmation": True, "index": index,
                    "hint": "FL Studio is showing a Confirm dialog for clearing the pattern. "
                            "Ask the user to answer it in FL; the bridge resumes afterwards."}

    @tools.read("Find Pattern by Name")
    def pattern_find_by_name(
        name: Annotated[
            str,
            Field(description="Exact pattern name to look up (case-insensitive, e.g. 'Drums')."),
        ],
    ) -> dict[str, Any]:
        """Find a pattern's 1-based index by exact case-insensitive name match.

        Use when you know a pattern's exact name; use `pattern_list` to browse all patterns
        or search partial names. Returns `index=None` and `name=None` when no pattern matches
        instead of raising an error.
        """
        return get_client().call("patterns.findByName", name=name)

    @tools.write("Select Next Pattern")
    def pattern_jump_to_next() -> dict[str, Any]:
        """Advance FL Studio's active selection to the next pattern index.

        Use for sequential stepping through patterns; prefer `pattern_select` whenever you
        already know the target 1-based index or `pattern_create` to allocate a new blank
        pattern. Returns the newly selected 1-based pattern index and name.
        """
        return get_client().call("patterns.jumpNext")

    @tools.write("Select Previous Pattern")
    def pattern_jump_to_previous() -> dict[str, Any]:
        """Move FL Studio's active selection backward to the previous pattern index.

        Use for sequential stepping backward; prefer `pattern_select` whenever you already
        know the target 1-based index. Clamps at pattern 1 and returns the resulting index
        and name.
        """
        return get_client().call("patterns.jumpPrev")

    @tools.write("Move Selected Patterns", destructive=True)
    def pattern_move(
        direction: Annotated[
            int,
            Field(description="Step direction in the pattern list: -1 moves up (lower index), +1 moves down (higher index)."),
        ],
    ) -> dict[str, Any]:
        """Reorder FL Studio's currently selected patterns one slot up or down in the pattern list.

        Select the target pattern with `pattern_select` first. Reordering shifts pattern
        indices in the project—call `pattern_list` afterward to refresh index mappings.
        Requires FL Studio 2026+ (returns `ok=False` on older builds).
        """
        return get_client().call("patterns.move", direction=direction)

    @tools.write("Duplicate Pattern Data", destructive=True)
    def pattern_duplicate_data(
        index: Annotated[
            int,
            Field(description="1-based pattern index whose notes and steps will be doubled in place."),
        ],
    ) -> dict[str, Any]:
        """Repeat all notes and step data inside a 1-based pattern, doubling its length in place.

        Use to turn a 2-bar pattern into a 4-bar pattern before editing the second half;
        use `pattern_clone` to copy a pattern into a separate pattern slot, or
        `piano_roll_duplicate` to duplicate notes on a single channel only. Undoable with
        `project_undo`; requires FL Studio 2026+ (`ok=False` on older builds).
        """
        return get_client().call("patterns.duplicateData", index=index)
