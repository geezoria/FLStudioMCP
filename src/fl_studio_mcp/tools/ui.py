"""UI helpers: focused window, show hints, open editors."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from ..bridge_client import get_client
from ._meta import ToolRegistrar


WindowName = Literal["mixer", "channel_rack", "playlist", "piano_roll", "browser",
                     "plugin", "plugin_generator", "plugin_effect"]


def register(tools: ToolRegistrar) -> None:
    @tools.read("Get Focused FL Studio Window")
    def ui_focused_window() -> dict[str, Any]:
        """Return the active window type, caption, and focus state inside FL Studio.

        Use to verify which FL window or plugin currently holds focus (for example before
        diagnosing modal dialogs or piano-roll focus); use `ui_show_window` to focus a
        specific panel or `ui_selected_channel` to check Channel Rack selection. Read-only.
        """
        return get_client().call("ui.focusedWindow")

    @tools.write("Show FL Studio Window", idempotent=True)
    def ui_show_window(
        name: Annotated[
            WindowName,
            Field(description="FL Studio window to show: 'mixer', 'channel_rack', 'playlist', 'piano_roll', 'browser', 'plugin', 'plugin_generator', or 'plugin_effect'."),
        ],
        focus: Annotated[
            bool,
            Field(description="Bring keyboard focus to the window after showing it (True by default)."),
        ] = True,
    ) -> dict[str, Any]:
        """Open and optionally focus one of FL Studio's main workspace windows.

        Use to display the Mixer, Channel Rack, Playlist, or Piano Roll; use
        `ui_open_piano_roll_for_channel` to target a specific channel's piano roll or
        `plugin_show_editor` to open a specific plugin GUI. Does not alter project audio or
        create an undo entry.
        """
        return get_client().call("ui.showWindow", name=name, focus=focus)

    @tools.write("Hide FL Studio Window", idempotent=True)
    def ui_hide_window(
        name: Annotated[
            WindowName,
            Field(description="FL Studio window to close/hide: 'mixer', 'channel_rack', 'playlist', 'piano_roll', 'browser', 'plugin', 'plugin_generator', or 'plugin_effect'."),
        ],
    ) -> dict[str, Any]:
        """Hide or close one of FL Studio's main workspace windows by name.

        Use to clear floating panels or declutter the workspace; use `plugin_show_editor`
        with `show=False` to close a specific plugin's editor window. Safe to call when the
        window is already hidden; does not modify project data.
        """
        return get_client().call("ui.hideWindow", name=name)

    @tools.write("Display FL Studio Hint")
    def ui_hint(
        message: Annotated[
            str,
            Field(description="Short status text to display in FL Studio's top-left hint bar."),
        ],
    ) -> dict[str, Any]:
        """Show a transient status message in FL Studio's top-left hint bar.

        Use to give the user live progress feedback during multi-step sessions or ask them
        to answer a prompt in FL Studio. Overwrites the hint display temporarily without
        modifying the project or undo history.
        """
        return get_client().call("ui.hint", message=message)

    @tools.write("Open Plugin or Project Picker")
    def ui_show_picker(
        mode: Annotated[
            Literal["plugin", "project"],
            Field(description="Picker panel to open: 'plugin' (instrument/effect picker) or 'project' (pattern/clip picker)."),
        ] = "plugin",
    ) -> dict[str, Any]:
        """Open FL Studio 2026's Plugin Picker or Project Picker overlay for the user.

        Use `mode='plugin'` when the user needs to load a Channel Rack instrument (FL's
        scripting API can load mixer effects via `mixer_load_effect`, but cannot load
        instruments into the Channel Rack). Returns `ok=False` on FL versions lacking the API.
        """
        return get_client().call("ui.showPicker", mode=mode)

    @tools.write("Open Channel Piano Roll", idempotent=True)
    def ui_open_piano_roll_for_channel(
        channel: Annotated[
            int,
            Field(description="0-based global Channel Rack index whose piano roll will be opened."),
        ],
        pattern: Annotated[
            int | None,
            Field(description="Optional 1-based pattern index to select before opening the piano roll; omit to keep the current pattern."),
        ] = None,
    ) -> dict[str, Any]:
        """Select a channel (and optionally a pattern) and open its Piano Roll window in FL Studio.

        Note that `piano_roll_*` tools already accept `channel` and `pattern` directly and
        open the target automatically; use this standalone tool when preparing the UI for
        manual user inspection or before calling tools that operate on the open piano roll.
        Raises a tool error if `channel` or `pattern` is out of range.
        """
        return get_client().call("ui.openPianoRoll", channel=channel, pattern=pattern)

    @tools.read("Get Selected Channel from UI")
    def ui_selected_channel() -> dict[str, Any]:
        """Return the 0-based global index and name of the channel currently focused in the UI.

        Equivalent to `channel_selected` from the UI namespace; use `channel_all` to inspect
        every channel in the Channel Rack or `channel_select` to change selection. Read-only.
        """
        return get_client().call("ui.selectedChannel")

    @tools.write("Scroll to Channel", idempotent=True)
    def ui_scroll_to_channel(
        channel: Annotated[
            int,
            Field(description="0-based global Channel Rack index to scroll into view."),
        ],
    ) -> dict[str, Any]:
        """Scroll FL Studio's Channel Rack viewport so the specified 0-based channel is visible.

        Use to bring an off-screen instrument into view without necessarily changing mixer
        focus; use `channel_select` to select the channel for editing or MIDI input. Does
        not alter audio or undo history; raises if `channel` is out of range.
        """
        return get_client().call("ui.scrollToChannel", channel=channel)

    @tools.write("Navigate FL Studio Browser")
    def ui_browser_navigate(
        direction: Annotated[
            int,
            Field(description="Step through the FL Studio Browser list: positive = next item (e.g. 1), negative = previous item (e.g. -1), 0 = read currently focused item without moving."),
        ] = 0,
        shift: Annotated[
            bool,
            Field(description="If True, expand or collapse folder nodes while navigating (default False)."),
        ] = False,
        tab: Annotated[
            int | None,
            Field(description="Optional Browser tab navigation direction integer passed to `ui.navigateBrowserTabs` before moving; omit/None to stay on the current tab."),
        ] = None,
    ) -> dict[str, Any]:
        """Move selection inside FL Studio's Browser panel and read back the focused node caption and file type.

        Pair with `ui_browser_select` to preview audio samples, expand folders, or load the focused
        preset/score item, and with `ui_show_window(name='browser')` to ensure the Browser is open.
        Returns a structured `ok=False` unsupported response on older FL versions lacking the API.
        """
        return get_client().call("ui.browserNavigate", direction=direction, shift=shift, tab=tab)

    @tools.write("Select or Preview Browser Item")
    def ui_browser_select(
        action: Annotated[
            Literal["select", "preview", "toggle"],
            Field(description="Action on the currently highlighted FL Studio Browser node: 'select' (trigger/open), 'preview' (audition audio sample), or 'toggle' (expand/collapse folder)."),
        ] = "select",
    ) -> dict[str, Any]:
        """Trigger, preview, or toggle the currently highlighted item in FL Studio's Browser panel.

        Use after positioning focus with `ui_browser_navigate`. Returns the resulting focused node
        caption and file type (or a structured unsupported response if the running FL version lacks
        the corresponding `ui.*Browser*` function).
        """
        return get_client().call("ui.browserSelect", action=action)

    @tools.write("Get or Set Global Snap Mode", idempotent=True)
    def ui_snap_mode(
        mode: Annotated[
            int | None,
            Field(description="Optional FL Studio `midi.Snap_*` integer code (-2..1023, e.g. 0 = Line, 1 = Cell, 3 = None, 4 = 1/6 step, 6 = 1/4 step, 8 = 1/2 step, 9 = Step, 10 = 1/6 beat, 12 = 1/4 beat, 14 = 1/2 beat, 15 = Beat, 16 = Bar). Omit/None to read current snap mode."),
        ] = None,
    ) -> dict[str, Any]:
        """Read or set FL Studio's global grid snap mode (`ui.getSnapMode` / `ui.setSnapMode`).

        Useful before Step Edit note entry (`transport_step_edit`) or quantized timeline edits so
        grid divisions match the intended rhythm. Returns `mode`, `previous`, and `method` when
        setting, or `mode` when reading.
        """
        return get_client().call("ui.snapMode", mode=mode)
