"""fLMCP MCP server.

Run with:
    python -m fl_studio_mcp
or:
    flmcp
"""

from __future__ import annotations

import logging
import os
import sys

from anyio import Lock
from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from . import __version__, prompts
from .resources import project as r_project
from .tools import _toolsets
from .tools.mixer import _PREFLIGHT_BULK_PATTERN, _compile_bulk_pattern

LOG_LEVEL = os.environ.get("FL_MCP_LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)

log = logging.getLogger("fl_studio_mcp")


def build_app() -> MCPServer:
    fl_state_lock = Lock()

    async def serialize_fl_calls(ctx: ServerRequestContext, call_next: CallNext) -> HandlerResult:
        params = ctx.params or {}
        if ctx.method == "tools/call" and params.get("name") == "mixer_bulk":
            args = params.get("arguments")
            pattern = args.get("name_pattern") if isinstance(args, dict) else None
            if isinstance(pattern, str):
                try:
                    compiled = _compile_bulk_pattern(pattern)
                except ValueError as exc:
                    return CallToolResult(is_error=True, content=[TextContent(type="text", text=f"ValueError: {exc}")])
                token = _PREFLIGHT_BULK_PATTERN.set((pattern, compiled))
                try:
                    async with fl_state_lock:
                        return await call_next(ctx)
                finally:
                    _PREFLIGHT_BULK_PATTERN.reset(token)
        # MCP 2 runs sync handlers in worker threads. The piano-roll request and
        # state files, selected channel/pattern and FL window focus are shared.
        if ctx.method in {"tools/call", "resources/read"}:
            async with fl_state_lock:
                return await call_next(ctx)
        return await call_next(ctx)

    mcp = MCPServer(
        "flmcp",
        title="fLMCP — FL Studio MCP",
        description="Compose, edit, mix and inspect FL Studio projects through MCP.",
        website_url="https://github.com/geezoria/FLStudioMCP",
        version=__version__,
        instructions=(
            "Call fl_ping first to verify bridge health and piano-roll script availability. "
            "The fLMCP Bridge controller script must be enabled in FL Studio (Options > MIDI Settings, "
            "controller type 'fLMCP Bridge'). Use fl_list_toolsets to inspect enabled groups or advise "
            "smaller presets (FLMCP_TOOLSETS=lean, core, or mix) when a focused tool surface is preferred.\n\n"
            "Index conventions: Channel Rack indices are global and 0-based; Pattern numbers are 1-based; "
            "Mixer track 0 is Master and inserts start at 1; FX slots are 0-based (0..N-1 per track: 10 on FL <2026.2, dynamic up to 25 on FL 2026.2+); Playlist track "
            "lanes are 1-based. Start with project_snapshot (or channel_all, pattern_list, mixer_all_tracks) "
            "to map names to indices.\n\n"
            "Tool selection guidance: prefer real-unit setters (mixer_set_volume_db, mixer_set_eq_band "
            "with gain_db/freq_hz, plugin_set_param_value) over normalized 0..1 setters. For drums, use "
            "gen_emit_drum_pattern_step_seq for multi-channel step-sequencer kits, gen_emit_drum_pattern_notes "
            "for single-channel piano-roll drum kits (FPC), and gen_emit_dnb_groove for 2-bar 32-step DnB "
            "breakbeats. For piano-roll notes, use piano_roll_add_notes for explicit notes, gen_emit_* for "
            "theory generators, voice_to_piano_roll / voice_notes_to_piano_roll for microphone input, and "
            "audio_melody_to_piano_roll for audio files. Save reversible mixer snapshots with "
            "mix_checkpoint_save (part of the mixer group) before multi-step mixing, and use project_undo "
            "to revert individual FL edits. Read back target state after writes.\n\n"
            "Known FL Studio scripting API boundaries: live scripts cannot place/delete Playlist clips, "
            "read live marker bar coordinates, load Channel Rack instruments, or force pattern-only/stem "
            "CLI exports. Use project_inspect_flp offline on saved .flp files for clips/markers, "
            "ui_show_picker(mode='plugin') for instrument loading, and FL's Export dialog for stems."
        ),
        middleware=[serialize_fl_calls],
    )

    _toolsets.register(mcp)
    r_project.register(mcp)
    prompts.register(mcp)

    log.info("flmcp %s initialised", __version__)
    return mcp


def main() -> None:
    app = build_app()
    if sys.platform == "darwin":
        from .bridge_client import get_client

        client = get_client()
        client.prepare_wake()
        try:
            app.run()
        finally:
            client.close()
    else:
        app.run()


if __name__ == "__main__":
    main()
