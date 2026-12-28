"""State protection across the SDK's flat and compact dispatch paths."""
import asyncio
from unittest.mock import Mock

from mcp.client import Client

from fl_studio_mcp.server import build_app
from fl_studio_mcp.tools import mixer, piano_roll


def test_flat_tools_reject_unknown_keys_before_dispatch_and_recover(monkeypatch):
    stage = Mock(return_value={"ok": True})
    bridge = Mock()
    bridge.call.return_value = {"ok": True}
    monkeypatch.setattr(piano_roll, "stage_and_run", stage)
    monkeypatch.setattr(mixer, "get_client", lambda: bridge)

    async def run():
        async with Client(build_app(toolsets="compact,mixer")) as client:
            enabled = await client.call_tool("fl_enable_toolsets", {"enable": "piano_roll"})
            assert not enabled.is_error
            for name, args, corrected in [
                ("piano_roll_edit_notes", {"updates": {"transpose": 2}, "filter": {"midi": 60}}, "filters"),
                ("piano_roll_clear", {"pattern_index": 1, "channel_index": 0}, "pattern"),
                ("mixer_mute", {"track": 1, "mute": False}, "muted"),
                ("mixer_solo", {"track": 2, "soloed": True}, "solo"),
                ("mixer_mute", {"track": 1, "muted": True, "dry_run": True}, "muted"),
            ]:
                bad = await client.call_tool(name, args)
                assert bad.is_error and corrected in bad.content[0].text
                stage.assert_not_called()
                bridge.call.assert_not_called()
            good = await client.call_tool("piano_roll_edit_notes", {
                "channel": 1, "pattern": 3, "updates": {"transpose": 2}, "filters": {"midi": 60}})
            assert not good.is_error and stage.call_count == 1
            assert stage.call_args.args[0][0]["filters"] == {"midi": 60}
            assert stage.call_args.kwargs["pattern"] == 3

    asyncio.run(run())
