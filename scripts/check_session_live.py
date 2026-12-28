"""Write checks for a disposable PassTwoBench.flp with the FX from docs/second-pass.md."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import tempfile


def scratch(pid):
    from fl_studio_mcp import cli, fl_windows

    user32 = fl_windows._user32()
    if not user32 or cli.fl_instance_count(fresh=True) != 1:
        raise RuntimeError("Requires one disposable Windows FL instance")
    titles = [title for _, cls, title, process in fl_windows._windows(user32)
              if cls == fl_windows.MAIN_FORM_CLASS and process == pid]
    if len(titles) != 1 or not titles[0].startswith("PassTwoBench.flp - FL Studio"):
        raise RuntimeError("Expected the supplied scratch PID with PassTwoBench.flp open")


async def check(pid):
    from mcp.client import Client
    from fl_studio_mcp import bridge_client, mix_session, sound_design
    from fl_studio_mcp.server import build_app

    scratch(pid)
    async with Client(build_app(toolsets="all")) as client:
        async def call(name, /, *, failure=False, **args):
            scratch(pid)
            result = await client.call_tool(name, args)
            data = result.structured_content or {}
            failed = bool(result.is_error or data.get("ok") is False or data.get("error"))
            if failed != failure:
                raise RuntimeError(f"{name}: {str(result.content)[:350]}")
            return data

        plan = await call("fl_setup", action="install_bridge", dry_run=True)
        assert plan["controller"]["skipped"] == "fl_running" and all(f["action"] == "keep" for f in plan["files"])
        print("PASS matching scripts, controller skipped while FL runs", flush=True)
        before = await call("mixer_track_info", track=1)
        await call("mixer_mute", track=1, mute=not before["is_muted"], failure=True)
        assert before == await call("mixer_track_info", track=1)
        mix_session.save("Scratch", track_indices=[1, 2, 3, 4])
        try:
            await call("mixer_mute", track=1, muted=not before["is_muted"])
            assert mix_session.diff("Scratch")["changes"]
        finally:
            scratch(pid)
            restored = mix_session.restore("Scratch")
            assert restored["ok"], restored
        assert before == await call("mixer_track_info", track=1)
        print("PASS unknown arguments, checkpoint, diff and verified restore", flush=True)

        bridge = bridge_client.get_client()
        loc = dict(index=1, slot=0, location="mixer")
        sound_design.save_patch_snapshot(bridge, "EQ2", **loc)
        patch = sound_design.load_patch_snapshot("EQ2")
        mapped = sound_design.map_plugin_controls(bridge, **loc)
        assert mapped["controls"] == patch["controls"] and patch["params"]
        assert mapped["from_cache"]
        sound_design.save_patch_snapshot(bridge, "EQ2-checked", mapped_only=True, expected_map=mapped, **loc)
        try:
            sound_design.save_patch_snapshot(bridge, "EQ2-wrong", mapped_only=True,
                                             expected_map={**mapped, "controls": {}}, **loc)
        except ValueError as exc:
            assert "changed after planning" in str(exc)
        else:
            raise AssertionError("A mismatched plan passed the backup guard")
        print("PASS live patch and mapping", patch["param_count"], mapped["mapped_count"], flush=True)

        patch_tool = "plugin_patch_morph"
        receipt = await call(patch_tool, action="snapshot", name="EQ2-copy", **loc)
        path = Path(receipt["path"])
        other = json.loads(path.read_text(encoding="utf-8"))
        assert other["layout_sha256"] == patch["layout_sha256"]
        args = dict(action="morph", snapshot_a="EQ2", snapshot_b="EQ2-copy", **loc)
        assert (await call(patch_tool, **args))["dry_run"]
        other["layout_sha256"] = "0" * 64
        path.write_text(json.dumps(other), encoding="utf-8")
        await call(patch_tool, dry_run=False, failure=True, **args)
        await call(patch_tool, action="restore", name="EQ2-copy", dry_run=False, failure=True, **loc)
        restore = dict(action="restore", name="EQ2", **loc)
        assert (await call(patch_tool, **restore))["dry_run"]
        assert (await call(patch_tool, dry_run=False, **restore))["applied_count"] == patch["param_count"]
        await call(patch_tool, action="snapshot", name="EQ2-after", **loc)
        assert sound_design.load_patch_snapshot("EQ2-after")["params"] == patch["params"]
        print("PASS live layout rejection, restore and parameter readback", flush=True)

        original = (await call("pattern_current"))["index"]
        index = (await call("pattern_create", name="PassTwo restore"))["index"]
        target = dict(channel=0, pattern=index)
        try:
            notes = [{"midi": 60, "duration_bars": .25, "color": 3},
                     {"midi": 64, "time_bars": .5, "duration_bars": .125}]
            result = await call("piano_roll_add_notes", notes=notes, clear_first=True, **target)
            saved = (await call("piano_roll_read", **target))["state"]["notes"]
            # FL quantizes velocity after the callback (0.8 becomes 0.796875).
            # Compare the committed score before and after the failed operation.
            assert [n["midi"] for n in result["state"]["notes"]] == [60, 64]
            assert [n["midi"] for n in saved] == [60, 64]
            await call("piano_roll_edit_notes", updates={"transpose": 2}, filter={"midi": 64}, failure=True, **target)
            await call("piano_roll_add_notes", notes=[notes[0], {"midi": 68, "duration_bars": 1e308}],
                       clear_first=True, failure=True, **target)
            actual = (await call("piano_roll_read", **target))["state"]["notes"]
            assert actual == saved, (actual, saved)
            edited = await call("piano_roll_edit_notes", updates={"transpose": 2}, filters={"midi": 64}, **target)
            assert [n["midi"] for n in edited["state"]["notes"]] == [60, 66]
            print("PASS failed replacement preserved notes, corrected filter edited one", flush=True)
        finally:
            await call("piano_roll_clear", **target)
            await call("pattern_select", index=original)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-pid", type=int, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use normal Python mode to keep all assertions")
    with tempfile.TemporaryDirectory() as folder:
        for key in ("STATE_DIR", "CHECKPOINT_DIR", "PATCH_STORE_DIR", "PLUGIN_MAP_CACHE"):
            os.environ["FLMCP_" + key] = str(Path(folder) / key)
        os.environ["FLMCP_JOURNAL_PERSIST"] = "0"
        asyncio.run(check(args.scratch_pid))
