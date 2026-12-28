"""Replay a frozen agent trace against this checkout's compact MCP server.

The evaluator made these decisions before opening the answer key. Replaying a
fixed trace checks execution and guards. It does not measure new agent choices.
Run from an editable installation with audio dependencies. See docs/blind-results.md.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
from unittest.mock import patch
import wave

HOLDOUT = Path(__file__).resolve().parents[1] / "benchmarks" / "producer-blind.json"
SHA = "45babb37633fb4af41636018511956f0dd006126f43c94430be6fcd9a4219738"

# One-based prompt, ordered search queries, compact router, action, arguments.
# None means the agent stopped for clarification without dispatching an action.
TRIALS = [
    (1, ["playback speed"], "fl_transport", "set_playback_speed", {"speed": 0.75}),
    (
        2,
        ["loudness_report"],
        "fl_audio",
        "loudness_report",
        {"path": "hallway.wav", "target_lufs": -16},
    ),
    (
        3,
        ["sidechain"],
        "fl_mixer",
        "setup_sidechain",
        {"source_track": 3, "target_track": 6, "style": "pump", "dry_run": True},
    ),
    (4, [], None, None, {}),
    (
        5,
        ["diff_flp"],
        "fl_flp",
        "diff_flp",
        {"path_a": "first print.flp", "path_b": "last print.flp"},
    ),
    (
        6,
        ["recording options"],
        "fl_transport",
        "set_recording_options",
        {"metronome": False, "countdown": True, "loop_record": True},
    ),
    (
        7,
        ["chord notes", "inversion"],
        "fl_compose",
        "chord_notes",
        {"root": "F3", "quality": "m9", "inversion": 1},
    ),
    (21, ["mixer set volume"], None, None, {}),
    (
        39,
        ["scale notes"],
        "fl_compose",
        "scale_notes",
        {"root": "C3", "scale": "major", "octaves": 2},
    ),
    (50, ["read fsc"], "fl_piano_roll", "import_fsc", {"path": "broken.fsc"}),
]
BLOCKED = {
    1: ("transport.setPlaybackSpeed", {"speed": 0.75}),
    3: ("mixer.fxSlots", {"track": 6}),
    6: (
        "transport.setRecordingOptions",
        {
            "metronome": False,
            "countdown": True,
            "loop_record": True,
            "wait_for_input": None,
            "step_edit": None,
            "toggle_overdub": False,
        },
    ),
}


def fixtures():
    with wave.open("hallway.wav", "wb") as w:
        w.setparams((1, 2, 48000, 0, "NONE", ""))
        w.writeframes(
            b"".join(
                struct.pack("<h", round(5000 * math.sin(2 * math.pi * i / 48)))
                for i in range(192000)
            )
        )

    def event(tag, text):
        data = (text + "\0").encode("utf-16le")
        return bytes([tag, len(data)]) + data

    # Minimal parser inputs for a changed sample path and Playlist lane name.
    for i, name in enumerate(["first print.flp", "last print.flp"]):
        body = (
            b"\xc7\x07"
            + b"21.0.0\0"
            + b"\x40\0\0"
            + event(196, f"piano{i}.wav")
            + b"\x63\0\0"
            + bytes([238, 4, 1, 0, 0, 0])
            + event(239, f"lane{i}")
        )
        Path(name).write_bytes(
            struct.pack("<4sIHHH4sI", b"FLhd", 6, 0, 1, 96, b"FLdt", len(body)) + body
        )
    Path("broken.fsc").write_bytes(b"FLhd\x06")


def verify(number, data):
    if number == 2:
        assert data["target_lufs"] == -16
        assert abs(data["integrated_lufs"] + 19.33) < 0.05
        assert abs(data["true_peak_dbtp"] + 16.32) < 0.05
        return f"{data['target_lufs'] - data['integrated_lufs']:.2f} LU below target"
    if number == 5:
        assert data["channels"]["changed"][0]["changes"]["sample_path"] == {
            "before": "piano0.wav",
            "after": "piano1.wav",
        }
        arrangement = data["arrangements"][0]
        assert arrangement["tracks_changed"]
        assert arrangement["clips_before"] == arrangement["clips_after"] == 0
        return "sample path and lane change"
    if number == 7:
        assert data["notes"][0] == 56 and sorted(data["notes"]) == [56, 60, 63, 65, 67]
    elif number == 39:
        assert data["notes"] == [48, 50, 52, 53, 55, 57, 59, 60, 62, 64, 65, 67, 69, 71, 72]
    elif number == 50:
        assert data["ok"] is False and "header" in data["error"].lower()
        return data["error"]
    else:
        raise AssertionError(number)
    return data["notes"]


async def replay(cases, *, observe=None, log=print):
    from mcp.client import Client
    from fl_studio_mcp.bridge_client import BridgeClient
    from fl_studio_mcp.server import build_app

    attempts = []

    def offline(self, action, **params):
        attempts.append((action, params))
        raise RuntimeError("offline trial - no FL")

    with (
        patch.object(BridgeClient, "call", offline),
        patch.object(BridgeClient, "call_batch", side_effect=AssertionError("unexpected batch")),
    ):
        async with Client(build_app(toolsets="compact")) as app:
            await _decisions(app, cases, attempts, observe, log)


async def _decisions(app, cases, attempts, observe, log):
    await app.list_tools()
    total = 0
    for number, queries, router, action, args in TRIALS:
        attempts.clear()
        calls = len(queries) + int(bool(router))
        total += calls
        acceptable = cases[number - 1]["acceptable"]
        for query in queries:
            result = await app.call_tool(
                "fl_search_tools",
                {
                    "query": query,
                    "limit": 2 if number <= 6 else 1,
                    "full_schema": True,
                },
            )
            if observe:
                observe(number, result)
            hits = result.structured_content["tools"]
            log(number, query, [item["name"] for item in hits])
        if not router:
            assert not acceptable and not attempts
            log(number, calls, "clarify (frozen decision)")
            continue
        assert any(
            item["name"] in acceptable
            and item["router"] == router
            and item["router_action"] == action
            for item in hits
        )
        result = await app.call_tool(router, {"action": action, "args": args})
        if observe:
            observe(number, result)
        if result.is_error:
            assert "offline trial - no FL" in result.content[0].text and attempts == [BLOCKED[number]]
            outcome = f"blocked at {attempts[0][0]}"
        else:
            assert not attempts and number not in BLOCKED
            outcome = verify(number, result.structured_content)
        log(number, calls, outcome)
    log(total, "replayed tool calls")


def sealed_cases():
    if not __debug__:
        raise RuntimeError("Run without -O to keep replay checks enabled.")
    raw = HOLDOUT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected holdout bytes. Use the original LF checkout.")
    return json.loads(raw)


def main():
    import fl_studio_mcp

    if Path(fl_studio_mcp.__file__).resolve().parents[1] != HOLDOUT.parents[1] / "src":
        raise RuntimeError("Install this checkout in editable mode before replaying.")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        env = {
            key: str(root)
            for key in (
                "HOME",
                "USERPROFILE",
                "APPDATA",
                "LOCALAPPDATA",
                "TEMP",
                "TMP",
                "FLMCP_USER_DATA_DIR",
                "FLMCP_PIANO_ROLL_DIR",
                "FLMCP_STATE_DIR",
                "FLMCP_BRIDGE_DIR",
            )
        }
        env.update(
            FLMCP_JOURNAL_PERSIST="0",
            FLMCP_JOURNAL_PATH="",
            FLMCP_DISABLE_TOOLS="",
            FLMCP_MIDI_PORT="flmcp-offline-benchmark",
            FLMCP_TOOLSETS="compact",
        )
        old = Path.cwd()
        try:
            os.chdir(root)
            with patch.dict(os.environ, env):
                fixtures()
                inputs = {path: path.read_bytes() for path in root.iterdir() if path.is_file()}
                asyncio.run(replay(sealed_cases()))
                assert all(path.read_bytes() == data for path, data in inputs.items())
        finally:
            os.chdir(old)


if __name__ == "__main__":
    main()
