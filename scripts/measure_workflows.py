"""Paired, isolated producer workflows. See docs/workflow-measurements.md for the protocol."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import http.client
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

if __package__:
    from .session_cases import SESSION_CASES, count_tokens, session_case
else:
    from session_cases import SESSION_CASES, count_tokens, session_case

BASE = "b5b31c7a7e622130e8ed2efbbec019845a03f7f9"
CASES = ("agent", "jam", "jam-fresh", "jam-path", "release", "analysis", "preview", "startup", "live", *SESSION_CASES)
LIVE_CASES = {"live", "checkpoint", "patch", "idle", "map", "roundtrip"}
# Ambiguous operations with an explicit target, plus requests where a generic list
# or color rule would get in the way. Each line is a separate producer request.
TUNE = """
playlist_mute_track mute playlist track 9 for this take
playlist_solo_track solo the playlist track called fills
playlist_set_track_name rename the playlist track to Chorus
playlist_track_count how many playlist tracks are there
playlist_set_track_color change the playlist track color
playlist_all_tracks show me all playlist tracks
mixer_mute mute mixer insert 2
mixer_solo solo the mixer track named pads
mixer_set_name rename that mixer track to BGV
mixer_count how many mixer inserts do I have
mixer_set_color change the mixer track color
mixer_all_tracks show me all mixer inserts
channel_mute mute channel number 4
channel_solo solo the selected channel
channel_set_name rename the channel to Layer
channel_count how many channels are in my project
channel_set_color set channel color to orange
channel_all show me all channels
"""
HOLDOUT = """
playlist_solo_track can you solo lane 6 in the playlist
playlist_mute_track playlist lane called strings needs muting
playlist_set_track_color make the colour of playlist lane 3 green
playlist_set_track_name in the playlist rename lane 4 to Guitar
playlist_track_count count the lanes on the playlist
playlist_all_tracks list every track in my playlist
channel_count give me a count of the channels in my rack
channel_solo solo just channel 12 for a moment
channel_set_color change the colour of the snare channel
channel_mute mute my kick in the channel rack
channel_all list the channels in this project
channel_set_name in the channel rack rename number 2 to Break
mixer_set_name rename insert 5 in the mixer
mixer_solo just solo insert 8 in my mixer
mixer_set_color mixer insert colour to red please
mixer_all_tracks list the tracks on my mixer
mixer_count count all tracks in the mixer
mixer_mute I need the reverb insert muted in my mixer
"""
# Additional independent paraphrases written without seeing the ranking rule
# or the above tasks. Recorded separately to expose limits with less literal verbs.
BLIND = """
playlist_mute_track Could you silence track 8 in the Playlist for now?
mixer_solo Let me hear just the bass insert in the mixer.
channel_set_name Call the second channel in the Channel Rack Glass Keys.
playlist_track_count How many tracks does the Playlist have altogether?
mixer_set_color Make mixer insert 6 dark green.
channel_all What's in my Channel Rack? Show me the full list.
playlist_solo_track Solo the backing vocals lane in the Playlist.
mixer_mute Mute insert 5 on the mixer.
channel_count How many channels are in my Channel Rack?
playlist_set_track_name Change the name of Playlist lane 4 to Ad Libs.
mixer_all_tracks Give me a list of all the mixer tracks.
channel_set_color Set the colour of the snare in the Channel Rack to purple.
playlist_all_tracks Show me every track in the Playlist.
mixer_set_name Rename mixer insert 7 to Drum Bus.
channel_solo I only want to hear the kick in the Channel Rack.
channel_mute Turn off the hi-hat channel in the Channel Rack.
playlist_set_track_color Paint the first Playlist track orange.
mixer_count What's the total number of mixer tracks in this project?
"""
CONTROL = """
playlist_list_markers list all markers on the playlist
channel_route_to_mixer route my kick channel to mixer insert 2
mixer_set_volume_db set mixer track 3 to -2 dB
mixer_fx_slots list all effects on mixer insert 6
channel_get_step_sequence show me the steps of the kick channel
mixer_load_effect load Fruity Limiter on the mixer
transport_set_tempo set the BPM to 175
pattern_list list all patterns
plugin_search_presets find presets for Sytrus
project_snapshot get a project snapshot
piano_roll_add_notes add notes to the piano roll
audio_delivery_check is my master ready for streaming delivery
"""
REVIEW = """
mixer_bulk unmute all mixer inserts
mixer_bulk set color for mixer tracks by name
mix_checkpoint_list list all mixer checkpoints
mixer_list_chains list all mixer chains
plugin_show_editor show the plugin UI on mixer track 5
"""
RECHECK = """
plugin_show_editor show the plugin GUI on mixer track 5
plugin_fpc_pads count FPC pads on channel 2
mixer_list_intents list mixer plugin intents
mixer_gain_stage show mixer gain staging for all tracks
"""
COMPOUND = """
channel_load_instrument Load Sytrus as a new channel and rename it Lead
mixer_bulk unmute mixer insert 1 and insert 2
mixer_organize set mixer colors based on role
"""
QUALIFIED = """
plugin_fpc_pads read FPC pad mute flags on channel 2
plugin_fpc_pads read pad mute states on an FPC drum channel
mixer_bulk dry run unmute mixer insert 1
mixer_bulk unmute mixer track regex ^Drum
mixer_bulk unmute any mixer insert containing kick
mixer_bulk unmute mixer insert one, two, three
project_flp_arrange rename playlist track 4 to Drums in a saved .flp file
project_flp_arrange rename a playlist lane offline in a copy of a saved .flp project
channel_load_instrument insert Sytrus as a channel, rename it Lead
channel_load_instrument insert a Sytrus channel, route it to mixer track 5
mixer_organize set mixer track colors according to roles
mixer_organize set mixer insert colors according to roles
"""
INSTRUCTIONS = """
mixer_load_effect show me how to add effects to mixer track 3
mixer_load_effect show how to add an FX to a mixer track
channel_set_step_sequence show me how to set a 16-step sequence on channel 3
"""
CAPABILITIES = """
fl_ping show server capabilities
fl_ping list server capability groups
fl_ping list optional extras
fl_ping show capture capabilities
"""
TOTALS = """
playlist_track_count show the total number of playlist tracks
playlist_track_count show me the number of playlist lanes
mixer_count list the total number of mixer inserts
mixer_count display total mixer inserts
"""
SESSION_CAPABILITIES = """
fl_ping show the server's current capabilities
fl_ping show server capabilities in this session
fl_ping which optional audio extras are available
fl_ping report optional extras and capture backends
fl_ping show available optional audio extras
fl_ping display current capabilities
"""
PROJECT_REPORTS = """
project_metadata report the project metadata
project_metadata project metadata report
project_metadata report project metadata and counts
"""


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 3)


def size(result):
    return len(result.model_dump_json(by_alias=True, exclude_none=True).encode())


async def agent(held):
    from mcp.client import Client
    from fl_studio_mcp import paths
    from fl_studio_mcp.server import build_app
    from fl_studio_mcp.tools import meta

    count = 511 if held else 128
    notes = [
        dict(
            midi=48 + i % 19,
            time_bars=i / 16,
            time_quarters=i / 4,
            duration_bars=0.0625,
            duration_quarters=0.25,
            velocity=0.75,
            pan=0.5,
            color=1,
            fcut=0.5,
            fres=0.5,
            pitchofs=0,
            selected=False,
            muted=False,
            slide=False,
            porta=False,
            release=0.5,
        )
        for i in range(count)
    ]
    folder = paths.piano_roll_dir()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ComposeWithLLM.pyscript").touch()
    (folder / "fLMCP_state.json").write_text(
        json.dumps(dict(ppq=96, quarters_per_bar=4, noteCount=count, notes=notes)), encoding="utf-8"
    )
    async with Client(build_app(toolsets="compact")) as client:
        listing = await client.list_tools()
        schemas = {t.name: t.input_schema for t in listing.tools}
        metrics = {"schema_B": size(listing)}
        # Keep host paths, optional installations and bridge uptime out of this size measurement.
        with (
            patch.object(meta, "_midi_status", return_value={"online": False, "error": "offline"}),
            patch.object(meta, "_capabilities", return_value={"server_version": "2.0.0"}),
            patch.object(meta, "_bridge_content_match", return_value=None),
        ):
            full = await client.call_tool("fl_ping", {})
            assert full.structured_content["piano_roll"]["last_state"]["notes"] == notes
            short = "include_notes" in schemas["fl_ping"]["properties"]
            ping = await client.call_tool("fl_ping", {"include_notes": False} if short else {})
            info = ping.structured_content
            assert not ping.is_error and info["piano_roll"]["last_state"]["noteCount"] == count
            assert json.loads(ping.content[0].text) == info
            expected = json.loads(full.content[0].text)
            if short:
                cached = expected["piano_roll"]["last_state"]
                cached["notes_omitted"] = len(cached.pop("notes"))
            assert info == expected
            metrics.update(ping_B=size(ping), full_B=size(full))
            texts = {"ping": [ping.content[0].text], "full": [full.content[0].text], "search": []}
            metrics["_texts"] = texts
            metrics["full_text_B"] = len(full.content[0].text.encode())
            metrics["search_B"] = 0
        picked = {}
        groups = [
            ("domain", HOLDOUT if held else TUNE), ("control", CONTROL),
            ("review", REVIEW), ("recheck", RECHECK), ("compound", COMPOUND),
            ("qualified", QUALIFIED), ("instructions", INSTRUCTIONS), ("capabilities", CAPABILITIES),
            ("totals", TOTALS), ("session_capabilities", SESSION_CAPABILITIES),
            ("project_reports", PROJECT_REPORTS),
        ]
        if held:
            groups.append(("blind", BLIND))
        for label, tasks in groups:
            correct = []
            for line in tasks.strip().splitlines():
                target, query = line.split(" ", 1)
                response = await client.call_tool("fl_search_tools", {"query": query})
                assert not response.is_error
                assert json.loads(response.content[0].text) == response.structured_content
                texts["search"].append(response.content[0].text)
                metrics["search_B"] += size(response)
                first = response.structured_content["tools"][0]
                picked[query] = first["name"]
                if first["name"] != target:
                    continue
                # Direct discovery tools have no router. Keep checking the
                # advertised action enum for every routed operation.
                if target in schemas:
                    callable_now = first["flat_enabled"] and first["availability"] in {"direct", "direct_and_router"}
                else:
                    callable_now = first.get("router_action") in schemas.get(
                        first.get("router"), {}
                    ).get("properties", {}).get("action", {}).get("enum", [])
                if callable_now:
                    correct.append(target)
            metrics[label] = len(correct)
        return metrics, picked


def audio_file(folder, held):
    """Gated, drifting test oscillator with vibrato, noise bursts and interspersed transients."""
    import numpy as np
    import soundfile as sf

    sr, seconds, hz = (48000, 24, 83) if held else (44100, 16, 170)
    t = np.arange(sr * seconds) / sr
    rng = np.random.default_rng(907 if held else 42)
    a = (
        np.sin(2 * np.pi * (hz * t + (1.3 if held else 7) * t**2) + 0.9 * np.sin(29 * t))
        * 0.4
        * (t % 0.5 < 0.4)
    )
    x = np.stack(
        [a + 0.15 * rng.normal(size=len(t)) * np.exp(-25 * (t % 0.25)) for _ in range(2)], axis=1
    )
    x[::19000] = 0.99
    path = folder / "signal.wav"
    sf.write(path, x, sr)
    return path


def fresh_take(folder):
    """Unseen 20 s mono register sweep with breath gaps and changing harmonics."""
    import numpy as np
    import soundfile as sf

    sr = 32000
    t = np.arange(20 * sr) / sr
    hz = 275 + 110 * np.sin(1.71 * t) + 4 * np.sin(31 * t)
    phase = (2 * np.pi / sr) * np.cumsum(hz)
    gate = np.clip(25 * np.sin(3.2 * t), 0, 1)
    signal = gate * (0.32 * np.sin(phase) + 0.18 * np.sin(2 * phase) * np.cos(4 * t))
    signal += np.random.default_rng(4339).normal(0, 0.003, len(t))
    path = folder / "sweep.wav"
    sf.write(path, signal, sr)
    return path


def audio_case(case, held, folder):
    from fl_studio_mcp.dnb import jam

    path = fresh_take(folder) if case == "jam-fresh" else audio_file(folder, held)
    bars = 10 if case == "jam-fresh" else (12 if held else 8)
    spec = {"title": "Bench", "bpm": 120, "sections": [{"name": "Cue", "bars": bars}]}
    if case in {"jam", "jam-fresh", "jam-path"}:
        from fl_studio_mcp.dnb import jam_server

        jam_server._get_ready()
        if case == "jam-path":
            # Reproduce the intermediate vectorization without blocking FFTs.
            from fl_studio_mcp.dnb import listen

            if hasattr(listen, "_YIN_BLOCK"):
                listen._YIN_BLOCK = sys.maxsize
        session = jam.Jam.begin(spec, folder)
        kind = "bass" if held else "melody"
        query = f"/api/take?track=Bench&kind={kind}&bpm=120&at_s=0&bars={bars}"
        data = path.read_bytes()
        with jam_server.JamServer(folder, port=0) as server:
            start = time.perf_counter()
            link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
            try:
                link.request("POST", query, data, {jam_server.TOKEN_HEADER: server.token})
                response = link.getresponse()
                result = json.load(response)
                ms = elapsed(start)
                assert response.status == 200, result
            finally:
                link.close()
            assert result["take"] == session.state()["takes"][-1]["take"]
            return {"upload_ms": ms}, digest(result["take"])
    if case == "release":
        from fl_studio_mcp.dnb import release

        start = time.perf_counter()
        release_result = release.release(spec, folder, mix=path, use_fl=False)
        ms = elapsed(start)
        assert release_result["ok"] and len(release_result["files"]) == 2
        for item in release_result["files"]:
            item["wav_sha256"] = hashlib.sha256(Path(item.pop("path")).read_bytes()).hexdigest()
        return {"release_ms": ms}, digest(release_result["files"])
    if case == "analysis":
        from fl_studio_mcp import ears_pro, loudness, musical_critique

        start = time.perf_counter()
        report = loudness.measure(str(path))
        metrics = {"loudness_ms": elapsed(start)}
        start = time.perf_counter()
        plan = ears_pro.plan_eq2_limiter_iteration(path, "streaming_pop" if held else "modern_trap")
        metrics["plan_ms"] = elapsed(start)
        start = time.perf_counter()
        critique = musical_critique.critique_audio(path, bpm=120)
        metrics["critique_ms"] = elapsed(start)
        # Critique includes the input file in both the report and suggested
        # calls. Only canonicalize that exact path, which differs per worker.
        payload = json.dumps([report, plan, critique], sort_keys=True, allow_nan=False)
        payload = payload.replace(json.dumps(str(path)), json.dumps(path.name))
        return metrics, hashlib.sha256(payload.encode()).hexdigest()
    from fl_studio_mcp.dnb import compose, preview, spec as song

    idea = compose.idea(
        "roller" if held else "jump_up", seed=78 if held else 13, form="drop", sounds="synth"
    )
    session = jam.Jam.begin(idea, folder)
    section = [idea["sections"][0]["name"]]
    start = time.perf_counter()
    first = session.loop(section)
    metrics = {"first_loop_ms": elapsed(start)}
    start = time.perf_counter()
    assert session.loop(section) == first
    metrics["cached_loop_ms"] = elapsed(start)
    start = time.perf_counter()
    report = preview.preview(song.load(idea), folder)
    metrics["preview_ms"] = elapsed(start)
    report["wav_sha256"] = hashlib.sha256(Path(report.pop("wav_path")).read_bytes()).hexdigest()
    return metrics, digest(report)


def live(held):
    """Read only. Scratch needs EQ2 then Limiter on Master, EQ2 alone on insert 1."""
    from fl_studio_mcp import bridge_client, ears_pro
    from fl_studio_mcp.tools.mixer import _read_eq2_limiter_state

    client = bridge_client.get_client()
    client.ping()
    read = _read_eq2_limiter_state if held else ears_pro.read_eq2_limiter_state_live
    try:
        with patch.object(client, "_exchange", wraps=client._exchange) as observed:
            start = time.perf_counter()
            result = read(client, int(held))
            ms = elapsed(start)
        assert len(result["current_bands"]) == 7
        assert (result["current_limiter_ceiling_db"] is None) == held
        if not held:
            assert result["readback"]["widths_read"] == 7
        return {"read_ms": ms, "exchanges": observed.call_count}, digest(result)
    finally:
        client.close()


async def startup():
    from mcp.client import Client
    from mcp.client.stdio import StdioServerParameters

    cmd = [sys.executable, "-m", "fl_studio_mcp"]
    start = time.perf_counter()
    subprocess.run(
        [*cmd, "install", "--command", "python", "--no-clients", "--no-midi"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    install = elapsed(start)
    params = StdioServerParameters(command=cmd[0], args=cmd[1:], env=dict(os.environ))
    start = time.perf_counter()
    async with Client(params) as client:
        listed = await client.list_tools()
        ms = elapsed(start)
        assert len(listed.tools) == 15
        start = time.perf_counter()
        r = await client.call_tool("fl_search_tools", {"query": "duck bass with the kick"})
        first = elapsed(start)
        assert not r.is_error
        return {
            "install_ms": install,
            "ready_ms": ms,
            "first_search_ms": first,
            "through_search_ms": ms + first,
            "search_B": size(r),
        }, r.structured_content["tools"][0]["name"]


def peak_mib():
    if sys.platform == "win32":
        import ctypes as c

        # PROCESS_MEMORY_COUNTERS starts with two DWORDs then PeakWorkingSetSize.
        buf = (c.c_size_t * 12)()
        if not c.WinDLL("psapi").GetProcessMemoryInfo(c.c_void_p(-1), c.byref(buf), c.sizeof(buf)):
            raise OSError("GetProcessMemoryInfo")
        return round(buf[8 // c.sizeof(c.c_size_t)] / 2**20, 1)
    import resource

    return round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (2**20 if sys.platform == "darwin" else 1024),
        1,
    )


def worker(case, held, folder, scratch_pid=None):
    import fl_studio_mcp

    if not os.environ.get("FLMCP_BENCH_ROOT") or Path(os.environ["FLMCP_BENCH_ROOT"]) != folder:
        raise RuntimeError("Run the driver without --worker to create a disposable workspace")
    if case not in LIVE_CASES and Path(os.environ["FLMCP_USER_DATA_DIR"]) != folder:
        raise RuntimeError("Expected an isolated user data folder")
    assert (
        Path(fl_studio_mcp.__file__).resolve().parents[1]
        == Path(os.environ["PYTHONPATH"]).resolve()
    )
    cpu = time.process_time()
    if case in SESSION_CASES:
        metrics, check = session_case(case, held, folder, scratch_pid)
    elif case == "live":
        metrics, check = live(held)
    elif case == "agent":
        metrics, check = asyncio.run(agent(held))
    elif case == "startup":
        metrics, check = asyncio.run(startup())
    else:
        metrics, check = audio_case(case, held, folder)
    metrics["peak_MiB"] = peak_mib()
    metrics["cpu_ms"] = round((time.process_time() - cpu) * 1000, 3)
    count_tokens(metrics)
    print(json.dumps({"metrics": metrics, "check": check}))


def snapshot(rev, folder):
    if rev == "work":
        return Path("src").resolve()
    archive = folder.with_suffix(".zip")
    subprocess.run(
        ["git", "archive", "--format=zip", "-o", str(archive), rev, "src", "fl_bridge"], check=True
    )
    with zipfile.ZipFile(archive) as files:
        files.extractall(folder)
    return folder / "src"


def run(case, held, source, folder, scratch_pid=None):
    env = dict(
        os.environ,
        TEMP=str(folder.resolve()),
        TMP=str(folder.resolve()),
        TMPDIR=str(folder.resolve()),
        PYTHONPATH=str(source),
        PYTHONUTF8="1",
        PYTHONHASHSEED="0",
        FLMCP_BENCH_ROOT=str(folder.resolve()),
        FLMCP_STATE_DIR=str(folder / "state"),
        FLMCP_JOURNAL_PATH="",
        FLMCP_JOURNAL_PERSIST="0",
        FL_MCP_LOG_LEVEL="WARNING",
        FLMCP_TOOLSETS="compact",
        FLMCP_DISABLE_TOOLS="",
    )
    env.update(FLMCP_PLUGIN_MAP_CACHE=str(folder / "map.json"), FLMCP_PATCH_STORE_DIR=str(folder / "patches"),
               FLMCP_CHECKPOINT_DIR=str(folder / "checkpoints"))
    if case not in LIVE_CASES:
        env.update(
            FLMCP_USER_DATA_DIR=str(folder.resolve()),
            FLMCP_BRIDGE_DIR=str(folder / "bridge"),
            FLMCP_MIDI_PORT="flmcp-offline-benchmark",
            FLMCP_PIANO_ROLL_DIR=str(folder / "piano"),
        )
    cmd = [sys.executable, str(Path(__file__).resolve()), case, "--worker"]
    if scratch_pid:
        cmd.extend(["--scratch-pid", str(scratch_pid)])
    if held:
        cmd.append("--held")
    return json.loads(
        subprocess.check_output(cmd, cwd=folder, env=env, timeout=180, encoding="utf-8")
    )


def _resolve_revision(ref):
    if ref in (None, "work"):
        return ref
    return subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", ref + "^{object}"], encoding="ascii"
    ).strip()


def compare(args, root):
    # Pin once before extraction. A later --extend cannot silently follow a
    # moving branch or tag, even when both command lines spell it HEAD.
    for field in ("base", "head", "previous"):
        setattr(args, field, _resolve_revision(getattr(args, field)))
    versions = {"base": snapshot(args.base, root / "base")}
    if args.previous:
        versions["previous"] = snapshot(args.previous, root / "previous")
    if not args.solo:
        versions["head"] = snapshot(args.head, root / "head")
    results = {key: [] for key in versions}
    if args.extend:
        prior = json.loads(Path(args.extend).read_text("utf-8"))
        for field in ("case", "base", "head", "previous", "held"):
            if prior[field] != getattr(args, field):
                raise ValueError(f"Cannot extend series with different {field}")
        if "work" in (args.base, args.head, args.previous) or list(prior["results"]) != list(versions):
            raise ValueError("Extension requires the same fixed revisions")
        results = prior["results"]
        if len({len(rows) for rows in results.values()}) != 1 or len(results["base"]) >= args.pairs:
            raise ValueError("Expected complete prior pairs and a larger total")
    for i in range(len(results["base"]), args.pairs):
        order = list(versions)
        if i % 2:
            order.reverse()
        for key in order:
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                row = run(args.case, args.held, versions[key], Path(tmp), args.scratch_pid)
            results[key].append(row)
            print(i + 1, key, row["metrics"], flush=True)
    for key, rows in results.items():
        assert all(row["check"] == rows[0]["check"] for row in rows), (key, "unstable results")
        for field in rows[0]["metrics"]:
            values = [row["metrics"][field] for row in rows]
            quartiles = (
                statistics.quantiles(values, n=4, method="inclusive")
                if len(values) > 1
                else values * 3
            )
            print(key, field, "Q1/median/Q3", *(round(v, 3) for v in quartiles))
    old = results["base"][0]["check"]
    if args.verbose:
        print("base", old)
    if not args.solo:
        new = results["head"][0]["check"]
        if args.case == "roundtrip" and args.held:
            assert all(row["metrics"]["complete"] for row in results["head"]), "Incomplete candidate snapshot"
            assert all(row["check"]["before"] == old["before"] for rows in results.values() for row in rows)
            assert new["before"] == new["after"], "Candidate changed an existing control"
        if args.case in ("roundtrip", "patch"):
            field = "applied" if args.case == "roundtrip" else "saved"
            for row in results["head"]:
                assert row["metrics"]["exact"] == row["metrics"][field], "Candidate lost FL precision"
        if args.case == "roundtrip" and args.held:
            print("3x Osc input and output hashes", {k: v[0]["check"] for k, v in results.items()})
        elif args.case in {"agent", "requests", "guard", "idle"}:
            print("Changed first results", {q: [v, new[q]] for q, v in old.items() if new[q] != v})
        else:
            assert old == new, (old, new)
            if args.previous:
                assert old == results["previous"][0]["check"]
            print("Same output", new)
        for field in results["base"][0]["metrics"]:
            pairs = [
                (a["metrics"][field], b["metrics"][field])
                for a, b in zip(results["base"], results["head"])
            ]
            before, after = map(statistics.median, zip(*pairs))
            print(
                field,
                "change %",
                round((after / before - 1) * 100, 2) if before else None,
                "lower",
                sum(b < a for a, b in pairs),
                "/",
                args.pairs,
            )
    if args.json:
        with Path(args.json).open("x", encoding="utf-8") as out:
            json.dump({"case": args.case, "held": args.held, "base": args.base, "head": args.head,
                       "previous": args.previous,
                       "results": results}, out, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--head", default="work")
    parser.add_argument("--previous", help="Also interleave the preceding implementation in each pair")
    parser.add_argument("--extend", help="Keep all earlier pairs from this JSON and continue to --pairs total")
    parser.add_argument("--held", action="store_true", help="use the held-out input")
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--solo", action="store_true", help="baseline only")
    parser.add_argument("--scratch-pid", type=int, help="roundtrip only. Rewrites a patch in disposable PassTwoBench.flp")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json", help="Also write raw measurements and checks to a new file")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use normal Python mode so output equivalence checks run")
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if (args.case == "roundtrip") != bool(args.scratch_pid):
        parser.error("Use --scratch-pid only with roundtrip, which requires the disposable FL process ID")
    if args.worker:
        if os.environ.get("FLMCP_BENCH_PROFILE") == "1":
            import cProfile
            import pstats
            with cProfile.Profile() as profile:
                worker(args.case, args.held, Path.cwd(), args.scratch_pid)
            pstats.Stats(profile, stream=sys.stderr).strip_dirs().sort_stats("time").print_stats(30)
        else:
            worker(args.case, args.held, Path.cwd(), args.scratch_pid)
    else:
        with tempfile.TemporaryDirectory(prefix="flmcp-workflows-") as root:
            compare(args, Path(root))


if __name__ == "__main__":
    main()
