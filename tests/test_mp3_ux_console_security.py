"""Wave MP3-4 tests: Everyday Creator UX 9.5+, Search 3.0 Gaps, Console Security (MP2-SEC-1/5) & POSIX Fixes."""

from __future__ import annotations

import ctypes
import json
import re
import socket
import sys
from pathlib import Path
from typing import Any

import pytest
from anyio import run
from mcp.client import Client

from fl_studio_mcp import (
    bridge_client,
    console_server,
    flp_builder,
    prompts,
    session_console,
    variations,
)
from fl_studio_mcp.server import (
    OFFLINE_NON_BLOCKING_TOOLS,
    _is_non_blocking_tool_call,
    build_app,
)
from fl_studio_mcp.tools import plugins as plugin_tools


@pytest.fixture(autouse=True)
def _isolate_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FLMCP_PERSIST_STATE", "0")
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()
    yield
    session_console.clear_telemetry()
    session_console.reset_sync_state()
    variations.reset_takes_store()


# ---------------------------------------------------------------------------
# 1. P1 UX: fl_plugins auto-sets location="mixer" for Master/mixer name & slot >= 0
# ---------------------------------------------------------------------------


def test_compact_plugins_auto_sets_mixer_location_for_master_name_and_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    bridge_calls: list[tuple[str, dict[str, Any]]] = []

    class _MockPluginBridge:
        def call_batch(self, actions):
            return [{"ok": True, "result": self.call(a, **p)} for a, p in actions]

        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            bridge_calls.append((action, dict(params)))
            if action == "mixer.allTracks":
                return {
                    "tracks": [
                        {"index": 0, "name": "Master"},
                        {"index": 3, "name": "Vox Bus"},
                    ],
                }
            if action == "channels.all":
                return {"channels": [{"index": 0, "name": "Kick"}]}
            if action == "plugins.name":
                loc = params.get("location")
                idx = params.get("index")
                slot = params.get("slot")
                if loc == "mixer" and slot is not None and slot >= 0:
                    return {"ok": True, "name": f"MixerFX_t{idx}_s{slot}"}
                return {"ok": True, "name": f"ChannelGen_{idx}"}
            if action == "plugins.params":
                return {
                    "ok": True,
                    "count": 2, "total": 2,
                    "params": [
                        {"idx": 0, "name": "Filter Cutoff", "value": 0.5, "display": "1200 Hz"},
                        {"idx": 1, "name": "Attack", "value": 0.2, "display": "15 ms"},
                    ],
                    "location": params.get("location"),
                    "index": params.get("index"),
                    "slot": params.get("slot"),
                }
            return {"ok": True, **params}

    mock_bridge = _MockPluginBridge()
    monkeypatch.setattr(bridge_client, "get_client", lambda: mock_bridge)
    monkeypatch.setattr(plugin_tools, "get_client", lambda: mock_bridge)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            # 1) shape_sound (legacy intent mode) with index="Master", slot=0, no location -> mixer track 0, slot 0
            bridge_calls.clear()
            r_shape = await client.call_tool(
                "fl_plugins",
                {
                    "action": "shape_sound",
                    "args": {"index": "Master", "slot": 0, "intent": "warm_pad", "dry_run": True},
                },
            )
            assert not r_shape.is_error, r_shape.content[0].text
            shape_data = r_shape.structured_content
            assert shape_data["ok"] is True
            assert shape_data["plugin"] == "MixerFX_t0_s0"
            plugin_targets = [
                (a, p.get("location"), p.get("index"), p.get("slot"))
                for a, p in bridge_calls
                if a.startswith("plugins.")
            ]
            assert plugin_targets
            assert all(loc == "mixer" and idx == 0 and sl == 0 for _, loc, idx, sl in plugin_targets), plugin_targets

            # 1b) shape_sound (semantic macro mode) with index="Master", slot=0, no location -> mixer track 0, slot 0
            bridge_calls.clear()
            r_macro = await client.call_tool(
                "fl_plugins",
                {
                    "action": "shape_sound",
                    "args": {"index": "Master", "slot": 0, "macro": "warmer", "dry_run": True},
                },
            )
            assert not r_macro.is_error, r_macro.content[0].text
            macro_data = r_macro.structured_content
            assert macro_data["plugin"] == "MixerFX_t0_s0"
            assert macro_data["location"] == "mixer"
            assert macro_data["index"] == 0
            assert macro_data["slot"] == 0
            assert macro_data["track"] == 0
            assert macro_data["channel"] is None
            macro_targets = [
                (a, p.get("location"), p.get("index"), p.get("slot"))
                for a, p in bridge_calls
                if a.startswith("plugins.")
            ]
            assert macro_targets
            assert all(loc == "mixer" and idx == 0 and sl == 0 for _, loc, idx, sl in macro_targets), macro_targets

            # 2) params with index="Master", slot=0, no location -> targets mixer track 0, slot 0
            bridge_calls.clear()
            r_params = await client.call_tool(
                "fl_plugins",
                {"action": "params", "args": {"index": "Master", "slot": 0}},
            )
            assert not r_params.is_error, r_params.content[0].text
            assert any(
                a == "plugins.params"
                and p.get("location") == "mixer"
                and p.get("index") == 0
                and p.get("slot") == 0
                for a, p in bridge_calls
            ), bridge_calls

            # 3) params with live mixer track name "Vox Bus" and slot=1, no location -> mixer track 3, slot 1
            bridge_calls.clear()
            r_vox = await client.call_tool(
                "fl_plugins",
                {"action": "params", "args": {"index": "Vox Bus", "slot": 1}},
            )
            assert not r_vox.is_error, r_vox.content[0].text
            assert any(
                a == "plugins.params"
                and p.get("location") == "mixer"
                and p.get("index") == 3
                and p.get("slot") == 1
                for a, p in bridge_calls
            ), bridge_calls

            # 4) params with integer index=2 and slot=0, no location -> auto-sets location="mixer"
            bridge_calls.clear()
            r_int = await client.call_tool(
                "fl_plugins",
                {"action": "params", "args": {"index": 2, "slot": 0}},
            )
            assert not r_int.is_error, r_int.content[0].text
            assert any(
                a == "plugins.params"
                and p.get("location") == "mixer"
                and p.get("index") == 2
                and p.get("slot") == 0
                for a, p in bridge_calls
            ), bridge_calls

            # 5) params with numeric string index="2" and slot=0, no location -> auto-sets location="mixer"
            bridge_calls.clear()
            r_str_int = await client.call_tool(
                "fl_plugins",
                {"action": "params", "args": {"index": "2", "slot": 0}},
            )
            assert not r_str_int.is_error, r_str_int.content[0].text
            assert any(
                a == "plugins.params"
                and p.get("location") == "mixer"
                and p.get("index") == 2
                and p.get("slot") == 0
                for a, p in bridge_calls
            ), bridge_calls

            # 6) Channel Rack generator (slot=-1, no location) remains location="channel"
            bridge_calls.clear()
            r_chan = await client.call_tool(
                "fl_plugins",
                {"action": "params", "args": {"index": 0, "slot": -1}},
            )
            assert not r_chan.is_error, r_chan.content[0].text
            assert any(
                a == "plugins.params"
                and p.get("location") == "channel"
                and p.get("index") == 0
                and p.get("slot") == -1
                for a, p in bridge_calls
            ), bridge_calls

            # 7) Explicit location="channel" is respected and never silently overwritten
            bridge_calls.clear()
            r_explicit = await client.call_tool(
                "fl_plugins",
                {"action": "params", "args": {"index": 0, "slot": 0, "location": "channel"}},
            )
            assert not r_explicit.is_error, r_explicit.content[0].text
            assert any(
                a == "plugins.params" and p.get("location") == "channel"
                for a, p in bridge_calls
            ), bridge_calls

    run(exercise)


# ---------------------------------------------------------------------------
# 2. P1 UX: Search 3.0 Round-3 Gap Closure & Compact Schema Budget
# ---------------------------------------------------------------------------


def test_search_3_round3_gap_closure_and_disambiguation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    async def exercise() -> None:
        async with Client(build_app()) as client:
            tools = (await client.list_tools()).tools
            schema_chars = len(json.dumps([t.model_dump(mode="json", exclude_none=True) for t in tools]))
            assert schema_chars < 26_500, f"compact_schema_chars={schema_chars}"

            async def top_names(query: str, limit: int = 5) -> list[str]:
                res = (await client.call_tool("fl_search_tools", {"query": query, "limit": limit})).structured_content
                return [row["name"] for row in res["tools"]]

            # 1. Connection / health queries -> fl_ping #1
            assert (await top_names("check if fl studio is connected"))[0] == "fl_ping"
            assert (await top_names("is fl studio running"))[0] == "fl_ping"
            assert (await top_names("fl studio health online"))[0] == "fl_ping"

            # 2. Stem split -> audio_separate_stems #1 (beats mixer_vocal_chain)
            assert (await top_names("split song into vocals and drums"))[0] == "audio_separate_stems"

            # 3. Bridge disambiguation: FL bridge -> fl_setup #1, song bridge -> project_arrange_song #1
            fl_bridge_res = await top_names("fix fl studio bridge")
            assert fl_bridge_res[0] == "fl_setup", fl_bridge_res
            assert "fl_reconnect" in fl_bridge_res[:3], fl_bridge_res
            assert (await top_names("song bridge"))[0] == "project_arrange_song"
            assert (await top_names("add a bridge section"))[0] == "project_arrange_song"

            # 4. Stereo width -> mixer_set_stereo_separation in Top 3
            stereo_res = await top_names("stereo width shaper")
            assert "mixer_set_stereo_separation" in stereo_res[:3], stereo_res

            # 5. Mud between two elements -> mixer_auto_unmask in Top 3 (while muddy boxy mix stays mixer_diagnose #1)
            mud_res = await top_names("fix mud between bass and vocal")
            assert "mixer_auto_unmask" in mud_res[:3], mud_res
            assert (await top_names("fix muddy boxy mix"))[0] == "mixer_diagnose"

            # 6. Hi-hat choke / cut group -> audio_build_kit in Top 3
            choke_res = await top_names("choke open hihat with closed hat")
            assert "audio_build_kit" in choke_res[:3], choke_res
            cut_res = await top_names("hihat cut group")
            assert "audio_build_kit" in cut_res[:3], cut_res

            # 7. Copy chords from audio -> audio_transcribe_chords #1 (while copy last two bars stays piano_roll_duplicate #1)
            assert (await top_names("copy chords from audio"))[0] == "audio_transcribe_chords"
            assert (await top_names("copy last two bars"))[0] == "piano_roll_duplicate"

    run(exercise)


# ---------------------------------------------------------------------------
# 3. Console Security (MP2-SEC-1, MP2-SEC-5) & Honest fl_applied
# ---------------------------------------------------------------------------


def _raw_http_post(
    port: int,
    *,
    headers: list[tuple[str, str]],
    body: bytes,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    req_lines = [
        "POST /api/action HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        *[f"{k}: {v}" for k, v in headers],
        "",
        "",
    ]
    raw = "\r\n".join(req_lines).encode("ascii") + body
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(raw)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    resp = b"".join(chunks)
    head_bytes, _, body_bytes = resp.partition(b"\r\n\r\n")
    head_lines = head_bytes.decode("iso-8859-1").split("\r\n")
    status = int(head_lines[0].split(" ", 2)[1])
    resp_headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status, resp_headers, json.loads(body_bytes.decode("utf-8"))


def test_mp2_sec_1_console_morph_snapshot_id_validation() -> None:
    # Valid safe snapshot IDs pass (flat and compact)
    for good in ("warm", "bright_v2.1-pad", "A" * 128, "snap.1", "0-9_a-z"):
        assert console_server.is_action_allowed(
            "plugin_patch_morph",
            {"action": "morph", "snapshot_a": good, "snapshot_b": "b", "t": 0.5, "dry_run": True},
        )
        assert console_server.is_action_allowed(
            "fl_plugins",
            {"action": "patch_morph", "args": {"action": "morph", "snapshot_a": "a", "snapshot_b": good}},
        )

    # Path traversal, slashes, control chars, empty, whitespace, >128 chars rejected for both snapshot_a and snapshot_b
    bad_ids: tuple[Any, ...] = (
        ".",
        "..",
        "../secret",
        "..\\secret",
        "dir/snap",
        "dir\\snap",
        "foo..bar",
        "snap\nline",
        "snap\rline",
        "snap\x00null",
        "snap\ttab",
        "",
        "   ",
        "bad space",
        "bad;semi",
        "a" * 129,
        123,
    )
    for bad in bad_ids:
        assert not console_server.is_action_allowed(
            "plugin_patch_morph",
            {"action": "morph", "snapshot_a": bad, "snapshot_b": "valid", "t": 0.5},
        ), f"snapshot_a={bad!r} should be rejected"
        assert not console_server.is_action_allowed(
            "plugin_patch_morph",
            {"action": "morph", "snapshot_a": "valid", "snapshot_b": bad, "t": 0.5},
        ), f"snapshot_b={bad!r} should be rejected"
        assert not console_server.is_action_allowed(
            "fl_plugins",
            {"action": "patch_morph", "args": {"action": "morph", "snapshot_a": bad, "snapshot_b": "valid"}},
        ), f"compact snapshot_a={bad!r} should be rejected"


def test_mp2_sec_5_console_rejects_duplicate_and_comma_transfer_encoding() -> None:
    def _ok_dispatcher(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}

    body = json.dumps({"name": "fl_job_list", "arguments": {}}).encode("utf-8")
    with console_server.ConsoleServer(
        port=0,
        state_provider=lambda _p: {"ok": True},
        dispatcher=_ok_dispatcher,
    ) as srv:
        base_headers = [
            ("X-FLMCP-Token", srv.token),
            ("Content-Type", "application/json"),
            ("Content-Length", str(len(body))),
        ]

        # 1) Duplicate Transfer-Encoding headers (TE.TE smuggling vector: identity + chunked)
        st, hdrs, payload = _raw_http_post(
            srv.port,
            headers=[*base_headers, ("Transfer-Encoding", "identity"), ("Transfer-Encoding", "chunked")],
            body=body,
        )
        assert st == 400 and payload["error"] == "chunked_encoding_not_supported"
        assert hdrs.get("connection", "").lower() == "close"

        # 2) Duplicate identity headers also rejected (len(te_headers) > 1)
        st2, hdrs2, payload2 = _raw_http_post(
            srv.port,
            headers=[*base_headers, ("Transfer-Encoding", "identity"), ("Transfer-Encoding", "identity")],
            body=body,
        )
        assert st2 == 400 and payload2["error"] == "chunked_encoding_not_supported"
        assert hdrs2.get("connection", "").lower() == "close"

        # 3) Comma-separated Transfer-Encoding: identity, chunked
        st3, hdrs3, payload3 = _raw_http_post(
            srv.port,
            headers=[*base_headers, ("Transfer-Encoding", "identity, chunked")],
            body=body,
        )
        assert st3 == 400 and payload3["error"] == "chunked_encoding_not_supported"
        assert hdrs3.get("connection", "").lower() == "close"

        # 4) Non-identity single token (gzip)
        st4, hdrs4, payload4 = _raw_http_post(
            srv.port,
            headers=[*base_headers, ("Transfer-Encoding", "gzip")],
            body=body,
        )
        assert st4 == 400 and payload4["error"] == "chunked_encoding_not_supported"
        assert hdrs4.get("connection", "").lower() == "close"

        # 5) Single Transfer-Encoding: identity with valid Content-Length still works
        st5, _, payload5 = _raw_http_post(
            srv.port,
            headers=[*base_headers, ("Connection", "close"), ("Transfer-Encoding", "identity")],
            body=body,
        )
        assert st5 == 200 and payload5["ok"] is True


def test_console_server_honest_fl_applied_for_take_keep_and_discard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = variations.TakesStore(persist=False)
    monkeypatch.setattr(variations, "get_takes_store", lambda: store)

    bridge_calls: list[tuple[str, dict[str, Any]]] = []

    class _OnlineBridge:
        def is_connected(self) -> bool:
            return True

        def call(self, action: str, **params: Any) -> dict[str, Any]:
            bridge_calls.append((action, dict(params)))
            if action == "patterns.list":
                return {"ok": True, "patterns": [{"index": 5, "name": "p1"}, {"index": 6, "name": "p2"}]}
            return {"ok": True}

    monkeypatch.setattr(bridge_client, "get_client", lambda: _OnlineBridge())

    # Batch 1: offline takes with NO live pattern_index -> fl_applied MUST be False even when bridge is connected!
    b_no_target = store.register_batch(
        kind="compose",
        label="no_live_target",
        takes=[
            {"label": "v1", "notes": [{"midi": 60, "time_bars": 0.0, "duration_bars": 0.5}], "note_count": 1},
            {"label": "v2", "notes": [{"midi": 62, "time_bars": 0.0, "duration_bars": 0.5}], "note_count": 1},
        ],
    )
    t_no_keep = b_no_target["takes"][0]["take_id"]
    t_no_disc = b_no_target["takes"][1]["take_id"]

    # Batch 2: live takes WITH owned_pattern + pattern_index -> fl_applied MUST be True when bridge succeeds!
    b_live = store.register_batch(
        kind="compose",
        label="live_patterns",
        takes=[
            {"label": "p1", "pattern_index": 5, "owned_pattern": True},
            {"label": "p2", "pattern_index": 6, "owned_pattern": True},
        ],
    )
    t_live_keep = b_live["takes"][0]["take_id"]
    t_live_disc = b_live["takes"][1]["take_id"]

    with console_server.ConsoleServer(port=0) as srv:
        disc_no_target = srv.dispatch("fl_take_discard", {"take_id": t_no_disc})
        assert disc_no_target["ok"] is True
        assert disc_no_target["cleared_pattern"] is None
        assert disc_no_target["fl_applied"] is False

        keep_no_target = srv.dispatch("fl_take_keep", {"take_id": t_no_keep, "discard_others": False})
        assert keep_no_target["ok"] is True
        assert keep_no_target["fl_applied"] is False

        disc_live = srv.dispatch("fl_take_discard", {"take_id": t_live_disc})
        assert disc_live["ok"] is True
        assert disc_live["cleared_pattern"] == 6
        assert disc_live["fl_applied"] is True

        keep_live = srv.dispatch("fl_take_keep", {"take_id": t_live_keep, "discard_others": False})
        assert keep_live["ok"] is True
        assert keep_live["fl_applied"] is True
        assert any(a == "patterns.select" and p.get("index") == 5 for a, p in bridge_calls)
        assert any(a == "patterns.clear" and p.get("index") == 6 for a, p in bridge_calls)


# ---------------------------------------------------------------------------
# 4. P2 UX: prompts.py genre mapping, server.py non-blocking & instructions, meta.py docstring
# ---------------------------------------------------------------------------


def test_prompts_make_beat_maps_every_genre_to_valid_flp_sketch_beat_style(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv("FLMCP_TOOLSETS", "compact")
    monkeypatch.delenv("FLMCP_DISABLE_TOOLS", raising=False)

    expected_mappings = {
        "drill": "uk_drill",
        "drum_and_bass": "dnb",
        "lofi": "lofi",
        "lo_fi": "lofi",
        "hip_hop": "boom_bap",
        "boombap": "boom_bap",
        "deep_house": "house",
        "tech_house": "house",
        "rnb": "rnb_neosoul",
        "pop": "house",
        "trap": "trap",
        "house": "house",
        "boom_bap": "boom_bap",
        "dark_trap": "dark_trap",
        "uk_drill": "uk_drill",
        "dnb": "dnb",
    }
    for raw_genre, expected_style in expected_mappings.items():
        assert prompts._sketch_style_for_genre(raw_genre) == expected_style

    all_genres = tuple(dict.fromkeys((*prompts.DRUM_GENRES, *expected_mappings.keys(), "ambient_custom")))
    style_re = re.compile(r'"style":\s*[\'"]([a-z0-9_]+)[\'"]')

    async def exercise() -> None:
        async with Client(build_app()) as client:
            seen_styles: set[str] = set()
            for genre in all_genres:
                text = (
                    await client.get_prompt("make_beat", {"genre": genre, "bpm": "140", "bars": "4"})
                ).messages[0].content.text
                m = style_re.search(text)
                assert m is not None, f"Missing style in make_beat prompt for {genre!r}"
                emitted = m.group(1)
                assert emitted in flp_builder.SKETCH_STYLES, (
                    f"make_beat({genre!r}) emitted invalid flp_sketch_beat style {emitted!r}"
                )
                seen_styles.add(emitted)

            # Verify every emitted style validates cleanly end-to-end through fl_flp(action="flp_sketch_beat")
            for st in sorted(seen_styles):
                res = await client.call_tool(
                    "fl_flp",
                    {
                        "action": "flp_sketch_beat",
                        "args": {
                            "output_path": str(tmp_path / f"beat_{st}.flp"),
                            "style": st,
                            "bars": 4,
                            "dry_run": True,
                        },
                    },
                )
                assert not res.is_error, f"style={st!r} failed: {res.content[0].text}"
                assert res.structured_content["dry_run"] is True

    run(exercise)


def test_server_non_blocking_tx_arrange_flp_aliases_instructions_and_meta_docstring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_new_offline = (
        "project_tx_begin",
        "project_tx_queue",
        "project_tx_preview",
        "project_tx_abort",
        "project_tx_status",
    )
    for name in expected_new_offline:
        assert name in OFFLINE_NON_BLOCKING_TOOLS
        assert _is_non_blocking_tool_call(name, {}) is True
        short = name.removeprefix("project_")
        assert _is_non_blocking_tool_call("fl_flp", {"action": short}) is True
        assert _is_non_blocking_tool_call("fl_project", {"action": short}) is True

    # `project_arrange_song` is argument-aware: offline/preview stays non-blocking, while commit=True acquires lock
    assert "project_arrange_song" not in OFFLINE_NON_BLOCKING_TOOLS
    assert _is_non_blocking_tool_call("project_arrange_song", {}) is True
    assert _is_non_blocking_tool_call("project_arrange_song", {"commit": True}) is False
    assert _is_non_blocking_tool_call("fl_flp", {"action": "arrange_song"}) is True
    assert _is_non_blocking_tool_call("fl_flp", {"action": "arrange_song", "args": {"commit": True}}) is False
    assert _is_non_blocking_tool_call("fl_project", {"action": "arrange_song"}) is True

    # `project_tx_commit` probes live FL `project.changedFlag` and may reopen FL, so it stays serialized
    assert "project_tx_commit" not in OFFLINE_NON_BLOCKING_TOOLS
    assert _is_non_blocking_tool_call("project_tx_commit", {"tx_id": "tx-1"}) is False
    assert _is_non_blocking_tool_call("fl_flp", {"action": "tx_commit", "args": {"tx_id": "tx-1"}}) is False

    for stripped in ("sketch_beat", "preview", "build", "arrange", "add_automation"):
        assert _is_non_blocking_tool_call("fl_flp", {"action": stripped}) is True
        assert _is_non_blocking_tool_call("fl_project", {"action": stripped}) is True

    # Live actions still require fl_state_lock
    assert _is_non_blocking_tool_call("fl_project", {"action": "save"}) is False
    assert _is_non_blocking_tool_call("fl_flp", {"action": "sync_handoff"}) is False
    assert _is_non_blocking_tool_call("fl_mixer", {"action": "count"}) is False

    app = build_app(toolsets="all")
    inst = app.instructions or ""
    assert "fl_project(action='setup', args={'action': 'self_test', 'test_audio_loopback': True})" in inst
    assert 2_000 <= len(inst) <= 2_900

    async def check_meta_doc() -> None:
        async with Client(app) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            sc = tools["fl_session_console"]
            inc_desc = sc.input_schema["properties"]["include_html"]["description"]
            assert "(about 115 KB)" in inc_desc
            assert "(about 30 KB)" not in inc_desc

    run(check_meta_doc)


# ---------------------------------------------------------------------------
# 5. POSIX Compatibility Simulation (macOS / Linux without get_last_error or winreg)
# ---------------------------------------------------------------------------


def test_posix_simulation_win32_toolhelp_and_setup_sha_tests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import importlib.util

    v21_path = Path(__file__).with_name("test_search_and_ux_v21.py")
    spec = importlib.util.spec_from_file_location("_mp3_test_search_and_ux_v21", v21_path)
    assert spec is not None and spec.loader is not None
    v21 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v21)

    # Simulate macOS/Linux where ctypes.get_last_error does not exist
    monkeypatch.delattr(ctypes, "get_last_error", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    v21.test_cli_win32_toolhelp_error_checking_and_tasklist_fallback(monkeypatch)

    # Simulate macOS/Linux where `import winreg` raises ModuleNotFoundError
    monkeypatch.setitem(sys.modules, "winreg", None)
    v21.test_setup_service_sha_mismatch_message_and_compact_next_steps(monkeypatch, tmp_path)
