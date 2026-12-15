"""Tests for FL Studio offline mixer routing topology (ev 235 + ev 225 send levels)."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from fl_studio_mcp import flp_builder, flp_parser, flp_routing, flp_writer, paths

_FL_INSTALL = paths.fl_install_dir()
_FL_DATA = (_FL_INSTALL / "Data") if _FL_INSTALL is not None else Path("__missing__")
_NEWSTUFF = _FL_DATA / "Demo projects" / "NewStuff.flp"
_DRUM_MIX = _FL_DATA / "Templates" / "Utility" / "Drum mix" / "Drum mix.flp"
_HAS_FL_CORPUS = _NEWSTUFF.is_file()


def _pid(src: int, dst: int, *, modern: bool = True) -> int:
    plug_base = 0x7000 if modern else 0x2000
    send_base = 0x2000 if modern else 0x1F40
    return ((plug_base + (src << 6)) << 16) | (send_base + dst)


def _track_blocks(body: bytes) -> list[list[tuple[int, bytes]]]:
    blocks: list[list[tuple[int, bytes]]] = []
    cur: list[tuple[int, bytes]] | None = None
    for key, _pay, raw in flp_parser._iter_raw_events(memoryview(body)):
        if key == 236:
            cur = [(key, bytes(raw))]
            blocks.append(cur)
        elif key in (225, 133):
            cur = None
        elif cur is not None:
            cur.append((key, bytes(raw)))
    return blocks


def _build_legacy_mixer_body(track_count: int = 127, extra_ev225: bytes = b"") -> bytes:
    """Build a synthetic FL 20.9.2 FLdt body with full-length ev 235 arrays and 0x2000 ev 225."""
    enc = flp_writer._encode_event
    parts = [enc(199, b"20.9.2.2963\0")]
    for idx in range(track_count):
        is_edge = idx == 0 or idx == track_count - 1
        parts.append(enc(42, 0))
        parts.append(enc(236, struct.pack("<III", 0, 0x0C if is_edge else 0x4C, 0)))
        for slot in range(10):
            parts.append(enc(98, slot))
        routing = bytearray(track_count)
        if not is_edge:
            routing[0] = 1
        parts.append(enc(235, bytes(routing)))
        parts.append(enc(154, -1))
    # Track 1 volume (12800) + orphan disabled send stub (track 5 -> 100 = 0, typical FL 20)
    base_ev225 = (
        struct.pack("<III", 0, ((0x2000 + (1 << 6)) << 16) | 0x1FC0, 12800)
        + struct.pack("<III", 0, _pid(5, 100, modern=False), 0)
        + extra_ev225
    )
    parts.append(enc(225, base_ev225))
    parts.append(enc(133, 158))
    return b"".join(parts)


# ---------------------------------------------------------------------------
# build_ev235_routing & build_ev225_sends (Wave 2 fresh FLP helper APIs)
# ---------------------------------------------------------------------------

def test_build_ev235_routing_defaults_bus_send_sidechain_and_legacy():
    # Default routing: Master=0x00, inserts 1..6 = 0x01 (to Master), Current=0x00.
    default = flp_routing.build_ev235_routing(8, [])
    assert len(default) == 8
    assert default[0] == b"\x00"
    assert default[7] == b"\x00"
    for i in range(1, 7):
        assert default[i] == b"\x01"

    # Bus + send + sidechain topology:
    # - Track 1 (Kick): disconnect from Master, route to Drum Bus (5), sidechain to Bass (3)
    # - Track 2 (Snare): disconnect from Master, route to Drum Bus (5), send to Verb (6)
    # - Track 3 (Bass): stays on Master
    # - Track 5 (Drum Bus) & 6 (Verb): stay on Master
    routes = [
        {"src": 1, "dst": 0, "enabled": False},
        {"src": 1, "dst": 5},
        {"src": 1, "dst": 3, "sidechain": True},
        {"src": 2, "dst": 0, "enabled": False},
        {"src": 2, "dst": 5},
        {"src": 2, "dst": 6, "level": 0.4},
    ]
    built = flp_routing.build_ev235_routing(8, routes)
    assert built[0] == b"\x00"
    assert built[1] == bytes([0, 0, 0, 1, 0, 1])      # dst 3 & 5 only (len 6, trimmed)
    assert built[2] == bytes([0, 0, 0, 0, 0, 1, 1])   # dst 5 & 6 only (len 7, trimmed)
    assert built[3] == b"\x01"
    assert built[5] == b"\x01"
    assert built[6] == b"\x01"
    assert built[7] == b"\x00"

    # Full-length legacy arrays (trimmed=False)
    full = flp_routing.build_ev235_routing(8, routes, trimmed=False)
    assert all(len(b) == 8 for b in full)
    assert full[1] == bytes([0, 0, 0, 1, 0, 1, 0, 0])

    # default_to_master=False starts empty
    sparse = flp_routing.build_ev235_routing(6, [{"src": 1, "dst": 0}], default_to_master=False)
    assert sparse[1] == b"\x01"
    assert sparse[2] == b"\x00"

    # Companion build_ev225_sends encodes only explicit levels (sidechain 0 & 0.4 = 6400)
    ev225 = flp_routing.build_ev225_sends(routes, track_count=8)
    recs = [struct.unpack_from("<III", ev225, i) for i in range(0, len(ev225), 12)]
    assert recs == [
        (0, _pid(1, 3, modern=True), 0),
        (0, _pid(2, 6, modern=True), 6400),
    ]
    ev225_leg = flp_routing.build_ev225_sends(routes, target_version=(20, 9, 2), track_count=8)
    recs_leg = [struct.unpack_from("<III", ev225_leg, i) for i in range(0, len(ev225_leg), 12)]
    assert recs_leg == [
        (0, _pid(1, 3, modern=False), 0),
        (0, _pid(2, 6, modern=False), 6400),
    ]


# ---------------------------------------------------------------------------
# decode_mixer_routing & apply_mixer_routing round-trips
# ---------------------------------------------------------------------------

def test_apply_and_decode_buses_sends_and_sidechains_on_fresh_flp(tmp_path):
    flp_path = tmp_path / "mix.flp"
    flp_builder.build_flp(
        flp_path,
        tempo=128.0,
        channels=[
            {"name": "Kick", "kind": "sampler", "mixer_track": 1},
            {"name": "Snare", "kind": "sampler", "mixer_track": 2},
            {"name": "Bass", "kind": "sampler", "mixer_track": 3},
        ],
        mixer_tracks={"1": "Kick", "2": "Snare", "3": "Bass", "10": "Drum Bus", "11": "Reverb"},
        dry_run=False,
    )
    raw_flp = flp_path.read_bytes()
    dt_len = struct.unpack_from("<I", raw_flp, 18)[0]
    body = raw_flp[22:22 + dt_len]

    before = flp_routing.decode_mixer_routing(body)
    assert before["track_count"] == 18
    assert before["insert_count"] == 16
    assert before["plug_base"] == 0x7000 and before["send_base"] == 0x2000
    assert len(before["routes"]) == 16
    assert all(r["dst"] == 0 and r["level"] is None and not r["sidechain"] for r in before["routes"])

    patched_body = flp_routing.apply_mixer_routing(
        body,
        [
            {"src": 1, "dst": 0, "enabled": False},
            {"src": 1, "dst": 10},                        # Kick -> Drum Bus (default unity)
            {"src": 1, "dst": 3, "sidechain": True},      # Kick -> Bass (0.0 sidechain)
            {"src": 2, "dst": 0, "enabled": False},
            {"src": 2, "dst": 10, "level": 0.8},          # Snare -> Drum Bus (explicit 0.8 = 12800)
            {"src": 2, "dst": 11, "level": 0.35},         # Snare -> Reverb (35% = 5600)
            {"src": 10, "dst": 11, "level": 1.0},         # Drum Bus -> Reverb (max = 16000)
        ],
    )
    after = flp_routing.decode_mixer_routing(patched_body)
    assert after["by_track"][0] == []
    assert after["by_track"][17] == []
    assert after["by_track"][1] == [
        {"src": 1, "dst": 3, "enabled": True, "level": 0.0, "sidechain": True},
        {"src": 1, "dst": 10, "enabled": True, "level": None, "sidechain": False},
    ]
    assert after["by_track"][2] == [
        {"src": 2, "dst": 10, "enabled": True, "level": 0.8, "sidechain": False},
        {"src": 2, "dst": 11, "enabled": True, "level": 0.35, "sidechain": False},
    ]
    assert after["by_track"][10] == [
        {"src": 10, "dst": 0, "enabled": True, "level": None, "sidechain": False},
        {"src": 10, "dst": 11, "enabled": True, "level": 1.0, "sidechain": False},
    ]

    # Disconnecting the sidechain removes its ev 225 record; re-enabling as normal route removes 0-level too.
    cleared_body = flp_routing.apply_mixer_routing(
        patched_body,
        [
            {"src": 1, "dst": 3, "enabled": False},
            {"src": 2, "dst": 10, "enabled": True},  # reset explicit 0.8 -> default None
        ],
    )
    cleared = flp_routing.decode_mixer_routing(cleared_body)
    assert cleared["by_track"][1] == [{"src": 1, "dst": 10, "enabled": True, "level": None, "sidechain": False}]
    assert cleared["by_track"][2] == [
        {"src": 2, "dst": 10, "enabled": True, "level": None, "sidechain": False},
        {"src": 2, "dst": 11, "enabled": True, "level": 0.35, "sidechain": False},
    ]

    # Full container round-trip parses cleanly through flp_parser._inspect()
    patched_flp = flp_routing.apply_mixer_routing(
        raw_flp, [{"src": 1, "dst": 3, "sidechain": True}]
    )
    assert patched_flp[:4] == b"FLhd"
    inspected = flp_parser._inspect(patched_flp)
    assert inspected["ok"] and not inspected["warnings"]
    assert flp_routing.decode_mixer_routing(patched_flp)["by_track"][1][1]["sidechain"] is True


def test_preserves_untouched_tracks_fx_slots_and_ev225_byte_for_byte(tmp_path):
    ev212 = bytes(52)
    state = bytes(range(48))
    # Chain with track volume + slot mix + plugin param in ev 225
    chain_ev225 = (
        struct.pack("<III", 0, ((0x7000 + (0 << 6)) << 16) | 0x1FC0, 11000)
        + struct.pack("<III", 0, ((0x7000 + (0 << 6) + 0) << 16) | 0x1F01, 9600)
        + struct.pack("<III", 0, ((0x7000 + (0 << 6) + 0) << 16) | 3, 777)
    )
    chain = {
        "slots": [{"slot": 0, "plugin": "Fruity Limiter", "ev212": ev212, "ev213": state}],
        "ev225_raw": chain_ev225,
    }
    flp_path = tmp_path / "with_fx.flp"
    flp_builder.build_flp(
        flp_path,
        channels=[{"name": "Kick", "kind": "sampler", "mixer_track": 1}],
        mixer_chains={"1": chain, "4": chain},
        dry_run=False,
    )
    raw = flp_path.read_bytes()
    body = raw[22:22 + struct.unpack_from("<I", raw, 18)[0]]

    # Empty routes list is a strict byte-for-byte no-op.
    assert flp_routing.apply_mixer_routing(body, []) == body

    # Patch ONLY track 1 (add sidechain to 4); keep tracks 0, 2..17 untouched!
    patched = flp_routing.apply_mixer_routing(
        body, [{"src": 1, "dst": 4, "sidechain": True}]
    )
    before_blocks = _track_blocks(body)
    after_blocks = _track_blocks(patched)
    assert len(before_blocks) == len(after_blocks) == 18

    for t in range(18):
        if t == 1:
            # On track 1, every non-235 event (FX plugin, ev 236, ev 98, tails) is byte-for-byte identical!
            assert [ev for ev in before_blocks[1] if ev[0] != 235] == [ev for ev in after_blocks[1] if ev[0] != 235]
        else:
            assert after_blocks[t] == before_blocks[t], f"Untouched track {t} changed!"

    # Every original ev 225 record (volumes, slot mix, plugin params) stays verbatim at the front!
    old_225 = next(bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(body)) if k == 225)
    new_225 = next(bytes(p) for k, p, _ in flp_parser._iter_raw_events(memoryview(patched)) if k == 225)
    assert new_225[:len(old_225)] == old_225
    assert new_225[len(old_225):] == struct.pack("<III", 0, _pid(1, 4, modern=True), 0)


def test_inserts_ev235_when_missing_on_track_and_disconnects_all_routes():
    enc = flp_writer._encode_event
    # Track 1 has NO ev 235 initially (like FL 24.2.99.4720 unrouted track)
    body = b"".join([
        enc(199, b"24.2.99.4720\0"),
        enc(236, struct.pack("<III", 0, 0x0C, 0)), enc(98, 0), enc(165, 3),
        enc(236, struct.pack("<III", 0, 0x4C, 0)), enc(98, 0), enc(165, 3),
        enc(236, struct.pack("<III", 0, 0x4C, 0)), enc(98, 0), enc(235, b"\x01"), enc(165, 3),
        enc(236, struct.pack("<III", 0, 0x0C, 0)), enc(98, 0), enc(165, 3),
        enc(133, 158),
    ])
    patched = flp_routing.apply_mixer_routing(
        body,
        [
            {"src": 1, "dst": 2, "level": 0.5},
            {"src": 2, "dst": 0, "enabled": False},  # track 2 now has zero outgoing routes -> b"\x00"
        ],
    )
    blocks = _track_blocks(patched)
    # Track 1 received ev 235 right after ev 98 and before ev 165
    assert [k for k, _ in blocks[1]] == [236, 98, 235, 165]
    assert flp_routing.decode_mixer_routing(patched)["by_track"][1] == [
        {"src": 1, "dst": 2, "enabled": True, "level": 0.5, "sidechain": False}
    ]
    assert flp_routing.decode_mixer_routing(patched)["by_track"][2] == []
    # Track 2's ev 235 payload is b"\x00"
    ev235_tr2 = next(p for k, p in blocks[2] if k == 235)
    assert ev235_tr2 == enc(235, b"\x00")


def test_legacy_fl20_routing_decode_and_apply():
    extra = struct.pack("<III", 0, _pid(70, 5, modern=False), 8000)
    body = _build_legacy_mixer_body(127, extra_ev225=extra)
    # Orphan disabled ev 225 stub (5 -> 100 = 0) and (70 -> 5 = 8000) must NOT appear as enabled routes
    dec = flp_routing.decode_mixer_routing(body)
    assert dec["plug_base"] == 0x2000 and dec["send_base"] == 0x1F40
    assert dec["by_track"][5] == [{"src": 5, "dst": 0, "enabled": True, "level": None, "sidechain": False}]
    assert dec["by_track"][70] == [{"src": 70, "dst": 0, "enabled": True, "level": None, "sidechain": False}]

    # Route track 70 -> track 5 at 0.5 and sidechain 1 -> 70
    patched = flp_routing.apply_mixer_routing(
        body,
        [
            {"src": 70, "dst": 5, "level": 0.5},
            {"src": 1, "dst": 70, "sidechain": True},
        ],
    )
    # Legacy ev 235 payloads stay full 127 bytes!
    blocks = _track_blocks(patched)
    ev235_1 = next(raw for k, raw in blocks[1] if k == 235)
    assert len(ev235_1) == 1 + 1 + 127  # key(1) + varint len(1) + 127 bytes
    dec2 = flp_routing.decode_mixer_routing(patched)
    assert {"src": 70, "dst": 5, "enabled": True, "level": 0.5, "sidechain": False} in dec2["by_track"][70]
    assert {"src": 1, "dst": 70, "enabled": True, "level": 0.0, "sidechain": True} in dec2["by_track"][1]


def test_atomic_direction_reversal_avoids_false_cycle(tmp_path):
    flp_path = tmp_path / "rev.flp"
    flp_builder.build_flp(flp_path, dry_run=False)
    body = flp_path.read_bytes()[22:]
    step1 = flp_routing.apply_mixer_routing(body, [{"src": 1, "dst": 2}])
    # Atomically reverse 1 -> 2 into 2 -> 1
    step2 = flp_routing.apply_mixer_routing(
        step1,
        [{"src": 1, "dst": 2, "enabled": False}, {"src": 2, "dst": 1, "enabled": True}],
    )
    dec = flp_routing.decode_mixer_routing(step2)
    assert (1, 2) not in {(r["src"], r["dst"]) for r in dec["routes"]}
    assert (2, 1) in {(r["src"], r["dst"]) for r in dec["routes"]}


# ---------------------------------------------------------------------------
# Validation, bounds checks, Master/Current guards & cycle detection
# ---------------------------------------------------------------------------

def test_cycle_detection_and_bounds_validation(tmp_path):
    flp_path = tmp_path / "val.flp"
    flp_builder.build_flp(flp_path, dry_run=False)  # 18 tracks: 0=Master, 1..16=inserts, 17=Current
    body = flp_path.read_bytes()[22:]

    # Self-loop
    with pytest.raises(ValueError, match="itself"):
        flp_routing.apply_mixer_routing(body, [{"src": 1, "dst": 1}])
    with pytest.raises(ValueError, match="itself"):
        flp_routing.build_ev235_routing(8, [{"src": 2, "dst": 2}])

    # 2-node cycle A -> B -> A
    with pytest.raises(ValueError, match=r"feedback cycle.*1 -> 2 -> 1"):
        flp_routing.apply_mixer_routing(body, [{"src": 1, "dst": 2}, {"src": 2, "dst": 1}])
    with pytest.raises(ValueError, match=r"feedback cycle.*1 -> 2 -> 1"):
        flp_routing.build_ev235_routing(8, [{"src": 1, "dst": 2}, {"src": 2, "dst": 1}])

    # 3-node cycle 1 -> 2 -> 3 -> 1
    with pytest.raises(ValueError, match=r"feedback cycle.*1 -> 2 -> 3 -> 1"):
        flp_routing.apply_mixer_routing(
            body, [{"src": 1, "dst": 2}, {"src": 2, "dst": 3}, {"src": 3, "dst": 1}]
        )

    # Cycle formed with an already-existing route in the FLP!
    with_existing = flp_routing.apply_mixer_routing(body, [{"src": 2, "dst": 3}, {"src": 3, "dst": 4}])
    with pytest.raises(ValueError, match=r"feedback cycle.*2 -> 3 -> 4 -> 2"):
        flp_routing.apply_mixer_routing(with_existing, [{"src": 4, "dst": 2}])

    # Master track 0 cannot route OUT to an insert
    with pytest.raises(ValueError, match="Master track"):
        flp_routing.apply_mixer_routing(body, [{"src": 0, "dst": 1}])
    with pytest.raises(ValueError, match="Master track"):
        flp_routing.build_ev235_routing(8, [{"src": 0, "dst": 1}])

    # Hidden Current track (17) cannot be src OR dst
    with pytest.raises(ValueError, match="Current track"):
        flp_routing.apply_mixer_routing(body, [{"src": 17, "dst": 0}])
    with pytest.raises(ValueError, match="Current track"):
        flp_routing.apply_mixer_routing(body, [{"src": 1, "dst": 17}])

    # Out-of-bounds indices & bools
    for bad_spec in (
        {"src": -1, "dst": 0},
        {"src": 18, "dst": 0},
        {"src": 1, "dst": 18},
        {"src": True, "dst": 0},
        {"src": 1, "dst": False},
    ):
        with pytest.raises(ValueError):
            flp_routing.apply_mixer_routing(body, [bad_spec])

    # Invalid levels and contradictory sidechain flags
    for bad_spec in (
        {"src": 1, "dst": 2, "level": -0.01},
        {"src": 1, "dst": 2, "level": 1.01},
        {"src": 1, "dst": 2, "level": float("nan")},
        {"src": 1, "dst": 2, "level": True},
        {"src": 1, "dst": 2, "sidechain": True, "enabled": False},
        {"src": 1, "dst": 2, "sidechain": True, "level": 0.5},
        {"src": 1, "dst": 2, "sidechain": "yes"},
    ):
        with pytest.raises(ValueError):
            flp_routing.apply_mixer_routing(body, [bad_spec])

    # Project with no mixer tracks rejected
    with pytest.raises(ValueError, match="no mixer tracks"):
        flp_routing.apply_mixer_routing(flp_writer._encode_event(199, b"26.1.0\0"), [{"src": 1, "dst": 0}])


# ---------------------------------------------------------------------------
# Optional FL Studio 2026 factory corpus verification (skipped offline in CI)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_FL_CORPUS, reason="FL Studio 2026 factory .flp corpus not installed")
def test_decode_newstuff_and_drum_mix_routing():
    ns = flp_routing.decode_mixer_routing(_NEWSTUFF.read_bytes())
    assert ns["track_count"] == 29
    assert ns["plug_base"] == 0x7000 and ns["send_base"] == 0x2000
    # Track 1 (KICK) routes to Master (unity) and sidechains to 11, 12, 14, 21!
    assert ns["by_track"][1] == [
        {"src": 1, "dst": 0, "enabled": True, "level": None, "sidechain": False},
        {"src": 1, "dst": 11, "enabled": True, "level": 0.0, "sidechain": True},
        {"src": 1, "dst": 12, "enabled": True, "level": 0.0, "sidechain": True},
        {"src": 1, "dst": 14, "enabled": True, "level": 0.0, "sidechain": True},
        {"src": 1, "dst": 21, "enabled": True, "level": 0.0, "sidechain": True},
    ]
    # Track 24 (Main Vox) sends to track 27 at 7983 / 16000
    vox_27 = next(r for r in ns["by_track"][24] if r["dst"] == 27)
    assert vox_27["level"] == pytest.approx(7983 / 16000.0)
    assert vox_27["sidechain"] is False

    # Exact byte-for-byte reproduction of all 29 ev 235 payloads in NewStuff.flp!
    raw_ns = _NEWSTUFF.read_bytes()
    orig_235 = [bytes(pay) for k, pay, _ in flp_parser._iter_raw_events(memoryview(raw_ns)[22:]) if k == 235]
    rebuilt_235 = flp_routing.build_ev235_routing(
        ns["track_count"], ns["routes"], default_to_master=False, trimmed=True
    )
    assert rebuilt_235 == orig_235 and len(orig_235) == 29

    if _DRUM_MIX.is_file():
        dm = flp_routing.decode_mixer_routing(_DRUM_MIX.read_bytes())
        assert dm["track_count"] == 18
        snare_verb = next(r for r in dm["by_track"][2] if r["dst"] == 6)
        assert snare_verb["level"] == pytest.approx(8006 / 16000.0)
        kick_bus = next(r for r in dm["by_track"][1] if r["dst"] == 7)
        assert kick_bus["level"] is None and not kick_bus["sidechain"]


@pytest.mark.skipif(not _HAS_FL_CORPUS, reason="FL Studio 2026 factory .flp corpus not installed")
def test_decode_all_factory_flp_mixer_routing():
    flps = sorted(_FL_DATA.rglob("*.flp"))
    assert len(flps) >= 100
    total_routes = 0
    total_sidechains = 0
    for path in flps:
        info = flp_routing.decode_mixer_routing(path.read_bytes())
        assert info["track_count"] >= 18
        assert info["by_track"][0] == []
        assert info["by_track"][info["track_count"] - 1] == []
        adj = {t: {r["dst"] for r in rs} for t, rs in info["by_track"].items()}
        flp_routing._check_acyclic(adj, info["track_count"])
        for r in info["routes"]:
            total_routes += 1
            if r["sidechain"]:
                assert r["level"] == 0.0
                total_sidechains += 1
            elif r["level"] is not None:
                assert 0.0 < r["level"] <= 1.0
    assert total_routes >= 50_000
    assert total_sidechains >= 15_000
