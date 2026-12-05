"""Mixer: track volume/pan/mute/solo/arm/name/color/stereo-sep/routes/FX slots."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import math
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from .. import fx_chains, fx_intents, mix_doctor, mix_session
from ..bridge_client import get_client
from ._meta import ToolRegistrar

try:
    from re import _compiler as _regex_compiler
    from re import _parser as _regex_parser
except ImportError:  # Python 3.10
    import sre_compile as _regex_compiler
    import sre_parse as _regex_parser

PEAK_SAMPLE_INTERVAL = 0.05
METER_SETTLE = 0.3  # after a start, the meters still hold the last level heard


def _watch_peaks(seconds: float, play: bool) -> tuple[dict[int, float], dict[int, str], int, bool]:
    """Sample mixer.peaks for `seconds`, holding each track's loudest linear peak."""
    seconds = min(120.0, max(1.0, float(seconds)))
    client = get_client()
    started = False
    if play and not client.call("transport.status").get("is_playing"):
        client.call("transport.start")
        started = True
    held: dict[int, float] = {}
    names: dict[int, str] = {}
    samples = 0
    begin = time.monotonic()
    try:
        while time.monotonic() - begin < seconds:
            result = client.call("mixer.peaks", include_silent=False)
            if not started or time.monotonic() - begin >= METER_SETTLE:
                samples += 1
                for t in result.get("tracks", []):
                    level = max(float(t.get("left") or 0), float(t.get("right") or 0))
                    held[t["track"]] = max(held.get(t["track"], 0.0), level)
                    names[t["track"]] = t.get("name")
            time.sleep(PEAK_SAMPLE_INTERVAL)
    finally:
        if started:
            client.call("transport.stop")
    return held, names, samples, started


@contextmanager
def _section(start_bar, end_bar):
    if start_bar is None and end_bar is None:
        yield {}, False
        return
    start = 1 if start_bar is None else start_bar
    if not math.isfinite(start) or start < 1 or (end_bar is not None and
            (not math.isfinite(end_bar) or end_bar <= start)):
        raise ValueError("Use 1-based bars with end_bar greater than start_bar")
    client = get_client()
    status = client.call("transport.status")
    if status["is_recording"]:
        raise ValueError("Stop recording before auditioning a section")
    selection = client.call("arrangement.selectionStatus")
    was_playing = status["is_playing"]
    info = {"start_bar": start, "end_bar": end_bar, "looped": False}
    with ExitStack() as cleanup:
        if was_playing:
            client.call("transport.stop")
            cleanup.callback(client.call, "transport.start")
        cleanup.callback(client.call, "transport.setPosition", unit="ticks", position=status["position_ticks"])
        if status["loop_mode"] != "song":
            cleanup.callback(client.call, "transport.setLoopMode", mode=status["loop_mode"])
            client.call("transport.setLoopMode", mode="song")
        if selection["can_set"]:
            if selection["active"]:
                cleanup.callback(client.call, "arrangement.setSelection", start_tick=selection["start_tick"],
                                 end_tick=selection["end_tick"])
            else:
                cleanup.callback(client.call, "arrangement.clearSelection")
            if end_bar is None:
                client.call("arrangement.clearSelection")
            else:
                result = client.call("arrangement.setSelection", start_bar=start, end_bar=end_bar)
                if not result.get("active"):
                    raise ValueError("FL did not activate the requested playlist selection")
                info["looped"] = True
        elif end_bar is not None:
            info["note"] = "This FL build supports seeking only. The end bar is not looped."
        client.call("transport.setPosition", unit="ticks", position=round((start-1)*selection["ticks_per_bar"]))
        yield info, was_playing


def _stage_preset(preset: Path, data_system: str) -> Path | None:
    """Copy a preset to the temp folder when that is on FL's drive: FL loads presets only
    through a path relative to its Data/System folder, and none reaches another drive."""
    staging = Path(tempfile.gettempdir()) / "fLMCP presets"
    if not data_system or Path(data_system).drive.lower() != staging.drive.lower():
        return None
    staging.mkdir(parents=True, exist_ok=True)
    target = staging / preset.name
    shutil.copyfile(preset, target)
    return target


def _edit(action, **params):
    return {"action": action, "params": params}


def _run_edits(client, edits):
    results = []
    for offset in range(0, len(edits), 32):
        batch = edits[offset:offset + 32]
        try:
            rows = client.call_batch([(op["action"], op["params"]) for op in batch])
        except Exception as exc:
            return results + [{**op, "ok": False, "error": str(exc)} for op in batch]
        if len(rows) != len(batch):
            return results + [{**op, "ok": False, "error": "Incomplete bridge batch response"} for op in batch]
        for op, row in zip(batch, rows):
            payload = row.get("result") or {}
            ok = bool(row.get("ok")) and payload.get("ok") is not False
            if op["action"] == "mixer.route" and payload.get("active") is not None:
                ok = ok and bool(payload["active"]) == op["params"]["enabled"]
            results.append({**op, **row, "ok": ok})
    return results


def _default_name(track):
    return track.get("name") in (None, "", f"Insert {track['index']}")


def _active_insert(track, fed, destinations):
    i = track["index"]
    return i > 0 and (i in fed or i in destinations or track.get("customized")
                      or not _default_name(track) or track.get("sends") not in (None, [0]))


def _destinations(tracks):
    return {dst for t in tracks.values() for dst in t.get("sends") or [] if dst != 0}


_PREFLIGHT_BULK_PATTERN = ContextVar("preflight_bulk_pattern", default=None)
_BULK_ATOMS = {"LITERAL", "NOT_LITERAL", "ANY", "IN", "CATEGORY"}
_BULK_REPEATS = {"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"}


class _BulkMatcher:
    __slots__ = ("_matchers",)

    def __init__(self, matchers):
        self._matchers = tuple(matchers)

    def search(self, text: str) -> bool:
        return any(match(text) for match in self._matchers)


def _bulk_subpattern(flags, items):
    state = _regex_parser.State()
    state.flags = flags
    return _regex_parser.SubPattern(state, list(items))


def _strip_bulk_groups(nodes, flags):
    cleaned = []
    for op, arg in nodes:
        kind = str(op)
        if kind == "SUBPATTERN":
            _, add_flags, del_flags, inner = arg
            inner_clean = _strip_bulk_groups(inner, (flags | add_flags) & ~del_flags)
            if add_flags or del_flags:
                cleaned.append((op, (None, add_flags, del_flags, _bulk_subpattern(flags, inner_clean))))
            else:
                cleaned.extend(inner_clean)
        elif kind in _BULK_REPEATS:
            minimum, maximum, body = arg
            cleaned.append((op, (minimum, maximum, _bulk_subpattern(flags, _strip_bulk_groups(body, flags)))))
        else:
            cleaned.append((op, arg))
    return cleaned


def _compile_fixed_sub(flags, items):
    if not items:
        return None, 0
    sub = _bulk_subpattern(flags, _strip_bulk_groups(items, flags))
    low, high = sub.getwidth()
    assert low == high
    return _regex_compiler.compile(sub, flags), low


def _expand_bulk_branches(nodes, flags):
    seqs = [[]]
    for op, arg in nodes:
        kind = str(op)
        if kind == "SUBPATTERN":
            _, add_flags, del_flags, inner = arg
            sub_seqs = _expand_bulk_branches(inner, (flags | add_flags) & ~del_flags)
            if add_flags or del_flags:
                wrapped = []
                for seq in sub_seqs:
                    tagged = []
                    for item in seq:
                        iop, iarg = item
                        if str(iop) in _BULK_REPEATS and iarg[0] != iarg[1]:
                            minimum, maximum, body = iarg
                            body_sub = _bulk_subpattern(flags, _strip_bulk_groups(body, flags))
                            tagged.append((iop, (minimum, maximum, _bulk_subpattern(flags, [(op, (None, add_flags, del_flags, body_sub))]))))
                        else:
                            item_sub = _bulk_subpattern(flags, _strip_bulk_groups([item], flags))
                            tagged.append((op, (None, add_flags, del_flags, item_sub)))
                    wrapped.append(tagged)
                sub_seqs = wrapped
            seqs = [left + right for left in seqs for right in sub_seqs]
        elif kind == "BRANCH":
            expanded = []
            for branch in arg[1]:
                for right in _expand_bulk_branches(branch, flags):
                    for left in seqs:
                        expanded.append(left + right)
            seqs = expanded
        else:
            for seq in seqs:
                seq.append((op, arg))
    return seqs


def _make_bulk_branch_matcher(items, flags):
    maxrepeat = _regex_parser.MAXREPEAT
    var_positions = [i for i, (op, arg) in enumerate(items)
                     if str(op) in _BULK_REPEATS and arg[0] != arg[1]]
    if not var_positions:
        rx, _ = _compile_fixed_sub(flags, items)
        return (lambda s, rx=rx: rx.search(s) is not None) if rx is not None else (lambda _s: True)

    idx = var_positions[0]
    p_items = items[:idx]
    _, (min_r, max_r, body) = items[idx]
    s_items = items[idx + 1:]

    clean_body = _strip_bulk_groups(body, flags)
    rx_p, wp = _compile_fixed_sub(flags, p_items)
    rx_s, _ = _compile_fixed_sub(flags, s_items)
    rx_r, wr = _compile_fixed_sub(flags, clean_body)
    if wr == 0:
        rx_ps, _ = _compile_fixed_sub(flags, p_items + s_items)
        return (lambda s, rx=rx_ps: rx.search(s) is not None) if rx_ps is not None else (lambda _s: True)

    rx_ps = _compile_fixed_sub(flags, p_items + s_items)[0] if min_r == 0 else None
    if rx_s is None:
        if min_r == 0:
            return (lambda s, rx=rx_p: rx.search(s) is not None) if rx_p is not None else (lambda _s: True)
        fixed = p_items + [(_regex_parser.MAX_REPEAT, (min_r, min_r, _bulk_subpattern(flags, clean_body)))]
        rx_pr, _ = _compile_fixed_sub(flags, fixed)
        return lambda s, rx=rx_pr: rx.search(s) is not None

    m1 = max(1, min_r)
    if wr == 1:
        rx_run = _regex_compiler.compile(
            _bulk_subpattern(flags, [(_regex_parser.MAX_REPEAT, (1, maxrepeat, _bulk_subpattern(flags, clean_body)))]),
            flags,
        )
        is_dot = len(clean_body) == 1 and str(clean_body[0][0]) == "ANY"
        dotall = bool(flags & re.DOTALL)

        def match_w1(s: str) -> bool:
            if rx_p is not None:
                mp0 = rx_p.search(s)
                if mp0 is None:
                    return False
                p_min_end = mp0.end()
            else:
                p_min_end = 0
            if rx_s.search(s, p_min_end + min_r) is None:
                return False
            if min_r == 0 and (rx_ps is None or rx_ps.search(s) is not None):
                return True
            if is_dot and max_r == maxrepeat and (dotall or "\n" not in s):
                return rx_s.search(s, p_min_end + m1) is not None
            for run in rx_run.finditer(s, p_min_end):
                rs, re_ = run.span()
                if re_ - rs < m1:
                    continue
                if rx_p is None:
                    ms = rx_s.search(s, rs + m1)
                    if ms is not None and ms.start() <= re_:
                        return True
                else:
                    if wp > re_ - m1:
                        continue
                    mp = rx_p.search(s, max(0, rs - wp))
                    if mp is None or mp.end() > re_ - m1:
                        continue
                    if max_r == maxrepeat:
                        ms = rx_s.search(s, mp.end() + m1)
                        if ms is not None and ms.start() <= re_:
                            return True
                    else:
                        while mp is not None and mp.end() <= re_ - m1:
                            end = mp.end()
                            ms = rx_s.search(s, end + m1)
                            if ms is None or ms.start() > re_:
                                break
                            if ms.start() - end <= max_r:
                                return True
                            next_start = max(mp.start() + 1, ms.start() - max_r - wp)
                            mp = rx_p.search(s, next_start)
            return False

        return match_w1

    rx_rs, _ = _compile_fixed_sub(flags, clean_body + s_items)

    def match_wn(s: str) -> bool:
        if rx_p is not None:
            mp0 = rx_p.search(s)
            if mp0 is None:
                return False
            p_min_end = mp0.end()
        else:
            p_min_end = 0
        if rx_s.search(s, p_min_end + min_r * wr) is None:
            return False
        if min_r == 0 and (rx_ps is None or rx_ps.search(s) is not None):
            return True
        n = len(s)
        pos = p_min_end + (m1 - 1) * wr
        visited_fail = set()
        while pos <= n:
            mrs = rx_rs.search(s, pos)
            if mrs is None:
                break
            cur = mrs.start()
            pos = cur + 1
            reps = 1
            if reps >= m1:
                if rx_p is None:
                    return True
                if cur >= wp:
                    mp = rx_p.match(s, cur - wp)
                    if mp is not None and mp.end() == cur:
                        return True
            cur0 = cur
            while cur - wr >= p_min_end and (max_r == maxrepeat or reps < max_r):
                if max_r == maxrepeat and reps >= m1 and cur in visited_fail:
                    break
                if rx_r.match(s, cur - wr) is None:
                    break
                cur -= wr
                reps += 1
                if reps >= m1:
                    if rx_p is None:
                        return True
                    if cur >= wp:
                        mp = rx_p.match(s, cur - wp)
                        if mp is not None and mp.end() == cur:
                            return True
            if max_r == maxrepeat:
                mark = cur0 - (m1 - 1) * wr
                while mark >= cur:
                    visited_fail.add(mark)
                    mark -= wr
        return False

    return match_wn


def _compile_bulk_pattern(name_pattern):
    if name_pattern is None:
        return None
    if len(name_pattern) > 200:
        raise ValueError("name_pattern must be at most 200 characters")
    try:
        tree = _regex_parser.parse(name_pattern, re.IGNORECASE)
    except re.error:
        return None  # Invalid regex syntax can still match a literal track name.
    except OverflowError as exc:
        raise ValueError("name_pattern contains an oversized quantifier") from exc

    def only_atoms(nodes):
        for op, arg in nodes:
            kind = str(op)
            if kind in _BULK_ATOMS:
                continue
            if kind == "SUBPATTERN" and only_atoms(arg[-1]):
                continue
            return False
        return True

    def inspect(nodes):
        variable_repeats = 0
        alternatives = 1
        for op, arg in nodes:
            kind = str(op)
            if kind in _BULK_ATOMS or kind == "AT":
                continue
            if kind == "SUBPATTERN":
                repeats, branches = inspect(arg[-1])
                variable_repeats += repeats
                alternatives *= branches
            elif kind == "BRANCH":
                branches = [inspect(branch) for branch in arg[1]]
                variable_repeats += max(repeats for repeats, _ in branches)
                alternatives *= sum(count for _, count in branches)
            elif kind in _BULK_REPEATS:
                minimum, maximum, body = arg
                variable_repeats += minimum != maximum
                if (minimum > 200 or (maximum != _regex_parser.MAXREPEAT and maximum > 200)
                        or not only_atoms(body)):
                    raise ValueError("name_pattern uses unsafe repetition. Repeat only character atoms or fixed sequences of character atoms, with explicit counts up to 200.")
            else:
                raise ValueError("name_pattern uses an unsupported regex construct. Backreferences, lookarounds, conditionals and atomic groups are not allowed.")
            if variable_repeats > 1:
                raise ValueError("name_pattern uses unsafe repetition. Use at most one variable quantifier per branch.")
            if alternatives > 64:
                raise ValueError("name_pattern has more than 64 combinations of regex alternatives")
        return variable_repeats, alternatives

    inspect(tree)
    flags = tree.state.flags
    branches = _expand_bulk_branches(tree, flags)
    return _BulkMatcher(_make_bulk_branch_matcher(branch, flags) for branch in branches)


def _bulk_match(tracks, indexes, name_pattern, regex):
    if indexes is not None:
        invalid = sorted(set(indexes) - tracks.keys())
        if invalid:
            raise ValueError(f"Mixer track indices out of range: {invalid}")
    literal = name_pattern.casefold() if name_pattern is not None else None
    matched = []
    for i, track in tracks.items():
        if indexes is not None and i not in indexes:
            continue
        name = track["name"][:256]
        if literal is None or literal in name.casefold() or (regex is not None and regex.search(name)):
            matched.append(track)
    return matched


def _solo_audible(tracks, indexes):
    downstream = {i: set(t.get("sends") or []) for i, t in tracks.items()}
    upstream = {i: {src for src, dst in downstream.items() if i in dst} for i in tracks}

    def reachable(graph):
        seen = set(indexes)
        pending = list(indexes)
        while pending:
            neighbors = graph.get(pending.pop(), set()) - seen
            seen.update(neighbors)
            pending.extend(neighbors)
        return seen

    sources = reachable(upstream)
    return sources | reachable(downstream)


def _organize_plan(channels, layout, route_channels, rename, color, create_buses):
    tracks = {t["index"]: t for t in layout["tracks"]}
    fed = {}
    for ch in channels:
        if ch.get("type") == 5:  # Automation clips carry no audio.
            continue
        fed.setdefault(ch["fx_track"], []).append(ch)
    destinations = _destinations(tracks)
    free = [i for i, t in sorted(tracks.items()) if i and not _active_insert(t, fed, destinations)
            and t.get("sends") == [0] and t.get("master_send_level") is not None
            and abs(t["master_send_level"] - 0.8) < .001 and not (t.get("is_solo") or t.get("is_muted"))]
    notes, edits, assignments, buses = [], [], [], []
    if not layout.get("routing_known") and (route_channels or create_buses):
        notes.append("FL cannot verify insert routing. Channel assignments and bus creation are skipped.")
        route_channels = create_buses = False
    if route_channels:
        for ch in fed.pop(0, []):
            if not free:
                notes.append(f"No verified free insert for channel {ch['index']} ({ch['name']}).")
                continue
            track = free.pop(0)
            assignments.append({"channel": ch["index"], "previous_fx_track": 0, "track": track})
            fed[track] = [ch]
    groups = {}
    for i, t in sorted(tracks.items()):
        if i == 0:
            continue
        sources = fed.get(i, [])
        names = list(dict.fromkeys(ch["name"].strip() for ch in sources if (ch.get("name") or "").strip()))
        if rename and names and _default_name(t):
            edits.append(_edit("mixer.setName", track=i, name=" / ".join(names)[:64]))
        roles = {mix_doctor.track_role(name) for name in names}
        role = mix_doctor.track_role(t["name"]) or (next(iter(roles)) if len(roles) == 1 else None)
        if not role:
            continue
        if color:
            role_color = layout["named_colors"][mix_doctor.ROLE_COLORS[role]]
            if t.get("color") != role_color:
                edits.append(_edit("mixer.setColor", track=i, color=role_color))
        if (create_buses and i not in destinations and not mix_doctor.is_bus_name(t["name"])
                and t.get("sends") == [0] and t.get("master_send_level") is not None
                and abs(t["master_send_level"] - 0.8) < .001):
            groups.setdefault(role, []).append(i)
    edits.extend(_edit("channels.routeToMixer", index=op["channel"], mixer_track=op["track"]) for op in assignments)
    for role, members in groups.items():
        if len(members) < 2:
            continue
        if not free:
            notes.append(f"No verified free insert for the {role} bus.")
            continue
        bus = free.pop(0)
        name = f"{role.title()} Bus"
        buses.append({"track": bus, "name": name, "role": role, "sources": members})
        edits.append(_edit("mixer.setName", track=bus, name=name))
        if color:
            edits.append(_edit("mixer.setColor", track=bus, color=layout["named_colors"][mix_doctor.ROLE_COLORS[role]]))
        edits.append(_edit("mixer.route", src_track=bus, dst_track=0, enabled=True))
    connects = [_edit("mixer.route", src_track=i, dst_track=bus["track"], enabled=True)
                for bus in buses for i in bus["sources"]]
    disconnects = [_edit("mixer.route", src_track=op["params"]["src_track"], dst_track=0, enabled=False)
                   for op in connects]
    return edits, connects, disconnects, assignments, buses, notes


def _verify_layout(edits, channels, layout):
    tracks = {t["index"]: t for t in layout["tracks"]}
    targets = {c["index"]: c["fx_track"] for c in channels}
    results = []
    for edit in edits:
        action, p = edit["action"], edit["params"]
        if action == "mixer.route":
            sends = tracks.get(p["src_track"], {}).get("sends")
            actual = p["dst_track"] in sends if sends is not None and layout.get("routing_known") else None
            expected = p["enabled"]
        elif action == "channels.routeToMixer":
            actual, expected = targets.get(p["index"]), p["mixer_track"]
        else:
            field = "name" if action == "mixer.setName" else "color"
            actual, expected = tracks.get(p["track"], {}).get(field), p[field]
        results.append({**edit, "actual": actual, "verified": actual == expected})
    return results


def register(tools: ToolRegistrar, describe_toolsets=None) -> None:
    @tools.read("Count Mixer Tracks")
    def mixer_count() -> dict[str, Any]:
        """Return total FL Studio Mixer track count (`count`, including Master at 0) and insert count (FL 2025.1+).

        Use to check valid Mixer track bounds before routing or editing—FL 2026 projects
        can have fewer than 125 inserts (default template has 16). Use `mixer_all_tracks`
        to list track names and fader levels. Read-only.
        """
        return get_client().call("mixer.count")

    @tools.read("Get Mixer Track Details")
    def mixer_track_info(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks; verify max index via `mixer_count`)."),
        ],
    ) -> dict[str, Any]:
        """Read gain (normalized and dB), pan, mute/solo/arm, stereo separation, and FX slots for one Mixer track.

        Use to inspect or verify a single Mixer track after edits; use `mixer_all_tracks`
        to overview all active inserts, `mixer_get_eq` for 3-band track EQ, or
        `mixer_fx_slots` for per-slot wet/dry mix and bypass switches. Raises if `track` is out of range.
        """
        return get_client().call("mixer.trackInfo", track=track)

    @tools.read("List Mixer Tracks")
    def mixer_all_tracks(
        include_empty: Annotated[
            bool,
            Field(description="If False (default), omit unnamed default-named inserts with default settings; set True to return every Mixer track."),
        ] = False,
    ) -> dict[str, Any]:
        """List FL Studio Mixer tracks with track indices (0 = Master), names, fader levels, and routing state.

        Use this or `project_snapshot` to resolve Mixer track names to numeric indices.
        Defaults to active/named tracks so responses stay compact; pass `include_empty=True`
        to locate free inserts for new routing. Read-only.
        """
        return get_client().call("mixer.allTracks", include_empty=include_empty)

    @tools.write("Set Mixer Track Volume", idempotent=True)
    def mixer_set_volume(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        volume: Annotated[
            float,
            Field(description="Normalized FL Studio fader position from 0.0 (-inf dB) to 1.0 (+5.6 dB), where 0.8 equals 0.0 dB unity."),
        ],
    ) -> dict[str, Any]:
        """Set a Mixer track's fader using FL Studio's normalized 0.0..1.0 position (0.8 = 0 dB unity).

        Prefer `mixer_set_volume_db` whenever working in decibels (it verifies exact dB
        readback); use this tool only when matching a raw normalized fader value or
        `channel_set_volume` for pre-mixer channel gain. Clamped to 0.0..1.0, undoable via
        `project_undo`; raises if `track` is out of range.
        """
        return get_client().call("mixer.setVolume", track=track, volume=volume)

    @tools.write("Set Mixer Track Pan", idempotent=True)
    def mixer_set_pan(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        pan: Annotated[
            float,
            Field(description="Stereo pan from -1.0 (hard left) through 0.0 (center) to +1.0 (hard right); clamped."),
        ],
    ) -> dict[str, Any]:
        """Set a Mixer track's stereo pan knob from -1.0 (left) to +1.0 (right).

        Use to pan a post-FX Mixer bus or insert track; use `channel_set_pan` to pan an
        instrument pre-FX in the Channel Rack, or `mixer_set_stereo_separation` to widen or
        collapse stereo width to mono. Undoable via `project_undo`; raises on invalid `track`.
        """
        return get_client().call("mixer.setPan", track=track, pan=pan)

    @tools.write("Mute or Unmute Mixer Track")
    def mixer_mute(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        muted: Annotated[
            Optional[bool],
            Field(description="True to mute the Mixer track, False to unmute, or None/omit to toggle its current mute state."),
        ] = None,
    ) -> dict[str, Any]:
        """Mute, unmute, or toggle an FL Studio Mixer track by index (0 = Master).

        Pass `muted=True/False` for deterministic state or omit (`None`) to toggle. Use
        `channel_mute` to mute a Channel Rack instrument, `playlist_mute_track` to mute a
        Playlist lane, or `mixer_solo` to isolate one Mixer track. Raises if `track` is invalid.
        """
        return get_client().call("mixer.mute", track=track, muted=muted)

    @tools.write("Solo or Unsolo Mixer Track")
    def mixer_solo(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        solo: Annotated[
            Optional[bool],
            Field(description="True to solo this Mixer track (muting other inserts), False to unsolo, or None/omit to toggle."),
        ] = None,
    ) -> dict[str, Any]:
        """Solo, unsolo, or toggle solo on an FL Studio Mixer track by index.

        Soloing mutes all other Mixer inserts until unsoloed (left-on solos are flagged by
        `mixer_diagnose`). Use `mixer_mute` to silence one track, `channel_solo` for a
        Channel Rack instrument, or `playlist_solo_track` for a Playlist lane. Raises if
        `track` is out of range.
        """
        return get_client().call("mixer.solo", track=track, solo=solo)

    @tools.write("Arm or Disarm Mixer Track")
    def mixer_arm(
        track: Annotated[
            int,
            Field(description="Mixer track index to arm or disarm for disk audio recording (0 = Master, 1..N = insert tracks)."),
        ],
        armed: Annotated[
            Optional[bool],
            Field(description="True to arm for audio recording, False to disarm, or None/omit to toggle arm state."),
        ] = None,
    ) -> dict[str, Any]:
        """Arm, disarm, or toggle disk-recording arm state on an FL Studio Mixer track.

        Controls which Mixer tracks render/record audio when recording in FL Studio; pair
        with `transport_record` to start/stop global recording. Raises a tool error if
        `track` is out of range.
        """
        return get_client().call("mixer.arm", track=track, armed=armed)

    @tools.write("Rename Mixer Track", idempotent=True)
    def mixer_set_name(
        track: Annotated[
            int,
            Field(description="Mixer track index to rename (0 = Master, 1..N = insert tracks)."),
        ],
        name: Annotated[
            str,
            Field(description="New display label for the Mixer track (e.g. 'Drum Bus', 'Lead Vocal', 'Reverb Send')."),
        ],
    ) -> dict[str, Any]:
        """Rename an FL Studio Mixer track by index (0 = Master, 1..N = inserts).

        Use `channel_set_name` for Channel Rack instruments, `pattern_rename` for Patterns,
        or `playlist_set_track_name` for Playlist lanes. Raises a tool error if `track` is invalid.
        """
        return get_client().call("mixer.setName", track=track, name=name)

    @tools.write("Set Mixer Track Color", idempotent=True)
    def mixer_set_color(
        track: Annotated[
            int,
            Field(description="Mixer track index whose color will change (0 = Master, 1..N = insert tracks)."),
        ],
        color: Annotated[
            str,
            Field(description="Named color such as orange or cyan, '#RRGGBB' hex, or 'rgb(r,g,b)'."),
        ],
    ) -> dict[str, Any]:
        """Set the display color of an FL Studio Mixer track by index.

        Use `mixer_bulk` to color several inserts at once, or `channel_set_color` for the
        Channel Rack. Raises a tool error if the Mixer track index is out of range.
        """
        return get_client().call("mixer.setColor", track=track, color=color)

    @tools.write("Edit Mixer Tracks in Bulk", destructive=True)
    def mixer_bulk(
        action: Annotated[
            Literal["mute", "unmute", "solo", "unsolo", "color", "route", "reset_solos", "unmute_all"],
            Field(description="Mixer edit to perform. Reset actions default to all applicable inserts."),
        ],
        tracks: Annotated[list[int] | None, Field(description="Optional list of 0-based Mixer track indices. Track 0 is Master.")] = None,
        name_pattern: Annotated[str | None, Field(description=(
            "Optional case-insensitive literal substring or Python regex search, intersected with tracks. "
            "Maximum 200 pattern characters. Searches the first 256 characters of each track name. "
            "Regex supports literals, dot, character classes and categories, anchors, groups, inline flags, "
            "alternation, and quantifiers on single character atoms or fixed sequences of character atoms. "
            "At most 64 combinations of parsed alternatives and 1 variable quantifier per branch. "
            "Explicit repeat counts are at most 200. No nested repetition, backreferences, lookarounds, "
            "conditionals, or atomic groups. Invalid regex syntax is treated as a literal substring."
        ))] = None,
        color: Annotated[str | None, Field(description="Required for color edits. Use a named color, #RRGGBB, or rgb(r,g,b).")] = None,
        dst_track: Annotated[int | None, Field(description="Required route destination index, from 0 (Master) through the last insert.")] = None,
        enabled: Annotated[bool, Field(description="Enable routes when True and disconnect them when False. Applies only to route edits.")] = True,
        dry_run: Annotated[bool, Field(description="Preview the matched tracks and ordered edits without changing the mix when True.")] = False,
    ) -> dict[str, Any]:
        """Mute, audition, color or route a set of Mixer tracks by index or name.

        Use `mixer_organize` to allocate inserts or build stem buses, and `mixer_route` for one connection.
        For group solo, FL marks the first match as soloed and keeps the other matches and their feeds
        and sends audible. Use `reset_solos` to release the native solo. The tool validates selectors
        before editing and reports individual FL results. Preview with `dry_run=True`.
        """
        global_action = action in {"reset_solos", "unmute_all"}
        if not global_action and tracks is None and not name_pattern:
            raise ValueError("Supply tracks or name_pattern for this bulk edit")
        regex = None
        if name_pattern is not None:
            preflight = _PREFLIGHT_BULK_PATTERN.get()
            regex = (preflight[1] if preflight is not None and preflight[0] == name_pattern
                     else _compile_bulk_pattern(name_pattern))
        client = get_client()
        layout = action in {"solo", "unmute_all"}
        data = client.call("mixer.allTracks", include_empty=True, **({"layout": True} if layout else {}))
        by_index = {t["index"]: t for t in data["tracks"]}
        matched = _bulk_match(by_index, tracks, name_pattern, regex)
        if action in {"reset_solos", "unsolo"}:
            matched = [t for t in matched if t.get("is_solo") and (t["index"] or action == "unsolo")]
        if action == "unmute_all":
            fed = {c["fx_track"] for c in client.call("channels.all")["channels"] if c.get("type") != 5}
            destinations = _destinations(by_index)
            matched = [t for t in matched if t.get("is_muted") and _active_insert(t, fed, destinations)]
        indexes = [t["index"] for t in matched]
        if action == "color":
            if color is None:
                raise ValueError("Supply color for the color action")
            value = client.call("mixer.colorValue", color=color)["color"]
            edits = [_edit("mixer.setColor", track=i, color=value) for i in indexes]
        elif action == "route":
            if dst_track not in by_index or any(i == 0 or i == dst_track for i in indexes):
                raise ValueError("Supply a valid destination and distinct non-Master source tracks")
            edits = [_edit("mixer.route", src_track=i, dst_track=dst_track, enabled=enabled) for i in indexes]
        elif action == "solo":
            edits = []
            if indexes:
                if len(indexes) > 1 and (0 in indexes or not data.get("routing_known")):
                    raise ValueError("Group solo needs insert tracks and readable routes")
                edits = [_edit("mixer.solo", track=indexes[0], solo=True)]
                if len(indexes) > 1:
                    audible = _solo_audible(by_index, indexes)
                    edits.extend(_edit("mixer.mute", track=i, muted=False) for i in sorted(audible - {indexes[0]}))
        elif action in {"unsolo", "reset_solos"}:
            edits = [_edit("mixer.solo", track=i, solo=False) for i in indexes]
        else:
            edits = [_edit("mixer.mute", track=i, muted=action == "mute") for i in indexes]
        response = {"action": action, "dry_run": dry_run, "matched": matched, "plan": edits}
        if dry_run or not edits:
            return {**response, "ok": True, "results": []}
        client.call("project.saveUndo", name=f"fLMCP bulk {action}")
        if action == "solo":
            results = _run_edits(client, edits[:1])
            if results[0]["ok"]:
                results.extend(_run_edits(client, edits[1:]))
        else:
            results = _run_edits(client, edits)
        return {**response, "ok": len(results) == len(edits) and all(r["ok"] for r in results), "results": results}

    @tools.write("Organize Mixer Inserts and Buses", destructive=True)
    def mixer_organize(
        route_master_channels: Annotated[bool, Field(description="Give each audio channel routed straight to Master its own unused insert.")] = True,
        rename_from_channels: Annotated[bool, Field(description="Name default-named inserts after the channels feeding them.")] = True,
        color_by_role: Annotated[bool, Field(description="Assign consistent colors to inserts recognized as drums, bass, vocals, synths, or effects.")] = True,
        create_buses: Annotated[bool, Field(description="Create role buses for groups of at least two eligible inserts feeding Master directly.")] = False,
        dry_run: Annotated[bool, Field(description="Return the routing, naming, and color plan without edits by default. Set False to checkpoint and apply.")] = True,
    ) -> dict[str, Any]:
        """Organize the mix by assigning audio channels to unused inserts, naming tracks, coloring roles and optionally building buses.

        Use `mixer_bulk` for edits to a list of tracks with known indices. Preview this plan first.
        Existing sends and non-unity Master routes are preserved. Applying saves a Mixer checkpoint,
        records original channel assignments and verifies the layout. Inserts whose availability
        cannot be verified are skipped.
        """
        client = get_client()

        def read_layout():
            return client.call("mixer.allTracks", include_empty=True, layout=True)

        def read_channels():
            return client.call("channels.all")["channels"]

        channels = read_channels()
        layout = read_layout()
        if "named_colors" not in layout:
            return {"ok": False, "error": "The bridge lacks mixer layout support. Update the FL Studio bridge."}
        options = (route_master_channels, rename_from_channels, color_by_role, create_buses)
        planned = _organize_plan(channels, layout, *options)
        prep, connects, disconnects, assignments, buses, notes = planned
        plan = prep + connects + disconnects
        response = {"ok": True, "dry_run": dry_run, "plan": plan, "channel_assignments": assignments,
                    "buses": buses, "notes": notes}
        if dry_run or not plan:
            return response
        checkpoint = mix_session.automatic_name("pre-organize")
        mix_session.save(checkpoint, channel_indices=[op["channel"] for op in assignments])
        response["checkpoint"] = checkpoint
        if _organize_plan(read_channels(), read_layout(), *options) != planned:
            return {**response, "ok": False, "error": "The project layout changed after planning. Preview again."}
        client.call("project.saveUndo", name="fLMCP organize mixer")
        results = _run_edits(client, prep)
        prepared = len(results) == len(prep) and all(r["ok"] for r in results)
        if prepared and connects:
            # Confirm bus setup before touching source routes. Only detach a direct Master
            # send after a fresh read confirms that this source is connected to its bus.
            prepared = all(op["verified"] for op in _verify_layout(prep, read_channels(), read_layout()))
            if prepared:
                results.extend(_run_edits(client, connects))
                readback = _verify_layout(connects, (), read_layout())
                safe = [op for op, state in zip(disconnects, readback) if state["verified"]]
                results.extend(_run_edits(client, safe))
        verification = _verify_layout(plan, read_channels(), read_layout())
        return {**response, "ok": prepared and len(results) == len(plan) and all(r["ok"] for r in results)
                and all(v["verified"] for v in verification), "results": results, "verification": verification}

    @tools.write("Set Mixer Stereo Separation", idempotent=True)
    def mixer_set_stereo_separation(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        separation: Annotated[
            float,
            Field(description="Stereo separation from -1.0 (100% separated / widest) through 0.0 (original) to +1.0 (100% merged / mono); clamped."),
        ],
    ) -> dict[str, Any]:
        """Set a Mixer track's stereo separation knob from -1.0 (widest) to +1.0 (merged mono).

        Use `+1.0` to mono-sum sub-bass/kick tracks or negative values to widen pads/synths;
        use `mixer_set_pan` to move left/right balance. Clamped to -1.0..1.0 and undoable
        via `project_undo`; raises if `track` is out of range.
        """
        return get_client().call("mixer.setStereoSep", track=track, separation=separation)

    @tools.write("Set Mixer Send Level", idempotent=True)
    def mixer_set_send_level(
        src_track: Annotated[
            int,
            Field(description="Source Mixer track index sending audio (1..N; cannot route Master to inserts)."),
        ],
        dst_track: Annotated[
            int,
            Field(description="Destination Mixer bus/send track index receiving audio (0 = Master, 1..N = inserts)."),
        ],
        level: Annotated[
            float,
            Field(description="Normalized send gain from 0.0 (silent) to 1.0 (max; 0.8 = 0 dB unity send)."),
        ],
    ) -> dict[str, Any]:
        """Set the audio send level (0.0..1.0) along an active route between two Mixer tracks.

        Enable the route with `mixer_route` first if the tracks are not yet connected; use
        `channel_route_to_mixer` to route a Channel Rack instrument to its initial Mixer
        insert. Clamped to 0.0..1.0; raises a tool error if either track index is out of range.
        """
        return get_client().call("mixer.setSendLevel", src_track=src_track, dst_track=dst_track, level=level)

    @tools.write("Enable or Disable Mixer Route", idempotent=True)
    def mixer_route(
        src_track: Annotated[
            int,
            Field(description="Source Mixer track index (1..N)."),
        ],
        dst_track: Annotated[
            int,
            Field(description="Destination Mixer track index (0 = Master, 1..N = bus/return insert)."),
        ],
        enabled: Annotated[
            bool,
            Field(description="True (default) to connect `src_track` to `dst_track`, False to disconnect the route."),
        ] = True,
    ) -> dict[str, Any]:
        """Connect or disconnect an audio route (bus or sidechain send) between two Mixer tracks.

        Use to build drum/vocal buses or reverb sends, then adjust gain with
        `mixer_set_send_level`; use `channel_route_to_mixer` instead to assign a Channel
        Rack instrument to an insert. Disconnecting a track from Master without another
        route silences it (flagged by `mixer_diagnose`); raises on out-of-range tracks.
        """
        return get_client().call("mixer.route", src_track=src_track, dst_track=dst_track, enabled=enabled)

    @tools.read("List Mixer FX Slots")
    def mixer_fx_slots(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
    ) -> dict[str, Any]:
        """List all allocated 0-based FX slots on a Mixer track with plugin names, IDs, enable switches, and wet/dry mix.

        Returns each track's current slot capacity (10 on older FL Studio, dynamically up to
        25 per track on FL Studio 2026.2+). Prefer this over `plugin_list_mixer_track` when
        you need per-slot `enabled` (bypass), `mix` (0..1 dry/wet), and the track-wide
        `slots_enabled` master FX switch; empty slots have `plugin_id=-1`. Pair with
        `mixer_set_slot` or `mixer_load_effect`.
        """
        return get_client().call("mixer.fxSlots", track=track)

    @tools.write("Set Mixer FX Slot", idempotent=True)
    def mixer_set_slot(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        slot: Annotated[
            int,
            Field(description="0-based FX slot index within the track's current capacity (inspect loaded slots with `mixer_fx_slots`)."),
        ],
        enabled: Annotated[
            Optional[bool],
            Field(description="True to enable the FX slot, False to bypass it, or None/omit to leave unchanged."),
        ] = None,
        mix: Annotated[
            Optional[float],
            Field(description="Wet/dry Mix knob from 0.0 (fully dry) to 1.0 (fully wet), or None/omit to leave unchanged."),
        ] = None,
    ) -> dict[str, Any]:
        """Enable/bypass a single loaded Mixer FX slot (0-based) and/or set its wet/dry Mix knob (0.0..1.0).

        Use `mixer_set_slots_enabled` to bypass all FX slots on a track at once, or
        `plugin_set_param_value` to tune parameters inside the loaded effect. Reports the
        requested slot state (FL's mix readback lags within the same callback); raises on
        invalid `track` or `slot`.
        """
        return get_client().call("mixer.setSlot", track=track, slot=slot, enabled=enabled, mix=mix)

    @tools.write("Enable or Bypass All FX Slots", idempotent=True)
    def mixer_set_slots_enabled(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        enabled: Annotated[
            bool,
            Field(description="True to enable the track's entire FX rack, False to bypass all FX slots on the track at once."),
        ] = True,
    ) -> dict[str, Any]:
        """Switch a Mixer track's master FX bypass button on (`enabled=True`) or off (`enabled=False`).

        Use for quick A/B comparison of a track's full FX chain; use `mixer_set_slot` to
        bypass only one individual 0-based slot. Raises a tool error if `track` is invalid.
        """
        return get_client().call("mixer.setSlotsEnabled", track=track, enabled=enabled)

    @tools.write("Load Effect into Mixer Track")
    def mixer_load_effect(
        track: Annotated[
            int,
            Field(description="Destination Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        plugin: Annotated[
            str,
            Field(description="Effect name from FL's Plugin database (discover via `plugin_search`, e.g. 'Fruity Reeverb 2', 'Fruity Limiter', or a scanned VST) or absolute path to an `.fst` preset."),
        ],
    ) -> dict[str, Any]:
        """Load an effect plugin or `.fst` preset into the next free 0-based FX slot of a Mixer track.

        Use `plugin_search(kind='effect')` first if unsure of the exact plugin name, or
        `mixer_apply_chain` to load a curated multi-effect stock chain with checkpoints.
        Returns the 0-based slot index it landed in so you can tune it via
        `plugin_set_param_value(..., location='mixer')`; fails if all allocated FX slots on
        the track are full or the preset cannot be resolved. (FL's API cannot load Channel
        Rack instruments.)
        """
        from .. import paths
        from ..plugin_database import resolve

        entry = resolve(plugin, "effect")
        install = paths.fl_install_dir()
        client = get_client()
        fl_dir = str(install) if install else None
        result = client.call("mixer.loadEffect", track=track, preset=str(entry.path), fl_dir=fl_dir)
        if result.get("other_drive"):
            staged = _stage_preset(entry.path, str(result.get("data_system") or ""))
            if staged is not None:
                result = client.call("mixer.loadEffect", track=track, preset=str(staged), fl_dir=fl_dir)
        result.pop("other_drive", None)
        result.pop("data_system", None)
        result["plugin"] = entry.name
        return result

    @tools.read("Read Mixer Peak Meters")
    def mixer_peaks(
        track: Annotated[
            Optional[int],
            Field(description="Optional single Mixer track index (0 = Master, 1..N = insert) to meter; omit/None to read all active tracks."),
        ] = None,
        include_silent: Annotated[
            bool,
            Field(description="When `track` is omitted, set True to include silent (-inf dB) tracks; False (default) returns only tracks with signal."),
        ] = False,
    ) -> dict[str, Any]:
        """Take an instant snapshot of FL Studio Mixer peak meters (`left`/`right` linear, `peak_db` in dBFS, and `clipping`).

        Use for a single instantaneous meter reading while FL is playing; prefer
        `mixer_peak_watch` to hold true max peaks over several seconds of playback, or
        `mixer_diagnose` for a full actionable mix health report. Linear `1.0` = `0 dBFS`
        (above `1.0` clips). Read-only.
        """
        result = get_client().call("mixer.peaks", track=track, include_silent=include_silent)
        for t in result.get("tracks", []):
            level = max(float(t.get("left") or 0), float(t.get("right") or 0))
            t["peak_db"] = round(20 * math.log10(level), 1) if level > 0 else None
            t["clipping"] = level > 1.0
        return result

    @tools.write("Set Mixer Track Volume in dB", idempotent=True)
    def mixer_set_volume_db(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        db: Annotated[
            float,
            Field(description="Target fader level in decibels (0.0 = unity; FL faders span -inf to ~+5.6 dB)."),
        ],
    ) -> dict[str, Any]:
        """Set a Mixer track fader to an exact level in decibels and verify the result via readback.

        Preferred over `mixer_set_volume` for all mixing tasks; use `mixer_gain_stage` to
        balance all inserts and Master automatically from measured peaks. Undoable via
        `project_undo`; returns actual `volume_db`, `clamped`, and `verified` (within 0.05 dB).
        """
        client = get_client()
        result = client.call("mixer.setVolumeDb", track=track, db=db)
        info = client.call("mixer.trackInfo", track=result["track"])
        shown = info.get("volume_db")
        expected = result.get("expected_db")
        info["clamped"] = result.get("clamped", False)
        info["verified"] = isinstance(shown, (int, float)) and (
            shown == float("-inf") if expected is None else abs(shown - expected) <= 0.05)
        if not info["verified"] and isinstance(shown, (int, float)) and db < -60 and shown < -60:
            info["note"] = "FL's fader moves in steps too coarse to hit levels below about -60 dB exactly."
        return info

    @tools.read("Watch Mixer Peaks During Playback")
    def mixer_peak_watch(
        seconds: Annotated[
            float,
            Field(description="Duration in seconds to monitor and hold peak levels (clamped to 1.0..120.0; default 8.0)."),
        ] = 8.0,
        play: Annotated[
            bool,
            Field(description="If True (default), start playback when FL is stopped and stop again when finished; if False, monitor current playback state."),
        ] = True,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive start bar on the Playlist to audition (temporarily switches to Song mode and restores transport afterward)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive end bar on the Playlist to loop during auditioning (must exceed `start_bar`)."),
        ] = None,
    ) -> dict[str, Any]:
        """Monitor FL Studio playback for 1–120 seconds and return the maximum held peak (dBFS) per Mixer track.

        Use when you need reliable held peak readings across a musical phrase or specific
        Playlist bar range; use `mixer_peaks` for a zero-wait instant snapshot or
        `mixer_diagnose` for full problem detection with fix recommendations. Temporarily
        starts/stops playback and restores original playhead, loop mode, and Playlist selection.
        """
        with _section(start_bar, end_bar) as (section, was_playing):
            held, names, samples, started = _watch_peaks(seconds, play or was_playing)
        tracks = [{"track": t, "name": names.get(t), "peak": round(v, 4),
                   "peak_db": mix_doctor.to_db(v), "clipping": v >= mix_doctor.CLIP}
                  for t, v in sorted(held.items(), key=lambda kv: -kv[1])]
        return {"seconds": seconds, "section": section, "samples": samples, "started_playback": started, "tracks": tracks}

    @tools.read("Diagnose Mix")
    def mixer_diagnose(
        listen_seconds: Annotated[
            float,
            Field(description="Seconds to play and hold peak meters before diagnosing (0 = use current instant meters; e.g. 8.0 for a full phrase)."),
        ] = 0.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist bar to start auditioning (defaults to 8 s if `listen_seconds=0`; restores transport afterward)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist bar to loop during diagnosis (must exceed `start_bar`)."),
        ] = None,
    ) -> dict[str, Any]:
        """Analyze the mix for level, routing, EQ, effects-order and stem-group issues.

        Best starting point for mixing assistance: checks Master clipping/headroom, hot
        inserts, unrouted tracks, stray solos, bypassed/off FX slots, muted active inserts,
        channels routed straight to Master, overlapping EQ boosts, missing low cuts,
        FX order, and ungrouped drums or vocals. Returns `evidence`, `fix`, `tool`, and
        `args` for each issue. Pair with `mix_checkpoint_save` before applying fixes, or
        `audio_loudness_report` for integrated BS.1770 LUFS on a rendered file.
        """
        held = None
        section = {}
        if listen_seconds > 0 or start_bar is not None or end_bar is not None:
            with _section(start_bar, end_bar) as (section, _):
                held, _names, _samples, _started = _watch_peaks(listen_seconds or 8.0, True)
        snapshot = get_client().call("mixer.snapshot")
        result = mix_doctor.diagnose(snapshot, held)
        if describe_toolsets is not None:
            availability = describe_toolsets()
            enabled = availability["groups"]["mixer"]["enabled_tools"]
            for finding in result["findings"]:
                tool = finding.get("tool")
                if tool and tool not in enabled:
                    finding.update(available=False, requires_toolset="mixer")
                    if tool in availability["disabled_tools"]:
                        finding["fix"] += f" Remove {tool} from FLMCP_DISABLE_TOOLS and restart to use it."
                    else:
                        finding["fix"] += f" Enable the mixer toolset and restart to use {tool}."
        result["section"] = section
        if not snapshot.get("routing_known"):
            result["note"] = "This FL can't read routes, so 'goes nowhere' isn't checked."
        return result

    @tools.write("Select Mixer Track", idempotent=True)
    def mixer_select(
        track: Annotated[
            int,
            Field(description="Mixer track index to focus in FL Studio's Mixer (0 = Master, 1..N = insert tracks)."),
        ],
    ) -> dict[str, Any]:
        """Focus and highlight a single Mixer track in FL Studio's Mixer window.

        Use to bring a track's FX rack and EQ into view for the user; note that other
        `mixer_*` tools take an explicit `track` parameter and do not require selecting the
        track first. Does not create an undo entry; raises if `track` is out of range.
        """
        return get_client().call("mixer.select", track=track)

    @tools.read("Read Mixer EQ")
    def mixer_get_eq(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
    ) -> dict[str, Any]:
        """Read all three built-in Mixer track EQ bands (0 = low, 1 = mid, 2 = high) in normalized and real units (dB, Hz).

        Returns `gain`, `frequency`, `bandwidth` (normalized) plus `gain_db` (dB) and
        `freq_hz` (Hz) for each band. Pair with `mixer_set_eq_band` to adjust track EQ, or
        use `plugin_params` to inspect a loaded parametric EQ plugin. Raises on invalid `track`.
        """
        return get_client().call("mixer.getEQ", track=track)

    @tools.write("Set Mixer EQ Band", idempotent=True)
    def mixer_set_eq_band(
        track: Annotated[
            int,
            Field(description="Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        band: Annotated[
            int,
            Field(description="Built-in Mixer EQ band index: 0 = Low shelf, 1 = Mid peaking, 2 = High shelf."),
        ],
        gain: Annotated[
            float | None,
            Field(description="Optional legacy normalized gain passed directly to FL (0.5 = 0 dB flat). Prefer `gain_db`."),
        ] = None,
        frequency: Annotated[
            float | None,
            Field(description="Optional normalized frequency (0.0..1.0). Prefer `freq_hz`."),
        ] = None,
        gain_db: Annotated[
            float | None,
            Field(description="Target band gain in decibels (-18.0..+18.0 dB, 0.0 = flat). Preferred over `gain`."),
        ] = None,
        freq_hz: Annotated[
            float | None,
            Field(description="Target band center/corner frequency in Hertz (10..16000 Hz). Preferred over `frequency`."),
        ] = None,
        bandwidth: Annotated[
            float | None,
            Field(description="Optional normalized band width / Q (0.0..1.0); omit to keep current width."),
        ] = None,
    ) -> dict[str, Any]:
        """Adjust one band (0 = low, 1 = mid, 2 = high) of a Mixer track's built-in 3-band EQ in real or normalized units.

        Prefer `gain_db` (-18..+18 dB) and `freq_hz` (10..16000 Hz) over raw normalized
        `gain`/`frequency`; omit any field to keep its current value. Returns both normalized
        and real-unit readback; for surgical multi-band filtering, load `Fruity Parametric EQ 2`
        via `mixer_load_effect`.
        """
        return get_client().call("mixer.setEQBand", track=track, band=band, gain=gain,
                                 frequency=frequency, gain_db=gain_db, freq_hz=freq_hz, bandwidth=bandwidth)

    @tools.write("Link Channel to Mixer Track", idempotent=True)
    def mixer_link_to_channel(
        channel: Annotated[
            int,
            Field(description="0-based global Channel Rack index to link to `track`."),
        ],
        track: Annotated[
            int,
            Field(description="Destination Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        mode: Annotated[
            str,
            Field(description="Legacy compatibility mode string (defaults to 'replace'); retained for backwards compatibility."),
        ] = "replace",
    ) -> dict[str, Any]:
        """Link a 0-based Channel Rack instrument to a target Mixer track from the Mixer side.

        Equivalent to `channel_route_to_mixer` (prefer `channel_route_to_mixer` for simple
        channel routing, and `mixer_route` for Mixer-to-Mixer sends). Validates both
        `channel` and `track` bounds before applying and raises a tool error if out of range.
        """
        return get_client().call("mixer.linkChannelToTrack", channel=channel, track=track, mode=mode)

    @tools.write("Save Mix Checkpoint")
    def mix_checkpoint_save(
        name: Annotated[
            str,
            Field(description="Unique checkpoint name (alphanumeric, hyphens, underscores, e.g. 'before-mastering', 'rough-mix-v1')."),
        ],
        include_plugin_params: Annotated[
            bool,
            Field(description="If True (default), also snapshot automatable parameter values of every loaded mixer FX plugin."),
        ] = True,
        notes: Annotated[
            str,
            Field(description="Optional free-text description of this mix state for later comparison in `mix_checkpoint_list`."),
        ] = "",
    ) -> dict[str, Any]:
        """Capture a named server-side snapshot of all Mixer controls, routing, EQ, FX slots, and optional FX parameters.

        Part of the `mixer` group's checkpoint workflow: call before major EQ, gain-staging,
        or FX-chain edits so you can inspect changes with `mix_checkpoint_diff` and roll
        back with verified readback via `mix_checkpoint_restore` (safer than repeated
        `project_undo` calls across many mixer tweaks). Fails if `name` is invalid or already exists.
        """
        return mix_session.save(name, include_plugin_params, notes)

    @tools.read("List Mix Checkpoints")
    def mix_checkpoint_list() -> dict[str, Any]:
        """List all saved server-side mix checkpoints with their names, timestamps, track counts, and notes.

        Use to find checkpoint names before calling `mix_checkpoint_diff` or
        `mix_checkpoint_restore`. Reads local checkpoint files without touching FL Studio.
        """
        return mix_session.list_saved()

    @tools.read("Compare Mix Checkpoints")
    def mix_checkpoint_diff(
        name: Annotated[
            str,
            Field(description="Baseline saved checkpoint name (discover names via `mix_checkpoint_list`)."),
        ],
        other: Annotated[
            str | None,
            Field(description="Optional second saved checkpoint name to compare against; omit/None to diff `name` against the live FL Studio Mixer."),
        ] = None,
    ) -> dict[str, Any]:
        """Report exact Mixer parameter, EQ, routing, and FX differences between a checkpoint and the live Mixer (or another checkpoint).

        Use after mixing edits to review every changed track before committing or restoring
        with `mix_checkpoint_restore`. Read-only; raises a tool error if a checkpoint name
        does not exist.
        """
        return mix_session.diff(name, other)

    @tools.write("Restore Mix Checkpoint", destructive=True)
    def mix_checkpoint_restore(
        name: Annotated[
            str,
            Field(description="Saved checkpoint name to restore (must match the currently open project; check `mix_checkpoint_list`)."),
        ],
        dry_run: Annotated[
            bool,
            Field(description="If True, preview every restoration step without modifying FL Studio; if False (default), apply and verify by readback."),
        ] = False,
    ) -> dict[str, Any]:
        """Restore Mixer faders, pan, EQ, routing, FX slot states, and plugin parameters to a saved checkpoint with readback verification.

        Preview first with `dry_run=True` on large mixes. Always restore onto the same
        project the checkpoint was saved from. Organizer checkpoints also restore the
        original channel-to-insert assignments when the saved channel name still matches its index.
        Because FL's API cannot remove loaded plugins,
        FX slots added after the checkpoint are bypassed rather than deleted; removing or
        replacing plugins requires FL Studio's UI.
        """
        return mix_session.restore(name, dry_run)

    @tools.write("Stage Mixer Gain", destructive=True)
    def mixer_gain_stage(
        listen_seconds: Annotated[
            float,
            Field(description="Duration in seconds (1.0..120.0, default 8.0) to measure held peaks per pass."),
        ] = 8.0,
        target_insert_db: Annotated[
            float,
            Field(description="Target maximum peak ceiling in dBFS for active insert tracks (default -12.0 dBFS)."),
        ] = -12.0,
        target_master_db: Annotated[
            float,
            Field(description="Target maximum peak ceiling in dBFS for the Master bus after inserts are staged (default -6.0 dBFS)."),
        ] = -6.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition the loudest section (restores transport afterward)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during metering (must exceed `start_bar`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), measure peaks and return proposed dB adjustments without moving faders; set False to apply with an automatic checkpoint."),
        ] = True,
    ) -> dict[str, Any]:
        """Measure held peaks across active Mixer tracks and compute or apply peak-based gain staging to target dBFS headroom.

        Always preview with `dry_run=True` (default) first and get user approval before
        passing `dry_run=False`; applying automatically saves a `pre-gain-stage` mix
        checkpoint, adjusts inserts via `mixer_set_volume_db`, re-measures Master, adjusts
        Master, and verifies resulting peak headroom. Use `mixer_set_volume_db` instead for
        single-track fader adjustments.
        """
        def measure():
            with _section(start_bar, end_bar):
                held, _, _, _ = _watch_peaks(listen_seconds, True)
            return held

        tracks = get_client().call("mixer.snapshot")["tracks"]
        peaks = measure()
        plan = mix_doctor.gain_plan(tracks, peaks, target_insert_db, target_master_db)
        result = {"ok": True, "dry_run": dry_run, "adjustments": plan, "applied": []}
        if dry_run or not plan:
            return result
        name = mix_session.automatic_name("pre-gain-stage")
        mix_session.save(name)
        result["checkpoint"] = name

        def apply(row):
            info = mixer_set_volume_db(row["track"], row["after_db"])
            result["applied"].append({**row, "verified": info["verified"], "actual_db": info["volume_db"]})
            result["ok"] = result["ok"] and info["verified"]

        try:
            for row in plan:
                if row["track"] != 0:
                    apply(row)
            peaks = measure()
            master = [t for t in tracks if t["index"] == 0]
            for row in mix_doctor.gain_plan(master, peaks, target_insert_db, target_master_db):
                apply(row)
                peaks = measure()
            result["insert_checks"] = [
                {"track": row["track"], "peak_dbfs": mix_doctor.to_db(peaks.get(row["track"])),
                 "target_dbfs": target_insert_db}
                for row in result["applied"] if row["track"] != 0]
            result["verified_peaks_dbfs"] = {i: mix_doctor.to_db(p) for i, p in peaks.items()}
            level = peaks.get(0)
            result["master_verified"] = bool(level and 20*math.log10(level) <= target_master_db + .05)
            result["ok"] = result["ok"] and result["master_verified"]
        except Exception as exc:
            result.update(ok=False, error=str(exc))
        return result

    @tools.read("List Musical FX Intents")
    def mixer_list_intents() -> dict[str, Any]:
        """List calibrated EQ, dynamics, reverb, and delay intents with stock plugin targets and metering support.

        Use `mixer_apply_intent` to resolve one intent against the effects on a Mixer track.
        Use `mixer_list_chains` to discover multi-plugin recipes. The catalog is available with FL Studio closed.
        """
        return {"intents": fx_intents.describe()}

    @tools.write("Apply Musical FX Intent", destructive=True)
    def mixer_apply_intent(
        track: Annotated[int, Field(description="Destination Mixer track index. Track 0 is Master.")],
        intent: Annotated[str, Field(description="Recipe name from mixer_list_intents, such as de_mud or compress_vocal.")],
        amount: Annotated[float, Field(description="Intensity multiplier clamped to 0.25–2.0. Default 1.0 uses the calibrated recipe.")] = 1.0,
        slot: Annotated[int | None, Field(description="Specific 0-based FX slot within the track's current capacity (see `mixer_fx_slots`). Omit to find a compatible loaded effect automatically.")] = None,
        freq_hz: Annotated[float | None, Field(description="Override an EQ intent's cutoff or center frequency in Hertz (20–16000).")] = None,
        auto_load: Annotated[bool, Field(description="Plan or load the recommended stock plugin into the first free slot when needed.")] = False,
        measure_seconds: Annotated[float, Field(description="For dynamics, sample the mixer track-output peak over 1–120 seconds of playback. Zero uses preset targets unless bars are supplied.")] = 0.0,
        start_bar: Annotated[float | None, Field(description="Optional 1-based inclusive Playlist bar for dynamics metering. Uses 8 seconds by default.")] = None,
        end_bar: Annotated[float | None, Field(description="Optional 1-based exclusive Playlist bar for dynamics metering. Must exceed start_bar.")] = None,
        dry_run: Annotated[bool, Field(description="Preview exact targets without editing the FX by default. Set False to checkpoint and apply.")] = True,
    ) -> dict[str, Any]:
        """Preview or apply one calibrated musical treatment to a Mixer insert or Master.

        Use `mixer_list_intents` to compare recipes and `mixer_apply_chain` to add multiple effects.
        Metering temporarily auditions playback and uses a track-output peak estimate to derive a
        dynamics threshold. Downstream effects and fader gain can change the reading relative to the slot input.
        Applying saves a checkpoint and verifies the parameters and slot state. A silent meter, incompatible
        plugin or bypassed rack can prevent applying. EQ can fall back to the built-in three-band EQ.
        """
        values, amount, threshold = fx_intents.settings(intent, amount, freq_hz, None)
        if not math.isfinite(measure_seconds) or measure_seconds < 0:
            raise ValueError("measure_seconds must be finite and at least zero")
        measure = measure_seconds > 0 or start_bar is not None or end_bar is not None
        if measure and threshold is None:
            raise ValueError("Peak metering is available for dynamics intents")
        client = get_client()
        plan = fx_intents.resolve_target(client, track, intent, values, slot, auto_load)
        response = {"track": track, "intent": intent, "amount": amount, "dry_run": dry_run,
                    "measured_peak_db": None, "threshold": threshold, "plan": plan}
        if "error" in plan:
            return {**response, "ok": False, "error": plan["error"]}
        if measure:
            with _section(start_bar, end_bar) as (section, _), ExitStack() as cleanup:
                if not section:
                    status = client.call("transport.status")
                    if status.get("is_recording"):
                        raise ValueError("Stop recording before measuring peaks")
                    if not status.get("is_playing"):
                        cleanup.callback(client.call, "transport.setPosition", unit="ticks", position=status["position_ticks"])
                held, _names, samples, _started = _watch_peaks(measure_seconds or 8.0, True)
            peak = held.get(track, 0)
            measured = mix_doctor.to_db(peak) if math.isfinite(peak) else None
            response.update({"section": section, "samples": samples, "measured_peak_db": measured,
                             "measurement": "track-output peak estimate from the FL mixer meter",
                             "threshold": None})
            if measured is None:
                return {**response, "ok": False, "plan": None, "error": "No signal measured on this track"}
            values, _, threshold = fx_intents.settings(intent, amount, freq_hz, measured)
            plan = fx_intents.resolve_target(client, track, intent, values, slot, auto_load)
            response.update({"plan": plan, "threshold": threshold})
            if "error" in plan:
                return {**response, "ok": False, "error": plan["error"]}
        if dry_run:
            return {**response, "ok": True}
        checkpoint = mix_session.automatic_name("pre-intent")
        mix_session.save(checkpoint)
        try:
            client.call("project.saveUndo", name=f"fLMCP {intent}")
            result = fx_intents.apply(client, track, intent, plan, values, mixer_load_effect, mixer_set_slot)
        except Exception as exc:
            result = {"ok": False, "error": str(exc)}
        return {**response, "checkpoint": checkpoint, **result}

    @tools.read("List Stock FX Chains")
    def mixer_list_chains() -> dict[str, Any]:
        """List built-in FL Studio stock FX chain recipes (names, purposes, plugins, slot mix, and real-unit targets).

        Call this before `mixer_apply_chain` to choose an appropriate chain name (such as
        vocal, drum bus, bass, or master limiter chains). Runs locally without calling FL Studio.
        """
        return {"chains": {name: {"description": desc, "effects": fx}
                           for name, (desc, fx) in fx_chains.CHAINS.items()}}

    @tools.write("Apply Stock FX Chain", destructive=True)
    def mixer_apply_chain(
        track: Annotated[
            int,
            Field(description="Destination Mixer track index (0 = Master, 1..N = insert tracks)."),
        ],
        chain: Annotated[
            str,
            Field(description="Built-in stock FX chain name from `mixer_list_chains`."),
        ],
        dry_run: Annotated[
            bool,
            Field(description="If True (default), return the planned stock `.fst` plugins, slot mix, and parameter targets without editing FL; set False to save a checkpoint and apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Preview or apply a curated multi-plugin FL Studio stock FX chain onto a Mixer track with verified settings.

        Preview with `dry_run=True` (default) first; applying (`dry_run=False`) saves an
        automatic `pre-chain` mix checkpoint, appends each plugin via `mixer_load_effect`,
        sets wet/dry mix and real-unit parameters, and reports per-step verification. Use
        `mixer_load_effect` instead to load a single custom or third-party VST plugin.
        """
        plan = fx_chains.plan(chain)
        if dry_run:
            return {"ok": all("error" not in s for s in plan), "dry_run": True, "track": track, "plan": plan}
        client = get_client()
        client.call("mixer.fxSlots", track=track)
        name = mix_session.automatic_name("pre-chain")
        mix_session.save(name)
        results = []
        for step in plan:
            try:
                results.append(fx_chains.apply_step(client, track, step, mixer_load_effect, mixer_set_slot))
            except Exception as exc:
                results.append({"plugin": step["plugin"], "ok": False, "error": str(exc)})
        return {"ok": all(s["ok"] for s in results), "checkpoint": name, "steps": results}
