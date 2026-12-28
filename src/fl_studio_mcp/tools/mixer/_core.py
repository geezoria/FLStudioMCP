"""Core Mixer track, routing, bulk-edit, and organize tools plus helpers."""

from __future__ import annotations

from contextvars import ContextVar
import re
from typing import Annotated, Any, Callable, Literal, Optional

from mcp.server.mcpserver import Context
from pydantic import Field

from ._helpers import _pkg

try:
    from re import _compiler as _regex_compiler
    from re import _parser as _regex_parser
except ImportError:  # Python 3.10
    import sre_compile as _regex_compiler
    import sre_parse as _regex_parser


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
    pkg = _pkg()
    mix_doctor = pkg.mix_doctor
    tracks = {t["index"]: t for t in layout["tracks"]}
    fed = {}
    for ch in channels:
        if ch.get("type") == 5:  # Automation clips carry no audio.
            continue
        fed.setdefault(ch["fx_track"], []).append(ch)
    destinations = pkg._destinations(tracks)
    free = [i for i, t in sorted(tracks.items()) if i and not pkg._active_insert(t, fed, destinations)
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
        if rename and names and pkg._default_name(t):
            edits.append(pkg._edit("mixer.setName", track=i, name=" / ".join(names)[:64]))
        roles = {mix_doctor.track_role(name) for name in names}
        role = mix_doctor.track_role(t["name"]) or (next(iter(roles)) if len(roles) == 1 else None)
        if not role:
            continue
        if color:
            role_color = layout["named_colors"][mix_doctor.ROLE_COLORS[role]]
            if t.get("color") != role_color:
                edits.append(pkg._edit("mixer.setColor", track=i, color=role_color))
        if (create_buses and i not in destinations and not mix_doctor.is_bus_name(t["name"])
                and t.get("sends") == [0] and t.get("master_send_level") is not None
                and abs(t["master_send_level"] - 0.8) < .001):
            groups.setdefault(role, []).append(i)
    edits.extend(pkg._edit("channels.routeToMixer", index=op["channel"], mixer_track=op["track"]) for op in assignments)
    for role, members in groups.items():
        if len(members) < 2:
            continue
        if not free:
            notes.append(f"No verified free insert for the {role} bus.")
            continue
        bus = free.pop(0)
        name = f"{role.title()} Bus"
        buses.append({"track": bus, "name": name, "role": role, "sources": members})
        edits.append(pkg._edit("mixer.setName", track=bus, name=name))
        if color:
            edits.append(pkg._edit("mixer.setColor", track=bus, color=layout["named_colors"][mix_doctor.ROLE_COLORS[role]]))
        edits.append(pkg._edit("mixer.route", src_track=bus, dst_track=0, enabled=True))
    connects = [pkg._edit("mixer.route", src_track=i, dst_track=bus["track"], enabled=True)
                for bus in buses for i in bus["sources"]]
    disconnects = [pkg._edit("mixer.route", src_track=op["params"]["src_track"], dst_track=0, enabled=False)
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


def _set_volume_db(client, *, track, db, report_rejection=False):
    options = {"report_rejection": True} if report_rejection else {}
    result = client.call("mixer.setVolumeDb", track=track, db=db, **options)
    if result.get("ok") is False:
        return result
    info = client.call("mixer.trackInfo", track=result["track"])
    if info.get("ok") is False:
        # A rejected readback cannot retract the earlier fader write.
        return {"ok": False, "error": info.get("error") or "Could not read the applied fader"}
    shown = info.get("volume_db")
    expected = result.get("expected_db")
    info["clamped"] = result.get("clamped", False)
    info["verified"] = isinstance(shown, (int, float)) and (
        shown == float("-inf") if expected is None else abs(shown - expected) <= 0.05)
    if not info["verified"] and isinstance(shown, (int, float)) and db < -60 and shown < -60:
        info["note"] = "FL's fader moves in steps too coarse to hit levels below about -60 dB exactly."
    return info


def register(tools: Any, *, refs: dict[str, Callable[..., Any]] | None = None) -> None:
    @tools.read("Count Mixer Tracks")
    def mixer_count() -> dict[str, Any]:
        """Return total FL Studio Mixer track count (`count`, including Master at 0) and insert count (FL 2025.1+).

        Use to check valid Mixer track bounds before routing or editing—FL 2026 projects
        can have fewer than 125 inserts (default template has 16). Use `mixer_all_tracks`
        to list track names and fader levels. Read-only.
        """
        return _pkg().get_client().call("mixer.count")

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
        return _pkg().get_client().call("mixer.trackInfo", track=track)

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
        return _pkg().get_client().call("mixer.allTracks", include_empty=include_empty)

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
        return _pkg().get_client().call("mixer.setVolume", track=track, volume=volume)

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
        return _pkg().get_client().call("mixer.setPan", track=track, pan=pan)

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
        return _pkg().get_client().call("mixer.mute", track=track, muted=muted)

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
        return _pkg().get_client().call("mixer.solo", track=track, solo=solo)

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
        return _pkg().get_client().call("mixer.arm", track=track, armed=armed)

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
        return _pkg().get_client().call("mixer.setName", track=track, name=name)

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
        return _pkg().get_client().call("mixer.setColor", track=track, color=color)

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
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Mute, audition, color or route a set of Mixer tracks by index or name.

        Use `mixer_organize` to allocate inserts or build stem buses, and `mixer_route` for one connection.
        For group solo, FL marks the first match as soloed and keeps the other matches and their feeds
        and sends audible. Use `reset_solos` to release the native solo. The tool validates selectors
        before editing and reports individual FL results. Preview with `dry_run=True`.
        """
        pkg = _pkg()
        global_action = action in {"reset_solos", "unmute_all"}
        if not global_action and tracks is None and not name_pattern:
            raise ValueError("Supply tracks or name_pattern for this bulk edit")
        regex = None
        if name_pattern is not None:
            preflight = pkg._PREFLIGHT_BULK_PATTERN.get()
            regex = (preflight[1] if preflight is not None and preflight[0] == name_pattern
                     else pkg._compile_bulk_pattern(name_pattern))
        client = pkg.get_client()
        layout = action in {"solo", "unmute_all"}
        data = client.call("mixer.allTracks", include_empty=True, **({"layout": True} if layout else {}))
        by_index = {t["index"]: t for t in data["tracks"]}
        matched = pkg._bulk_match(by_index, tracks, name_pattern, regex)
        if action in {"reset_solos", "unsolo"}:
            matched = [t for t in matched if t.get("is_solo") and (t["index"] or action == "unsolo")]
        if action == "unmute_all":
            fed = {c["fx_track"] for c in client.call("channels.all")["channels"] if c.get("type") != 5}
            destinations = pkg._destinations(by_index)
            matched = [t for t in matched if t.get("is_muted") and pkg._active_insert(t, fed, destinations)]
        indexes = [t["index"] for t in matched]
        if action == "color":
            if color is None:
                raise ValueError("Supply color for the color action")
            value = client.call("mixer.colorValue", color=color)["color"]
            edits = [pkg._edit("mixer.setColor", track=i, color=value) for i in indexes]
        elif action == "route":
            if dst_track not in by_index or any(i == 0 or i == dst_track for i in indexes):
                raise ValueError("Supply a valid destination and distinct non-Master source tracks")
            edits = [pkg._edit("mixer.route", src_track=i, dst_track=dst_track, enabled=enabled) for i in indexes]
        elif action == "solo":
            edits = []
            if indexes:
                if len(indexes) > 1 and (0 in indexes or not data.get("routing_known")):
                    raise ValueError("Group solo needs insert tracks and readable routes")
                edits = [pkg._edit("mixer.solo", track=indexes[0], solo=True)]
                if len(indexes) > 1:
                    audible = pkg._solo_audible(by_index, indexes)
                    edits.extend(pkg._edit("mixer.mute", track=i, muted=False) for i in sorted(audible - {indexes[0]}))
        elif action in {"unsolo", "reset_solos"}:
            edits = [pkg._edit("mixer.solo", track=i, solo=False) for i in indexes]
        else:
            edits = [pkg._edit("mixer.mute", track=i, muted=action == "mute") for i in indexes]
        response = {"action": action, "dry_run": dry_run, "matched": matched, "plan": edits}
        if dry_run or not edits:
            return {**response, "ok": True, "results": []}
        if ctx is not None:
            confirm = pkg._confirm_destructive_action(
                ctx,
                message=f"Apply mixer bulk '{action}' across {len(matched)} track(s) ({len(edits)} edit(s))?",
                summary={"action": action, "matched_count": len(matched), "edit_count": len(edits)},
            )
            if not confirm.get("approved"):
                return {**response, "ok": False, "cancelled": True, "elicitation": confirm, "results": []}
        client.call("project.saveUndo", name=f"fLMCP bulk {action}")
        if action == "solo":
            results = pkg._run_edits(client, edits[:1])
            if results[0]["ok"]:
                results.extend(pkg._run_edits(client, edits[1:]))
        else:
            results = pkg._run_edits(client, edits)
        return {**response, "ok": len(results) == len(edits) and all(r["ok"] for r in results), "results": results}

    @tools.write("Organize Mixer Inserts and Buses", destructive=True)
    def mixer_organize(
        route_master_channels: Annotated[bool, Field(description="Give each audio channel routed straight to Master its own unused insert.")] = True,
        rename_from_channels: Annotated[bool, Field(description="Name default-named inserts after the channels feeding them.")] = True,
        color_by_role: Annotated[bool, Field(description="Assign consistent colors to inserts recognized as drums, bass, vocals, synths, or effects.")] = True,
        create_buses: Annotated[bool, Field(description="Create role buses for groups of at least two eligible inserts feeding Master directly.")] = False,
        dry_run: Annotated[bool, Field(description="Return the routing, naming, and color plan without edits by default. Set False to checkpoint and apply.")] = True,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Organize the mix by assigning audio channels to unused inserts, naming tracks, coloring roles and optionally building buses.

        Use `mixer_bulk` for edits to a list of tracks with known indices. Preview this plan first.
        Existing sends and non-unity Master routes are preserved. Applying saves a Mixer checkpoint,
        records original channel assignments and verifies the layout. Inserts whose availability
        cannot be verified are skipped.
        """
        pkg = _pkg()
        client = pkg.get_client()

        def read_layout():
            return client.call("mixer.allTracks", include_empty=True, layout=True)

        def read_channels():
            return client.call("channels.all")["channels"]

        channels = read_channels()
        layout = read_layout()
        if "named_colors" not in layout:
            return {"ok": False, "error": "The bridge lacks mixer layout support. Update the FL Studio bridge."}
        options = (route_master_channels, rename_from_channels, color_by_role, create_buses)
        planned = pkg._organize_plan(channels, layout, *options)
        prep, connects, disconnects, assignments, buses, notes = planned
        plan = prep + connects + disconnects
        response = {"ok": True, "dry_run": dry_run, "plan": plan, "channel_assignments": assignments,
                    "buses": buses, "notes": notes}
        if dry_run or not plan:
            return response
        if ctx is not None:
            confirm = pkg._confirm_destructive_action(
                ctx,
                message=(
                    f"Organize mixer: {len(plan)} edit(s), {len(assignments)} channel assignment(s), "
                    f"and {len(buses)} bus(es)?"
                ),
                summary={
                    "edit_count": len(plan),
                    "channel_assignments": len(assignments),
                    "buses": len(buses),
                },
            )
            if not confirm.get("approved"):
                return {**response, "ok": False, "cancelled": True, "elicitation": confirm, "results": []}
        checkpoint = pkg.mix_session.automatic_name("pre-organize")
        affected_tracks = sorted({
            v for op in plan for k in ("track", "src_track", "dst_track")
            if isinstance((v := op["params"].get(k)), int)
        })
        pkg.mix_session.save(
            checkpoint,
            include_plugin_params=False,
            channel_indices=[op["channel"] for op in assignments],
            track_indices=affected_tracks or None,
        )
        response["checkpoint"] = checkpoint
        if pkg._organize_plan(read_channels(), read_layout(), *options) != planned:
            return {**response, "ok": False, "error": "The project layout changed after planning. Preview again."}
        client.call("project.saveUndo", name="fLMCP organize mixer")
        results = pkg._run_edits(client, prep)
        prepared = len(results) == len(prep) and all(r["ok"] for r in results)
        if prepared and connects:
            # Confirm bus setup before touching source routes. Only detach a direct Master
            # send after a fresh read confirms that this source is connected to its bus.
            prepared = all(op["verified"] for op in pkg._verify_layout(prep, read_channels(), read_layout()))
            if prepared:
                results.extend(pkg._run_edits(client, connects))
                readback = pkg._verify_layout(connects, (), read_layout())
                safe = [op for op, state in zip(disconnects, readback) if state["verified"]]
                results.extend(pkg._run_edits(client, safe))
        verification = pkg._verify_layout(plan, read_channels(), read_layout())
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
        return _pkg().get_client().call("mixer.setStereoSep", track=track, separation=separation)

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
        return _pkg().get_client().call("mixer.setSendLevel", src_track=src_track, dst_track=dst_track, level=level)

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
        return _pkg().get_client().call("mixer.route", src_track=src_track, dst_track=dst_track, enabled=enabled)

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
        return _set_volume_db(_pkg().get_client(), track=track, db=db)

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
        return _pkg().get_client().call("mixer.select", track=track)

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
        select: Annotated[
            bool,
            Field(description="If True, also focus `track` in FL Studio's Mixer after linking (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Link a 0-based Channel Rack instrument to a target Mixer track from the Mixer side.

        Equivalent to `channel_route_to_mixer` (prefer `channel_route_to_mixer` for simple
        channel routing, and `mixer_route` for Mixer-to-Mixer sends). Validates both
        `channel` and `track` bounds before applying and raises a tool error if out of range.
        """
        return _pkg().get_client().call(
            "mixer.linkChannelToTrack",
            channel=channel,
            track=track,
            mode=mode,
            select=select,
        )
