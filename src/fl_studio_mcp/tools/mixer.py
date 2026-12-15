"""Mixer: track volume/pan/mute/solo/arm/name/color/stereo-sep/routes/FX slots."""

from __future__ import annotations

import array
import asyncio
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import functools
import logging
import math
import re
import shutil
import struct
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Optional
from uuid import uuid4

from mcp.server.mcpserver import Context
from pydantic import Field

from .. import (
    fx_chains,
    fx_intents,
    mcp_ux,
    mix_balance,
    mix_converge,
    mix_doctor,
    mix_macros,
    mix_session,
    session_console,
    vocal_engine,
)
from ..bridge_client import get_client
from ._meta import ToolRegistrar

log = logging.getLogger(__name__)

try:
    from re import _compiler as _regex_compiler
    from re import _parser as _regex_parser
except ImportError:  # Python 3.10
    import sre_compile as _regex_compiler
    import sre_parse as _regex_parser

PEAK_SAMPLE_INTERVAL = 0.05
METER_SETTLE = 0.3  # after a start, the meters still hold the last level heard


def _watch_peaks(
    seconds: float,
    play: bool,
    ctx: Any = None,
) -> tuple[dict[int, float], dict[int, str], int, bool]:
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
    last_report = -1.0
    try:
        while True:
            elapsed = time.monotonic() - begin
            if elapsed >= seconds:
                break
            result = client.call("mixer.peaks", include_silent=False)
            if not started or elapsed >= METER_SETTLE:
                samples += 1
                for t in result.get("tracks", []):
                    level = max(float(t.get("left") or 0), float(t.get("right") or 0))
                    held[t["track"]] = max(held.get(t["track"], 0.0), level)
                    names[t["track"]] = t.get("name")
            if ctx is not None and (last_report < 0.0 or elapsed - last_report >= 0.25):
                last_report = elapsed
                mcp_ux.report_progress_sync(
                    ctx,
                    min(0.99, max(0.0, elapsed / seconds)),
                    1.0,
                    f"Watching mixer peaks ({elapsed:.1f}s / {seconds:.1f}s)",
                )
            time.sleep(PEAK_SAMPLE_INTERVAL)
    finally:
        if started:
            client.call("transport.stop")
    if ctx is not None:
        mcp_ux.report_progress_sync(ctx, 1.0, 1.0, f"Peak watch complete ({samples} samples)")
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


AUDIO_EXTRA_HINT = 'pip install "flmcp-studio[audio]"'


def _audio_deps_error() -> dict[str, Any] | None:
    """A structured error when the `[audio]` extra (numpy, scipy, soundfile) is missing, else None."""
    import importlib.util

    missing = [pkg for pkg in ("numpy", "scipy", "soundfile") if importlib.util.find_spec(pkg) is None]
    if not missing:
        return None
    return {"ok": False, "error": f"missing optional audio dependencies ({', '.join(missing)})",
            "hint": AUDIO_EXTRA_HINT}


# Fruity Parametric EQ 2 band-type switch positions for the shapes the fitter plans with.
_EQ2_SHAPES = {"low_shelf": (5 / 7, "Low shelf"), "peaking": (6 / 7, "Peaking"), "high_shelf": (1.0, "High shelf")}
EQ2_WIDTH_NOTE = (
    "Band widths were left as they are: Fruity Parametric EQ 2 has no verified mapping from the "
    "planned `bw_q` to its width knob. The next bounce measures the real curve either way."
)


def _eq2_limiter_slots(client, track: int) -> dict[str, Any]:
    """The EQ 2 and limiter slots the EQ 2 master fit reads and writes on `track`.

    The last Fruity Limiter on the track, and the last Fruity Parametric EQ 2
    before it (or the last EQ 2 at all when none sits before it).
    """
    from .. import ears_pro

    slots = client.call("mixer.fxSlots", track=track).get("slots") or []

    def named(plugin: str) -> list[int]:
        return [int(s["slot"]) for s in slots
                if s.get("valid") and str(s.get("name") or "").casefold() == plugin.casefold()]

    limiter_slots = named(ears_pro.LIMITER_PLUGIN)
    limiter_slot = limiter_slots[-1] if limiter_slots else None
    eq_slots = named(ears_pro.EQ2_PLUGIN)
    eq_before = [slot for slot in eq_slots if limiter_slot is None or slot < limiter_slot]
    eq_slot = (eq_before or eq_slots)[-1] if eq_slots else None
    return {"eq_slot": eq_slot, "limiter_slot": limiter_slot, "eq_slots": eq_slots, "limiter_slots": limiter_slots}


_READBACK_NUMBER = re.compile(r"([-+]?\d+(?:[.,]\d+)?)\s*(k)?\s*(hz|db)\b", re.IGNORECASE)


def _parse_display(text: Any, unit: str) -> float | None:
    """A value in `unit` ('hz' or 'db') from a plugin display string such as '1.2 kHz' or '-3.0 dB'."""
    if not isinstance(text, str):
        return None
    match = _READBACK_NUMBER.search(text)
    if not match or match.group(3).lower() != unit:
        return None
    value = float(match.group(1).replace(",", "."))
    if match.group(2):
        value *= 1000.0
    return value if math.isfinite(value) else None


def _read_eq2_limiter_state(client, track: int) -> dict[str, Any]:
    """Read the live EQ 2 band freqs/levels and the limiter ceiling the master fit would edit.

    Returns `current_bands` (list or None), `current_limiter_ceiling_db` (float or
    None) and a JSON-clean `readback` summary. Display strings that don't parse
    (or a missing plugin) leave the value None, so the planner uses its defaults.
    """
    picked = _eq2_limiter_slots(client, track)
    eq_slot, limiter_slot = picked["eq_slot"], picked["limiter_slot"]

    def displays(slot: int, needle: str, wanted: set[str]) -> dict[str, str | None]:
        loc = {"index": track, "slot": slot, "location": "mixer"}
        found = client.call("plugins.findParam", **loc, name_contains=needle)
        out: dict[str, str | None] = {}
        for match in found.get("matches") or []:
            name = str(match.get("name", ""))
            if name.casefold() in wanted and name.casefold() not in out:
                got = client.call("plugins.getParam", **loc, param=match["idx"])
                out[name.casefold()] = got.get("value_string")
        return out

    bands: list[dict[str, Any]] = []
    if eq_slot is not None:
        wanted = {f"band {b} {k}" for b in range(1, 8) for k in ("freq", "level")}
        shown = displays(eq_slot, "Band", wanted)
        for band in range(1, 8):
            freq = _parse_display(shown.get(f"band {band} freq"), "hz")
            gain = _parse_display(shown.get(f"band {band} level"), "db")
            row: dict[str, Any] = {"band": band}
            if freq is not None and freq > 0:
                row["freq_hz"] = freq
            if gain is not None:
                row["gain_db"] = gain
            if len(row) > 1:
                bands.append(row)
    ceiling = None
    if limiter_slot is not None:
        shown = displays(limiter_slot, "Limiter ceiling", {"limiter ceiling"})
        ceiling = _parse_display(shown.get("limiter ceiling"), "db")
    return {
        "current_bands": bands or None,
        "current_limiter_ceiling_db": ceiling,
        "readback": {"eq_slot": eq_slot, "limiter_slot": limiter_slot, "bands_read": len(bands),
                     "limiter_ceiling_db": ceiling},
    }


_AUDIO_PREVIEW_MAX_FILES = 24


def _audio_preview_dir() -> Path:
    d = Path(tempfile.gettempdir()) / "flmcp_audio_previews"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prune_audio_previews(preview_dir: Path, keep: int = _AUDIO_PREVIEW_MAX_FILES) -> None:
    try:
        files = sorted(
            (p for p in preview_dir.glob("*.wav") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in files[keep:]:
            stale.unlink(missing_ok=True)
    except OSError:
        pass


def _write_pcm16_wav_bytes(
    samples_f32: list[float] | Any,
    sample_rate: int,
    channels: int,
    *,
    max_bytes: int = 700_000,
) -> bytes | None:
    """Encode normalized [-1, 1] audio samples to a bounded 16-bit PCM WAV byte string."""
    import io

    if sample_rate <= 0 or channels < 1:
        return None
    if hasattr(samples_f32, "ndim"):  # numpy array (frames, ch)
        import numpy as np

        arr = np.asarray(samples_f32, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.size == 0:
            return None
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        arr = np.clip(arr, -1.0, 1.0)
        out_ch = int(arr.shape[1])
        out_rate = int(sample_rate)
        if 44 + arr.shape[0] * out_ch * 2 > max_bytes:
            mono = arr.mean(axis=1)
            out_ch = 1
            if out_rate > 22050:
                step = max(1, int(round(out_rate / 22050)))
                n_out = len(mono) // step
                if n_out > 0:
                    mono = mono[: n_out * step].reshape(n_out, step).mean(axis=1)
                    out_rate = max(8000, out_rate // step)
            max_frames = max(1, (max_bytes - 44) // 2)
            mono = mono[:max_frames]
            pcm = np.round(np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
        else:
            pcm = np.round(arr * 32767.0).astype("<i2")
        raw = pcm.tobytes()
    else:
        n_frames = len(samples_f32) // channels
        if n_frames <= 0:
            return None
        out_ch = channels
        out_rate = int(sample_rate)
        if 44 + n_frames * out_ch * 2 > max_bytes:
            mono_list = [
                sum(float(samples_f32[f * channels + c]) for c in range(channels)) / channels
                for f in range(n_frames)
            ]
            out_ch = 1
            if out_rate > 22050:
                step = max(1, int(round(out_rate / 22050)))
                mono_list = [
                    sum(mono_list[i : i + step]) / step
                    for i in range(0, (len(mono_list) // step) * step, step)
                ]
                out_rate = max(8000, out_rate // step)
            max_frames = max(1, (max_bytes - 44) // 2)
            mono_list = mono_list[:max_frames]
            vals = array.array("h", (max(-32767, min(32767, int(round(v * 32767.0)))) for v in mono_list))
        else:
            vals = array.array(
                "h",
                (
                    max(-32767, min(32767, int(round(max(-1.0, min(1.0, float(v))) * 32767.0))))
                    for v in samples_f32[: n_frames * channels]
                ),
            )
        if sys.byteorder == "big":
            vals.byteswap()
        raw = vals.tobytes()

    if 44 + len(raw) > max_bytes:
        return None
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(out_ch)
        wf.setsampwidth(2)
        wf.setframerate(out_rate)
        wf.writeframes(raw)
    return buf.getvalue()


def _decode_float32_wav_stdlib(path: Path, max_sec: float) -> tuple[list[float], int, int] | None:
    """Pure-stdlib IEEE float32 WAV reader fallback for preview encoding."""
    try:
        raw_file = path.read_bytes()
    except OSError:
        return None
    if len(raw_file) < 44 or raw_file[:4] != b"RIFF" or raw_file[8:12] != b"WAVE":
        return None
    fmt_tag: int | None = None
    channels = 0
    sample_rate = 0
    bits = 0
    data_bytes: bytes | None = None
    pos = 12
    total = len(raw_file)
    while pos + 8 <= total:
        chunk_id = raw_file[pos : pos + 4]
        (chunk_size,) = struct.unpack_from("<I", raw_file, pos + 4)
        body_start = pos + 8
        body_end = min(total, body_start + chunk_size)
        if chunk_id == b"fmt " and body_end - body_start >= 16:
            fmt_tag, channels, sample_rate, _avg, _align, bits = struct.unpack_from(
                "<HHIIHH", raw_file, body_start,
            )
        elif chunk_id == b"data":
            data_bytes = raw_file[body_start:body_end]
        pos = body_start + chunk_size + (chunk_size & 1)
    if fmt_tag != 3 or bits != 32 or channels < 1 or sample_rate <= 0 or not data_bytes:
        return None
    frame_bytes = channels * 4
    n_frames = len(data_bytes) // frame_bytes
    if max_sec > 0:
        n_frames = min(n_frames, max(1, int(max_sec * sample_rate)))
    if n_frames <= 0:
        return None
    vals = array.array("f")
    vals.frombytes(data_bytes[: n_frames * frame_bytes])
    if sys.byteorder != "little":
        vals.byteswap()
    return [v if math.isfinite(v) else 0.0 for v in vals], sample_rate, channels


def _wav_bytes_sampwidth(data: bytes) -> int | None:
    """Sample width in bytes of an in-memory WAV, or None when it can't be read."""
    import io
    import wave

    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            return int(wf.getsampwidth())
    except Exception:
        return None


def _is_pcm16_wav(path: Path) -> bool:
    """True for a stdlib-readable 16-bit PCM WAV file."""
    import wave

    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getsampwidth() == 2
    except Exception:
        return False


def _retain_audio_preview(
    source: str | Path | None,
    slug: str,
    *,
    max_sec: float = 15.0,
    max_bytes: int = 700_000,
) -> Path | None:
    """Create a retained, stdlib-readable PCM16 WAV preview in tempdir and prune older previews.

    Handles both PCM WAVs (via stdlib `mcp_ux.encode_audio_clip_wav`) and IEEE float32 WAVs
    written by `live_audio.capture_live` (or FLAC/OGG when `soundfile` is installed).
    Returns None gracefully on missing, empty (0-byte), or unreadable files.
    """
    if source is None:
        return None
    p = Path(source).expanduser()
    try:
        if not p.is_file() or p.stat().st_size <= 0:
            return None
    except OSError:
        return None

    wav_bytes: bytes | None = None
    encoded = mcp_ux.encode_audio_clip_wav(p, max_sec=max_sec, max_bytes=max_bytes)
    if encoded is not None and _wav_bytes_sampwidth(encoded[0]) == 2:
        wav_bytes = encoded[0]
    else:
        # Float, 24/32-bit PCM (e.g. PCM_24 stems) or compressed audio: convert to PCM16.
        try:
            import soundfile as sf

            with sf.SoundFile(str(p)) as fh:
                sr = int(fh.samplerate)
                ch = int(fh.channels)
                frames = fh.frames if max_sec <= 0 else min(fh.frames, max(1, int(max_sec * sr)))
                data = fh.read(frames=frames, dtype="float32", always_2d=True)
            wav_bytes = _write_pcm16_wav_bytes(data, sr, ch, max_bytes=max_bytes)
        except Exception:
            decoded = _decode_float32_wav_stdlib(p, max_sec=max_sec)
            if decoded is not None:
                samples, sr, ch = decoded
                wav_bytes = _write_pcm16_wav_bytes(samples, sr, ch, max_bytes=max_bytes)

    if not wav_bytes:
        return None
    try:
        preview_dir = _audio_preview_dir()
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(slug or "preview")).strip("-") or "preview"
        dest = preview_dir / f"{safe_slug[:32]}-{uuid4().hex[:8]}.wav"
        dest.write_bytes(wav_bytes)
        _prune_audio_previews(preview_dir)
        return dest
    except OSError as exc:
        log.debug("Could not write audio preview for %s: %s", p, exc)
        return None


def _retain_mixed_audio_preview(
    path_a: str | Path | None,
    path_b: str | Path | None,
    slug: str,
    *,
    max_sec: float = 15.0,
) -> Path | None:
    """Sum two solo captures 50/50 into a retained PCM16 A/B preview (falls back to path_b)."""
    if path_a is not None and path_b is not None:
        pa, pb = Path(path_a), Path(path_b)
        try:
            if pa.is_file() and pb.is_file() and pa.stat().st_size > 0 and pb.stat().st_size > 0:
                import numpy as np
                import soundfile as sf

                with sf.SoundFile(str(pa)) as fa, sf.SoundFile(str(pb)) as fb:
                    if fa.samplerate == fb.samplerate and fa.samplerate > 0:
                        sr = int(fa.samplerate)
                        max_frames = int(max_sec * sr) if max_sec > 0 else max(fa.frames, fb.frames)
                        n = min(fa.frames, fb.frames, max_frames)
                        if n > 0:
                            a = fa.read(frames=n, dtype="float32", always_2d=True)
                            b = fb.read(frames=n, dtype="float32", always_2d=True)
                            ch = max(a.shape[1], b.shape[1])
                            if a.shape[1] < ch:
                                a = np.repeat(a, ch, axis=1)
                            if b.shape[1] < ch:
                                b = np.repeat(b, ch, axis=1)
                            mixed = 0.5 * (a[:, :ch] + b[:, :ch])
                            wav_bytes = _write_pcm16_wav_bytes(mixed, sr, ch)
                            if wav_bytes:
                                preview_dir = _audio_preview_dir()
                                safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(slug or "ab")).strip("-") or "ab"
                                dest = preview_dir / f"{safe_slug[:32]}-{uuid4().hex[:8]}.wav"
                                dest.write_bytes(wav_bytes)
                                _prune_audio_previews(preview_dir)
                                return dest
        except Exception:
            log.debug("Could not mix A/B preview; falling back to secondary clip", exc_info=True)
    return _retain_audio_preview(path_b or path_a, slug, max_sec=max_sec)


def _make_balance_progress_cb(
    ctx: Any,
) -> tuple[Callable[[dict[str, Any]], None] | None, Any]:
    """Bridge `mix_balance` event-dict progress callbacks to `mcp_ux.make_progress_forwarder(ctx)`."""
    forwarder = mcp_ux.make_progress_forwarder(ctx)
    if forwarder is None:
        return None, None

    def _on_event(ev: dict[str, Any]) -> None:
        if not isinstance(ev, dict):
            return
        phase = str(ev.get("phase") or "working")
        step = ev.get("step")
        total = ev.get("total")
        name = str(ev.get("name") or "")
        role = str(ev.get("role") or "")
        if phase == "measuring" and total:
            frac = min(0.85, max(0.0, (float(step or 0) / max(1.0, float(total))) * 0.85))
            label = f"{name} ({role})" if name and role else (name or role or "track")
            msg = f"Measuring {label} [{step}/{total}]"
        elif phase == "applying":
            frac = 0.90
            msg = f"Applying {total or 0} mix adjustment(s)"
        elif phase == "bouncing" and total:
            frac = min(0.95, max(0.0, float(step or 0) / max(1.0, float(total))))
            msg = f"Bouncing {name or 'stem'} [{step}/{total}]"
        else:
            frac = 0.5
            msg = phase
        forwarder(frac, msg)

    return _on_event, forwarder


def _confirm_destructive_action(
    ctx: Any,
    *,
    message: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Invoke `mcp_ux.confirm_or_elicit(..., fallback_approve=True)` safely from a sync tool."""
    coro_fn = functools.partial(
        mcp_ux.confirm_or_elicit,
        ctx,
        message=message,
        summary=summary,
        dry_run=False,
        fallback_approve=True,
    )
    try:
        from anyio import from_thread

        return from_thread.run(coro_fn)
    except RuntimeError:
        pass
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_fn())
    # Called directly on the event-loop thread: we can neither await the elicitation nor
    # block on it without deadlocking, so refuse instead of silently approving.
    log.warning("Destructive-action confirmation invoked on the event-loop thread; refusing")
    return {
        "approved": False,
        "mode": "unavailable_on_event_loop",
        "reason": "Confirmation could not be requested from the event-loop thread; nothing was changed.",
        "summary": summary,
    }


def _load_live_memory_roles(client: Any) -> dict[str, Any] | None:
    """Best-effort load of per-project mixer/channel roles from project_memory."""
    try:
        from .. import project_memory

        project_path: str | None = None
        project_name: str | None = None
        try:
            meta = client.call("project.metadata")
            if isinstance(meta, dict):
                raw_title = meta.get("title") or meta.get("project_name")
                if isinstance(raw_title, str) and raw_title.strip():
                    project_name = raw_title.strip()
                raw_path = meta.get("path") or meta.get("flp_path")
                if isinstance(raw_path, str) and raw_path.strip():
                    project_path = raw_path.strip()
        except Exception:
            pass
        if project_path is None:
            try:
                from .. import fl_windows, flp_transaction

                title_fn = getattr(fl_windows, "fl_main_window_title", None)
                title = title_fn() if callable(title_fn) else None
                if title:
                    resolved = flp_transaction.resolve_live_project_path(window_title=str(title))
                    if resolved.get("ok"):
                        project_path = resolved["path"]
            except Exception:
                pass
        memory = project_memory.load_memory(project_path, project_name=project_name)
        if not isinstance(memory, dict):
            return None
        mx = memory.get("mixer_roles") or {}
        ch = memory.get("channel_roles") or {}
        if mx or ch:
            return {"mixer_roles": mx, "channel_roles": ch}
    except Exception:
        log.debug("Could not load project memory roles", exc_info=True)
    return None


def _capture_live_section(
    client: Any,
    seconds: float,
    *,
    start_bar: float | None = None,
    end_bar: float | None = None,
    output_path: str | None = None,
    backend: str = "auto",
    device: str | None = None,
    strict_fl_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Start FL transport if stopped, audition optional bar range, capture live audio, restore transport."""
    from .. import live_audio

    started = False
    with _section(start_bar, end_bar) as (section, _was_playing):
        if not client.call("transport.status").get("is_playing"):
            client.call("transport.start")
            started = True
            time.sleep(0.08)
        try:
            cap = live_audio.capture_live(
                seconds,
                output_path=output_path,
                backend=backend,
                device=device,
                strict_fl_only=strict_fl_only,
            )
        finally:
            if started:
                client.call("transport.stop")
    prov = cap.get("capture_provenance")
    if strict_fl_only and isinstance(prov, dict) and prov.get("isolated_to_fl") is False:
        if cap.get("temporary") and cap.get("path"):
            Path(cap["path"]).unlink(missing_ok=True)
        raise RuntimeError(
            "Live capture was not isolated to FL Studio (capture_provenance.isolated_to_fl=False) "
            "while strict_fl_only=True. Refusing unisolated desktop/browser audio."
        )
    return cap, section, started


def _call_batch_checked(client: Any, edits: list[tuple[str, dict[str, Any]]]) -> list[str]:
    """Run `edits` in batches of 16 and return one message per failed edit.

    Inspects every batch item's ``ok`` field (the bridge reports a failed action as
    ``{"ok": False, "error": ...}`` without raising) and keeps going after a failure.
    """
    failures: list[str] = []
    for offset in range(0, len(edits), 16):
        chunk = edits[offset : offset + 16]
        try:
            results = client.call_batch(chunk)
        except Exception as exc:  # noqa: BLE001 - surfaced as a warning
            failures.extend(f"{action}({params}) failed: {exc}" for action, params in chunk)
            continue
        if not isinstance(results, list):
            continue
        for (action, params), item in zip(chunk, results):
            if isinstance(item, dict) and item.get("ok") is False:
                failures.append(f"{action}({params}) failed: {item.get('error') or 'unknown error'}")
    return failures


def _restore_solo_mute(
    client: Any,
    orig_states: dict[int, tuple[bool, bool]],
    last_soloed: int | None,
) -> list[str]:
    """Unconditionally clear temporary solo and restore original mixer mute/solo flags.

    Each step runs on its own, so a failed un-solo never skips the mute/solo restore.
    Returns one warning per failed step (empty when everything was restored).
    """
    warnings: list[str] = []
    if last_soloed is not None:
        try:
            res = client.call("mixer.solo", track=last_soloed, solo=False)
            if isinstance(res, dict) and res.get("ok") is False:
                warnings.append(f"mixer.solo(track={last_soloed}, solo=False) failed: {res.get('error')}")
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed clearing temporary solo on track %s", last_soloed, exc_info=True)
            warnings.append(f"mixer.solo(track={last_soloed}, solo=False) failed: {exc}")
    restore_edits: list[tuple[str, dict[str, Any]]] = [
        ("mixer.solo", {"track": idx, "solo": True})
        for idx, (_muted, soloed) in sorted(orig_states.items())
        if soloed
    ]
    restore_edits.extend(
        ("mixer.mute", {"track": idx, "muted": muted})
        for idx, (muted, _soloed) in sorted(orig_states.items())
    )
    warnings.extend(_call_batch_checked(client, restore_edits))
    if warnings:
        log.warning("Mixer solo/mute restore had %d failure(s): %s", len(warnings), warnings)
    return warnings


def _apply_eq2_limiter_plan(
    client,
    plan: dict[str, Any],
    track: int,
    auto_load: bool,
    load_effect,
    *,
    apply_width: bool = False,
) -> dict[str, Any]:
    """Write one `plan_eq2_limiter_iteration` result to the EQ 2 and limiter on `track`.

    Uses the last Fruity Limiter on the track and the last Fruity Parametric EQ 2 before
    it. Delegates parameter writes (including calibrated `Band N width` when
    `apply_width=True`) to `ears_pro.apply_eq2_plan_live` under a scoped mix checkpoint.
    """
    from .. import ears_pro

    picked = _eq2_limiter_slots(client, track)
    eq_slot, limiter_slot = picked["eq_slot"], picked["limiter_slot"]
    eq_slots, limiter_slots = picked["eq_slots"], picked["limiter_slots"]
    eq_edits = plan["eq"].get("edits") or []
    missing = [plugin for plugin, slot in ((ears_pro.EQ2_PLUGIN, eq_slot), (ears_pro.LIMITER_PLUGIN, limiter_slot))
               if slot is None]
    if missing and not auto_load:
        return {"ok": False, "applied": False, "applied_edits": [],
                "error": f"{' and '.join(missing)} not found on mixer track {track}",
                "hint": "Pass auto_load_plugins=True, or load them with mixer_load_effect (the EQ before the limiter)."}

    def order_error(eq_at: int, lim_at: int) -> dict[str, Any]:
        return {"ok": False, "applied_edits": [],
                "targets": {"eq": {"plugin": ears_pro.EQ2_PLUGIN, "slot": eq_at},
                            "limiter": {"plugin": ears_pro.LIMITER_PLUGIN, "slot": lim_at}},
                "error": (f"{ears_pro.EQ2_PLUGIN} (slot {eq_at}) sits after {ears_pro.LIMITER_PLUGIN} "
                          f"(slot {lim_at}) on mixer track {track}; EQ edits there would bypass the ceiling, "
                          "so nothing was written"),
                "hint": (f"Move {ears_pro.EQ2_PLUGIN} to a slot before {ears_pro.LIMITER_PLUGIN} in FL's mixer "
                         "(or load a new EQ 2 into an earlier slot), then call again.")}

    if eq_edits and not missing and eq_slot > limiter_slot:
        return {**order_error(eq_slot, limiter_slot), "applied": False}

    checkpoint = mix_session.automatic_name("pre-eq2-master")
    mix_session.save(checkpoint, include_plugin_params=True, track_indices=[track])
    restore_hint = f"mix_checkpoint_restore('{checkpoint}')"
    out: dict[str, Any] = {"checkpoint": checkpoint, "undo_hint": restore_hint}
    loaded: list[str] = []
    edits: list[dict[str, Any]] = []

    def applied_any() -> bool:
        return any(row.get("verified") for row in edits) or bool(loaded)

    try:
        client.call("project.saveUndo", name="fLMCP EQ2 master fit")
        for plugin in missing:  # the EQ first, so it lands before a limiter loaded with it
            got = load_effect(track, plugin)
            new = got.get("loaded") or []
            if not got.get("ok") or len(new) != 1:
                return {**out, "ok": False, "applied": bool(loaded), "applied_edits": [],
                        "error": f"Could not load {plugin} on mixer track {track}", "load": got,
                        "hint": f"Restore with {restore_hint} to remove anything loaded so far."}
            loaded.append(plugin)
            if plugin == ears_pro.EQ2_PLUGIN:
                eq_slot = int(new[0]["slot"])
            else:
                limiter_slot = int(new[0]["slot"])

        if eq_edits and eq_slot > limiter_slot:
            # A freshly loaded EQ 2 landed in the next free slot, after the existing limiter.
            fail = order_error(eq_slot, limiter_slot)
            fail["hint"] += f" Or restore with {restore_hint} to remove the loaded plugin."
            return {**out, **fail, "applied": bool(loaded), "loaded": list(loaded)}

        warnings: list[str] = []
        if len(eq_slots) > 1 or len(limiter_slots) > 1:
            warnings.append(
                f"Several instances found (EQ 2 slots {eq_slots}, limiter slots {limiter_slots}): "
                f"edited EQ slot {eq_slot} and limiter slot {limiter_slot}."
            )

        live_res = ears_pro.apply_eq2_plan_live(
            client,
            plan,
            track=track,
            eq_slot=eq_slot,
            limiter_slot=limiter_slot,
            apply_width=apply_width,
            apply_limiter=True,
            auto_load_plugins=False,
            save_undo=False,
        )
        edits = list(live_res.get("applied_edits") or [])
        if eq_edits and not apply_width:
            warnings.append(EQ2_WIDTH_NOTE)
        elif not eq_edits and eq_slot > limiter_slot:
            warnings.append(
                f"The EQ (slot {eq_slot}) sits after the limiter (slot {limiter_slot}); it was not edited, "
                "but move it before the limiter before applying EQ changes."
            )
    except Exception as exc:  # noqa: BLE001 - keep the checkpoint in the answer whatever failed after it
        return {**out, "ok": False, "applied": applied_any(), "applied_edits": edits,
                "error": f"{type(exc).__name__}: {exc}",
                "hint": f"The step stopped part-way; restore with {restore_hint}."}

    failed = [row for row in edits if not row.get("verified")]
    out.update({
        "ok": not failed,
        "applied": applied_any(),
        "master_track": track,
        "targets": {"eq": {"plugin": ears_pro.EQ2_PLUGIN, "slot": eq_slot, "loaded": ears_pro.EQ2_PLUGIN in loaded},
                    "limiter": {"plugin": ears_pro.LIMITER_PLUGIN, "slot": limiter_slot,
                                "loaded": ears_pro.LIMITER_PLUGIN in loaded}},
        "applied_edits": edits,
        "width_applied": bool(apply_width and eq_edits),
    })
    if failed:
        out["error"] = f"{len(failed)} of {len(edits)} parameter writes were not verified"
        out["hint"] = f"See `applied_edits`; restore with {restore_hint}."
    if warnings:
        out["warnings"] = warnings
    return out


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
        ctx: Context | None = None,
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
        if ctx is not None:
            confirm = _confirm_destructive_action(
                ctx,
                message=f"Apply mixer bulk '{action}' across {len(matched)} track(s) ({len(edits)} edit(s))?",
                summary={"action": action, "matched_count": len(matched), "edit_count": len(edits)},
            )
            if not confirm.get("approved"):
                return {**response, "ok": False, "cancelled": True, "elicitation": confirm, "results": []}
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
        ctx: Context | None = None,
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
        if ctx is not None:
            confirm = _confirm_destructive_action(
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
        checkpoint = mix_session.automatic_name("pre-organize")
        affected_tracks = sorted({
            v for op in plan for k in ("track", "src_track", "dst_track")
            if isinstance((v := op["params"].get(k)), int)
        })
        mix_session.save(
            checkpoint,
            include_plugin_params=False,
            channel_indices=[op["channel"] for op in assignments],
            track_indices=affected_tracks or None,
        )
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
        preset: Annotated[
            str | None,
            Field(description="Optional user or factory `.fst` preset name (discover via `plugin_search_presets`, e.g. 'Cathedral' for `Fruity Reeverb 2`) or full `.fst` path to load instead of the blank init plugin."),
        ] = None,
    ) -> dict[str, Any]:
        """Load an effect plugin or named `.fst` preset into the next free 0-based FX slot of a Mixer track.

        Use `plugin_search(kind='effect')` for blank plugin init presets, `plugin_search_presets`
        to discover user and factory effect presets (loaded directly when `preset` is provided),
        or `mixer_apply_chain` for a curated multi-effect stock chain with checkpoints.
        Returns the 0-based slot index it landed in so you can tune it via
        `plugin_set_param_value(..., location='mixer')`; fails if all allocated FX slots on
        the track are full or the preset cannot be resolved. (FL's API cannot load Channel
        Rack instruments.)
        """
        from .. import paths
        from ..plugin_database import resolve, resolve_preset

        if preset:
            preset_entry = resolve_preset(preset, plugin=plugin or None, kind="effect")
            entry_path = preset_entry.path
            entry_name = preset_entry.plugin or plugin or preset_entry.name
            preset_meta = preset_entry.as_dict()
        else:
            entry = resolve(plugin, "effect")
            entry_path = entry.path
            entry_name = entry.name
            preset_meta = None
        install = paths.fl_install_dir()
        client = get_client()
        fl_dir = str(install) if install else None
        result = client.call("mixer.loadEffect", track=track, preset=str(entry_path), fl_dir=fl_dir)
        if result.get("other_drive"):
            staged = _stage_preset(entry_path, str(result.get("data_system") or ""))
            if staged is not None:
                result = client.call("mixer.loadEffect", track=track, preset=str(staged), fl_dir=fl_dir)
        result.pop("other_drive", None)
        result.pop("data_system", None)
        result["plugin"] = entry_name
        if preset_meta is not None:
            result["preset"] = preset_meta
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
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Monitor FL Studio playback for 1–120 seconds and return the maximum held peak (dBFS) per Mixer track.

        Use when you need reliable held peak readings across a musical phrase or specific
        Playlist bar range; use `mixer_peaks` for a zero-wait instant snapshot or
        `mixer_diagnose` for full problem detection with fix recommendations. Temporarily
        starts/stops playback and restores original playhead, loop mode, and Playlist selection.
        """
        with _section(start_bar, end_bar) as (section, was_playing):
            held, names, samples, started = _watch_peaks(seconds, play or was_playing, ctx=ctx)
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
            compact_enabled = (availability["groups"].get("compact") or {}).get("enabled_tools") or []
            compact_mixer = "fl_mixer" in compact_enabled
            for finding in result["findings"]:
                tool = finding.get("tool")
                if not tool or tool in enabled:
                    continue
                if tool in availability["disabled_tools"]:
                    finding.update(available=False, requires_toolset="mixer")
                    finding["fix"] += f" Remove {tool} from FLMCP_DISABLE_TOOLS and restart to use it."
                elif compact_mixer:
                    short_action = tool
                    for pref in ("mixer_", "mix_"):
                        if short_action.startswith(pref):
                            short_action = short_action[len(pref):]
                            break
                    finding.update(router="fl_mixer", router_action=short_action)
                else:
                    finding.update(available=False, requires_toolset="mixer")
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
        tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 0-based Mixer track indices to capture for a fast scoped checkpoint (e.g. `[0, 1, 2]`). Omit/None to snapshot the entire Mixer."),
        ] = None,
    ) -> dict[str, Any]:
        """Capture a named server-side snapshot of Mixer controls, routing, EQ, FX slots, and optional FX parameters.

        Part of the `mixer` group's checkpoint workflow: call before major EQ, gain-staging,
        or FX-chain edits so you can inspect changes with `mix_checkpoint_diff` and roll
        back with verified readback via `mix_checkpoint_restore`. Pass `tracks=[...]` for fast
        single-track or bus-only snapshots on large projects instead of reading every insert.
        Fails if `name` is invalid or already exists.
        """
        return mix_session.save(name, include_plugin_params, notes, track_indices=tracks)

    @tools.write("Delete or Prune Mix Checkpoints", destructive=True)
    def mix_checkpoint_delete(
        name: Annotated[
            str | None,
            Field(description="Exact saved checkpoint name to delete (discover via `mix_checkpoint_list`). Leave None when pruning with `prune_prefix`."),
        ] = None,
        prune_prefix: Annotated[
            str | None,
            Field(description="Optional filename prefix to prune (e.g. 'pre-' to trim automatic rollback points while keeping `keep_latest` newest matches)."),
        ] = None,
        keep_latest: Annotated[
            int,
            Field(description="Number of newest matching checkpoints to keep when `prune_prefix` is used (default 20, >= 0)."),
        ] = 20,
    ) -> dict[str, Any]:
        """Delete a single saved server-side mix checkpoint by `name`, or prune older automatic checkpoints matching `prune_prefix`.

        Pass exactly one of `name` (remove one checkpoint) or `prune_prefix` (retain the newest
        `keep_latest` snapshots starting with that prefix, e.g. 'pre-'). Only removes local JSON
        checkpoint files managed by fLMCP; never touches FL Studio or `.flp` files.
        """
        if bool(name) == (prune_prefix is not None):
            raise ValueError("Provide either name or prune_prefix (not both)")
        if name:
            return mix_session.delete(name)
        return mix_session.prune(keep=keep_latest, prefix=prune_prefix or "")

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
        staged_tracks = sorted({0, *(row["track"] for row in plan)})
        mix_session.save(name, include_plugin_params=False, track_indices=staged_tracks)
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
        mix_session.save(checkpoint, include_plugin_params=(plan["target"] != "track_eq"), track_indices=[track])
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
        mix_session.save(name, track_indices=[track])
        results = []
        for step in plan:
            try:
                results.append(fx_chains.apply_step(client, track, step, mixer_load_effect, mixer_set_slot))
            except Exception as exc:
                results.append({"plugin": step["plugin"], "ok": False, "error": str(exc)})
        return {"ok": all(s["ok"] for s in results), "checkpoint": name, "steps": results}

    @tools.write("Listen and Measure Live Mix", destructive=True)
    def mixer_listen(
        seconds: Annotated[
            float,
            Field(description="Duration in seconds to audition and capture live output audio (0.5 to 60.0, default 4.0). Use >= 3.0 s for LRA and short-term LUFS."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition (temporarily switches to Song mode and restores transport afterward)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during capture (must exceed `start_bar`)."),
        ] = None,
        target_lufs: Annotated[
            float,
            Field(description="Target integrated loudness in LUFS for flagging gain headroom or over-compression (default -14.0 LUFS)."),
        ] = -14.0,
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference audio file (WAV/FLAC/OGG/MP3) for level-matched 6-band tonal and stereo comparison."),
        ] = None,
        output_path: Annotated[
            str | None,
            Field(description="Optional `.wav` destination path to retain the recorded audio; omit to delete the temporary capture after analysis."),
        ] = None,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Audio capture backend: 'auto' (Windows FL-only WASAPI process loopback -> endpoint loopback / macOS 14.2+ CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input' (e.g. BlackHole)."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive output/input device name substring (see `audio_list_loopback_devices`)."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser loopback fallback (default False)."),
        ] = False,
        include_media: Annotated[
            bool,
            Field(description="If True (default), attach a playable audio preview entry via MCP `_media` for clients supporting inline `AudioContent`."),
        ] = True,
    ) -> dict[str, Any]:
        """Audition the live FL Studio mix without closing FL Studio and return full BS.1770 loudness, true peak, tonal balance, and stereo metrics.

        Solves the offline-render limitation during active mixing: starts FL playback on the
        requested `start_bar`–`end_bar` section, captures desktop/loopback audio (WASAPI loopback
        on Windows with FL Studio ASIO, native macOS 14.2+ CoreAudio Process Tap isolating FL
        Studio, or a virtual loopback input like BlackHole), restores the transport, and analyzes
        the recording with optional `reference_path` comparison. Passing `output_path` writes/overwrites
        a `.wav` file on disk. Pass `strict_fl_only=True` to forbid desktop fallback and surface
        `capture_provenance`. Use `mixer_peak_watch` when you only need per-track linear peak meters.
        """
        import importlib.util

        missing = [pkg for pkg in ("numpy", "scipy", "soundfile") if importlib.util.find_spec(pkg) is None]
        if missing:
            return {"ok": False, "error": f"missing optional audio dependencies ({', '.join(missing)}). Install with: pip install \"flmcp-studio[audio]\""}
        if reference_path is not None and not Path(reference_path).is_file():
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}
        if not math.isfinite(seconds) or not 0.5 <= seconds <= 60.0:
            raise ValueError("seconds must be finite and between 0.5 and 60.0")

        client = get_client()
        cap, section, started = _capture_live_section(
            client,
            seconds,
            start_bar=start_bar,
            end_bar=end_bar,
            output_path=output_path,
            backend=backend,
            device=device,
            strict_fl_only=strict_fl_only,
        )

        wav = Path(cap["path"])
        out: dict[str, Any] = {"ok": True, "section": section, "started_playback": started, "capture": cap}
        if isinstance(cap.get("capture_provenance"), dict):
            out["capture_provenance"] = cap["capture_provenance"]
        try:
            from ..loudness import compare, report
            out["loudness"] = report(str(wav), target_lufs)
            session_console.record_meters(out["loudness"])  # feeds the Session Console gauges
            if reference_path is not None:
                out["reference_comparison"] = compare(str(wav), reference_path)
            if include_media and wav.is_file() and wav.stat().st_size > 0:
                # Retain a bounded PCM16 preview before deleting temporary raw captures so
                # `_meta.py`'s `rich_media` wrapper can encode inline `AudioContent`.
                if cap.get("temporary"):
                    preview_wav = _retain_audio_preview(wav, "listen")
                    if preview_wav is not None:
                        out["_media"] = [mcp_ux.make_media_entry("audio", preview_wav, label="Live Mix Listen")]
                elif mcp_ux.encode_audio_clip_wav(wav, max_sec=15.0) is not None:
                    out["_media"] = [mcp_ux.make_media_entry("audio", wav, label="Live Mix Listen")]
                else:
                    preview_wav = _retain_audio_preview(wav, "listen")
                    media_path = preview_wav if preview_wav is not None else wav
                    out["_media"] = [mcp_ux.make_media_entry("audio", media_path, label="Live Mix Listen")]
        finally:
            if cap.get("temporary"):
                wav.unlink(missing_ok=True)
                cap["path"] = None
        return out

    def _compare_masking_impl(
        track_a: int,
        track_b: int,
        *,
        seconds: float,
        start_bar: float | None,
        end_bar: float | None,
        backend: str,
        device: str | None,
        strict_fl_only: bool = False,
        retain_preview_slug: str | None = None,
    ) -> tuple[dict[str, Any], Path | None]:
        import importlib.util
        from ..live_audio import analyze_masking

        if track_a == track_b or track_a <= 0 or track_b <= 0:
            raise ValueError("track_a and track_b must be distinct insert track indices (>= 1)")
        if not math.isfinite(seconds) or not 0.5 <= seconds <= 30.0:
            raise ValueError("seconds must be finite and between 0.5 and 30.0")
        missing = [pkg for pkg in ("numpy", "scipy", "soundfile") if importlib.util.find_spec(pkg) is None]
        if missing:
            return {
                "ok": False,
                "error": f"missing optional audio dependencies ({', '.join(missing)}). Install with: pip install \"flmcp-studio[audio]\"",
            }, None

        client = get_client()
        layout = client.call("mixer.allTracks", include_empty=True).get("tracks") or []
        by_idx = {t["index"]: t for t in layout}
        if track_a not in by_idx or track_b not in by_idx:
            raise ValueError("track_a or track_b is out of range for this project's Mixer")
        label_a = by_idx[track_a].get("name") or f"Insert {track_a}"
        label_b = by_idx[track_b].get("name") or f"Insert {track_b}"
        orig_states = {t["index"]: (bool(t.get("is_muted")), bool(t.get("is_solo"))) for t in layout}

        last_soloed: int | None = None

        def _capture_solo(track_idx: int) -> dict[str, Any]:
            nonlocal last_soloed
            last_soloed = track_idx  # before the call: a raised-but-applied solo must be undone
            client.call("mixer.solo", track=track_idx, solo=True)
            cap, _, _ = _capture_live_section(
                client,
                seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                backend=backend,
                device=device,
                strict_fl_only=strict_fl_only,
            )
            return cap

        cap_a: dict[str, Any] | None = None
        cap_b: dict[str, Any] | None = None
        preview_path: Path | None = None
        report: dict[str, Any] | None = None
        try:
            cap_a = _capture_solo(track_a)
            cap_b = _capture_solo(track_b)
            report = analyze_masking(cap_a["path"], cap_b["path"], label_a=label_a, label_b=label_b)
            report["track_a"] = track_a
            report["track_b"] = track_b
            report["seconds_per_track"] = seconds
            report["silent_a"] = bool(cap_a.get("silent_capture"))
            report["silent_b"] = bool(cap_b.get("silent_capture"))
            if isinstance(cap_a.get("capture_provenance"), dict) or isinstance(cap_b.get("capture_provenance"), dict):
                report["capture_provenance"] = {
                    "track_a": cap_a.get("capture_provenance"),
                    "track_b": cap_b.get("capture_provenance"),
                }
            if retain_preview_slug is not None:
                preview_path = _retain_mixed_audio_preview(
                    cap_a.get("path"), cap_b.get("path"), retain_preview_slug,
                )
            return report, preview_path
        finally:
            # Clear the active solo (even if capture failed on track_a) and restore mute/solo flags.
            masking_warnings = _restore_solo_mute(client, orig_states, last_soloed)
            if masking_warnings and isinstance(report, dict):
                report["restore_warnings"] = masking_warnings
            for cap in (cap_a, cap_b):
                if cap and cap.get("path"):
                    Path(cap["path"]).unlink(missing_ok=True)

    @tools.read("Compare Spectral Masking Between Two Tracks")
    def mixer_compare_masking(
        track_a: Annotated[
            int,
            Field(description="First 1-based Mixer insert track index (e.g. Kick)."),
        ],
        track_b: Annotated[
            int,
            Field(description="Second 1-based Mixer insert track index (e.g. Bass or Vocal; must differ from `track_a`)."),
        ],
        seconds: Annotated[
            float,
            Field(description="Capture duration in seconds per soloed track (0.5 to 30.0, default 3.0)."),
        ] = 3.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for both tracks so the exact same musical phrase is compared."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during both passes."),
        ] = None,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live capture backend: 'auto' (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input'."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring (see `audio_list_loopback_devices`)."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser fallback (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Solo two Mixer tracks one after another, capture their live audio, and detect real per-band spectral masking clashes (20 Hz–16 kHz).

        Unlike `mixer_diagnose` (which inspects built-in 3-band EQ knobs), this tool measures
        actual audio spectra via live loopback capture (no closing FL Studio) across 8 frequency
        bands and reports actionable EQ carving or sidechain ducking suggestions. Automatically
        restores original solo/mute states and transport position afterward.
        """
        report, _ = _compare_masking_impl(
            track_a,
            track_b,
            seconds=seconds,
            start_bar=start_bar,
            end_bar=end_bar,
            backend=backend,
            device=device,
            strict_fl_only=strict_fl_only,
        )
        return report

    @tools.write("Setup Sidechain Compression", destructive=True)
    def mixer_setup_sidechain(
        source_track: Annotated[
            int,
            Field(description="1-based trigger Mixer insert track index (e.g. Kick; cannot be Master 0)."),
        ],
        target_track: Annotated[
            int,
            Field(description="0-based destination Mixer track index to duck (e.g. Bass or Pad insert; must differ from `source_track`)."),
        ],
        style: Annotated[
            Literal["gentle", "duck", "pump"],
            Field(description="Sidechain response preset: 'gentle' (transparent 2.5:1), 'duck' (tight 4.5:1 default), or 'pump' (heavy 8:1 EDM pumping)."),
        ] = "duck",
        amount: Annotated[
            float,
            Field(description="Intensity multiplier clamped to 0.25–2.0 scaling threshold margin and ratio (default 1.0)."),
        ] = 1.0,
        slot: Annotated[
            int | None,
            Field(description="Optional 0-based FX slot on `target_track` containing an existing compressor/limiter; omit to reuse Fruity Limiter or auto-load one."),
        ] = None,
        auto_load: Annotated[
            bool,
            Field(description="If True (default), load `Fruity Limiter` into the first free slot on `target_track` when none is present."),
        ] = True,
        measure_seconds: Annotated[
            float,
            Field(description="Optional playback duration (1–60 s) to measure `source_track` peak and derive the compressor threshold automatically; 0 uses preset threshold."),
        ] = 0.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar when metering `source_track`."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar when metering `source_track`."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), return the planned silent send route and compressor settings without modifying FL Studio; set False to save a scoped checkpoint and apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Route a silent (0%) sidechain send from `source_track` to `target_track` and configure sidechain compression with a scoped rollback checkpoint.

        Replaces a multi-step manual workflow (`mixer_route` + `mixer_set_send_level(0.0)` +
        loading `Fruity Limiter` + tuning threshold/ratio/attack/release). Preview with
        `dry_run=True` first. Reports `sidechain_input_bound` honestly if the plugin requires a
        one-click sidechain selector assignment inside FL Studio's UI.
        """
        if not math.isfinite(measure_seconds) or measure_seconds < 0 or measure_seconds > 60:
            raise ValueError("measure_seconds must be finite and between 0 and 60")
        client = get_client()
        source_peak_db: float | None = None
        if measure_seconds > 0 or start_bar is not None or end_bar is not None:
            with _section(start_bar, end_bar):
                held, _, _, _ = _watch_peaks(measure_seconds or 4.0, True)
            peak = held.get(source_track, 0.0)
            source_peak_db = mix_doctor.to_db(peak) if peak > 0 else None
        plan = mix_macros.plan_sidechain(
            client, source_track, target_track,
            style=style, amount=amount, slot=slot, auto_load=auto_load,
            source_peak_db=source_peak_db,
        )
        if not plan.get("ok") or dry_run:
            return {**plan, "dry_run": dry_run, "source_peak_db": source_peak_db}
        checkpoint = mix_session.automatic_name("pre-sidechain")
        mix_session.save(checkpoint, track_indices=[source_track, target_track])
        try:
            client.call("project.saveUndo", name=f"fLMCP sidechain {source_track}->{target_track}")
            applied = mix_macros.apply_sidechain(client, plan, mixer_load_effect, mixer_set_slot)
            return {**applied, "dry_run": False, "checkpoint": checkpoint, "source_peak_db": source_peak_db, "plan": plan}
        except Exception as exc:
            return {"ok": False, "dry_run": False, "checkpoint": checkpoint, "error": str(exc), "plan": plan}

    @tools.write("Setup Parallel FX Send Return", destructive=True)
    def mixer_setup_send(
        source_tracks: Annotated[
            list[int],
            Field(description="List of 1-based Mixer insert track indices to feed into the parallel FX return track."),
        ],
        return_track: Annotated[
            int | None,
            Field(description="Optional 1-based destination Mixer insert index for the return bus; omit/None to auto-pick the first unused uncustomized insert."),
        ] = None,
        effect: Annotated[
            str,
            Field(description="Built-in return recipe ('reverb_return' default, 'delay_return') or any effect name from FL's Plugin database."),
        ] = "reverb_return",
        preset: Annotated[
            str | None,
            Field(description="Optional user or factory `.fst` preset name (see `plugin_search_presets`) to load on the return track instead of the default recipe."),
        ] = None,
        send_level: Annotated[
            float,
            Field(description="Normalized send level from each source track to the return track (0.0..1.0, default 0.25)."),
        ] = 0.25,
        name: Annotated[
            str | None,
            Field(description="Optional label for the return track (defaults to 'Reverb Send', 'Delay Send', or '<effect> Send')."),
        ] = None,
        color: Annotated[
            str | None,
            Field(description="Optional named color (e.g. 'cyan', 'teal') or '#RRGGBB' hex for the return track."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview the allocated return track, sends, and effect without modifying FL; set False to save a scoped checkpoint and apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Create and wire a parallel FX send/return bus (e.g. shared 100%-wet reverb or synced delay) for one or more Mixer inserts in a single step.

        Allocates an unused insert when `return_track` is omitted, names and colors it, connects
        every track in `source_tracks` at `send_level`, loads the 100%-wet effect (or named `.fst`
        preset), and saves a scoped rollback checkpoint when `dry_run=False`.
        """
        client = get_client()
        plan = mix_macros.plan_send(
            client, source_tracks,
            return_track=return_track, effect=effect, preset=preset,
            send_level=send_level, name=name, color=color,
        )
        if not plan.get("ok") or dry_run:
            return {**plan, "dry_run": dry_run}
        checkpoint = mix_session.automatic_name("pre-send")
        mix_session.save(checkpoint, track_indices=[*plan["source_tracks"], plan["return_track"]])
        try:
            client.call("project.saveUndo", name=f"fLMCP send {plan['return_name']}")
            applied = mix_macros.apply_send(client, plan, mixer_load_effect, mixer_set_slot)
            return {**applied, "dry_run": False, "checkpoint": checkpoint, "plan": plan}
        except Exception as exc:
            return {"ok": False, "dry_run": False, "checkpoint": checkpoint, "error": str(exc), "plan": plan}

    @tools.write("Auto-Fix Mix Doctor Findings", destructive=True)
    def mixer_auto_fix(
        listen_seconds: Annotated[
            float,
            Field(description="Optional seconds of playback (0 = instant snapshot, 1..120 = held peaks) used by `mixer_diagnose` before selecting fixes."),
        ] = 0.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition when `listen_seconds > 0`."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop when `listen_seconds > 0`."),
        ] = None,
        severities: Annotated[
            list[Literal["high", "medium", "low"]] | None,
            Field(description="Finding severities eligible for automatic fixing (default None -> `['high', 'medium']`; pass `['high', 'medium', 'low']` to include gentle cleanup suggestions)."),
        ] = None,
        allow_organize: Annotated[
            bool,
            Field(description="If True, also allow `mixer_organize` restructuring fixes (default False to limit changes to safe level/routing/bypass/EQ fixes)."),
        ] = False,
        max_fixes: Annotated[
            int,
            Field(description="Maximum number of findings to apply in one pass (default 12, >= 1)."),
        ] = 12,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), preview planned fixes and skipped findings without modifying FL; set False to save a checkpoint and execute."),
        ] = True,
    ) -> dict[str, Any]:
        """Run `mixer_diagnose` and preview or apply its safe, actionable fixes in one checkpointed batch.

        Always review the `dry_run=True` preview first. By default fixes only `'high'` and
        `'medium'` findings (clipping faders, dead-end inserts, left-on solos, disabled FX racks,
        overlapping EQ boosts) and leaves structural `mixer_organize` proposals untouched unless
        `allow_organize=True`. Applying saves a mix checkpoint and native FL undo marker first.
        """
        diagnosis = mixer_diagnose(listen_seconds=listen_seconds, start_bar=start_bar, end_bar=end_bar)
        plan = mix_macros.plan_auto_fix(
            diagnosis,
            severities=tuple(severities) if severities is not None else ("high", "medium"),
            allow_organize=allow_organize,
            max_fixes=max_fixes,
        )
        planned = plan["planned"]
        if dry_run or not planned:
            return {
                "ok": True,
                "dry_run": dry_run,
                "summary_before": diagnosis.get("summary"),
                "planned": planned,
                "skipped": plan["skipped"],
            }

        dispatch: dict[str, Any] = {
            "mixer_set_volume_db": mixer_set_volume_db,
            "mixer_route": mixer_route,
            "mixer_solo": mixer_solo,
            "mixer_mute": mixer_mute,
            "mixer_set_slots_enabled": mixer_set_slots_enabled,
            "mixer_set_slot": mixer_set_slot,
            "mixer_set_eq_band": mixer_set_eq_band,
            "mixer_apply_intent": mixer_apply_intent,
            "mixer_organize": mixer_organize,
        }
        needs_full = any(step["tool"] in {"mixer_solo", "mixer_organize"} for step in planned)
        needs_params = any(step["tool"] == "mixer_apply_intent" for step in planned)
        checkpoint = mix_session.automatic_name("pre-autofix")
        mix_session.save(
            checkpoint,
            include_plugin_params=needs_params,
            track_indices=None if needs_full else (plan["affected_tracks"] or None),
        )
        get_client().call("project.saveUndo", name="fLMCP mixer auto-fix")
        results = []
        all_ok = True
        for step in planned:
            fn = dispatch.get(step["tool"])
            if fn is None:
                results.append({**step, "ok": False, "error": f"Unsupported auto-fix tool: {step['tool']}"})
                all_ok = False
                continue
            try:
                outcome = fn(**step["args"])
                step_ok = not (isinstance(outcome, dict) and outcome.get("ok") is False)
                results.append({**step, "ok": step_ok, "result": outcome})
                all_ok = all_ok and step_ok
            except Exception as exc:
                results.append({**step, "ok": False, "error": str(exc)})
                all_ok = False
        return {
            "ok": all_ok,
            "dry_run": False,
            "checkpoint": checkpoint,
            "summary_before": diagnosis.get("summary"),
            "applied": results,
            "skipped": plan["skipped"],
        }

    @tools.write("Auto-Match Mix to Reference or Genre Profile", destructive=True)
    def mixer_auto_match_reference(
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference WAV/FLAC/MP3 audio file to match. Omit to use a built-in calibrated genre `profile`."),
        ] = None,
        profile: Annotated[
            Literal["modern_trap", "dnb", "streaming_pop", "house_club", "lofi_chill", "hiphop_boom_bap", "rock_master"] | None,
            Field(description="Built-in mastering target profile when `reference_path` is omitted (default `'streaming_pop'`)."),
        ] = None,
        target_lufs: Annotated[
            float | None,
            Field(description="Optional explicit integrated LUFS override (-30.0..-3.0); defaults to the reference file or genre profile LUFS."),
        ] = None,
        ceiling_dbtp: Annotated[
            float,
            Field(description="Maximum safe True Peak ceiling in dBTP (-6.0..0.0, default -1.0). Any iteration exceeding this triggers automatic trim or rollback."),
        ] = -1.0,
        seconds: Annotated[
            float,
            Field(description="Duration in seconds of each live loopback audition pass (0.5..30.0, default 4.0)."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to loop (e.g. the loudest drop/chorus)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop."),
        ] = None,
        max_iterations: Annotated[
            int,
            Field(description="Maximum closed-loop Measure -> Adjust -> Re-Measure passes when `dry_run=False` (1..4, default 2)."),
        ] = 2,
        adjust_eq: Annotated[
            bool,
            Field(description="If True (default), apply damped Master 3-band EQ corrections toward the target tonal curve."),
        ] = True,
        adjust_gain: Annotated[
            bool,
            Field(description="If True (default), trim/raise Master volume within safe True Peak headroom toward target LUFS."),
        ] = True,
        adjust_stereo: Annotated[
            bool,
            Field(description="If True (default), adjust Master stereo separation toward target stereo width and low-end mono correlation."),
        ] = True,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live audio capture backend: 'auto' (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input'."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring (see `audio_list_loopback_devices`)."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), capture once, score against the target, and preview the exact planned Master adjustments without editing FL Studio; set False to run the closed-loop convergence engine."),
        ] = True,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser fallback (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Run a closed-loop live Measure -> Adjust -> Re-Measure mastering pass on the Master track toward a reference audio file or genre profile.

        Captures live mix output via `mixer_listen`, computes damped Master EQ, gain/headroom,
        and stereo-separation deltas against either `reference_path` or one of 7 calibrated
        profiles (`modern_trap`, `dnb`, `streaming_pop`, `house_club`, `lofi_chill`,
        `hiphop_boom_bap`, `rock_master`), applies changes under a scoped Master checkpoint,
        and re-measures after each iteration. Automatically rolls back to the best-scoring
        checkpoint if True Peak exceeds `ceiling_dbtp` or composite error worsens. Records
        before/after A/B audio to the Session Console and MCP `_media` when captures exist.
        Always preview with `dry_run=True` first; requires `[audio]` extras for BS.1770 analysis.
        """
        if not 1 <= max_iterations <= 4:
            raise ValueError("max_iterations must be between 1 and 4")
        if reference_path is not None and not Path(reference_path).is_file():
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}

        target = mix_converge.resolve_target(
            reference_path=reference_path,
            profile=profile,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
        )
        client = get_client()
        forwarder = mcp_ux.make_progress_forwarder(ctx)

        def _prog(fraction: float, message: str) -> None:
            if forwarder is not None:
                forwarder(fraction, message)

        def _read_master_state() -> tuple[list[dict[str, Any]], float, float]:
            info = client.call("mixer.trackInfo", track=0)
            eq_resp = client.call("mixer.getEQ", track=0)
            eq_bands = eq_resp.get("bands") or []
            vol_db = float(info.get("volume_db") if info.get("volume_db") is not None else 0.0)
            stereo_sep = float(info.get("stereo_separation") if info.get("stereo_separation") is not None else 0.0)
            return eq_bands, vol_db, stereo_sep

        def _measure_now() -> dict[str, Any]:
            return mixer_listen(
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                target_lufs=target.integrated_lufs,
                backend=backend,
                device=device,
                strict_fl_only=strict_fl_only,
                include_media=True,
            )

        def _media_path(listen_res: dict[str, Any]) -> Path | None:
            entries = listen_res.get("_media") or []
            if entries and isinstance(entries[0], dict) and entries[0].get("path"):
                p = Path(str(entries[0]["path"]))
                return p if p.is_file() else None
            return None

        try:
            _prog(0.1, f"Capturing baseline mix for {target.label}")
            first_listen = _measure_now()
            if not first_listen.get("ok"):
                return first_listen
            measured = first_listen["loudness"]
            before_media = _media_path(first_listen)
            eq_bands, vol_db, stereo_sep = _read_master_state()
            first_plan = mix_converge.plan_master_iteration(
                measured, target, eq_bands, vol_db, stereo_sep,
                adjust_eq=adjust_eq, adjust_gain=adjust_gain, adjust_stereo=adjust_stereo,
            )
            if not first_plan.get("has_signal"):
                return {
                    "ok": False,
                    "dry_run": dry_run,
                    "error": "Captured silence — no measurable mix loudness or spectral energy.",
                    "hint": "Make sure FL Studio has audible tracks in the selected bar range and live loopback is active.",
                    "baseline_score": first_plan["scored"],
                }

            if dry_run or first_plan["converged"] or not first_plan["actions"]:
                _prog(1.0, "Reference match preview ready")
                preview_out: dict[str, Any] = {
                    "ok": True,
                    "dry_run": dry_run,
                    "target": {
                        "label": target.label,
                        "integrated_lufs": target.integrated_lufs,
                        "ceiling_dbtp": target.true_peak_ceiling_dbtp,
                        "width_side_mid": target.width_side_mid,
                        "bands_relative_db": target.bands_relative_db,
                    },
                    "baseline_score": first_plan["scored"],
                    "converged": first_plan["converged"],
                    "planned_actions": first_plan["actions"],
                    "available_profiles": sorted(mix_converge.GENRE_PROFILES),
                }
                if isinstance(first_listen.get("capture_provenance"), dict):
                    preview_out["capture_provenance"] = first_listen["capture_provenance"]
                return preview_out

            initial_cp = mix_session.automatic_name("pre-match-ref")
            mix_session.save(initial_cp, track_indices=[0], include_plugin_params=False)
            best_cp = initial_cp
            best_error = first_plan["scored"]["composite_error"]
            best_tp_excess = float(first_plan["scored"].get("true_peak_excess_db") or 0.0)
            best_after_media: Path | None = None
            best_after_loudness: dict[str, Any] | None = None
            iterations: list[dict[str, Any]] = []
            rolled_back = False
            cur_plan = first_plan

            try:
                client.call("project.saveUndo", name=f"fLMCP auto-match {target.label}")
                for step_num in range(1, max_iterations + 1):
                    actions = cur_plan["actions"]
                    if not actions:
                        break
                    _prog(
                        0.15 + 0.75 * ((step_num - 0.5) / max_iterations),
                        f"Iteration {step_num}/{max_iterations}: applying Master adjustments",
                    )
                    applied_log = []
                    for act in actions:
                        if act["kind"] == "eq_band":
                            res_a = mixer_set_eq_band(track=0, band=act["band"], gain_db=act["after_db"], freq_hz=act["freq_hz"])
                        elif act["kind"] == "master_volume_db":
                            res_a = mixer_set_volume_db(track=0, db=act["after_db"])
                        elif act["kind"] == "stereo_separation":
                            res_a = mixer_set_stereo_separation(track=0, separation=act["after"])
                        else:
                            res_a = {"ok": True}
                        if isinstance(res_a, dict) and res_a.get("ok") is False:
                            raise RuntimeError(str(res_a.get("error") or f"Master edit failed: {act['kind']}"))
                        applied_log.append(act)

                    _prog(
                        0.15 + 0.75 * (step_num / max_iterations),
                        f"Iteration {step_num}/{max_iterations}: re-measuring live mix",
                    )
                    re_listen = _measure_now()
                    if not re_listen.get("ok"):
                        mix_session.restore(best_cp)
                        rolled_back = True
                        iterations.append({"iteration": step_num, "actions": applied_log, "error": re_listen.get("error"), "rolled_back": True})
                        break

                    after_measured = re_listen["loudness"]
                    eq_bands, vol_db, stereo_sep = _read_master_state()
                    next_plan = mix_converge.plan_master_iteration(
                        after_measured, target, eq_bands, vol_db, stereo_sep,
                        adjust_eq=adjust_eq, adjust_gain=adjust_gain, adjust_stereo=adjust_stereo,
                    )
                    after_err = next_plan["scored"]["composite_error"]
                    after_tp_excess = float(next_plan["scored"].get("true_peak_excess_db") or 0.0)
                    tp_violated = after_tp_excess > 0.15 and after_tp_excess > best_tp_excess
                    improved = bool(next_plan.get("has_signal")) and (after_err < best_error - 0.05) and not tp_violated
                    iter_entry: dict[str, Any] = {
                        "iteration": step_num,
                        "actions": applied_log,
                        "score_before": cur_plan["scored"],
                        "score_after": next_plan["scored"],
                        "improved": improved,
                    }
                    if tp_violated:
                        iter_entry["true_peak_rollback"] = True
                    if improved:
                        best_error = after_err
                        best_tp_excess = after_tp_excess
                        best_after_media = _media_path(re_listen)
                        best_after_loudness = after_measured
                        iter_cp = mix_session.automatic_name(f"match-iter-{step_num}")
                        mix_session.save(iter_cp, track_indices=[0], include_plugin_params=False)
                        best_cp = iter_cp
                        iterations.append(iter_entry)
                        cur_plan = next_plan
                        if next_plan["converged"]:
                            break
                    else:
                        mix_session.restore(best_cp)
                        rolled_back = True
                        iter_entry["rolled_back_to"] = best_cp
                        iterations.append(iter_entry)
                        break
            except Exception as exc:
                rollback_ok = False
                rollback_error: str | None = None
                try:
                    rb = mix_session.restore(best_cp)
                    rollback_ok = bool(rb.get("ok", True)) if isinstance(rb, dict) else True
                    if not rollback_ok and isinstance(rb, dict):
                        rollback_error = str(rb.get("error") or "checkpoint restore failed")
                except Exception as rb_exc:
                    rollback_error = str(rb_exc)
                out: dict[str, Any] = {
                    "ok": False,
                    "dry_run": False,
                    "checkpoint": initial_cp,
                    "best_checkpoint": best_cp,
                    "rolled_back": rollback_ok,
                    "error": str(exc),
                    "iterations": iterations,
                }
                if rollback_error is not None:
                    out["rollback_error"] = rollback_error
                return out

            _prog(1.0, "Reference match complete" if not rolled_back else "Rolled back to best checkpoint")
            final_out: dict[str, Any] = {
                "ok": True,
                "dry_run": False,
                "checkpoint": initial_cp,
                "best_checkpoint": best_cp,
                "rolled_back": rolled_back,
                "target": {
                    "label": target.label,
                    "integrated_lufs": target.integrated_lufs,
                    "ceiling_dbtp": target.true_peak_ceiling_dbtp,
                },
                "baseline_error": first_plan["scored"]["composite_error"],
                "final_error": best_error,
                "error_reduction": round(first_plan["scored"]["composite_error"] - best_error, 3),
                "converged": cur_plan["converged"] and not rolled_back,
                "iterations": iterations,
            }
            if before_media is not None and best_after_media is not None:
                ab = session_console.record_ab_audio(
                    before_media,
                    best_after_media,
                    label=f"Auto-Match ({target.label})",
                    before_lufs=measured.get("integrated_lufs"),
                    after_lufs=(best_after_loudness or {}).get("integrated_lufs"),
                    before_tp_db=measured.get("true_peak_dbtp"),
                    after_tp_db=(best_after_loudness or {}).get("true_peak_dbtp"),
                )
                if ab is not None:
                    final_out["ab_audio_recorded"] = True
                final_out["_media"] = [
                    mcp_ux.make_media_entry("audio", before_media, label="Before Auto-Match"),
                    mcp_ux.make_media_entry("audio", best_after_media, label="After Auto-Match"),
                ]
            return final_out
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Auto-Unmask Two Clashing Tracks", destructive=True)
    def mixer_auto_unmask(
        primary_track: Annotated[
            int,
            Field(description="1-based Mixer insert track index to protect and keep forward (e.g. Kick or Lead Vocal)."),
        ],
        secondary_track: Annotated[
            int,
            Field(description="1-based Mixer insert track index to carve EQ pockets into (e.g. 808/Bass or Pad/Synth; must differ from `primary_track`)."),
        ],
        seconds: Annotated[
            float,
            Field(description="Live loopback capture duration per soloed track in seconds (0.5..30.0, default 3.0)."),
        ] = 3.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for both tracks."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop."),
        ] = None,
        max_cut_db: Annotated[
            float,
            Field(description="Maximum per-band EQ cut depth in dB on `secondary_track` (0.5..9.0, default 4.5)."),
        ] = 4.5,
        apply_sidechain: Annotated[
            bool,
            Field(description="If True and a sub/bass clash (<= 250 Hz) is detected, also wire gentle sidechain ducking from `primary_track` -> `secondary_track` (default False)."),
        ] = False,
        verify: Annotated[
            bool,
            Field(description="If True (default) and `dry_run=False`, re-run `mixer_compare_masking` after applying cuts to report measured before/after overlap reduction."),
        ] = True,
        backend: Annotated[
            Literal["auto", "wasapi_process", "wasapi", "coreaudio_tap", "input"],
            Field(description="Live capture backend: 'auto' (Windows WASAPI process/endpoint loopback / macOS CoreAudio Process Tap), 'wasapi_process', 'wasapi', 'coreaudio_tap', or 'input'."),
        ] = "auto",
        device: Annotated[
            str | None,
            Field(description="Optional case-insensitive loopback/input device name substring."),
        ] = None,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), measure spectral masking and preview the exact EQ cuts (and optional sidechain) without modifying FL Studio; set False to save a scoped checkpoint and apply."),
        ] = True,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True, require process-isolated FL-only live audio capture and refuse desktop/browser fallback (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Detect spectral clashes between two Mixer tracks via live loopback capture and automatically carve complementary EQ pockets on `secondary_track`.

        Runs `mixer_compare_masking` on `primary_track` vs. `secondary_track`, maps the worst
        competing bands onto `secondary_track`'s 3-band track EQ (and optionally wires gentle
        low-end sidechain ducking when clashes fall below 250 Hz), applies changes under a
        scoped rollback checkpoint, and optionally re-measures to verify overlap reduction
        while recording before/after A/B audio to Session Console and MCP `_media`.
        Always preview with `dry_run=True` first.
        """
        if not math.isfinite(max_cut_db) or not 0.5 <= max_cut_db <= 9.0:
            raise ValueError("max_cut_db must be finite and between 0.5 and 9.0")
        forwarder = mcp_ux.make_progress_forwarder(ctx)

        def _prog(fraction: float, message: str) -> None:
            if forwarder is not None:
                forwarder(fraction, message)

        try:
            _prog(0.1, f"Measuring spectral masking between tracks {primary_track} and {secondary_track}")
            masking_before, before_preview = _compare_masking_impl(
                primary_track,
                secondary_track,
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                backend=backend,
                device=device,
                strict_fl_only=strict_fl_only,
                retain_preview_slug=None if dry_run else f"unmask-before-{primary_track}-{secondary_track}",
            )
            if not masking_before.get("ok"):
                return masking_before

            client = get_client()
            sec_eq = (client.call("mixer.getEQ", track=secondary_track) or {}).get("bands") or []
            plan = mix_converge.plan_unmask_actions(
                masking_before,
                primary_track=primary_track,
                secondary_track=secondary_track,
                current_secondary_eq=sec_eq,
                max_cut_db=max_cut_db,
            )
            if dry_run or (not plan["eq_cuts"] and not (apply_sidechain and plan["recommend_sidechain"])):
                _prog(1.0, "Auto-unmask preview ready")
                return {
                    **plan,
                    "dry_run": dry_run,
                    "apply_sidechain": apply_sidechain and plan["recommend_sidechain"],
                    "masking_before": {
                        "overall_overlap": masking_before.get("overall_overlap"),
                        "clashes": masking_before.get("clashes"),
                    },
                }

            checkpoint = mix_session.automatic_name("pre-unmask")
            mix_session.save(
                checkpoint,
                track_indices=[primary_track, secondary_track],
                include_plugin_params=bool(apply_sidechain and plan["recommend_sidechain"]),
            )

            applied_cuts = []
            sidechain_result = None
            masking_after = None
            after_preview: Path | None = None
            overlap_reduction = None
            try:
                _prog(0.45, f"Applying {len(plan['eq_cuts'])} unmask EQ cut(s) on track {secondary_track}")
                client.call("project.saveUndo", name=f"fLMCP unmask {primary_track}/{secondary_track}")
                for cut in plan["eq_cuts"]:
                    res = mixer_set_eq_band(
                        track=secondary_track,
                        band=cut["band"],
                        gain_db=cut["after_db"],
                        freq_hz=cut["freq_hz"],
                        bandwidth=cut["bandwidth"],
                    )
                    applied_cuts.append({**cut, "result": res})

                if apply_sidechain and plan["recommend_sidechain"]:
                    _prog(0.65, f"Setting up gentle sidechain {primary_track} -> {secondary_track}")
                    sc_plan = mix_macros.plan_sidechain(
                        client, primary_track, secondary_track, style="gentle",
                    )
                    if sc_plan.get("ok"):
                        sidechain_result = mix_macros.apply_sidechain(
                            client, sc_plan, mixer_load_effect, mixer_set_slot,
                        )
                    else:
                        sidechain_result = sc_plan

                if verify:
                    _prog(0.75, "Re-measuring masking to verify overlap reduction")
                    masking_after, after_preview = _compare_masking_impl(
                        primary_track,
                        secondary_track,
                        seconds=seconds,
                        start_bar=start_bar,
                        end_bar=end_bar,
                        backend=backend,
                        device=device,
                        strict_fl_only=strict_fl_only,
                        retain_preview_slug=f"unmask-after-{primary_track}-{secondary_track}",
                    )
                    if masking_after.get("ok"):
                        before_ov = float(masking_before.get("overall_overlap") or 0.0)
                        after_ov = float(masking_after.get("overall_overlap") or 0.0)
                        overlap_reduction = round(before_ov - after_ov, 3)
            except Exception as exc:
                return {
                    "ok": False,
                    "dry_run": False,
                    "checkpoint": checkpoint,
                    "primary_track": primary_track,
                    "secondary_track": secondary_track,
                    "applied_eq_cuts": applied_cuts,
                    "sidechain": sidechain_result,
                    "error": str(exc),
                }

            _prog(1.0, "Auto-unmask complete")
            cuts_ok = all(not (isinstance(c.get("result"), dict) and c["result"].get("ok") is False) for c in applied_cuts)
            sc_ok = sidechain_result is None or bool(sidechain_result.get("ok", True))
            unmask_out: dict[str, Any] = {
                "ok": cuts_ok and sc_ok,
                "dry_run": False,
                "checkpoint": checkpoint,
                "primary_track": primary_track,
                "secondary_track": secondary_track,
                "applied_eq_cuts": applied_cuts,
                "sidechain": sidechain_result,
                "overall_overlap_before": masking_before.get("overall_overlap"),
                "overall_overlap_after": masking_after.get("overall_overlap") if masking_after else None,
                "overlap_reduction": overlap_reduction,
                "clashes_before": masking_before.get("clashes"),
                "clashes_after": masking_after.get("clashes") if masking_after else None,
            }
            if before_preview is not None and after_preview is not None:
                ab = session_console.record_ab_audio(
                    before_preview,
                    after_preview,
                    label=f"Auto-Unmask (Track {primary_track} / {secondary_track})",
                )
                if ab is not None:
                    unmask_out["ab_audio_recorded"] = True
                unmask_out["_media"] = [
                    mcp_ux.make_media_entry("audio", before_preview, label="Before Auto-Unmask"),
                    mcp_ux.make_media_entry("audio", after_preview, label="After Auto-Unmask"),
                ]
            return unmask_out
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Fit & Apply 7-Band EQ2 & Limiter", destructive=True, idempotent=False)
    def mixer_fit_eq2_master(
        audio_path: Annotated[
            str,
            Field(description="Path to the current master bounce (WAV/FLAC), e.g. from `project_render`. Re-render and call again after applying each plan."),
        ],
        target: Annotated[
            str | dict[str, Any],
            Field(description="Tonal target: a genre profile name ('modern_trap', 'dnb', 'streaming_pop', 'house_club', 'lofi_chill', 'hiphop_boom_bap', 'rock_master'), a reference WAV path, or a dict with `bands_relative_db`."),
        ],
        max_step_db: Annotated[
            float,
            Field(description="Largest gain or ceiling change per iteration in dB (default 2.5); keeps each closed-loop step gentle."),
        ] = 2.5,
        ceiling_dbtp: Annotated[
            float,
            Field(description="Target true-peak ceiling for the limiter in dBTP (-6.0..0.0, default -1.0)."),
        ] = -1.0,
        owned_eq_tag: Annotated[
            str,
            Field(description="Name of the Fruity Parametric EQ 2 instance fLMCP owns on the master (default 'fLMCP EQ2'); the plan only targets this instance."),
        ] = "fLMCP EQ2",
        owned_limiter_tag: Annotated[
            str,
            Field(description="Name of the Fruity Limiter instance fLMCP owns after the EQ (default 'fLMCP Limiter')."),
        ] = "fLMCP Limiter",
        current_bands: Annotated[
            list[dict[str, Any]] | None,
            Field(description="Optional current 7-band Parametric EQ 2 settings from the previous iteration (list of `{band, freq_hz, gain_db, bw_q}`) so incremental step limits and convergence know the existing curve."),
        ] = None,
        current_limiter_ceiling_db: Annotated[
            float | None,
            Field(description="Optional current Fruity Limiter ceiling in dB (e.g. from the previous iteration's `limiter.ceiling_db`; defaults to 0.0 dB) so convergence detects when the ceiling is already settled."),
        ] = None,
        apply: Annotated[
            bool,
            Field(description="If False (default), only plan: offline, no FL edits. If True, save a mix checkpoint and write the plan to the Fruity Parametric EQ 2 and Fruity Limiter on `master_track`."),
        ] = False,
        master_track: Annotated[
            int,
            Field(description="Mixer track that carries the mastering EQ 2 and limiter when `apply=True` (0 = Master, the default; 1..N = insert tracks)."),
        ] = 0,
        auto_load_plugins: Annotated[
            bool,
            Field(description="With `apply=True`: if True, load a missing Fruity Parametric EQ 2 or Fruity Limiter into the track's next free FX slot; if False (default), report the missing plugin and change nothing."),
        ] = False,
        apply_width: Annotated[
            bool,
            Field(description="With `apply=True`: if True, also write calibrated `Band N width` (Q) targets safely clamped to PEQ2's safe range; False (default) preserves legacy 3-param-per-band behavior."),
        ] = False,
        max_iterations: Annotated[
            int,
            Field(description="With `apply=True`: 1 (default) applies one single-step plan from `audio_path`; 2..8 runs closed-loop multi-iteration live convergence (`ears_pro.converge_eq2_master`) with automatic best-checkpoint rollback and before/after A/B audio."),
        ] = 1,
        seconds: Annotated[
            float,
            Field(description="Live loopback re-capture duration in seconds used between steps when `apply=True` and `max_iterations > 1` (0.5..30.0, default 4.0)."),
        ] = 4.0,
        strict_fl_only: Annotated[
            bool,
            Field(description="When `apply=True` and `max_iterations > 1`, require process-isolated FL-only live audio capture (default False)."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Plan, and optionally apply, closed-loop 7-band Fruity Parametric EQ 2 + Fruity Limiter mastering toward a genre or reference curve.

        With `apply=False` (default) this is an offline plan with no FL edits: apply `eq.edits`
        and `limiter.ceiling_db` yourself, or call again with `apply=True`. Applying saves a
        `pre-eq2-master-...` mix checkpoint of `master_track`, then writes each edited band's
        type, frequency (Hz), level (dB), and (when `apply_width=True`) calibrated `Band N width`
        on the last Parametric EQ 2 before the track's last Fruity Limiter, plus the limiter's
        ceiling (dB). Pass `max_iterations > 1` with `apply=True` to run multi-step live
        re-measurement convergence with automatic rollback and Session Console A/B audio.
        Loudness is LUFS. Needs the `[audio]` extra.
        """
        missing = _audio_deps_error()
        if missing:
            return missing
        if isinstance(max_iterations, bool) or not 1 <= max_iterations <= 8:
            raise ValueError("max_iterations must be an integer between 1 and 8")
        from .. import ears_pro

        client = None
        live: dict[str, Any] | None = None
        if apply:
            if isinstance(master_track, bool) or master_track < 0:
                raise ValueError("master_track must be a mixer track index >= 0 (0 = Master)")
            client = get_client()

            if max_iterations > 1:
                if not math.isfinite(seconds) or not 0.5 <= seconds <= 30.0:
                    raise ValueError("seconds must be finite and between 0.5 and 30.0")
                forwarder = mcp_ux.make_progress_forwarder(ctx)
                step_counter = {"n": 0}
                step_previews: dict[int, Path] = {}
                step_loudness: dict[int, dict[str, Any]] = {}
                before_preview = _retain_audio_preview(audio_path, "eq2-before")
                try:
                    from .. import loudness

                    step_loudness[0] = loudness.report(str(audio_path))
                except Exception:
                    pass

                def _capture_step() -> str | dict[str, Any]:
                    idx = step_counter["n"]
                    step_counter["n"] += 1
                    if idx == 0:
                        if forwarder is not None:
                            forwarder(0.1, "Analyzing baseline master bounce")
                        return audio_path
                    if forwarder is not None:
                        forwarder(
                            min(0.9, 0.15 + 0.75 * (idx / max_iterations)),
                            f"EQ2 convergence iteration {idx}/{max_iterations}: capturing live mix",
                        )
                    cap, _, _ = _capture_live_section(
                        client, seconds, strict_fl_only=strict_fl_only,
                    )
                    if cap.get("path"):
                        prev = _retain_audio_preview(cap["path"], f"eq2-iter-{idx}")
                        if prev is not None:
                            step_previews[idx] = prev
                        try:
                            from .. import loudness

                            step_loudness[idx] = loudness.report(str(cap["path"]))
                        except Exception:
                            pass
                    return cap

                try:
                    conv = ears_pro.converge_eq2_master(
                        client,
                        _capture_step,
                        target,
                        max_iterations=max_iterations,
                        master_track=master_track,
                        max_step_db=max_step_db,
                        ceiling_dbtp=ceiling_dbtp,
                        apply_width=apply_width,
                        auto_load_plugins=auto_load_plugins,
                        load_effect=mixer_load_effect,
                    )
                finally:
                    if forwarder is not None:
                        forwarder(1.0, "EQ2 master convergence complete")
                        forwarder.close()

                best_idx = int(conv.get("best_iteration") or 0)
                after_preview = step_previews.get(best_idx) if best_idx > 0 else None
                if before_preview is not None and after_preview is not None:
                    b_rep = step_loudness.get(0) or {}
                    a_rep = step_loudness.get(best_idx) or {}
                    ab = session_console.record_ab_audio(
                        before_preview,
                        after_preview,
                        label=f"EQ2 Master Fit ({conv.get('target', target)})",
                        before_lufs=b_rep.get("integrated_lufs"),
                        after_lufs=a_rep.get("integrated_lufs"),
                        before_tp_db=conv.get("baseline_true_peak_dbtp"),
                        after_tp_db=conv.get("final_true_peak_dbtp"),
                    )
                    if ab is not None:
                        conv["ab_audio_recorded"] = True
                    conv["_media"] = [
                        mcp_ux.make_media_entry("audio", before_preview, label="Before EQ2 Master Fit"),
                        mcp_ux.make_media_entry("audio", after_preview, label="After EQ2 Master Fit"),
                    ]
                return conv

            if current_bands is None or current_limiter_ceiling_db is None:
                # Plan from the plugins' real state, so the step limit and convergence hold.
                try:
                    state = (
                        ears_pro.read_eq2_limiter_state_live(client, master_track)
                        if apply_width
                        else _read_eq2_limiter_state(client, master_track)
                    )
                except Exception as exc:  # noqa: BLE001 - a failed readback falls back to the defaults
                    live = {"error": f"{type(exc).__name__}: {exc}"}
                else:
                    live = state["readback"]
                    if current_bands is None:
                        current_bands = state["current_bands"]
                    if current_limiter_ceiling_db is None:
                        current_limiter_ceiling_db = state["current_limiter_ceiling_db"]

        plan = ears_pro.plan_eq2_limiter_iteration(
            audio_path,
            target,
            max_step_db=max_step_db,
            ceiling_dbtp=ceiling_dbtp,
            owned_eq_tag=owned_eq_tag,
            owned_limiter_tag=owned_limiter_tag,
            current_bands=current_bands,
            current_limiter_ceiling_db=current_limiter_ceiling_db,
        )
        if not apply:
            return plan
        result = {
            **plan,
            **_apply_eq2_limiter_plan(
                client,
                plan,
                master_track,
                auto_load_plugins,
                mixer_load_effect,
                apply_width=apply_width,
            ),
        }
        if live is not None:
            result["live_state"] = live
        return result

    @tools.write("Analyze Arrangement Sections & Spectrogram", idempotent=True)
    def mixer_analyze_sections(
        audio_path: Annotated[
            str,
            Field(description="Path to the mix bounce to analyze (WAV/FLAC). The file must start at bar 1 when sections are cut by `bpm`."),
        ],
        bpm: Annotated[
            float | None,
            Field(description="Song tempo in BPM (20..400) used to cut sections every `bars_per_section` bars. Required unless `markers` are given."),
        ] = None,
        bars_per_section: Annotated[
            float,
            Field(description="Section length in bars when cutting by `bpm` (integer >= 1, default 8; fractional values are truncated)."),
        ] = 8.0,
        markers: Annotated[
            list[Any] | None,
            Field(description="Optional section start times: seconds (numbers) or dicts with `start_sec`/`time` and `name` (e.g. [{'start_sec': 0, 'name': 'intro'}]). Overrides `bpm` cutting."),
        ] = None,
        reference_path: Annotated[
            str | None,
            Field(description="Optional reference track path; it is cut the same way and compared section by section (mix minus reference)."),
        ] = None,
        spectrogram_png: Annotated[
            str | None,
            Field(description="Optional output `.png` path (must end in `.png` and differ from input audio) for a log-frequency spectrogram of the mix with section lines (1024x384)."),
        ] = None,
        comparison_png: Annotated[
            str | None,
            Field(description="Optional output `.png` path (must end in `.png` and differ from input audio) for a section energy/loudness chart (mix orange, reference cyan, 1024x400)."),
        ] = None,
        overwrite_png: Annotated[
            bool,
            Field(description="If True, allow replacing an existing `.png` file at `spectrogram_png` or `comparison_png`; False (default) refuses overwriting existing files."),
        ] = False,
        include_base64: Annotated[
            bool,
            Field(description="If True, embed the rendered PNGs as base64 strings in the result (renders them in memory even without paths). Default False keeps responses small."),
        ] = False,
    ) -> dict[str, Any]:
        """Analyze per-section loudness (LUFS), dynamics, stereo width and brightness of a bounce, with section contrast flags and optional `.png` chart exports.

        Runs offline without touching FL Studio (writes only optional `.png` output paths when
        supplied, refusing non-`.png` paths, input-audio collisions, and existing files unless
        `overwrite_png=True`). When `.png` paths are written, attaches native MCP `_media` image
        entries so MCP 2.x clients display the spectrogram and comparison charts inline. Use to
        check that drops hit harder than verses and to compare an arrangement's energy curve
        against a reference. Times are seconds. Needs the `[audio]` extra. The result also feeds
        the Session Console's energy curve.
        """
        missing = _audio_deps_error()
        if missing:
            return missing
        from .. import ears_pro

        protected = {Path(audio_path).expanduser().resolve()}
        if reference_path:
            protected.add(Path(reference_path).expanduser().resolve())
        for label, out_p in (("spectrogram_png", spectrogram_png), ("comparison_png", comparison_png)):
            if not out_p:
                continue
            target_p = Path(out_p).expanduser().resolve()
            if target_p.suffix.lower() != ".png":
                raise ValueError(f"{label} must end with .png, got {out_p!r}")
            if target_p in protected:
                raise ValueError(f"{label} must not point to an input audio file: {target_p}")
            if target_p.exists() and not overwrite_png:
                raise FileExistsError(
                    f"{label} already exists: {target_p}. Pass overwrite_png=True or choose a new .png path."
                )
        if (spectrogram_png and comparison_png
                and Path(spectrogram_png).expanduser().resolve() == Path(comparison_png).expanduser().resolve()):
            raise ValueError("spectrogram_png and comparison_png must be different files")

        result = ears_pro.analyze_sections(
            audio_path,
            markers=markers,
            bpm=bpm,
            bars_per_section=max(1, int(bars_per_section)),
            reference_path=reference_path,
        )
        renders: dict[str, Any] = {}
        media: list[dict[str, Any]] = []
        if spectrogram_png or include_base64:
            starts = [float(s["start_sec"]) for s in result.get("sections") or [] if s.get("start_sec")]
            renders["spectrogram"] = ears_pro.render_spectrogram_png(
                audio_path, spectrogram_png, markers=starts, return_base64=include_base64,
            )
            spec_out = renders["spectrogram"].get("path")
            if spec_out and Path(spec_out).is_file():
                media.append(mcp_ux.make_media_entry("image", spec_out, label="Mix Spectrogram"))
        if comparison_png or include_base64:
            renders["comparison"] = ears_pro.render_section_comparison_png(
                result, comparison_png, return_base64=include_base64,
            )
            cmp_out = renders["comparison"].get("path")
            if cmp_out and Path(cmp_out).is_file():
                media.append(mcp_ux.make_media_entry("image", cmp_out, label="Section Energy Comparison"))
        for render in renders.values():
            if not include_base64:
                render.pop("base64", None)
        if renders:
            result["renders"] = renders
        if media:
            result["_media"] = media
        # Feeds the Session Console's energy curve and gauges; bars when the tempo is known.
        session_console.record_sections(result, bpm=bpm)
        return result

    @tools.write("Balance Mix by Role", destructive=True)
    def mixer_balance(
        profile: Annotated[
            str,
            Field(description="Genre role-balance target profile ('trap', 'house', 'dnb', 'pop', 'hiphop', 'rock', 'electronic', or common aliases like 'modern_trap' / 'streaming_pop'). Default 'trap'."),
        ] = "trap",
        reference_path: Annotated[
            str | None,
            Field(description="Optional path to a reference audio file or directory of pre-split stem WAVs to derive target role loudness ratios from."),
        ] = None,
        tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 1-based Mixer insert track indices to balance; omit/None to balance all active unmuted inserts with recognized roles."),
        ] = None,
        seconds: Annotated[
            float,
            Field(description="Live capture duration in seconds per soloed role track (0.5..60.0, default 4.0)."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition (e.g. the main chorus/drop)."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during measurement."),
        ] = None,
        max_step_db: Annotated[
            float,
            Field(description="Maximum fader adjustment per track in dB (0.5..12.0, default 6.0)."),
        ] = 6.0,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True (default), require process-isolated FL-only live audio capture and refuse desktop/browser fallback."),
        ] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), solo-measure active role tracks and return bounded dB fader adjustments without editing FL; set False to checkpoint and apply."),
        ] = True,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Solo active Mixer tracks by musical role, measure short-term LUFS via FL-only live capture, and plan or apply bounded genre/reference fader balance.

        Uses persistent project memory roles (`project_memory_get`) when available and falls back
        to track/channel name heuristics across canonical roles (`kick`, `bass_808`, `drums`,
        `vocal`, `lead`, `chords_pad`, `fx_perc`). Enforces `max_step_db` bounds and Master
        anti-clipping headroom, flags the worst spectrally overlapping role pair for
        `mixer_auto_unmask` / sidechain, saves a scoped mix checkpoint before live moves
        (`dry_run=False`), forwards MCP progress, and records before/after A/B audio when master
        captures exist. Always preview with `dry_run=True` first; requires `[audio]` extra.
        """
        missing = _audio_deps_error()
        if missing:
            return missing
        if isinstance(seconds, bool) or not math.isfinite(seconds) or not 0.5 <= seconds <= 60.0:
            raise ValueError("seconds must be finite and between 0.5 and 60.0")
        if isinstance(max_step_db, bool) or not math.isfinite(max_step_db) or not 0.5 <= max_step_db <= 12.0:
            raise ValueError("max_step_db must be finite and between 0.5 and 12.0")
        mix_balance._resolve_profile(profile)
        mix_balance._validate_bar_range(start_bar, end_bar)
        if reference_path is not None and not Path(reference_path).expanduser().exists():
            return {"ok": False, "error": f"reference_path not found: {reference_path}"}

        from .. import live_audio

        client = get_client()
        memory_roles = _load_live_memory_roles(client)
        progress_cb, forwarder = _make_balance_progress_cb(ctx)

        def _capture(sec: float, output_path: str | Path | None = None, strict_fl_only: bool = True) -> dict[str, Any]:
            return live_audio.capture_live(
                sec, output_path=output_path, strict_fl_only=strict_fl_only,
            )

        checkpoint: str | None = None
        before_preview: Path | None = None
        after_preview: Path | None = None
        before_loudness: dict[str, Any] | None = None
        after_loudness: dict[str, Any] | None = None

        def _try_master_snapshot(slug: str) -> tuple[Path | None, dict[str, Any] | None]:
            cap: dict[str, Any] | None = None
            try:
                cap, _, _ = _capture_live_section(
                    client,
                    min(float(seconds), 4.0),
                    start_bar=start_bar,
                    end_bar=end_bar,
                    strict_fl_only=strict_fl_only,
                )
                wav_p = Path(str(cap["path"]))
                rep: dict[str, Any] | None = None
                try:
                    from .. import loudness

                    rep = loudness.report(str(wav_p))
                except Exception:
                    rep = None
                prev = _retain_audio_preview(wav_p, slug)
                return prev, rep
            except Exception:
                log.debug("Optional master A/B snapshot (%s) skipped", slug, exc_info=True)
                return None, None
            finally:
                if cap and cap.get("temporary") and cap.get("path"):
                    Path(str(cap["path"])).unlink(missing_ok=True)

        try:
            if tracks is not None:
                for raw_t in tracks:
                    if isinstance(raw_t, bool) or not isinstance(raw_t, int) or raw_t <= 0:
                        raise ValueError(f"tracks must contain positive insert indices (>= 1), got {raw_t!r}")

            if not dry_run:
                scoped_tracks: list[int] | None = None
                if tracks is not None:
                    if tracks:
                        scoped_tracks = sorted({0, *tracks})
                else:
                    try:
                        all_t = (client.call("mixer.allTracks", include_empty=True) or {}).get("tracks") or []
                        all_c = (client.call("channels.all") or {}).get("channels") or []
                        inferred_t = mix_balance.infer_mixer_roles(all_t, all_c, memory_roles=memory_roles)
                        if inferred_t:
                            scoped_tracks = sorted({0, *inferred_t})
                    except Exception:
                        scoped_tracks = None
                checkpoint = mix_session.automatic_name("pre-balance")
                mix_session.save(checkpoint, include_plugin_params=False, track_indices=scoped_tracks)
                before_preview, before_loudness = _try_master_snapshot("balance-before")

            result = mix_balance.balance_mix_live(
                client,
                _capture,
                profile=profile,
                reference_path=reference_path,
                tracks=tracks,
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                max_step_db=max_step_db,
                strict_fl_only=strict_fl_only,
                dry_run=dry_run,
                progress_cb=progress_cb,
                memory_roles=memory_roles,
            )

            if checkpoint is not None:
                result["checkpoint"] = checkpoint
                result["undo_hint"] = f"mix_checkpoint_restore('{checkpoint}')"
            if memory_roles is not None:
                result["memory_roles_used"] = True

            # Allow explicit before/after audio paths if supplied by engine or capture.
            if result.get("before_audio_path") and before_preview is None:
                before_preview = _retain_audio_preview(result["before_audio_path"], "balance-before")
            if result.get("after_audio_path"):
                after_preview = _retain_audio_preview(result["after_audio_path"], "balance-after")
            elif not dry_run and result.get("applied") and before_preview is not None:
                after_preview, after_loudness = _try_master_snapshot("balance-after")

            if after_loudness is not None:
                session_console.record_meters(after_loudness)

            if before_preview is not None and after_preview is not None:
                ab = session_console.record_ab_audio(
                    before_preview,
                    after_preview,
                    label=f"Mix Balance ({result.get('profile', profile)})",
                    before_lufs=(before_loudness or {}).get("integrated_lufs"),
                    after_lufs=(after_loudness or {}).get("integrated_lufs"),
                    before_tp_db=(before_loudness or {}).get("true_peak_dbtp"),
                    after_tp_db=(after_loudness or {}).get("true_peak_dbtp"),
                )
                if ab is not None:
                    result["ab_audio_recorded"] = True
                result["_media"] = [
                    mcp_ux.make_media_entry("audio", before_preview, label="Before Mix Balance"),
                    mcp_ux.make_media_entry("audio", after_preview, label="After Mix Balance"),
                ]

            if forwarder is not None:
                forwarder(1.0, "Mix balance complete")
            return result
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Bounce Live Multi-Track Stems", destructive=False)
    def mixer_bounce_stems(
        output_dir: Annotated[
            str,
            Field(description="Destination directory where sanitized `<index>_<name>.wav` stem WAVs and `stems_manifest.json` will be written."),
        ],
        tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 0-based Mixer track indices to bounce (0 = Master, 1..N = inserts); omit/None to bounce Master (when `include_master=True`) plus all active unmuted inserts."),
        ] = None,
        include_master: Annotated[
            bool,
            Field(description="If True (default), bounce the full unsoloed Master mix as `0_Master.wav` before soloing individual insert tracks."),
        ] = True,
        seconds: Annotated[
            float,
            Field(description="Live capture duration in seconds per bounced stem (0.5..60.0, default 8.0)."),
        ] = 8.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for every stem pass."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during every stem pass."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="If True (default), require process-isolated FL-only live audio capture and refuse desktop/browser fallback."),
        ] = True,
        normalize_db: Annotated[
            float | None,
            Field(description="Optional per-stem peak normalization ceiling in dBFS (-24.0..0.0, e.g. -1.0); omit/None to preserve raw levels."),
        ] = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Solo active Mixer tracks one by one to record live FL-only multi-track WAV stems plus a BS.1770 `stems_manifest.json`.

        Bypasses FL Studio's interactive stem-export boundary while keeping FL open: captures
        the optional Master bus and each requested/active unmuted insert into sanitized
        `<index>_<name>.wav` files inside `output_dir`, optionally peak-normalizes each stem to
        `normalize_db`, unconditionally restores original solo/mute and transport state, forwards
        MCP progress, and attaches a playable preview of the Master (or first) stem via `_media`.
        Requires the `[audio]` extra.
        """
        missing = _audio_deps_error()
        if missing:
            return missing

        from .. import live_audio

        client = get_client()
        progress_cb, forwarder = _make_balance_progress_cb(ctx)

        def _capture(sec: float, output_path: str | Path | None = None, strict_fl_only: bool = True) -> dict[str, Any]:
            return live_audio.capture_live(
                sec, output_path=output_path, strict_fl_only=strict_fl_only,
            )

        try:
            result = mix_balance.bounce_live_stems(
                client,
                _capture,
                output_dir=output_dir,
                tracks=tracks,
                include_master=include_master,
                seconds=seconds,
                start_bar=start_bar,
                end_bar=end_bar,
                strict_fl_only=strict_fl_only,
                normalize_db=normalize_db,
                progress_cb=progress_cb,
            )
            stems = result.get("stems") or []
            if result.get("ok") and stems:
                chosen = next((s for s in stems if s.get("is_master")), stems[0])
                if isinstance(chosen.get("loudness"), dict):
                    session_console.record_meters(chosen["loudness"])
                stem_path = Path(str(chosen.get("path") or ""))
                if stem_path.is_file() and stem_path.stat().st_size > 0:
                    label = f"Stem Preview: {chosen.get('name') or stem_path.stem}"
                    # Stems are written as PCM_24; inline previews stay PCM16.
                    if _is_pcm16_wav(stem_path) and mcp_ux.encode_audio_clip_wav(stem_path, max_sec=15.0) is not None:
                        result["_media"] = [mcp_ux.make_media_entry("audio", stem_path, label=label)]
                    else:
                        prev = _retain_audio_preview(stem_path, f"stem-{chosen.get('track', 0)}")
                        media_path = prev if prev is not None else stem_path
                        result["_media"] = [mcp_ux.make_media_entry("audio", media_path, label=label)]
            if forwarder is not None:
                forwarder(1.0, f"Bounced {len(stems)} stem(s)")
            return result
        finally:
            if forwarder is not None:
                forwarder.close()

    @tools.write("Plan or Apply Vocal Production Chain", destructive=True)
    def mixer_vocal_chain(
        track: Annotated[
            int,
            Field(description="Target 0-based Mixer track index for the vocal chain (1..N = vocal insert track; 0 = Master)."),
        ],
        style: Annotated[
            Literal["modern_pop", "rap_dry", "airy_rnb", "radio_podcast", "aggressive_trap"],
            Field(description="Vocal production style preset: 'modern_pop' (default), 'rap_dry', 'airy_rnb', 'radio_podcast', or 'aggressive_trap'."),
        ] = "modern_pop",
        key: Annotated[
            str | None,
            Field(description="Optional musical key root for Pitcher pitch correction (e.g. 'C', 'F#', 'Bb', or 'A minor')."),
        ] = None,
        scale: Annotated[
            str | None,
            Field(description="Optional musical scale for Pitcher (e.g. 'major', 'minor', 'chromatic', 'harmonic_minor', 'pentatonic_minor')."),
        ] = None,
        pitch_correction: Annotated[
            bool,
            Field(description="If True (default), include FL Studio's Pitcher pitch-correction stage at the start of the chain."),
        ] = True,
        pitch_speed: Annotated[
            Literal["subtle", "natural", "tight", "fast", "hard"],
            Field(description="Pitcher retune speed preset: 'subtle', 'natural' (default), 'tight', 'fast', or 'hard'."),
        ] = "natural",
        audio_path: Annotated[
            str | None,
            Field(description="Optional path to an isolated vocal audio file (WAV/FLAC) to measure 4–10 kHz sibilance and crest factor for automatic de-esser and compressor calibration."),
        ] = None,
        measure_seconds: Annotated[
            float,
            Field(description="Optional live capture duration (0.5..30.0 s) to solo `track` and measure sibilance/crest live when `audio_path` is omitted; 0.0 (default) skips live capture."),
        ] = 0.0,
        strict_fl_only: Annotated[
            bool,
            Field(description="When `measure_seconds > 0`, require process-isolated FL-only live audio capture (default True)."),
        ] = True,
        auto_load: Annotated[
            bool,
            Field(description="When `dry_run=False`, load each stage's FL stock plugin into the next free FX slot (default True); if False, reuse matching already-loaded slots only."),
        ] = True,
        dry_run: Annotated[
            bool,
            Field(description="If True (default), return the calibrated vocal chain plan and optional sibilance report without modifying FL Studio; set False to save a scoped checkpoint and apply."),
        ] = True,
    ) -> dict[str, Any]:
        """Plan or apply a calibrated FL Studio stock vocal production chain (Pitcher, cleanup EQ2, targeted de-esser, Fruity Limiter compressor, presence/air EQ2, and send specs).

        When `audio_path` is supplied (or `measure_seconds > 0` solos `track` for live FL-only
        capture), measures 4–10 kHz sibilance peak frequency, severity, and crest factor via
        `vocal_engine.measure_vocal_sibilance` to tune the de-esser center/cut and compressor
        threshold/ratio/attack/release automatically. With `dry_run=False`, saves a scoped
        checkpoint on `track`, loads requested stock effects (`auto_load=True`), writes verified
        real-unit parameters (and best-effort fuzzy targets for Pitcher/Maximus), and returns
        per-stage verification results. Always preview with `dry_run=True` first.
        """
        if isinstance(track, bool) or track < 0:
            raise ValueError("track must be a mixer track index >= 0")
        if isinstance(measure_seconds, bool) or not math.isfinite(measure_seconds) or measure_seconds < 0.0 or measure_seconds > 30.0:
            raise ValueError("measure_seconds must be finite and between 0.0 and 30.0")
        if 0.0 < measure_seconds < 0.5:
            raise ValueError("measure_seconds must be 0.0 or between 0.5 and 30.0")

        sibilance: dict[str, Any] | None = None
        measure_restore_warnings: list[str] = []
        if audio_path is not None:
            missing = _audio_deps_error()
            if missing:
                return missing
            if not Path(audio_path).expanduser().is_file():
                return {"ok": False, "error": f"audio_path not found: {audio_path}"}
            sibilance = vocal_engine.measure_vocal_sibilance(audio_path)
        elif measure_seconds > 0.0:
            missing = _audio_deps_error()
            if missing:
                return missing
            if track <= 0:
                raise ValueError("Live vocal solo measurement requires an insert track index (>= 1)")
            client = get_client()
            layout = client.call("mixer.allTracks", include_empty=True).get("tracks") or []
            by_idx = {t["index"]: t for t in layout}
            if track not in by_idx:
                raise ValueError(f"Mixer track {track} is out of range for this project")
            orig_states = {t["index"]: (bool(t.get("is_muted")), bool(t.get("is_solo"))) for t in layout}
            cap: dict[str, Any] | None = None
            last_soloed: int | None = None
            try:
                last_soloed = track  # before the call: a raised-but-applied solo must be undone
                client.call("mixer.solo", track=track, solo=True)
                cap, _, _ = _capture_live_section(
                    client, measure_seconds, strict_fl_only=strict_fl_only,
                )
                if cap.get("silent_capture"):
                    return {
                        "ok": False,
                        "track": track,
                        "dry_run": dry_run,
                        "error": f"Captured digital silence on vocal track {track}; ensure the vocal plays during audition.",
                    }
                sibilance = vocal_engine.measure_vocal_sibilance(cap["path"])
            finally:
                measure_restore_warnings = _restore_solo_mute(client, orig_states, last_soloed)
                if cap and cap.get("temporary") and cap.get("path"):
                    Path(str(cap["path"])).unlink(missing_ok=True)

        plan = vocal_engine.plan_vocal_chain(
            style=style,
            key=key,
            scale=scale,
            pitch_correction=pitch_correction,
            pitch_speed=pitch_speed,
            sibilance_metrics=sibilance,
        )
        if dry_run:
            preview: dict[str, Any] = {
                **plan,
                "track": track,
                "dry_run": True,
                "applied": False,
                "auto_load": auto_load,
            }
            if sibilance is not None:
                preview["sibilance"] = sibilance
            if measure_restore_warnings:
                preview["restore_warnings"] = measure_restore_warnings
            return preview

        client = get_client()
        existing_slots = (client.call("mixer.fxSlots", track=track) or {}).get("slots") or []
        checkpoint = mix_session.automatic_name("pre-vocal-chain")
        mix_session.save(checkpoint, include_plugin_params=True, track_indices=[track])
        restore_hint = f"mix_checkpoint_restore('{checkpoint}')"

        applied_stages: list[dict[str, Any]] = []
        used_slots: set[int] = set()

        def _apply_exact_params(loc: dict[str, Any], params_map: dict[str, Any]) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for pname, target_val in params_map.items():
                row: dict[str, Any] = {
                    "param": pname,
                    "target": target_val if isinstance(target_val, str) else target_val.get("display"),
                }
                try:
                    found = client.call("plugins.findParam", **loc, name_contains=pname)
                    matches = [
                        m for m in (found.get("matches") or [])
                        if str(m.get("name", "")).casefold() == pname.casefold()
                    ]
                    if len(matches) != 1:
                        row.update(verified=False, error="No unique parameter with this name")
                    else:
                        written = fx_chains.write_parameter(client, loc, matches[0]["idx"], target_val)
                        row.update(
                            verified=bool(written.get("verified")),
                            value_string=(written.get("readback") or {}).get(
                                "value_string", written.get("value_string"),
                            ),
                        )
                        if written.get("error"):
                            row["error"] = written["error"]
                except Exception as exc:  # noqa: BLE001
                    row.update(verified=False, error=str(exc))
                rows.append(row)
            return rows

        def _apply_fuzzy_targets(loc: dict[str, Any], targets: list[dict[str, Any]]) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for tspec in targets:
                lname = str(tspec.get("logical_name") or "")
                substrings = list(tspec.get("search_substrings") or ([lname] if lname else []))
                matched_param: dict[str, Any] | None = None
                ambiguous: list[str] = []
                for needle in substrings:
                    try:
                        found = client.call("plugins.findParam", **loc, name_contains=needle)
                    except Exception:
                        continue
                    matches = [m for m in (found.get("matches") or []) if isinstance(m, dict)]
                    if not matches:
                        continue
                    # 1. Exact case-insensitive name match wins.
                    exact = [m for m in matches if str(m.get("name", "")).strip().casefold() == needle.strip().casefold()]
                    if len(exact) == 1:
                        matched_param = exact[0]
                        break
                    # 2. Otherwise only a *unique* substring match is trusted.
                    if len(matches) == 1:
                        matched_param = matches[0]
                        break
                    for m in exact or matches:
                        mname = str(m.get("name", ""))
                        if mname not in ambiguous:
                            ambiguous.append(mname)
                if matched_param is None:
                    skipped_row: dict[str, Any] = {
                        "logical_name": lname,
                        "matched": False,
                        "verified": False,
                        "best_effort": True,
                        "skipped": True,
                    }
                    if ambiguous:
                        skipped_row["ambiguous_matches"] = ambiguous[:8]
                    rows.append(skipped_row)
                    continue
                pid = matched_param["idx"]
                pname = str(matched_param.get("name") or lname)
                row: dict[str, Any] = {
                    "logical_name": lname,
                    "param": pname,
                    "matched": True,
                    "best_effort": True,
                }
                try:
                    if tspec.get("value_normalized") is not None:
                        val = float(tspec["value_normalized"])
                        client.call("plugins.setParam", **loc, param=pid, value=val)
                        rb = client.call("plugins.getParam", **loc, param=pid)
                        row.update(
                            value=val,
                            value_string=rb.get("value_string"),
                            verified=rb.get("ok") is not False,
                        )
                    elif tspec.get("display_hint"):
                        written = fx_chains.write_parameter(client, loc, pid, str(tspec["display_hint"]))
                        row.update(
                            target=str(tspec["display_hint"]),
                            verified=bool(written.get("verified")),
                            value_string=(written.get("readback") or {}).get(
                                "value_string", written.get("value_string"),
                            ),
                        )
                except Exception as exc:  # noqa: BLE001
                    row.update(verified=False, error=str(exc))
                rows.append(row)
            return rows

        try:
            client.call("project.saveUndo", name=f"fLMCP vocal chain ({style})")
            for stage in plan["chain"]:
                plugin_name = str(stage["plugin"])
                best_effort = bool(stage.get("best_effort"))
                role = str(stage.get("role") or "")
                use_fallback = False
                slot: int | None = None
                loaded_flag = False

                if auto_load:
                    try:
                        got = mixer_load_effect(track, plugin_name)
                    except Exception as exc:  # noqa: BLE001
                        got = {"ok": False, "error": str(exc)}
                    new = got.get("loaded") or []
                    if got.get("ok") and len(new) == 1:
                        slot = int(new[0]["slot"])
                        loaded_flag = True
                    elif stage.get("fallback_plugin") and stage.get("fallback_params"):
                        fb_plugin = str(stage["fallback_plugin"])
                        try:
                            fb_got = mixer_load_effect(track, fb_plugin)
                        except Exception as exc:  # noqa: BLE001
                            fb_got = {"ok": False, "error": str(exc)}
                        fb_new = fb_got.get("loaded") or []
                        if fb_got.get("ok") and len(fb_new) == 1:
                            plugin_name = fb_plugin
                            slot = int(fb_new[0]["slot"])
                            loaded_flag = True
                            use_fallback = True
                        else:
                            applied_stages.append({
                                "role": role,
                                "plugin": plugin_name,
                                "ok": best_effort,
                                "skipped": True,
                                "best_effort": best_effort,
                                "error": f"Could not load {plugin_name} or fallback {fb_plugin}",
                                "load": got,
                            })
                            continue
                    else:
                        entry: dict[str, Any] = {
                            "role": role,
                            "plugin": plugin_name,
                            "ok": best_effort,
                            "skipped": True,
                            "best_effort": best_effort,
                            "load": got,
                        }
                        if best_effort:
                            entry["warning"] = f"Skipped best-effort plugin {plugin_name}: {got.get('error') or 'load failed'}"
                        else:
                            entry["error"] = f"Could not load {plugin_name} on mixer track {track}"
                        applied_stages.append(entry)
                        continue
                else:
                    match = next(
                        (
                            s for s in existing_slots
                            if s.get("valid")
                            and str(s.get("name") or "").casefold() == plugin_name.casefold()
                            and int(s["slot"]) not in used_slots
                        ),
                        None,
                    )
                    if match is None:
                        entry = {
                            "role": role,
                            "plugin": plugin_name,
                            "ok": best_effort,
                            "skipped": True,
                            "best_effort": best_effort,
                        }
                        msg = f"{plugin_name} is not loaded on mixer track {track} and auto_load=False"
                        entry["warning" if best_effort else "error"] = msg
                        applied_stages.append(entry)
                        continue
                    slot = int(match["slot"])

                assert slot is not None
                used_slots.add(slot)
                loc = {"index": track, "slot": slot, "location": "mixer"}
                if use_fallback:
                    param_rows = _apply_exact_params(loc, stage["fallback_params"])
                    stage_ok = all(r.get("verified") for r in param_rows)
                elif stage.get("param_matching") == "find_param_case_insensitive" and stage.get("param_targets"):
                    param_rows = _apply_fuzzy_targets(loc, stage["param_targets"])
                    fuzzy_applied = sum(1 for r in param_rows if r.get("matched") and r.get("verified"))
                    stage_ok = fuzzy_applied > 0
                else:
                    param_rows = _apply_exact_params(loc, stage.get("params") or {})
                    stage_ok = all(r.get("verified") for r in param_rows)

                mix_val = float(stage.get("mix", 1.0))
                try:
                    mixer_set_slot(track, slot, enabled=True, mix=mix_val)
                except Exception:
                    log.debug("mixer_set_slot failed on track %s slot %s", track, slot, exc_info=True)

                applied_stages.append({
                    "role": role,
                    "plugin": plugin_name,
                    "slot": slot,
                    "loaded": loaded_flag,
                    "used_fallback": use_fallback,
                    "best_effort": best_effort and not use_fallback,
                    "ok": stage_ok,
                    "parameters": param_rows,
                })
        except Exception as exc:  # noqa: BLE001
            err_out: dict[str, Any] = {
                **plan,
                "ok": False,
                "track": track,
                "dry_run": False,
                "applied": any(not s.get("skipped") for s in applied_stages),
                "checkpoint": checkpoint,
                "undo_hint": restore_hint,
                "applied_stages": applied_stages,
                "error": f"{type(exc).__name__}: {exc}",
            }
            if sibilance is not None:
                err_out["sibilance"] = sibilance
            return err_out

        out: dict[str, Any] = {
            **plan,
            "ok": all(s.get("ok") for s in applied_stages),
            "track": track,
            "dry_run": False,
            "applied": any(not s.get("skipped") for s in applied_stages),
            "checkpoint": checkpoint,
            "undo_hint": restore_hint,
            "applied_stages": applied_stages,
        }
        if sibilance is not None:
            out["sibilance"] = sibilance
        if measure_restore_warnings:
            out["restore_warnings"] = measure_restore_warnings
        return out

    @tools.read("Measure Vocal vs Beat Balance")
    def mixer_vocal_balance(
        vocal_audio_path: Annotated[
            str | None,
            Field(description="Optional path to an isolated vocal audio file (WAV/FLAC/MP3) for offline vocal-vs-beat balance analysis (pair with `beat_audio_path`)."),
        ] = None,
        beat_audio_path: Annotated[
            str | None,
            Field(description="Optional path to a beat/instrumental audio file (WAV/FLAC/MP3) for offline analysis (pair with `vocal_audio_path`)."),
        ] = None,
        vocal_track: Annotated[
            int | None,
            Field(description="Optional 1-based Mixer insert track index carrying the vocal for live solo capture when file paths are omitted."),
        ] = None,
        beat_tracks: Annotated[
            list[int] | None,
            Field(description="Optional list of 1-based Mixer insert track indices forming the beat/instrumental; omit with `vocal_track` to capture all active non-vocal tracks by muting `vocal_track`."),
        ] = None,
        style: Annotated[
            Literal["modern_pop", "rap_dry", "airy_rnb", "radio_podcast", "aggressive_trap"],
            Field(description="Vocal-to-beat balance style target: 'modern_pop' (default), 'rap_dry', 'airy_rnb', 'radio_podcast', or 'aggressive_trap'."),
        ] = "modern_pop",
        seconds: Annotated[
            float,
            Field(description="Live capture duration in seconds per soloed pass when capturing from FL Studio (0.5..30.0, default 4.0)."),
        ] = 4.0,
        start_bar: Annotated[
            float | None,
            Field(description="Optional 1-based inclusive Playlist start bar to audition for both vocal and beat live passes."),
        ] = None,
        end_bar: Annotated[
            float | None,
            Field(description="Optional 1-based exclusive Playlist end bar to loop during both live passes."),
        ] = None,
        strict_fl_only: Annotated[
            bool,
            Field(description="When capturing live from FL Studio, require process-isolated FL-only live audio capture (default True)."),
        ] = True,
    ) -> dict[str, Any]:
        """Measure vocal short-term LUFS and 1–4 kHz presence against the beat, returning exact vocal fader shift (dB) and beat pocket carve frequency.

        Works in two modes: (1) offline on two audio files (`vocal_audio_path` and
        `beat_audio_path`) without touching FL Studio, or (2) live in FL Studio by soloing
        `vocal_track` vs. `beat_tracks` (or muting `vocal_track` to hear the rest of the mix),
        capturing FL-only live audio, and unconditionally restoring original solo/mute and
        transport state in `finally`. Requires the `[audio]` extra.
        """
        missing = _audio_deps_error()
        if missing:
            return missing

        if vocal_audio_path is not None or beat_audio_path is not None:
            if not vocal_audio_path or not beat_audio_path:
                raise ValueError(
                    "Provide both vocal_audio_path and beat_audio_path for offline file analysis, "
                    "or omit both and supply vocal_track for live capture."
                )
            if not Path(vocal_audio_path).expanduser().is_file():
                return {"ok": False, "error": f"vocal_audio_path not found: {vocal_audio_path}"}
            if not Path(beat_audio_path).expanduser().is_file():
                return {"ok": False, "error": f"beat_audio_path not found: {beat_audio_path}"}
            report = vocal_engine.measure_vocal_balance(vocal_audio_path, beat_audio_path, style=style)
            return {**report, "mode": "offline_files"}

        if vocal_track is None or isinstance(vocal_track, bool) or vocal_track <= 0:
            raise ValueError(
                "Provide vocal_audio_path and beat_audio_path, or a 1-based vocal_track (>= 1) for live capture."
            )
        if isinstance(seconds, bool) or not math.isfinite(seconds) or not 0.5 <= seconds <= 30.0:
            raise ValueError("seconds must be finite and between 0.5 and 30.0")

        client = get_client()
        layout = client.call("mixer.allTracks", include_empty=True).get("tracks") or []
        by_idx = {t["index"]: t for t in layout}
        if vocal_track not in by_idx:
            raise ValueError(f"vocal_track {vocal_track} is out of range for this project's Mixer")

        resolved_beat: list[int] | None = None
        if beat_tracks is not None:
            if not beat_tracks:
                raise ValueError("beat_tracks must be a non-empty list of 1-based insert indices or None")
            resolved_beat = []
            seen: set[int] = set()
            for raw_t in beat_tracks:
                if isinstance(raw_t, bool) or not isinstance(raw_t, int) or raw_t <= 0:
                    raise ValueError(f"beat_tracks must contain 1-based insert indices (>= 1), got {raw_t!r}")
                if raw_t not in by_idx:
                    raise ValueError(f"Beat track {raw_t} is out of range for this project's Mixer")
                if raw_t == vocal_track:
                    raise ValueError("beat_tracks must not include vocal_track")
                if raw_t not in seen:
                    seen.add(raw_t)
                    resolved_beat.append(raw_t)

        orig_states = {t["index"]: (bool(t.get("is_muted")), bool(t.get("is_solo"))) for t in layout}
        last_soloed: int | None = None
        cap_vox: dict[str, Any] | None = None
        cap_beat: dict[str, Any] | None = None
        out: dict[str, Any] | None = None
        pass_warnings: list[str] = []

        try:
            # Pass 1: Solo vocal track.
            last_soloed = vocal_track  # before the call: a raised-but-applied solo must be undone
            client.call("mixer.solo", track=vocal_track, solo=True)
            cap_vox, _, _ = _capture_live_section(
                client, seconds, start_bar=start_bar, end_bar=end_bar, strict_fl_only=strict_fl_only,
            )

            # Pass 2: Isolate beat tracks (or mute vocal track while restoring original mix mutes).
            client.call("mixer.solo", track=vocal_track, solo=False)
            last_soloed = None
            if resolved_beat is not None:
                last_soloed = resolved_beat[0]
                client.call("mixer.solo", track=resolved_beat[0], solo=True)
                if len(resolved_beat) > 1:
                    unmute_edits = [
                        ("mixer.mute", {"track": idx, "muted": False})
                        for idx in resolved_beat[1:]
                    ]
                    unmute_edits.append(("mixer.mute", {"track": vocal_track, "muted": True}))
                    pass_warnings.extend(_call_batch_checked(client, unmute_edits))
            else:
                # The rest of the mix as the user set it up: original solos, then original
                # mutes, with only the vocal track muted.
                restore_mix: list[tuple[str, dict[str, Any]]] = [
                    ("mixer.solo", {"track": idx, "solo": True})
                    for idx, (_muted, soloed) in sorted(orig_states.items())
                    if soloed and idx != vocal_track
                ]
                restore_mix.extend(
                    ("mixer.mute", {"track": idx, "muted": (True if idx == vocal_track else muted)})
                    for idx, (muted, _soloed) in sorted(orig_states.items())
                )
                pass_warnings.extend(_call_batch_checked(client, restore_mix))

            cap_beat, _, _ = _capture_live_section(
                client, seconds, start_bar=start_bar, end_bar=end_bar, strict_fl_only=strict_fl_only,
            )

            if cap_vox.get("silent_capture") or cap_beat.get("silent_capture"):
                out = {
                    "ok": False,
                    "mode": "live_capture",
                    "vocal_track": vocal_track,
                    "beat_tracks": resolved_beat,
                    "silent_vocal": bool(cap_vox.get("silent_capture")),
                    "silent_beat": bool(cap_beat.get("silent_capture")),
                    "error": "Captured digital silence on vocal or beat pass; ensure both play in the audited section.",
                }
                if pass_warnings:
                    out["setup_warnings"] = pass_warnings
                return out  # the finally block still attaches restore_warnings

            report = vocal_engine.measure_vocal_balance(cap_vox["path"], cap_beat["path"], style=style)
            for act in report.get("recommended_actions") or []:
                if act.get("target") == "vocal_track":
                    act["track"] = vocal_track
                elif act.get("target") == "beat_bus" and resolved_beat and len(resolved_beat) == 1:
                    act["track"] = resolved_beat[0]
            out = {
                **report,
                "mode": "live_capture",
                "vocal_track": vocal_track,
                "beat_tracks": resolved_beat,
                "seconds_per_pass": seconds,
            }
            if isinstance(cap_vox.get("capture_provenance"), dict) or isinstance(cap_beat.get("capture_provenance"), dict):
                out["capture_provenance"] = {
                    "vocal": cap_vox.get("capture_provenance"),
                    "beat": cap_beat.get("capture_provenance"),
                }
            if pass_warnings:
                out["setup_warnings"] = pass_warnings
            return out
        finally:
            balance_warnings = _restore_solo_mute(client, orig_states, last_soloed)
            if balance_warnings and isinstance(out, dict):
                out["restore_warnings"] = balance_warnings
            for cap in (cap_vox, cap_beat):
                if cap and cap.get("temporary") and cap.get("path"):
                    Path(str(cap["path"])).unlink(missing_ok=True)
