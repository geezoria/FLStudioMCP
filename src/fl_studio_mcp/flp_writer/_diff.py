"""Trustworthy structural and musical `.flp` diffing across notes, FX, routing, and automation."""

from __future__ import annotations

from collections import Counter
import hashlib
import re
import struct
import sys
from pathlib import Path
from typing import Any

from ._events import _PATTERN_CONTEXT_END

_DIFF_LIST_CAP = 100


def _pkg() -> Any:
    """Resolve the package façade dynamically so monkeypatching `flp_writer.*` works."""
    return sys.modules[__package__]


def _scan_project(data: bytes) -> dict[str, Any]:
    """One pass over the raw events for what `flp_parser._inspect` doesn't decode."""
    parser = _pkg().flp_parser
    version: tuple[int, ...] = ()
    in_project_header = True
    ts_num: int | None = None
    ts_den: int | None = None
    ts_mode: int | None = None
    patterns: dict[int, bytearray] = {}
    cur_pattern: int | None = None
    mixer: list[list[dict[str, Any]]] = []
    mixer_muted: list[bool | None] = []
    in_mixer = False
    slot: dict[str, Any] | None = None
    ev225 = hashlib.sha256()
    has_ev225 = False
    events: Counter = Counter()

    def _flush_slot(explicit_index: int | None = None) -> None:
        nonlocal slot
        if slot is None or not mixer:
            slot = None
            return
        if slot["plugin"] or slot["state"]:
            track = len(mixer) - 1
            if explicit_index is not None:
                slot_idx = parser._mixer_slot_index(explicit_index, track, slot["header"])
            elif len(slot["header"]) >= 8:
                hdr_track, hdr_slot = struct.unpack_from("<II", slot["header"])
                slot_idx = hdr_slot if hdr_track == track and hdr_slot < 64 else len(mixer[-1])
            else:
                slot_idx = len(mixer[-1])
            mixer[-1].append({
                "slot": slot_idx,
                "plugin": slot["plugin"],
                "state_sha256": hashlib.sha256(slot["state"]).hexdigest()[:16] if slot["state"] else None,
                "header_sha256": hashlib.sha256(slot["header"]).hexdigest()[:16] if slot["header"] else None,
            })
        slot = None

    for key, payload, raw in parser._iter_raw_events(memoryview(data)[22:]):
        events[(key, hashlib.blake2b(raw, digest_size=12).digest())] += 1
        if key in (64, 65, 99, 236):
            in_project_header = False
        if key == 199 and not version:
            version = tuple(int(v) for v in re.findall(r"\d+", parser._string(payload, False))[:3])
        elif in_project_header and key == 17 and ts_num is None:
            ts_num = int.from_bytes(payload, "little")
        elif in_project_header and key == 18 and ts_den is None:
            ts_den = int.from_bytes(payload, "little")
        elif in_project_header and key == 35 and ts_mode is None:
            ts_mode = int.from_bytes(payload, "little")
        if key == 65:
            cur_pattern = int.from_bytes(payload, "little")
            patterns.setdefault(cur_pattern, bytearray())
        elif key in _PATTERN_CONTEXT_END:
            cur_pattern = None
        elif key == 224 and cur_pattern is not None:
            patterns[cur_pattern] += payload
        if key == 236:
            _flush_slot()
            in_mixer = True
            mixer.append([])
            ev_flags = struct.unpack_from("<II", payload, 0)[1] if len(payload) >= 8 else None
            mixer_muted.append((ev_flags & 0x08) == 0 if ev_flags is not None else None)
        elif key == 225:
            _flush_slot()
            in_mixer = False
            ev225.update(payload)
            has_ev225 = True
        elif in_mixer:
            if key == 201:
                _flush_slot()
                slot = {"plugin": parser._string(payload, version >= (11, 5)), "header": b"", "state": b""}
            elif key == 212:
                slot = slot or {"plugin": None, "header": b"", "state": b""}
                slot["header"] = bytes(payload)
            elif key == 213 and slot is not None and not slot["state"]:
                slot["state"] = bytes(payload)
            elif key == 98:
                _flush_slot(int.from_bytes(payload, "little"))
    _flush_slot()
    resolved_ts = parser._resolve_header_time_signature(ts_num, ts_den, ts_mode)
    time_sig: dict[str, int | None] = (
        resolved_ts if resolved_ts is not None else {"numerator": None, "denominator": None}
    )
    return {
        "version": version,
        "time_signature": time_sig,
        "patterns": {k: bytes(v) for k, v in patterns.items()},
        "mixer": mixer,
        "mixer_muted": mixer_muted,
        "mixer_params_sha256": ev225.hexdigest() if has_ev225 else None,
        "events": events,
    }


def _note_key(note: dict[str, Any]) -> tuple:
    return tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in sorted(note.items()))


def _diff_pattern_notes(left: dict[int, bytes], right: dict[int, bytes]) -> list[dict[str, Any]]:
    pkg = _pkg()
    out = []
    for index in sorted(left.keys() | right.keys()):
        raw_l, raw_r = left.get(index, b""), right.get(index, b"")
        if raw_l == raw_r:
            continue
        notes_l, notes_r = pkg.decode_full_notes(raw_l), pkg.decode_full_notes(raw_r)
        count_l = Counter(_note_key(n) for n in notes_l)
        count_r = Counter(_note_key(n) for n in notes_r)
        removed = [dict(k) for k in (count_l - count_r).elements()]
        added = [dict(k) for k in (count_r - count_l).elements()]
        changed = []
        for old in list(removed):
            # Pair a removed note with an added one at the same tick and channel (same key first).
            same = [n for n in added if n["position_ticks"] == old["position_ticks"] and n["channel"] == old["channel"]]
            if not same:
                continue
            new = next((n for n in same if n["midi"] == old["midi"]), same[0])
            removed.remove(old)
            added.remove(new)
            changes = {f: {"before": old[f], "after": new[f]} for f in old if old[f] != new[f]}
            changed.append({
                "position_ticks": old["position_ticks"],
                "channel": old["channel"],
                "midi": old["midi"],
                "changes": changes,
            })
        if not (added or removed or changed) and len(raw_l) % 24 == 0 and len(raw_r) % 24 == 0:
            # Same notes in another order.
            changed_order = True
        else:
            changed_order = False
        out.append({
            "index": index,
            "notes_before": len(notes_l),
            "notes_after": len(notes_r),
            "added_count": len(added),
            "removed_count": len(removed),
            "changed_count": len(changed),
            "reordered": changed_order,
            "added": added[:_DIFF_LIST_CAP],
            "removed": removed[:_DIFF_LIST_CAP],
            "changed": changed[:_DIFF_LIST_CAP],
        })
    return out


def _diff_mixer_slots(left: list[list[dict]], right: list[list[dict]], names: dict[int, Any]) -> list[dict[str, Any]]:
    out = []
    for track in range(max(len(left), len(right))):
        slots_l = left[track] if track < len(left) else []
        slots_r = right[track] if track < len(right) else []
        if slots_l == slots_r:
            continue
        by_l = {s["slot"]: s for s in slots_l}
        by_r = {s["slot"]: s for s in slots_r}
        out.append({
            "index": track,
            "name": names.get(track),
            "before": slots_l,
            "after": slots_r,
            "slots_added": sorted(by_r.keys() - by_l.keys()),
            "slots_removed": sorted(by_l.keys() - by_r.keys()),
            "plugins_changed": sorted(k for k in by_l.keys() & by_r.keys() if by_l[k]["plugin"] != by_r[k]["plugin"]),
            "states_changed": sorted(
                k for k in by_l.keys() & by_r.keys()
                if by_l[k]["plugin"] == by_r[k]["plugin"] and by_l[k] != by_r[k]
            ),
        })
    return out


def _automation_summary(data: bytes) -> dict[str, Any]:
    from .. import flp_automation  # lazy: flp_automation imports flp_writer

    found: dict[Any, dict[str, Any]] = {}
    for env in flp_automation.iter_automation_envelopes(data):
        try:
            dec = flp_automation.decode_automation_envelope(env["raw"])
        except ValueError as exc:
            entry: dict[str, Any] = {"channel": env["channel"], "name": env["name"], "error": str(exc)}
        else:
            entry = {
                "channel": env["channel"],
                "name": env["name"],
                "point_count": dec["point_count"],
                "length_beats": dec["length_beats"],
                "curve": [(p["mode_code"], p["tension"], p["tension_sign"]) for p in dec["points"]],
                "values": [(p["delta_beats"], p["value"]) for p in dec["points"]],
            }
        entry["sha256"] = hashlib.sha256(env["raw"]).hexdigest()[:16]
        found[env["channel"] if env["channel"] not in found else (env["channel"], len(found))] = entry
    return found


def _diff_automation(left: dict[Any, dict], right: dict[Any, dict]) -> dict[str, list]:
    def brief(e: dict[str, Any]) -> dict[str, Any]:
        return {k: e[k] for k in ("channel", "name", "point_count", "length_beats", "error") if k in e}

    keys_l, keys_r = set(left), set(right)
    changed = []
    for key in sorted(keys_l & keys_r, key=repr):
        a, b = left[key], right[key]
        if a["sha256"] == b["sha256"]:
            continue
        changed.append({
            "channel": a["channel"],
            "name_before": a["name"],
            "name_after": b["name"],
            "point_count": {"before": a.get("point_count"), "after": b.get("point_count")},
            "length_beats": {"before": a.get("length_beats"), "after": b.get("length_beats")},
            "curve_changed": a.get("curve") != b.get("curve"),
            "values_changed": a.get("values") != b.get("values"),
            "header_or_tail_changed": a.get("curve") == b.get("curve") and a.get("values") == b.get("values"),
        })
    return {
        "added": [brief(right[k]) for k in sorted(keys_r - keys_l, key=repr)],
        "removed": [brief(left[k]) for k in sorted(keys_l - keys_r, key=repr)],
        "changed": changed,
    }


def _link_key(link: dict[str, Any]) -> tuple[Any, ...]:
    return tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in sorted(link.items()))


def _diff_automation_links(data_a: bytes, data_b: bytes) -> dict[str, Any]:
    from .. import flp_automation  # lazy: flp_automation imports flp_writer

    try:
        links_a = flp_automation.decode_automation_links(data_a)
        links_b = flp_automation.decode_automation_links(data_b)
    except ValueError as exc:
        return {
            "added": [], "removed": [], "changed": [],
            "added_count": 0, "removed_count": 0, "changed_count": 0,
            "error": str(exc),
        }
    buckets_a: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    buckets_b: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for lk in links_a:
        buckets_a.setdefault(_link_key(lk), []).append(lk)
    for lk in links_b:
        buckets_b.setdefault(_link_key(lk), []).append(lk)
    removed: list[dict[str, Any]] = []
    added: list[dict[str, Any]] = []
    for k, items_a in buckets_a.items():
        extra = len(items_a) - len(buckets_b.get(k, ()))
        if extra > 0:
            removed.extend(dict(item) for item in items_a[-extra:])
    for k, items_b in buckets_b.items():
        extra = len(items_b) - len(buckets_a.get(k, ()))
        if extra > 0:
            added.extend(dict(item) for item in items_b[-extra:])
    changed: list[dict[str, Any]] = []
    for old in list(removed):
        match = next(
            (n for n in added if n.get("source_id") == old.get("source_id") and n.get("param_id") == old.get("param_id")),
            None,
        )
        if match is None:
            continue
        removed.remove(old)
        added.remove(match)
        diffs = {
            f: {"before": old.get(f), "after": match.get(f)}
            for f in (old.keys() | match.keys())
            if old.get(f) != match.get(f)
        }
        changed.append({
            "source_kind": match["source_kind"],
            "channel_index": match["channel_index"],
            "source_id": match["source_id"],
            "kind": match["kind"],
            "param_id": match["param_id"],
            "changes": diffs,
        })
    return {
        "added": added[:_DIFF_LIST_CAP],
        "removed": removed[:_DIFF_LIST_CAP],
        "changed": changed[:_DIFF_LIST_CAP],
        "added_count": len(added),
        "removed_count": len(removed),
        "changed_count": len(changed),
    }


def _diff_mixer_routing(data_a: bytes, data_b: bytes) -> dict[str, Any]:
    from .. import flp_routing  # lazy: flp_routing imports flp_writer

    try:
        routing_a = flp_routing.decode_mixer_routing(data_a)
        routing_b = flp_routing.decode_mixer_routing(data_b)
    except ValueError as exc:
        return {
            "added": [], "removed": [], "changed": [],
            "added_count": 0, "removed_count": 0, "changed_count": 0,
            "error": str(exc),
        }
    map_a = {(r["src"], r["dst"]): r for r in routing_a.get("routes", [])}
    map_b = {(r["src"], r["dst"]): r for r in routing_b.get("routes", [])}
    added = [dict(map_b[k]) for k in sorted(map_b.keys() - map_a.keys())]
    removed = [dict(map_a[k]) for k in sorted(map_a.keys() - map_b.keys())]
    changed: list[dict[str, Any]] = []
    for k in sorted(map_a.keys() & map_b.keys()):
        ra, rb = map_a[k], map_b[k]
        diffs = {
            f: {"before": ra.get(f), "after": rb.get(f)}
            for f in ("level", "sidechain")
            if ra.get(f) != rb.get(f)
        }
        if diffs:
            changed.append({
                "src": k[0],
                "dst": k[1],
                "before": dict(ra),
                "after": dict(rb),
                "changes": diffs,
            })
    return {
        "added": added[:_DIFF_LIST_CAP],
        "removed": removed[:_DIFF_LIST_CAP],
        "changed": changed[:_DIFF_LIST_CAP],
        "added_count": len(added),
        "removed_count": len(removed),
        "changed_count": len(changed),
    }


def _marker_signatures(info: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "arrangement": arr["index"],
            "position_ticks": m["position_ticks"],
            "name": m.get("name"),
            "numerator": m.get("numerator"),
            "denominator": m.get("denominator"),
        }
        for arr in info.get("arrangements", [])
        for m in arr.get("markers", [])
        if m.get("numerator") is not None or m.get("denominator") is not None
    ]


def diff_flp(path_a: str | Path, path_b: str | Path) -> dict[str, Any]:
    """Compare two `.flp` files: raw bytes, metadata, channels, patterns and every note field,
    mixer names, FX slots and routing/sends, automation envelopes and parameter links,
    time signatures and arrangements.

    `byte_identical` compares SHA-256 hashes; `musically_identical` means no structured
    field below differs; `identical` needs both. `unclassified_binary_changes` is True
    when the bytes differ but no structured field explains it (for example a plugin's
    channel state or an unknown event): `changed_event_ids` then lists the event ids that
    differ, so such a change is never reported as identical.
    """
    pkg = _pkg()
    parser = pkg.flp_parser
    a = parser.inspect_flp(path_a)
    if not a.get("ok"):
        return {"ok": False, "side": "path_a", "error": a.get("error"), "path": str(path_a)}
    b = parser.inspect_flp(path_b)
    if not b.get("ok"):
        return {"ok": False, "side": "path_b", "error": b.get("error"), "path": str(path_b)}
    try:
        data_a = Path(path_a).expanduser().read_bytes()
        data_b = Path(path_b).expanduser().read_bytes()
    except OSError as exc:
        return {"ok": False, "error": f"Can't read the projects: {exc}"}
    sha_a = hashlib.sha256(data_a).hexdigest()
    sha_b = hashlib.sha256(data_b).hexdigest()
    byte_identical = sha_a == sha_b

    meta_changes = {}
    for field in ("fl_version", "tempo", "ppq", "title", "author", "genre"):
        if a.get(field) != b.get(field):
            meta_changes[field] = {"before": a.get(field), "after": b.get(field)}

    def _diff_indexed(items_a: list[dict], items_b: list[dict], fields: tuple[str, ...]) -> dict[str, list]:
        map_a = {r["index"]: r for r in items_a}
        map_b = {r["index"]: r for r in items_b}
        added = [map_b[k] for k in sorted(map_b.keys() - map_a.keys())]
        removed = [map_a[k] for k in sorted(map_a.keys() - map_b.keys())]
        changed = []
        for k in sorted(map_a.keys() & map_b.keys()):
            diffs = {
                f: {"before": map_a[k].get(f), "after": map_b[k].get(f)}
                for f in fields if map_a[k].get(f) != map_b[k].get(f)
            }
            if diffs:
                changed.append({"index": k, "changes": diffs})
        return {"added": added, "removed": removed, "changed": changed}

    def _pat_summary(pats: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in p.items() if k != "notes"} for p in pats]

    ch_diff = _diff_indexed(
        a.get("channels", []), b.get("channels", []),
        ("name", "plugin", "sample_path", "plugin_path", "mixer_track"),
    )
    pat_diff = _diff_indexed(
        _pat_summary(a.get("patterns", [])), _pat_summary(b.get("patterns", [])),
        ("name", "note_count", "markers"),
    )
    scan_a, scan_b = pkg._scan_project(data_a), pkg._scan_project(data_b)

    def _with_muted(items: list[dict[str, Any]], flags: list[bool | None]) -> list[dict[str, Any]]:
        return [
            {**r, "muted": flags[r["index"]]}
            if isinstance(r.get("index"), int) and 0 <= r["index"] < len(flags) and flags[r["index"]] is not None
            else r
            for r in items
        ]

    mix_diff = _diff_indexed(
        _with_muted(a.get("mixer_tracks", []), scan_a.get("mixer_muted") or []),
        _with_muted(b.get("mixer_tracks", []), scan_b.get("mixer_muted") or []),
        ("name", "muted"),
    )

    arr_a = {r["index"]: r for r in a.get("arrangements", [])}
    arr_b = {r["index"]: r for r in b.get("arrangements", [])}
    arr_diffs = []
    for k in sorted(arr_a.keys() | arr_b.keys()):
        left, right = arr_a.get(k), arr_b.get(k)
        clips_l = len(left["clips"]) if left else 0
        clips_r = len(right["clips"]) if right else 0
        marks_l = left["markers"] if left else []
        marks_r = right["markers"] if right else []
        tracks_l = left["tracks"] if left else []
        tracks_r = right["tracks"] if right else []
        if (
            left is None or right is None or left.get("name") != right.get("name")
            or clips_l != clips_r or marks_l != marks_r or tracks_l != tracks_r
            or (left and right and left["clips"] != right["clips"])
        ):
            cnt_l = Counter(tuple(sorted(c.items())) for c in (left["clips"] if left else []))
            cnt_r = Counter(tuple(sorted(c.items())) for c in (right["clips"] if right else []))
            added = [dict(c) for c in (cnt_r - cnt_l).elements()]
            removed = [dict(c) for c in (cnt_l - cnt_r).elements()]
            arr_diffs.append({
                "index": k,
                "name_before": left.get("name") if left else None,
                "name_after": right.get("name") if right else None,
                "clips_before": clips_l,
                "clips_after": clips_r,
                "clips_added_count": len(added),
                "clips_removed_count": len(removed),
                "clips_added": added[:_DIFF_LIST_CAP],
                "clips_removed": removed[:_DIFF_LIST_CAP],
                "markers_before": len(marks_l),
                "markers_after": len(marks_r),
                "markers_changed": marks_l != marks_r,
                "tracks_changed": tracks_l != tracks_r,
            })

    note_diffs = pkg._diff_pattern_notes(scan_a["patterns"], scan_b["patterns"])
    mixer_names = {t["index"]: t.get("name") for t in b.get("mixer_tracks", [])}
    fx_diffs = pkg._diff_mixer_slots(scan_a["mixer"], scan_b["mixer"], mixer_names)
    mixer_params_changed = scan_a["mixer_params_sha256"] != scan_b["mixer_params_sha256"]
    try:
        auto_diff: dict[str, Any] = pkg._diff_automation(pkg._automation_summary(data_a), pkg._automation_summary(data_b))
    except ValueError as exc:
        auto_diff = {"added": [], "removed": [], "changed": [], "error": str(exc)}
    auto_links_diff = pkg._diff_automation_links(data_a, data_b)
    routing_diff = pkg._diff_mixer_routing(data_a, data_b)
    sig_markers_a, sig_markers_b = pkg._marker_signatures(a), pkg._marker_signatures(b)
    project_sig_changed = scan_a["time_signature"] != scan_b["time_signature"]
    time_sig = {
        "changed": project_sig_changed or sig_markers_a != sig_markers_b,
        "before": scan_a["time_signature"],
        "after": scan_b["time_signature"],
        "markers_before": sig_markers_a,
        "markers_after": sig_markers_b,
    }

    subsystem_error = bool(
        auto_diff.get("error") or auto_links_diff.get("error") or routing_diff.get("error")
    )
    musically_identical = not (
        meta_changes or arr_diffs or note_diffs or fx_diffs or mixer_params_changed or time_sig["changed"]
        or any(ch_diff.values()) or any(pat_diff.values()) or any(mix_diff.values())
        or any(auto_diff[k] for k in ("added", "removed", "changed"))
        or any(auto_links_diff[k] for k in ("added", "removed", "changed"))
        or any(routing_diff[k] for k in ("added", "removed", "changed"))
        or (not byte_identical and subsystem_error)
    )
    unclassified = not byte_identical and musically_identical
    changed_ids: list[int] = []
    if not byte_identical:
        ev_a, ev_b = scan_a["events"], scan_b["events"]
        changed_ids = sorted({key for key, _h in ((ev_a - ev_b) + (ev_b - ev_a))})
    return {
        "ok": True,
        "path_a": str(path_a),
        "path_b": str(path_b),
        "identical": byte_identical and musically_identical,
        "byte_identical": byte_identical,
        "musically_identical": musically_identical,
        "unclassified_binary_changes": unclassified,
        "sha256_before": sha_a,
        "sha256_after": sha_b,
        "changed_event_ids": changed_ids,
        "tempo_changed": bool("tempo" in meta_changes),
        "metadata": meta_changes,
        "time_signature": time_sig,
        "channels": ch_diff,
        "patterns": pat_diff,
        "pattern_notes": note_diffs,
        "mixer_tracks": mix_diff,
        "mixer_fx_slots": fx_diffs,
        "mixer_params_changed": mixer_params_changed,
        "mixer_routing": routing_diff,
        "automation_envelopes": auto_diff,
        "automation_links": auto_links_diff,
        "arrangements": arr_diffs,
    }


def summarize_diff(diff: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact (< 2 KB) structured summary of a `diff_flp()` result without raw note/clip arrays."""
    if not isinstance(diff, dict) or diff.get("ok") is False:
        return {"ok": False, **({k: diff[k] for k in ("error", "side", "path") if k in diff} if isinstance(diff, dict) else {})}
    meta, ch, pat = diff.get("metadata") or {}, diff.get("channels") or {}, diff.get("patterns") or {}
    ch_added, pnotes, arrs = ch.get("added") or (), diff.get("pattern_notes") or (), diff.get("arrangements") or ()
    if isinstance(arrs, dict):
        arr_summary = dict(arrs)
    else:
        arr_summary = {
            "clips_added_count": sum(int(a.get("clips_added_count", 0)) for a in arrs),
            "clips_removed_count": sum(int(a.get("clips_removed_count", 0)) for a in arrs),
            "markers_added": sum(max(0, int(a.get("markers_after", 0)) - int(a.get("markers_before", 0))) for a in arrs),
            "markers_removed": sum(max(0, int(a.get("markers_before", 0)) - int(a.get("markers_after", 0))) for a in arrs),
        }

    def _counts(block: Any) -> dict[str, Any]:
        if not isinstance(block, dict):
            return {"added_count": 0, "removed_count": 0, "changed_count": 0}
        res: dict[str, Any] = {
            "added_count": int(block.get("added_count", len(block.get("added") or ()))),
            "removed_count": int(block.get("removed_count", len(block.get("removed") or ()))),
            "changed_count": int(block.get("changed_count", len(block.get("changed") or ()))),
        }
        if block.get("error"):
            res["error"] = block["error"]
        return res

    added_names = ch.get("added_names")
    if added_names is None:
        added_names = [c.get("name") for c in list(ch_added)[:12]]
    return {
        "ok": True,
        "identical": bool(diff.get("identical")),
        "byte_identical": bool(diff.get("byte_identical")),
        "musically_identical": bool(diff.get("musically_identical")),
        "unclassified_binary_changes": bool(diff.get("unclassified_binary_changes")),
        "tempo_changed": bool(diff["tempo_changed"]) if isinstance(diff.get("tempo_changed"), bool) else bool("tempo" in meta),
        "metadata": dict(meta),
        "channels": {
            "added_count": int(ch.get("added_count", len(ch_added))),
            "removed_count": int(ch.get("removed_count", len(ch.get("removed") or ()))),
            "changed_count": int(ch.get("changed_count", len(ch.get("changed") or ()))),
            "added_names": list(added_names)[:12],
        },
        "patterns": {
            "added_count": int(pat.get("added_count", len(pat.get("added") or ()))),
            "removed_count": int(pat.get("removed_count", len(pat.get("removed") or ()))),
            "changed_count": int(pat.get("changed_count", len(pat.get("changed") or ()))),
            "total_notes_added": int(pat.get("total_notes_added", sum(int(p.get("added_count", 0)) for p in pnotes))),
            "total_notes_removed": int(pat.get("total_notes_removed", sum(int(p.get("removed_count", 0)) for p in pnotes))),
            "total_notes_changed": int(pat.get("total_notes_changed", sum(int(p.get("changed_count", 0)) for p in pnotes))),
        },
        "arrangements": arr_summary,
        "automation_envelopes": _counts(diff.get("automation_envelopes")),
        "automation_links": _counts(diff.get("automation_links")),
        "mixer_tracks": _counts(diff.get("mixer_tracks")),
        "mixer_params_changed": bool(diff.get("mixer_params_changed")),
        "mixer_routing": _counts(diff.get("mixer_routing")),
        "mixer_fx_slots_changed": len(diff.get("mixer_fx_slots") or ()),
        "time_signature_changed": bool((diff.get("time_signature") or {}).get("changed")),
    }


def _compact_tx_diff(diff: dict[str, Any]) -> dict[str, Any]:
    """Compact transaction diff (< 4 KB) combining `summarize_diff` with small capped structural lists."""
    if not isinstance(diff, dict) or diff.get("ok") is False:
        return diff
    out = summarize_diff(diff)
    ch, pat = diff.get("channels") or {}, diff.get("patterns") or {}
    out["channels"]["added"] = [
        {k: c[k] for k in ("index", "name", "kind", "plugin", "mixer_track") if c.get(k) is not None}
        for c in list(ch.get("added") or ())[:8]
    ]
    out["patterns"]["added"] = [
        {k: p[k] for k in ("index", "name", "note_count") if p.get(k) is not None}
        for p in list(pat.get("added") or ())[:8]
    ]
    pnotes = list(diff.get("pattern_notes") or ())
    _PN_KEYS = ("index", "notes_before", "notes_after", "added_count", "removed_count", "changed_count", "reordered")
    out["pattern_notes"] = [
        {**{k: p[k] for k in _PN_KEYS if k in p}, **({"changed": list(p["changed"])[:4]} if len(pnotes) <= 4 and int(p.get("changed_count", 0)) <= 4 and p.get("changed") else {})}
        for p in pnotes[:8]
    ]
    for key in ("automation_links", "mixer_routing"):
        raw_blk = diff.get(key)
        if isinstance(raw_blk, dict):
            for sub in ("added", "removed", "changed"):
                out[key][sub] = list(raw_blk.get(sub) or ())[:8]
    raw_mt = diff.get("mixer_tracks")
    if isinstance(raw_mt, dict):
        for sub in ("added", "removed"):
            out["mixer_tracks"][sub] = [{k: t[k] for k in ("index", "name", "muted") if t.get(k) is not None} for t in list(raw_mt.get(sub) or ())[:8]]
        out["mixer_tracks"]["changed"] = list(raw_mt.get("changed") or ())[:8]
    return out


_pkg_mod = sys.modules.get(__package__)
if _pkg_mod is not None and not hasattr(_pkg_mod, "summarize_diff"):
    setattr(_pkg_mod, "summarize_diff", summarize_diff)
