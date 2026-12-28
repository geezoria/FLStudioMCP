"""Server-side mixer checkpoints. Storage is independent of FL's scanned folders."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from .bridge_client import get_client
from .plugin_reads import inventories, require_normalized


_RESERVED_DEVICE_NAMES = {"CON", "PRN", "AUX", "NUL",
                          *(f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "0123456789¹²³")}


def _is_reserved_device_name(name):
    return name.partition(".")[0].rstrip(" ").upper() in _RESERVED_DEVICE_NAMES


def _directory():
    root = os.environ.get("FLMCP_CHECKPOINT_DIR")
    if root:
        return Path(root).expanduser()
    cache = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(cache) / "flmcp" / "checkpoints"


def _path(name):
    if (not re.fullmatch(r"[\w-][\w .-]{0,99}", name) or name.endswith((".", " "))
            or _is_reserved_device_name(name)):
        raise ValueError("Use a checkpoint name of 1–100 letters, digits, spaces, underscores, dots or hyphens")
    return _directory() / (name + ".json")


def automatic_name(prefix):
    return f"{prefix}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"


def _actions(client, actions):
    """Keep callback work bounded and reject partial/error responses."""
    for offset in range(0, len(actions), 16):
        batch = actions[offset:offset+16]
        rows = client.call_batch(batch)
        if len(rows) != len(batch):
            raise ValueError("Incomplete mixer batch response")
        for (action, _), row in zip(batch, rows):
            result = row.get("result") or {}
            if not row.get("ok") or result.get("ok") is False:
                raise ValueError(f"{action}: {row.get('error') or result.get('error')}")
            yield result


def _normalize_tracks(track_indices, count):
    if track_indices is None:
        return list(range(count)), False
    normalized = []
    seen = set()
    for raw in track_indices:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError("track_indices must contain integers")
        if not 0 <= raw < count:
            raise ValueError(f"Mixer track index {raw} out of range (0–{count - 1})")
        if raw not in seen:
            seen.add(raw)
            normalized.append(raw)
    if not normalized:
        raise ValueError("track_indices must not be empty")
    normalized.sort()
    return normalized, True


def _validate_fx_controls(track):
    # Older bridges or existing checkpoints may contain the -1 sentinel.
    # None denotes an API unavailable on this version and skips that control.
    for slot, fx in track["slots"].items():
        mix = fx.get("mix")
        if (fx.get("enabled") not in (True, False, None)
                or mix is not None and (type(mix) not in (int, float) or not 0 <= mix <= 1)):
            raise ValueError(f"Invalid FX control on track {track['index']} slot {slot}. "
                             "Check the effect and capture a fresh checkpoint with the updated bridge.")
        for index, param in fx.get("params", {}).items():
            require_normalized(param.get("value"), index)


def capture(include_plugin_params=True, channel_indices=(), track_indices=None):
    client = get_client()
    metadata = client.call("project.metadata")
    count = metadata["mixer_tracks"] - 1  # exclude FL's hidden Current track
    selected, is_scoped = _normalize_tracks(track_indices, count)
    tracks = {}
    reads = [("mixer.checkpointTrack", {"track": i}) for i in selected]
    for state in _actions(client, reads):
        _validate_fx_controls(state)
        tracks[str(state["index"])] = state
    if set(tracks) != {str(i) for i in selected}:
        raise ValueError("Mixer layout changed during capture")
    if include_plugin_params:
        locations = []
        effects = []
        for state in tracks.values():
            for slot, fx in state["slots"].items():
                locations.append({"index": state["index"], "slot": int(slot), "location": "mixer"})
                effects.append(fx)
        for fx, (name, _, rows, _) in zip(effects, inventories(client, locations), strict=True):
            if name != fx["name"]:
                raise ValueError("Plugin changed during capture")
            fx["params"] = {str(p["idx"]): {"name": p["name"], "value": p["value"]} for p in rows}
    checkpoint = {"schema": 1, "project": metadata.get("title"), "tracks": tracks,
                  "include_plugin_params": include_plugin_params, "mixer_track_count": count}
    if is_scoped:
        checkpoint["scoped_tracks"] = selected
    if channel_indices:
        targets = {str(c["index"]): {"name": c["name"], "target_fx_track": c.get("fx_track")}
                   for c in client.call("channels.all")["channels"]}
        checkpoint["channel_routes"] = {str(i): targets.get(str(i)) for i in channel_indices}
    return checkpoint


def _contains_control(data, control):
    track, slot, param = (control[k] for k in ("index", "slot", "param"))
    fx = data["tracks"].get(str(track), {}).get("slots", {}).get(str(slot), {})
    params = fx.get("params", {})
    layout = control.get("layout")
    return (data["include_plugin_params"] and fx.get("name") == control["expected_name"]
            and len(params) == control["expected_count"]
            and params.get(str(param), {}).get("name") == control["expected_label"]
            and (layout is None or all(params.get(str(i), {}).get("name") == label for i, label in layout)))


def save(name, include_plugin_params=True, notes="", *, channel_indices=(), track_indices=None, expected_control=None):
    path = _path(name)
    if path.exists():
        raise FileExistsError(f"Checkpoint {name!r} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = capture(include_plugin_params, channel_indices, track_indices=track_indices)
    if expected_control is not None and not _contains_control(data, expected_control):
        raise ValueError("Plugin layout changed during checkpoint capture")
    total_tracks = data.get("mixer_track_count", len(data["tracks"]))
    for route in data.get("channel_routes", {}).values():
        track = route and route["target_fx_track"]
        if type(track) is not int or not 0 <= track < total_tracks:
            raise ValueError("Could not read all channel assignments for the mixer checkpoint")
    header = {"name": name, "created": datetime.now(timezone.utc).isoformat(),
              "track_count": len(data["tracks"]), "notes": notes}
    if "scoped_tracks" in data:
        header["scoped_tracks"] = data["scoped_tracks"]
    data.update(header)
    # Publish only a fully written file, without replacing an existing rollback point.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        temp_path.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        os.link(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)
    return header


def _load(name):
    data = json.loads(_path(name).read_text(encoding="utf8"))
    if data.get("schema") != 1:
        raise ValueError("Unsupported checkpoint schema")
    return data


def list_saved():
    records = []
    for path in sorted(_directory().glob("*.json")):
        try:
            data = _load(path.stem)
            row = {k: data[k] for k in ("name", "created", "track_count", "notes")}
            if "scoped_tracks" in data:
                row["scoped_tracks"] = data["scoped_tracks"]
            records.append(row)
        except (ValueError, OSError, KeyError):
            continue
    return {"checkpoints": sorted(records, key=lambda r: r["created"], reverse=True)}


def delete(name):
    path = _path(name)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint {name!r} not found")
    path.unlink()
    return {"ok": True, "deleted": name}


def prune(keep=20, prefix="pre-"):
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 0:
        raise ValueError("keep must be a non-negative integer")
    saved = list_saved()["checkpoints"]
    matching = [row for row in saved if not prefix or row["name"].startswith(prefix)]
    to_remove = matching[keep:]
    deleted = []
    for row in to_remove:
        try:
            _path(row["name"]).unlink(missing_ok=True)
            deleted.append(row["name"])
        except OSError:
            continue
    return {
        "ok": True,
        "prefix": prefix,
        "kept": len(matching) - len(deleted),
        "deleted": deleted,
        "deleted_count": len(deleted),
    }


_CONTROLS = {"name": ("setName", "name"), "color": ("setColor", "color"),
             "volume": ("setVolume", "volume"), "pan": ("setPan", "pan"),
             "stereo_separation": ("setStereoSep", "separation"), "is_muted": ("mute", "muted"),
             "is_solo": ("solo", "solo"), "is_armed": ("arm", "armed"),
             "slots_enabled": ("setSlotsEnabled", "enabled")}


def _changes(before, after, *, restoring=False, exact_param=None):
    """Yield live field differences and an optional action to reach 'after'."""
    changes = []

    def add(track_index, field, old, new, action=None, *, exact=False, **params):
        if old == new or (not exact and isinstance(old, float) and isinstance(new, float)
                          and math.isclose(old, new, abs_tol=1e-6, rel_tol=1e-6)):
            return
        row = {"track": int(track_index), "field": field, "before": old, "after": new}
        changes.append((row, (action, params) if action else None))

    for key in sorted(before["tracks"].keys() | after["tracks"].keys(), key=int):
        a, b = before["tracks"].get(key), after["tracks"].get(key)
        if a is None or b is None:
            add(key, "track", a and a["name"], b and b["name"])
            continue
        track = int(key)
        for field, (method, arg) in _CONTROLS.items():
            value = b.get(field)
            add(track, field, a.get(field), value, "mixer."+method if value is not None else None,
                track=track, **{arg: value})
        add(track, "volume_db", a.get("volume_db"), b.get("volume_db"))
        routes_a, routes_b = a["routes"], b["routes"]
        if routes_a is not None and routes_b is not None:
            for dst in routes_a.keys() | routes_b.keys():
                old = {"level": routes_a[dst]} if dst in routes_a else None
                new = {"level": routes_b[dst]} if dst in routes_b else None
                loc = {"src_track": track, "dst_track": int(dst)}
                if new is not None and new["level"] is not None:
                    add(track, f"routes.{dst}", old, new, "mixer.setSendLevel", **loc, level=new["level"])
                else:
                    add(track, f"routes.{dst}", old, new, "mixer.route", **loc, enabled=new is not None)
        for band, fields in b["eq"].items():
            for field, value in fields.items():
                add(track, f"eq.{band}.{field}", a["eq"].get(band, {}).get(field), value,
                    "mixer.setEQBand" if value is not None else None, track=track, band=int(band), **{field: value})
        for slot in a["slots"].keys() | b["slots"].keys():
            old, new = a["slots"].get(slot), b["slots"].get(slot)
            path = f"slots.{slot}"
            if not old or not new or old["name"] != new["name"]:
                add(track, path+".name", old and old["name"], new and new["name"])
                # A slot filled since the checkpoint can be bypassed. Removing its
                # plugin still requires FL's UI and remains in the verified diff.
                if restoring and old and not new and old["enabled"]:
                    add(track, path+".enabled", True, False, "mixer.setSlot",
                        track=track, slot=int(slot), enabled=False, expected_name=old["name"])
                continue
            have_params = before["include_plugin_params"] and after["include_plugin_params"]
            changed_layout = False
            if restoring and have_params:
                # Even an unchanged label can refer to a different control
                # after a plugin reload. Leave that slot untouched.
                a_params, b_params = old["params"], new["params"]
                changed_layout = a_params.keys() != b_params.keys() or any(
                    item["name"] != b_params[i]["name"] for i, item in a_params.items()
                )
            for field in ("enabled", "mix"):
                value = new[field]
                action = "mixer.setSlot" if value is not None and not changed_layout else None
                add(track, path+"."+field, old[field], value, action,
                    track=track, slot=int(slot), expected_name=old["name"], **{field: value})
            if not have_params:
                continue
            for idx in old["params"].keys() | new["params"].keys():
                left, right = old["params"].get(idx), new["params"].get(idx)
                field = path+f".params.{idx}"
                if not left or not right or left["name"] != right["name"]:
                    add(track, field, left, right)
                    continue
                add(track, field+"."+right["name"], left["value"], right["value"],
                    None if changed_layout else "plugins.setParam",
                    exact=exact_param == (track, int(slot), int(idx)),
                    index=track, slot=int(slot), location="mixer", param=int(idx), value=right["value"],
                    expected_name=old["name"], expected_count=len(old["params"]), expected_label=left["name"])
    before_channels, after_channels = before.get("channel_routes"), after.get("channel_routes")
    if before_channels is not None and after_channels is not None:
        for key in sorted(after_channels, key=int):
            old, new = before_channels.get(key), after_channels[key]
            channel = int(key)
            old_name = old.get("name") if isinstance(old, dict) else None
            new_name = new.get("name") if isinstance(new, dict) else None
            if new_name is not None and (old is None or (old_name is not None and old_name != new_name)):
                changes.append(({"channel": channel, "field": "name", "before": old_name,
                                 "after": new_name, "error": "Channel identity mismatch"}, None))
                continue
            old_track = old["target_fx_track"] if isinstance(old, dict) else old
            new_track = new["target_fx_track"] if isinstance(new, dict) else new
            if old_track != new_track:
                row = {"channel": channel, "field": "fx_track", "before": old_track, "after": new_track}
                params = {"index": channel, "mixer_track": new_track}
                if new_name is not None:
                    params["expected_name"] = new_name
                action = ("channels.routeToMixer", params) if old_track is not None and new_track is not None else None
                changes.append((row, action))
    return changes


def diff(name, other=None):
    before = _load(name)
    if other:
        after = _load(other)
    else:
        scoped = before.get("scoped_tracks")
        after = capture(before["include_plugin_params"], before.get("channel_routes", ()),
                        track_indices=scoped)
    return {"from": name, "to": other or "live", "changes": [r for r, _ in _changes(before, after)]}


def _recovery_state(scoped, fields, control):
    """Read only dispatched controls. An older bridge may still return a full track."""
    client = get_client()
    metadata = client.call("project.metadata")
    selected, _ = _normalize_tracks(scoped, metadata["mixer_tracks"] - 1)
    reads = []
    for track in selected:
        keys = sorted(key for index, key in fields if index == track)
        if not keys:
            continue
        params = dict(track=track, recovery_fields=keys)
        if "ceiling" in keys and control and track == control["index"]:
            params["recovery_slot"] = control["slot"]
        reads.append(("mixer.checkpointTrack", params))
    tracks = {}
    for (_, params), state in zip(reads, _actions(client, reads), strict=True):
        if state["index"] != params["track"]:
            raise ValueError("Mixer layout changed during recovery")
        tracks[str(state["index"])] = state
    return {"project": metadata.get("title"), "tracks": tracks, "include_plugin_params": False}


def _control_reset(client, live, saved, control):
    """Read the entire label map, but only the value we can actually reset."""
    track, slot, param = (control[k] for k in ("index", "slot", "param"))
    loc = dict(index=track, slot=slot, location="mixer")
    fx = saved["tracks"][str(track)]["slots"][str(slot)]
    state = live["tracks"][str(track)]
    if state.get("recovery_error"):
        raise ValueError(state["recovery_error"])
    current = state["slots"].get(str(slot))
    if not current or current["name"] != fx["name"]:
        raise ValueError("Master limiter slot changed before recovery")
    order = tuple(i for i, _ in control["layout"])
    sparse = any(i != pos for pos, i in enumerate(order))
    name, count, rows, _ = next(inventories(client, [loc], resetting={param}, order=order, direct=sparse))
    if (name != fx["name"] or count != len(fx["params"])
            or tuple((p["idx"], p["name"]) for p in rows) != control["layout"]):
        raise ValueError("Master limiter layout changed before recovery")
    old = next(p["value"] for p in rows if p["idx"] == param)
    new = fx["params"][str(param)]["value"]
    if old == new:
        return []
    label = control["expected_label"]
    row = dict(track=track, field=f"slots.{slot}.params.{param}.{label}", before=old, after=new)
    params = dict(**loc, param=param, value=new, expected_name=name, expected_count=count, expected_label=label)
    return [(row, ("plugins.setParam", params))]


def restore(name, dry_run=False, *, exact_control=None, only_fields=None):
    """Limit automatic writes to dispatched controls. Always verify the full checkpoint."""
    saved = _load(name)
    for track in saved["tracks"].values():
        _validate_fx_controls(track)
    exact_param = None
    if exact_control is not None:
        if not _contains_control(saved, exact_control):
            return {"ok": False, "error": "Checkpoint does not contain the expected plugin control"}
        exact_param = tuple(exact_control[k] for k in ("index", "slot", "param"))
    channel_indices = saved.get("channel_routes", ())
    scoped = saved.get("scoped_tracks")

    def read_live():
        return capture(saved["include_plugin_params"], channel_indices, track_indices=scoped)

    def compare(current):
        return _changes(current, saved, restoring=True, exact_param=exact_param)

    live = read_live() if only_fields is None else _recovery_state(scoped, only_fields, exact_control)
    if saved["project"] and live["project"] and saved["project"] != live["project"]:
        return {"ok": False, "error": "The current project title differs from the checkpoint"}
    plan = compare(live)
    control_error = None
    if only_fields is not None:
        # A full-mix EQ action sets all three knobs of one band. Never admit
        # slot switches, routes or other producers' changes to this plan.
        plan = [(row, action) for row, action in plan if action and
                (row.get("track"), row["field"].rsplit(".", 1)[0]) in only_fields]
        if exact_control is not None and (exact_control["index"], "ceiling") in only_fields:
            try:
                plan.extend(_control_reset(get_client(), live, saved, exact_control))
            except Exception as exc:
                # Still undo earlier mixer edits when a plugin becomes unreadable.
                control_error = str(exc)
    response = {"name": name, "dry_run": dry_run, "changes": [r for r, _ in plan]}
    if control_error is not None:
        response["error"] = control_error
    if dry_run:
        mismatches = [row for row, _ in plan if row.get("error")]
        return {**response, "ok": not mismatches and control_error is None,
                **({"remaining": mismatches} if mismatches else {})}
    if not plan and only_fields is None:
        return {**response, "ok": True}
    client = get_client()
    # Solo changes can alter mutes on other tracks. Re-read those after soloing.
    solos = [action for _, action in plan if action and action[0] == "mixer.solo"]
    try:
        if solos:
            list(_actions(client, solos))
            plan = compare(read_live())
        actions = [action for _, action in plan if action and action[0] != "mixer.solo"]
        # Remove obsolete sends before enabling new routes to avoid transient feedback.
        actions.sort(key=lambda a: 0 if a[0] == "mixer.route" and not a[1]["enabled"] else 1)
        list(_actions(client, actions))
    except Exception as exc:
        response["error"] = str(exc)
    try:
        remaining = [r for r, _ in compare(read_live())]
    except Exception as exc:
        return {**response, "ok": False, "verification_error": str(exc)}
    return {**response, "ok": not remaining and "error" not in response, "remaining": remaining}
