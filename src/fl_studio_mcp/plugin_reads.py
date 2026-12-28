"""Bounded read-only batches for capturing plugin parameters in order."""
from __future__ import annotations

import math


def checked_batch(client, actions):
    rows = client.call_batch(actions)
    if len(rows) != len(actions):
        raise ValueError("Incomplete plugin batch response")
    results = []
    for (action, _), row in zip(actions, rows):
        result = row.get("result") or {}
        if not row.get("ok"):
            raise RuntimeError(f"{action} failed: {row.get('error')}")
        if result.get("ok") is False:
            raise ValueError(f"{action} failed: {result.get('error')}")
        results.append(result)
    return results


def validate_param(item, expected):
    value = item.get("value")
    if (item.get("idx") != expected or not isinstance(item.get("name"), str)
            or type(value) not in (int, float) or not math.isfinite(value)):
        raise ValueError(f"Could not capture parameter {expected}: {item.get('error') or 'invalid row'}")


def inventories(client, locations, *, limit=None, max_total=None):
    """Yield (plugin name, total, parameters) in location order. At most 512 controls per wake."""
    for start in range(0, len(locations), 4):
        group = locations[start:start + 4]
        names = [None] * len(group)
        totals = [None] * len(group)
        params = [[] for _ in group]
        pending = list(range(len(group)))
        while pending:
            actions = []
            for i in pending:
                loc = group[i]
                actions.append(("plugins.name", loc))
                count = 128 if limit is None else min(128, limit - len(params[i]))
                actions.append(("plugins.params", dict(loc, offset=len(params[i]), limit=count)))
            results = checked_batch(client, actions)
            more = []
            for pos, i in enumerate(pending):
                name = results[2 * pos].get("name")
                page = results[2 * pos + 1]
                total = page.get("total")
                if not isinstance(name, str) or not name.strip() or type(total) is not int or total < 0:
                    raise ValueError(f"No plugin or missing parameter count at {group[i]}")
                if max_total is not None and total > max_total:
                    raise ValueError(f"Cannot capture all {total} plugin parameters (limit {max_total})")
                if names[i] is not None and (names[i], totals[i]) != (name, total):
                    raise ValueError("Plugin changed during capture")
                names[i], totals[i] = name, total
                target = total if limit is None else min(total, limit)
                items = page.get("params")
                if not isinstance(items, list) or len(items) != min(128, target - len(params[i])):
                    raise ValueError("Incomplete plugin parameter list during capture")
                for item in items:
                    validate_param(item, len(params[i]))
                    params[i].append(item)
                if len(params[i]) < target:
                    more.append(i)
            pending = more
        yield from zip(names, totals, params)
