"""Bounded read-only batches for capturing plugin parameters in order."""
from __future__ import annotations

from dataclasses import dataclass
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


def require_normalized(value, index):
    """Reject missing readings and sentinels before any rounding or interpolation."""
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"Invalid value for parameter {index}. Expected a number from 0 to 1. "
                         "Check the plugin and capture its settings again.")


def matches_normalized(actual, target):
    """Allow FL's observed nearest 1/65536 step or ordinary float readback."""
    return actual == round(target * 65536) / 65536 or math.isclose(actual, target, abs_tol=1e-6)


def validate_param(item, expected, *, need_value=True):
    if (type(item.get("idx")) is not int or item["idx"] != expected
            or not isinstance(item.get("name"), str) or item.get("error")):
        raise ValueError(f"Could not capture parameter {expected}: {item.get('error') or 'invalid row'}")
    if need_value:
        require_normalized(item.get("value"), expected)


def _page(loc, offset, limit, required):
    params = dict(loc, offset=offset, limit=limit)
    if required is not None:
        # Bound both the request and its construction to this page.
        params["value_indices"] = [i for i in range(offset, offset + limit) if i in required]
    return "plugins.params", params


@dataclass(frozen=True)
class PluginTarget:
    """Identity for one operation. Never reuse labels or values across tool calls."""

    name: str
    total: int | None
    labels: dict[int, str]
    resetting: frozenset[int] | None = None
    positions: dict[int, int] | None = None

    @classmethod
    def from_map(cls, mapped):
        return cls(mapped["plugin"], mapped["param_count"],
                   {p["idx"]: p["name"] for p in mapped["controls"].values()})

    def guard(self, index):
        if self.total is None:
            return {"expected_name": self.name}
        if index not in self.labels:
            raise ValueError(f"Unknown parameter {index} in saved plugin layout")
        return {"expected_name": self.name, "expected_count": self.total,
                "expected_label": self.labels[index]}

    def recheck_chunk(self, client, loc, chunk):
        # A long restore spans many FL callbacks. Check the addresses in the
        # next batch, not the entire synth for every group of 32 writes.
        if self.total is None:
            if client.call("plugins.name", **loc).get("name", "").strip() != self.name:
                raise ValueError("Plugin changed during restore")
            return
        indices = sorted({int(c["param"]) for c in chunk})
        if self.positions is not None:
            # Direct adapters page by ordinal position, not parameter ID.
            # Verify only the pages that contain the upcoming writes.
            for offset in sorted({self.positions[i] // 128 * 128 for i in indices}):
                name, total, page = _direct_page(client, loc, offset, 128)
                if name != self.name or total != self.total:
                    raise ValueError("Plugin changed during restore")
                for pos, item in enumerate(page, offset):
                    i = item.get("idx")
                    validate_param(item, i, need_value=self.resetting is None or i in self.resetting)
                    if self.positions.get(i) != pos or self.labels[i] != item["name"].strip():
                        raise ValueError(f"Plugin layout changed at parameter {i}")
            return
        spans = []
        for i in indices:
            if not spans or i - spans[-1][0] >= 128:
                spans.append([i, i])
            else:
                spans[-1][1] = i
        for start in range(0, len(spans), 4):
            group = spans[start:start + 4]
            actions = [("plugins.name", loc)]
            actions.extend(_page(loc, a, b-a+1, self.resetting) for a, b in group)
            identity, *pages = checked_batch(client, actions)
            if identity.get("name", "").strip() != self.name:
                raise ValueError("Plugin changed during restore")
            for (a, b), page in zip(group, pages, strict=True):
                rows = page.get("params") or []
                if type(page.get("total")) is not int or page["total"] != self.total or len(rows) != b-a+1:
                    raise ValueError("Plugin layout changed or read was incomplete")
                for i, row in enumerate(rows, a):
                    # A span can include untouched gaps. Apply the same
                    # value requirements as the initial recovery scan.
                    validate_param(row, i, need_value=self.resetting is None or i in self.resetting)
                    if i in self.labels and row["name"].strip() != self.labels[i]:
                        raise ValueError(f"Plugin layout changed at parameter {i}")


def inventories(client, locations, *, limit=None, max_total=None, value_indices=None, _patch=False):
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
                actions.append(_page(loc, len(params[i]), count, value_indices))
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
                    index = len(params[i])
                    if _patch and type(item.get("idx")) is int and item["idx"] >= 0:
                        index = item["idx"]
                    need_value = value_indices is None or index in value_indices
                    validate_param(item, index, need_value=need_value)
                    if not need_value:
                        item = {"idx": index, "name": item["name"]}
                    params[i].append(item)
                if len(params[i]) < target:
                    more.append(i)
            pending = more
        yield from zip(names, totals, params)


def _direct_page(client, loc, offset, limit):
    identity = client.call("plugins.name", **loc)
    page = client.call("plugins.params", **loc, offset=offset, limit=limit)
    for result in (identity, page):
        if result.get("ok") is False:
            raise ValueError(f"Cannot confirm plugin layout: {result.get('error')}")
    name, total, rows = identity.get("name"), page.get("total"), page.get("params")
    if (not isinstance(name, str) or not name.strip() or type(total) is not int or total < 0
            or not isinstance(rows, list) or len(rows) != min(total - offset, limit)):
        raise ValueError("Incomplete direct plugin layout")
    return name.strip(), total, rows


def patch_inventory(client, loc, *, limit=None, resetting=None, direct=False):
    """Confirm nonordinal batch IDs against direct pages before using them as addresses."""
    if not direct:
        name, total, rows = next(inventories(
            client, [loc], limit=limit, max_total=16384 if limit is None else None,
            value_indices=resetting, _patch=True,
        ))
        if total and all(p["idx"] == i for i, p in enumerate(rows)):
            return name.strip(), total, rows, False
        # Some adapters only implement direct reads. Others forward the
        # sparse IDs through both paths. Never reinterpret a damaged batch.
        expected = (name.strip(), total, [(p["idx"], p["name"]) for p in rows])
    else:
        expected = None
    identity = None
    found = {}
    while True:
        offset = len(found)
        name, total, page = _direct_page(client, loc, offset, 128 if limit is None else min(128, limit-offset))
        if limit is None and total > 16384:
            raise ValueError(f"Cannot capture all {total} plugin parameters (limit 16384)")
        if identity is not None and identity != (name, total):
            raise ValueError("Plugin changed during direct capture")
        identity = name, total
        for item in page:
            i = item.get("idx")
            validate_param(item, i, need_value=resetting is None or i in resetting)
            if i < 0 or i in found:
                raise ValueError(f"Invalid or duplicate parameter {i} in plugin layout")
            found[i] = item
        if len(found) >= (total if limit is None else min(total, limit)):
            break
    if expected is not None and (expected[0] != name or (
        expected[1] and expected != (name, total, [(i, p["name"]) for i, p in found.items()])
    )):
        raise ValueError("Batch and direct plugin layouts disagree")
    return name, total, list(found.values()), True
