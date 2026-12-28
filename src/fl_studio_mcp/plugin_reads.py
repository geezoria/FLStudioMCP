"""Bounded read-only batches for capturing plugin parameters in order."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .protocol import RPCError


_COUNT_ACTION = "plugins.paramCount"
_UNKNOWN_COUNT = f"unknown action: {_COUNT_ACTION}"
_COUNT_DISPATCH_ERROR = f"ValueError: {_UNKNOWN_COUNT}"


def checked_batch(client, actions, *, direct=False):
    """Only for read actions. Never replay a failed batch as individual calls."""
    batch = getattr(client, "call_batch", None)
    if direct or not callable(batch):
        rows = [{"ok": True, "result": client.call(action, **p)} for action, p in actions]
    else:
        rows = batch(actions)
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


def _count_unsupported(reply):
    """Recognize an absent method, never a transport or device failure."""
    error = reply.get("error")
    if error == _COUNT_DISPATCH_ERROR:
        return True
    if isinstance(error, dict):
        return error.get("code") == -32601
    if reply.get("code") == -32601:
        return True
    return isinstance(error, str) and error.strip().casefold().replace("_", " ") in {
        "unsupported", "unsupported operation", "unsupported action", "unknown action",
        _UNKNOWN_COUNT.casefold(), "unsupported action: plugins.paramcount",
        "method not found", "not implemented",
    }


def page_total(client, loc, page):
    """Use a page's declared size, or the legacy count RPC. Never infer it from a prefix."""
    inline = page.get("count")
    if "count" in page and (type(inline) is not int or inline < 0):
        raise ValueError("Invalid inline plugin parameter count")
    if "total" in page:
        total = page["total"]
    else:
        # Some adapters only supply an inline count. Cross-check both
        # declarations when available, even on a single-control readback.
        try:
            count = client.call(_COUNT_ACTION, **loc)
        except NotImplementedError:
            if inline is None:
                raise
            return inline
        except ValueError as exc:
            # A direct adapter may dispatch through the bridge's _execute.
            if inline is None or str(exc) != _UNKNOWN_COUNT:
                raise
            return inline
        except RPCError as exc:
            # Protocol 2 wraps that same dispatcher error with its type.
            # A transport refusal (CommandNotRun) is never a capability signal.
            if (inline is None or type(exc) is not RPCError or exc.action != _COUNT_ACTION
                    or exc.message != _COUNT_DISPATCH_ERROR):
                raise
            return inline
        if not isinstance(count, dict):
            raise ValueError(f"Could not read plugin parameter count: {count}")
        if count.get("ok") is False or count.get("error"):
            if "count" not in page or "count" in count or not _count_unsupported(count):
                raise ValueError(f"Could not read plugin parameter count: {count}")
        total = count.get("count", inline)
    if inline is not None and inline != total:
        raise ValueError("Conflicting plugin parameter counts")
    if type(total) is not int or total < 0:
        raise ValueError("Missing or invalid plugin parameter count")
    return total


def parameter_id(item):
    """Resolve the two adapter spellings without mutating the response or guessing an address."""
    if not isinstance(item, dict):
        raise ValueError("Invalid plugin parameter row")
    index = item.get("idx", item.get("index"))
    if type(index) is not int or index < 0:
        raise ValueError(f"Invalid parameter index {index}")
    if "index" in item and (type(item["index"]) is not int or item["index"] != index):
        raise ValueError("Conflicting plugin parameter IDs")
    return index


def validate_param(item, expected, *, need_value=True):
    if (parameter_id(item) != expected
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
        if labels := mapped.get("_direct_labels"):
            return cls(mapped["plugin"], mapped["param_count"], labels,
                       positions={i: pos for pos, i in enumerate(labels)})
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
                requested = [i for i in indices if offset <= self.positions[i] < offset + 128]
                name, total, page = _direct_page(
                    client, loc, offset, 128, requested if self.resetting is not None else None,
                )
                if name.strip() != self.name or total != self.total:
                    raise ValueError("Plugin changed during restore")
                for pos, item in enumerate(page, offset):
                    i = parameter_id(item)
                    validate_param(item, i, need_value=self.resetting is None or i in requested)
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
                if page_total(client, loc, page) != self.total or len(rows) != b-a+1:
                    raise ValueError("Plugin layout changed or read was incomplete")
                for i, row in enumerate(rows, a):
                    # A span can include untouched gaps. Apply the same
                    # value requirements as the initial recovery scan.
                    validate_param(row, i, need_value=self.resetting is None or i in self.resetting)
                    if i in self.labels and row["name"].strip() != self.labels[i]:
                        raise ValueError(f"Plugin layout changed at parameter {i}")


def _batched_pages(client, locations, limit, max_total, value_indices):
    """Collect at most 512 controls per wake, in location order."""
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
                total = page_total(client, group[i], page)
                if not isinstance(name, str) or not name.strip():
                    raise ValueError(f"No plugin at {group[i]}")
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
                    index = parameter_id(item)
                    need_value = value_indices is None or index in value_indices
                    validate_param(item, index, need_value=need_value)
                    if not need_value:
                        item = {"idx": index, "name": item["name"]}
                    elif "idx" not in item:
                        item = dict(item, idx=index)
                    params[i].append(item)
                if len(params[i]) < target:
                    more.append(i)
            pending = more
        yield from zip(names, totals, params)


def _direct_page(client, loc, offset, limit, value_indices=None):
    identity = client.call("plugins.name", **loc)
    if identity.get("ok") is False:
        raise ValueError(identity.get("error") or "Cannot confirm plugin name")
    request = dict(loc, offset=offset, limit=limit)
    if value_indices is not None:
        request["value_indices"] = value_indices
    page = client.call("plugins.params", **request)
    if page.get("ok") is False:
        raise ValueError(f"Cannot confirm plugin layout: {page.get('error')}")
    name, total, rows = identity.get("name"), page_total(client, loc, page), page.get("params")
    if (not isinstance(name, str) or not name.strip()
            or not isinstance(rows, list) or len(rows) != min(total - offset, limit)):
        raise ValueError("Incomplete direct plugin layout")
    # Checkpoints retain the exact slot name. Normalize only for patch matching.
    return name, total, rows


def _direct_inventory(client, loc, limit, max_total, resetting, order):
    identity = None
    found = {}
    while True:
        offset = len(found)
        count = 128 if limit is None else min(128, limit-offset)
        # A full recovery snapshot preserves the order of the original
        # pages. Address values by ID, but request only this page's subset.
        required = None if resetting is None else [i for i in order[offset:offset+count] if i in resetting]
        name, total, page = _direct_page(client, loc, offset, count, required)
        if max_total is not None and total > max_total:
            raise ValueError(f"Cannot capture all {total} plugin parameters (limit {max_total})")
        if identity is not None and identity != (name, total):
            raise ValueError("Plugin changed during direct capture")
        identity = name, total
        for item in page:
            i = parameter_id(item)
            validate_param(item, i, need_value=resetting is None or i in resetting)
            if i in found:
                raise ValueError(f"Invalid or duplicate parameter {i} in plugin layout")
            found[i] = item if "idx" in item else dict(item, idx=i)
        if len(found) >= (total if limit is None else min(total, limit)):
            break
    return name, total, list(found.values()), True


def inventories(client, locations, *, limit=None, max_total=None, resetting=None, direct=False, order=()):
    """Share one layout check across mixer checkpoints, patch backups and mapping."""
    if direct or not callable(getattr(client, "call_batch", None)):
        for loc in locations:
            yield _direct_inventory(client, loc, limit, max_total, resetting, order)
        return
    batches = _batched_pages(client, locations, limit, max_total, resetting)
    for loc, (name, total, rows) in zip(locations, batches, strict=True):
        if total and all(p["idx"] == i for i, p in enumerate(rows)):
            yield name, total, rows, False
            continue
        # A zero count can also mean the adapter only implements direct
        # paging. A nonempty sparse batch must agree with the direct layout.
        expected = [(p["idx"], p["name"]) for p in rows]
        if len(set(i for i, _ in expected)) != len(expected):
            raise ValueError("Duplicate parameter in plugin layout")
        confirmed = _direct_inventory(client, loc, limit, max_total, resetting, order)
        if name.strip() != confirmed[0].strip() or total and (
            total != confirmed[1] or expected != [(p["idx"], p["name"]) for p in confirmed[2]]
        ):
            raise ValueError("Batch and direct plugin layouts disagree")
        yield confirmed


def patch_inventory(client, loc, *, limit=None, resetting=None, direct=False, order=()):
    name, total, rows, direct = next(inventories(
        client, [loc], limit=limit, max_total=16384 if limit is None else None,
        resetting=resetting, direct=direct, order=order,
    ))
    return name.strip(), total, rows, direct
