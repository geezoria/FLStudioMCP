"""Transaction compile pipeline, post-build ops, round-trip verification,
preview diff calculation, and FL reopen/changed-flag helpers for
`fl_studio_mcp.flp_transaction`."""

from __future__ import annotations

import contextlib
import inspect
import logging
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ._persistence import _Transaction, _pkg

log = logging.getLogger(__name__)


def _verify_pinned_patch_digest(
    patch_id: int,
    expected_sha: str | None,
    expected_src_sha: str | None,
) -> None:
    """Verify a queued ``graft_channel(patch_id=...)`` still matches its queue-time content digest."""
    if not expected_sha and not expected_src_sha:
        return
    from .. import patch_mine

    graft = patch_mine.get_patch_graft(int(patch_id), allow_newer=True)
    cur_sha = str(graft.get("sha256") or "").strip().lower()
    if expected_sha and cur_sha != expected_sha.strip().lower():
        raise ValueError(
            f"graft_channel: patch_id {patch_id} digest mismatch "
            f"(queued {expected_sha[:12]}, current {cur_sha[:12]}); re-queue with the current preset"
        )
    if expected_src_sha:
        src_path = graft.get("source_path")
        if isinstance(src_path, str) and src_path.strip():
            p = Path(src_path)
            if p.is_file():
                cur_src_sha = _pkg()._sha256_file(p)
                if cur_src_sha != expected_src_sha.strip().lower():
                    raise ValueError(
                        f"graft_channel: source file for patch_id {patch_id} changed since queueing "
                        f"({expected_src_sha[:12]} -> {cur_src_sha[:12]}); re-index and re-queue"
                    )


def _compile_kwargs(
    ops: list[dict[str, Any]],
    *,
    base_channel_count: int = 0,
    ppq: int = 96,
    beats_per_bar: float = 4.0,
) -> dict[str, Any]:
    """Fold queued ops into `flp_builder.build_flp` keyword arguments.

    `base_channel_count` is the number of channels already in the project, so a placed
    Automation Clip gets the global channel index the builder will give it.
    """
    post_build_ops = _pkg()._POST_BUILD_OPS
    kw: dict[str, Any] = {
        "tempo": None,
        "title": None,
        "author": None,
        "genre": None,
        "channels": [],
        "patterns": [],
        "placements": [],
        "markers": [],
        "track_names": {},
        "replace_clips": False,
        "mixer_chains": {},
    }
    for entry in ops:
        op, data = entry["op"], entry["payload"]
        if op in post_build_ops:
            continue  # applied to the built bytes by _apply_post_build_ops
        if op == "set_tempo":
            kw["tempo"] = data["tempo"]
        elif op == "set_metadata":
            kw.update(data)
        elif op == "add_channels":
            kw["channels"].extend(data["channels"])
        elif op == "add_patterns":
            kw["patterns"].extend(data["patterns"])
        elif op == "add_placements":
            kw["placements"].extend(data["placements"])
        elif op == "replace_clips":
            # Clips queued before a replace are discarded with the project's own clips.
            kw["replace_clips"] = True
            kw["placements"] = list(data["placements"])
        elif op == "add_markers":
            kw["markers"].extend(data["markers"])
        elif op == "set_track_names":
            kw["track_names"].update(data["track_names"])
        elif op == "graft_channel":
            spec = dict(data)
            pinned_sha = spec.pop("patch_sha256", None)
            pinned_src_sha = spec.pop("patch_source_sha256", None)
            if spec.get("patch_id") is not None:
                _verify_pinned_patch_digest(int(spec["patch_id"]), pinned_sha, pinned_src_sha)
            kw["channels"].append(spec)
        elif op == "graft_mixer_chain":
            chain = dict(data)
            track = chain.pop("mixer_track")
            if "patch_graft" in chain:
                kw["mixer_chains"][str(track)] = chain["patch_graft"]
            else:
                kw["mixer_chains"][str(track)] = chain  # {patch_path, source_mixer_track?, allow_newer}
        elif op == "add_automation_clip":
            from .. import flp_automation

            channel_index = base_channel_count + len(kw["channels"])
            spec = {"kind": "automation_clip", "points": data["points"]}
            for key in ("name", "color", "target", "formula"):
                if key in data:
                    spec[key] = data[key]
            kw["channels"].append(spec)
            if "track" in data:
                length = flp_automation.automation_length_ticks(
                    data["points"],
                    ppq=ppq,
                    beats_per_bar=beats_per_bar,
                )
                kw["placements"].append(
                    {
                        "channel": channel_index,
                        "track": data["track"],
                        "start_bar": data["start_bar"],
                        "length_ticks": max(1, length),
                    }
                )
    for key in ("channels", "patterns", "placements", "markers", "track_names", "mixer_chains"):
        if not kw[key]:
            kw[key] = None
    return kw


def _has_build_ops(kw: dict[str, Any]) -> bool:
    return any(v not in (None, False) for v in kw.values())


def _apply_routing_op(
    data: bytes,
    payload: dict[str, Any],
    backend: Callable[..., Any],
) -> tuple[bytes, dict[str, Any]]:
    """Run `set_mixer_routing` through `flp_routing.apply_mixer_routing` (or a custom backend)."""
    try:
        params = inspect.signature(backend).parameters
    except (TypeError, ValueError):
        params = {}
    if "mixer_track" in params and "mixer_track" in payload:
        result = backend(data, **payload)
        out_data, summary = result if isinstance(result, tuple) else (result, {})
        if not isinstance(out_data, (bytes, bytearray)):
            raise ValueError("the routing backend returned no FLP bytes")
        return bytes(out_data), summary or {"op": "set_mixer_routing"}

    if "mixer_track" in payload:
        src = int(payload["mixer_track"])
        replace = bool(payload.get("replace", False))
        converted: list[dict[str, Any]] = []
        for route in payload["routes"]:
            dst = route["dst"] if "dst" in route else route["to"]
            entry: dict[str, Any] = {"src": src, "dst": int(dst)}
            for key in ("enabled", "level", "sidechain"):
                if key in route:
                    entry[key] = route[key]
            converted.append(entry)
        effective_routes: list[dict[str, Any]] = []
        if replace:
            from .. import flp_routing

            current = flp_routing.decode_mixer_routing(data)
            track_count = int(current["track_count"])
            if track_count == 0:
                raise ValueError("Project has no mixer tracks (ev 236)")
            if src >= track_count:
                raise ValueError(f"mixer_track {src} out of range (project has {track_count} mixer tracks)")
            if track_count >= 3 and src == track_count - 1:
                raise ValueError(f"cannot route from FL Studio's hidden Current track ({src})")
            existing_dsts = {int(r["dst"]) for r in current["by_track"].get(src, [])}
            keep_dsts = {
                int(r["dst"])
                for r in converted
                if r.get("enabled", True) or r.get("sidechain") is True
            }
            for old_dst in sorted(existing_dsts - keep_dsts):
                effective_routes.append({"src": src, "dst": old_dst, "enabled": False})
        effective_routes.extend(converted)
    else:
        effective_routes = list(payload["routes"])

    result = backend(data, effective_routes)
    out_data, summary = result if isinstance(result, tuple) else (result, {})
    if not isinstance(out_data, (bytes, bytearray)):
        raise ValueError("the routing backend returned no FLP bytes")
    default_summary: dict[str, Any] = {
        "op": "set_mixer_routing",
        "routes_applied": len(effective_routes),
    }
    if "mixer_track" in payload:
        default_summary["mixer_track"] = payload["mixer_track"]
        default_summary["replace"] = bool(payload.get("replace", False))
    return bytes(out_data), (summary or default_summary)


def _apply_post_build_ops(
    data: bytes,
    ops: list[dict[str, Any]],
    *,
    beats_per_bar: float,
    start_position: int = 0,
) -> tuple[bytes, list[dict[str, Any]]]:
    """Apply the surgical and routing ops to built FLP bytes, in queue order."""
    from ._ops import _apply_replace_sample_op

    pkg = _pkg()
    post_build_ops = pkg._POST_BUILD_OPS
    summaries: list[dict[str, Any]] = []
    for offset, entry in enumerate(ops):
        position = start_position + offset
        op, payload = entry["op"], entry["payload"]
        if op not in post_build_ops:
            continue
        try:
            if op == "set_mixer_routing":
                backend = pkg._routing_backend()
                if backend is None:
                    raise ValueError("mixer routing edits are not available in this build")
                data, summary = pkg._apply_routing_op(data, payload, backend)
            elif op == "replace_sample":
                data, summary = _apply_replace_sample_op(data, payload)
            else:
                data, summary = pkg.flp_writer.apply_edit(data, op, payload, beats_per_bar=beats_per_bar)
        except ValueError as exc:
            raise ValueError(f"op #{position + 1} ({op}) failed: {exc}") from exc
        summaries.append({"position": position + 1, **(summary or {"op": op})})
    return data, summaries


def compile_transaction(tx: _Transaction, workdir: Path) -> tuple[bytes, dict[str, Any], Path, Path]:
    """Build the staged project from the base snapshot in true queue order.

    Contiguous runs of additive ops fold into a single `flp_builder.build_flp` call,
    interleaved with contiguous runs of post-build (surgical / routing) ops so queue
    order is always respected (e.g., `delete_clips` followed by `add_placements`).
    Accumulates deduplicated `warnings` across build runs and round-trip verifies the
    staged project. Returns `(bytes, build info, base, staged)`.
    """
    pkg = _pkg()
    if not tx.ops:
        raise ValueError("Nothing queued in this transaction")
    stem = pkg._safe_stem(tx.path.stem)
    base = workdir / f"base_{stem}.flp"
    staged = workdir / f"staged_{stem}.flp"
    base.write_bytes(tx.base_bytes)
    base_info = pkg.flp_parser.inspect_flp(base)
    if not base_info.get("ok"):
        raise ValueError(f"Base project can't be parsed: {base_info.get('error')}")

    post_build_ops = pkg._POST_BUILD_OPS
    runs: list[tuple[bool, int, list[dict[str, Any]]]] = []
    for idx, entry in enumerate(tx.ops):
        is_post = entry["op"] in post_build_ops
        if runs and runs[-1][0] == is_post:
            runs[-1][2].append(entry)
        else:
            runs.append((is_post, idx, [entry]))

    current_data = tx.base_bytes
    built: dict[str, Any] = {}
    all_edits: list[dict[str, Any]] = []
    all_warnings: list[str] = []
    seen_warnings: set[str] = set()
    last_was_post = False

    for run_idx, (is_post, start_idx, run_ops) in enumerate(runs):
        if not is_post:
            cur_info = base_info if run_idx == 0 else pkg.flp_parser._inspect(current_data)
            cur_channels = max((int(c["index"]) for c in cur_info.get("channels", [])), default=-1) + 1
            kw = pkg._compile_kwargs(
                run_ops,
                base_channel_count=cur_channels,
                ppq=int(cur_info.get("ppq") or 96),
                beats_per_bar=tx.beats_per_bar,
            )
            pkg._check_pattern_conflicts(cur_info, kw["patterns"])
            if pkg._has_build_ops(kw):
                run_in = base if run_idx == 0 else (workdir / f"run_{run_idx}_in_{stem}.flp")
                if run_idx > 0:
                    run_in.write_bytes(current_data)
                run_out = workdir / f"run_{run_idx}_out_{stem}.flp"
                built = pkg.flp_builder.build_flp(
                    run_out,
                    source_path=run_in,
                    beats_per_bar=tx.beats_per_bar,
                    overwrite=True,
                    dry_run=False,
                    **kw,
                )
                for w in built.get("warnings") or ():
                    if isinstance(w, str) and w and w not in seen_warnings:
                        seen_warnings.add(w)
                        all_warnings.append(w)
                current_data = run_out.read_bytes()
                last_was_post = False
        else:
            current_data, edits = pkg._apply_post_build_ops(
                current_data,
                run_ops,
                beats_per_bar=tx.beats_per_bar,
                start_position=start_idx,
            )
            all_edits.extend(edits)
            last_was_post = True

    staged.write_bytes(current_data)
    if last_was_post or not built:
        info = pkg.flp_parser._inspect(current_data)
        built = {**built, "bytes": len(current_data), "verified": pkg.flp_builder.verified_summary(info)}
    if all_edits:
        built = {**built, "edits": all_edits}
    built = {**built, "warnings": all_warnings}
    check = pkg.flp_parser.inspect_flp(staged)
    if not check.get("ok"):
        raise ValueError(f"Staged project failed verification: {check.get('error')}")
    if check.get("warnings"):
        raise ValueError(f"Staged project verification warnings: {check['warnings']}")
    return current_data, built, base, staged


def preview_transaction(
    tx: _Transaction,
    *,
    compile_fn: Callable[[_Transaction, Path], tuple[bytes, dict[str, Any], Path, Path]] = compile_transaction,
) -> dict[str, Any]:
    """Compile a transaction in a temp dir, diff against its base, and report disk drift."""
    pkg = _pkg()
    with tempfile.TemporaryDirectory(prefix="flmcp-tx-preview-") as td:
        _data, built, base, staged = compile_fn(tx, Path(td))
        diff = pkg.flp_writer.diff_flp(base, staged)
    diff["path_a"] = str(tx.path)
    diff["path_b"] = "(staged preview)"
    try:
        base_changed = pkg._sha256_file(tx.path) != tx.base_sha256
    except OSError:
        base_changed = True
    return {
        "ok": True,
        "tx_id": tx.tx_id,
        "path": str(tx.path),
        "ops": [o["op"] for o in tx.ops],
        "verified": built["verified"],
        "bytes": built["bytes"],
        "edits": built.get("edits", []),
        "warnings": list(built.get("warnings") or []),
        "diff": diff,
        "base_changed_on_disk": base_changed,
    }


def _run_reopen(reopen_fn: Callable[[str], Any] | None, path: Path) -> tuple[bool | None, str, bool]:
    """`(reloaded, note, requested)`.

    `reloaded` is True only when the reopen helper confirmed the load (FL's
    `OnProjectLoad` reported a successful load newer than the request:
    `load_confirmed=True`), False when nothing was requested, the request failed or FL
    reported a load error, and None when the reopen was only requested and FL has not
    confirmed it (e.g. macOS `open` exited 0, or a fresh FL is still starting).
    """
    if reopen_fn is None:
        return (
            False,
            (
                "Reopen the project in FL Studio (File > Recent files) to load this version. Until then FL "
                "still holds the old one in memory, and saving from FL would overwrite this change."
            ),
            False,
        )
    try:
        result = reopen_fn(str(path))
    except Exception as exc:
        return False, f"Automatic reload failed ({exc}). Reopen {path} in FL Studio (File > Recent files).", False
    unconfirmed = (
        f"Asked FL Studio to reopen {path.name}, but FL has not confirmed the load yet. Check that FL shows "
        "this project before editing or saving in FL; otherwise reopen it via File > Recent files."
    )
    if isinstance(result, dict):
        if not result.get("ok"):  # the hint says what to do; the error is often a bare code
            note = result.get("hint") or result.get("note") or result.get("error")
            return False, str(note or f"Reopen {path} in FL Studio."), False
        confirmed = result.get("load_confirmed")
        if confirmed is True:
            return True, str(result.get("note") or "Reloaded in FL Studio (confirmed by FL's OnProjectLoad)."), True
        if confirmed is False:
            return (
                False,
                str(
                    result.get("hint")
                    or f"FL Studio reported an error loading {path.name}. Reopen it via File > Recent files."
                ),
                True,
            )
        note = result.get("note") or result.get("hint")
        return None, (f"{note} {unconfirmed}" if note else unconfirmed), True
    if result is False:
        return False, f"Automatic reload was declined. Reopen {path} in FL Studio (File > Recent files).", False
    return None, unconfirmed, True


def _fl_has_unsaved_changes(check_changed_fn: Callable[[], Any] | None) -> tuple[bool, str | None]:
    """(abort, reason). A failing check aborts: we can't prove FL holds no unsaved work."""
    if check_changed_fn is None:
        return False, None
    try:
        changed = check_changed_fn()
    except Exception as exc:
        return True, f"changed_flag_check_failed: {exc}"
    if isinstance(changed, dict):  # e.g. a bridge reply
        if changed.get("ok") is False:
            return True, f"changed_flag_check_failed: {changed.get('error')}"
        changed = changed.get("changed", changed.get("value"))
        if changed is None:
            return True, "changed_flag_unknown"
    return (True, "fl_has_unsaved_changes") if changed else (False, None)


def _diff_versions_in_store(
    mgr: Any,
    project_path: str | Path,
    version_a: str | int,
    version_b: str | int,
) -> dict[str, Any]:
    """Structural diff between two archived versions (`'v0002'`, `2`, `'head'` or `'current'`)."""
    pkg = _pkg()
    p = pkg._project_file(project_path)
    root = pkg.store_dir(p)
    manifest = mgr._load_manifest(root, p)

    def resolve(ref: str | int) -> tuple[str, Path]:
        if isinstance(ref, str) and ref.strip().casefold() == "current":
            if not p.is_file():
                raise ValueError(f"Project file not found: {p}")
            return "current", p
        entry = mgr._find_version(manifest, ref)
        mgr._read_archived(root, entry)  # integrity & path-containment check
        return entry["id"], mgr._safe_archived_path(root, entry.get("file"))

    id_a, path_a = resolve(version_a)
    id_b, path_b = resolve(version_b)
    diff = pkg.flp_writer.diff_flp(path_a, path_b)
    return {"version_a": id_a, "version_b": id_b, **diff}


def _commit_to_store(
    mgr: Any, tx: _Transaction, new_bytes: bytes, built: dict[str, Any], *,
    check_changed_fn: Callable[[], Any] | None, allow_inplace_update: bool,
    compiled_op_ids: tuple[str, ...] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Archive base & new bytes, replace target atomically under the store & tx locks, and diff."""
    pkg = _pkg()
    tx_id = tx.tx_id
    eff_op_ids = pkg._tx_op_ids(tx.ops) if compiled_op_ids is None else compiled_op_ids
    persist_guard = bool(mgr._persist_pending and pkg.state_store.is_persistence_enabled())
    root = pkg.store_dir(tx.path)
    created_store = not root.exists()
    with mgr._store_lock(root):
        if created_store:
            pkg._hide_on_windows(root.parent.parent)
        manifest = mgr._load_manifest(root, tx.path)
        recovered = mgr._reconcile_pending(root, manifest, tx.path)
        if recovered:
            with contextlib.suppress(OSError):
                mgr._save_manifest(root, manifest)
        prev_head = manifest.get("head")

        def _cleanup_entry(entry: dict[str, Any] | None) -> None:
            if entry is not None:
                entry.pop("pending", None)
                entry.pop("pending_output", None)
                entry["applied"] = False
                manifest["head"] = prev_head
                with contextlib.suppress(OSError):
                    mgr._save_manifest(root, manifest)

        def _handle_tx_abort(reason_now: str | None, entry: dict[str, Any] | None = None) -> dict[str, Any] | None:
            if reason_now == "transaction_aborted":
                _cleanup_entry(entry)
                mgr._txs.pop(tx_id, None)
                raise ValueError(f"Unknown or finished transaction {tx_id!r}")
            if reason_now in ("transaction_modified", "transaction_io_error"):
                _cleanup_entry(entry)
                mgr._sync_pending_from_disk_locked()
                return pkg._tx_modified_response(tx_id, tx.path, reason_now)
            return None

        def _abort_concurrent(reason_now: str | None, new_entry: dict[str, Any] | None = None) -> dict[str, Any]:
            manifest["head"] = prev_head
            if new_entry is None:
                new_entry = mgr._archive(
                    root, manifest, new_bytes, kind="commit", parent=prev_head,
                    label=tx.label, tx_id=tx_id, ops=[o["op"] for o in tx.ops],
                )
            new_entry.pop("pending", None)
            new_entry.pop("pending_output", None)
            new_entry["applied"] = False
            manifest["events"].append({
                "type": "commit_aborted", "version_id": new_entry["id"],
                "tx_id": tx_id, "ts": pkg._now_iso(), "reason": reason_now,
            })
            mgr._save_manifest(root, manifest)
            mgr._txs.pop(tx_id, None)
            mgr._persist_pending_locked(deleted_tx_ids={tx_id})
            return {
                "ok": False, "error": "concurrent_edit", "reason": reason_now,
                "tx_id": tx_id, "path": str(tx.path),
                "archive_path": str(mgr._safe_archived_path(root, new_entry["file"])),
                "hint": f"The project changed while committing. Your edits are archived as {new_entry['id']} but were not applied.",
            }

        def _check_all() -> tuple[bool, str | None]:
            if allow_inplace_update:
                abort_now, reason_now = mgr._check_concurrent_edit(tx.path, tx.base_sha256, check_changed_fn)
                if abort_now:
                    return True, reason_now
            if persist_guard:
                tx_state = pkg._check_persisted_tx_unchanged(tx_id, eff_op_ids, state_dir=mgr._state_dir)
                if tx_state is not None:
                    return True, f"transaction_{tx_state}"
            return False, None

        # Check current base hash & persisted tx state under the store lock BEFORE changing manifest head!
        abort_now, reason_now = _check_all()
        if abort_now:
            tx_resp = _handle_tx_abort(reason_now)
            return (tx_resp if tx_resp is not None else _abort_concurrent(reason_now)), {}

        base_entry = mgr._ensure_archived(root, manifest, tx.base_bytes, kind="external")
        new_entry = mgr._archive(
            root, manifest, new_bytes, kind="commit", parent=base_entry["id"],
            label=tx.label, tx_id=tx_id, ops=[o["op"] for o in tx.ops],
        )
        archive_path = mgr._safe_archived_path(root, new_entry["file"])
        if allow_inplace_update:
            out_path = tx.path
        else:
            out_path = tx.path.with_name(f"{tx.path.stem} (fLMCP {new_entry['id']}).flp")
            n = 2
            while out_path.exists():
                out_path = tx.path.with_name(f"{tx.path.stem} (fLMCP {new_entry['id']}) {n}.flp")
                n += 1
            new_entry["pending_output"] = str(out_path)

        def _fail_write(exc: OSError) -> dict[str, Any]:
            new_entry.pop("pending", None)
            new_entry.pop("pending_output", None)
            new_entry["applied"] = False
            with contextlib.suppress(OSError):
                mgr._save_manifest(root, manifest)
            mgr._txs.pop(tx_id, None)
            mgr._persist_pending_locked(deleted_tx_ids={tx_id})
            hint = (
                "The project file couldn't be replaced (is it locked?). The new version is archived; roll back to it once the file is writable."
                if allow_inplace_update
                else "Could not write the versioned copy; the compiled version is still archived."
            )
            return {"ok": False, "error": "target_write_failed", "path": str(out_path),
                    "archive_path": str(archive_path), "detail": str(exc), "version_id": new_entry["id"], "hint": hint}

        def _mark_pending() -> None:
            manifest["head"] = base_entry["id"]
            new_entry["pending"] = True
            mgr._save_manifest(root, manifest)

        def _on_replaced() -> None:
            mgr._txs.pop(tx_id, None)
            mgr._persist_pending_locked(deleted_tx_ids={tx_id})

        try:
            replaced, abort_reason = pkg._replace_with_precheck(
                out_path, new_bytes, check_concurrent=_check_all, before_replace=_mark_pending,
                claim_tx=lambda: pkg._atomic_tx_claim(mgr, tx_id, eff_op_ids, enabled=persist_guard),
                on_replaced=_on_replaced,
            )
        except OSError as exc:
            return _fail_write(exc), {}
        if not replaced:
            tx_resp = _handle_tx_abort(abort_reason, new_entry)
            return (tx_resp if tx_resp is not None else _abort_concurrent(abort_reason, new_entry=new_entry)), {}

        new_entry.pop("pending", None)
        new_entry.pop("pending_output", None)
        if allow_inplace_update:
            manifest["head"], new_entry["applied"] = new_entry["id"], True
        else:
            new_entry["applied"], new_entry["output_path"] = False, str(out_path)
        manifest["events"].append({
            "type": "commit", "version_id": new_entry["id"], "parent": base_entry["id"],
            "tx_id": tx_id, "label": tx.label, "ts": pkg._now_iso(), "inplace": bool(allow_inplace_update),
        })
        warnings: list[str] = list(built.get("warnings") or [])
        try:
            mgr._save_manifest(root, manifest)
        except OSError as exc:
            log.warning("Could not finalize manifest for %s (%s); retaining pending recovery intent", new_entry["id"], exc)
            warnings.append(f"manifest_finalize_deferred: {type(exc).__name__}: {exc}")
        try:
            diff = pkg.flp_writer.diff_flp(mgr._safe_archived_path(root, base_entry.get("file")), archive_path)
        except Exception as exc:  # noqa: BLE001 - the replace already happened
            log.warning("Post-commit diff of %s failed: %s", new_entry["id"], exc)
            diff = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            diff_warn = f"diff_failed: {type(exc).__name__}: {exc}"
            if diff_warn not in warnings:
                warnings.append(diff_warn)
    return None, {"out_path": out_path, "base_entry": base_entry, "new_entry": new_entry,
                  "archive_path": archive_path, "diff": diff, "warnings": warnings, "recovered": recovered}

