"""Offline FLP transaction and per-project version archive tools
(`project_tx_begin`, `project_tx_queue`, `project_tx_preview`,
`project_tx_commit`, `project_tx_abort`, `project_versions`,
`project_version_diff`, `project_version_rollback`)."""

from __future__ import annotations

import asyncio
import functools
import logging
from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import Context
from pydantic import Field

from ._helpers import _mod, _pkg

log = logging.getLogger(__name__)


def _confirm(ctx: Any, *, message: str, summary: dict[str, Any]) -> dict[str, Any] | None:
    """Ask the user through MCP elicitation before a destructive file write.

    Returns None when there is no `ctx` (direct calls, tests): go ahead. Otherwise
    the `mcp_ux.confirm_or_elicit` answer; clients that can't elicit approve
    (`fallback_approve=True`), so only an explicit decline or cancel stops the call.
    Sync tools run in an anyio worker thread, where `from_thread.run` reaches the
    server's event loop. Never raises: a broken elicitation approves.
    """
    if ctx is None:
        return None
    mcp_ux = _mod("mcp_ux")

    ask = functools.partial(
        mcp_ux.confirm_or_elicit, ctx, message=message, summary=summary, fallback_approve=True,
    )
    try:
        from anyio import from_thread

        return from_thread.run(ask)
    except Exception as exc:  # noqa: BLE001 - not in an anyio worker thread
        log.debug("from_thread elicitation unavailable: %s", exc)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            return asyncio.run(ask())
        except Exception as exc:  # noqa: BLE001 - elicitation is best effort
            log.debug("elicitation failed: %s", exc)
            return {"approved": True, "mode": "fallback_preview", "reason": f"{type(exc).__name__}: {exc}"}
    # On the event-loop thread a sync tool can't await: behave like a non-eliciting client.
    return {"approved": True, "mode": "fallback_preview", "reason": "no worker thread for elicitation"}


def _not_confirmed(answer: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "ok": False,
        "error": "not_confirmed",
        "confirmation": {k: v for k, v in answer.items() if k != "summary"},
        **extra,
    }


def _tx_is_open(tx_id: Any) -> bool:
    """Whether `tx_id` is still a pending transaction of the shared manager."""
    mgr = _pkg().get_tx_manager()
    try:
        with mgr._lock:
            return str(tx_id) in mgr._txs
    except Exception:  # noqa: BLE001
        return False


def _tx_summary(tx_id: str) -> dict[str, Any] | None:
    """Label, project, queued ops and current head of an open transaction, or None if unknown."""
    mgr = _pkg().get_tx_manager()
    public = getattr(mgr, "summary", None)
    if callable(public):
        try:
            return public(tx_id)
        except Exception:  # noqa: BLE001 - unknown ids fail in commit() with the proper error
            return None
    # Read the transaction under the manager's lock: a concurrent queue()/commit()
    # mutates `ops` or drops the transaction.
    try:
        with mgr._lock:
            tx = mgr._get_tx(tx_id)
            ops = list(tx.ops)
            tx_path, label = tx.path, tx.label
    except Exception:  # noqa: BLE001 - unknown ids fail in commit() with the proper error
        return None
    counts: dict[str, int] = {}
    for item in ops:
        name = str(item.get("op") or "?") if isinstance(item, dict) else "?"
        counts[name] = counts.get(name, 0) + 1
    summary: dict[str, Any] = {
        "tx_id": tx_id,
        "project_path": str(tx_path),
        "label": label,
        "op_count": len(ops),
        "ops": counts,
    }
    try:
        summary["current_head"] = mgr.list_versions(tx_path).get("head")
    except Exception:  # noqa: BLE001 - version history is informational here
        pass
    return summary


def register(tools: Any) -> None:
    """Register the 8 FLP transaction and version archive tools."""

    @tools.write("Begin FLP Transaction", destructive=False)
    def project_tx_begin(
        project_path: Annotated[
            Optional[str],
            Field(description="Saved `.flp` to edit offline. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'` (save with Ctrl+S first)."),
        ] = None,
        label: Annotated[
            str,
            Field(description="Short human label stored with the resulting version (e.g. 'add drop markers')."),
        ] = "",
        beats_per_bar: Annotated[
            float | None,
            Field(description="Quarter-note beats per bar used to convert bar positions in queued ops to ticks. Omit (`None`, default) to auto-derive from the target `.flp`'s `time_signature` (e.g. 3.5 for 7/8, 4.0 for 4/4)."),
        ] = None,
    ) -> dict[str, Any]:
        """Start an offline, versioned edit transaction on a saved `.flp` and return its `tx_id`.

        Queue edits with `fl_flp(action='tx_queue')` (flat: `project_tx_queue`), check them with
        `fl_flp(action='tx_preview')` (flat: `project_tx_preview`), then write them with
        `fl_flp(action='tx_commit')` (flat: `project_tx_commit`), which archives every version under a
        hidden `.flmcp` folder so `fl_flp(action='version_rollback')` (flat: `project_version_rollback`)
        can restore it (or cancel with `tx_abort`). Does not modify the file yet.
        """
        pkg = _pkg()
        project_path = pkg._guard_optional_path(project_path, mode="write", purpose="project")
        path, error = pkg._resolve_project_path(project_path)
        if error:
            return error
        if path is not None:
            pkg.path_guard.guard_path(path, mode="write", purpose="project", allow_missing=True)
        return pkg.get_tx_manager().begin(path, label=label, beats_per_bar=beats_per_bar)

    @tools.write("Queue FLP Transaction Op", destructive=False)
    def project_tx_queue(
        tx_id: Annotated[
            str,
            Field(description="Transaction id returned by `fl_flp(action='tx_begin')` (flat: `project_tx_begin`)."),
        ],
        op: Annotated[
            Literal[
                "set_tempo",
                "set_metadata",
                "add_channels",
                "add_patterns",
                "add_placements",
                "replace_clips",
                "add_markers",
                "set_track_names",
                "set_mixer_tracks",
                "graft_channel",
                "graft_mixer_chain",
                "add_automation_clip",
                "move_clips",
                "delete_clips",
                "duplicate_section",
                "replace_pattern_notes",
                "transpose_pattern",
                "set_mixer_routing",
                "replace_sample",
            ],
            Field(description=(
                "Edit to queue (inspect with `tx_preview`, write with `tx_commit`, or cancel with `tx_abort`): "
                "set_tempo {tempo: 140}; set_metadata {title, author?, genre?}; "
                "add_channels {channels: [{name, kind, plugin?, sample_path?, mixer_track?}]}; "
                "add_patterns {patterns: [{index: 2, name?, notes: [...]}]}; add_placements / replace_clips "
                "{placements: [{pattern: 1, track: 1, start_bar: 1, length_bars: 4}]}; add_markers "
                "{markers: [{name: 'Drop', bar: 9}]}; set_track_names {track_names: {'1': 'Drums'}}; "
                "set_mixer_tracks {mixer_tracks: {'1': 'Kick', '2': {name: 'Bass', volume_db: -6, pan: 0, stereo_sep: 0, mute: False}}}; "
                "graft_channel {patch_path|patch_graft|patch_id, patch_channel_index|channel_index?, name?, mixer_track?, color?, allow_newer?}; "
                "graft_mixer_chain {mixer_track: 1, patch_path|patch_graft, source_mixer_track?, allow_newer?}; "
                "add_automation_clip {name, points|curve_preset, curve_params?, bars?, track?, start_bar?, target?, formula?}; "
                "move_clips {delta_bars: 4, pattern?: 1, track?: 1}; delete_clips {pattern?: 1, start_bar_min?: 5}; "
                "duplicate_section {start_bar: 1, end_bar: 5, dest_bar: 5, repeats?: 1, include_markers?: True}; "
                "replace_pattern_notes {pattern: 1, notes: [...], name?}; transpose_pattern {pattern: 1, semitones: 2, channel?}; "
                "set_mixer_routing {mixer_track: 1, routes: [{to: 2, level?: 0.8, sidechain?: False}], replace?} or {routes: [{src, dst, ...}]}; "
                "replace_sample {channel: 0, sample_path: 'C:/kick.wav'}. "
                "Clip filters: arrangement_index?, pattern?, channel?, track?, start_bar_min?, start_bar_max?, clip_indices?."
            )),
        ],
        payload: Annotated[
            dict[str, Any],
            Field(description=(
                "Fields for `op` (staged until `tx_commit`; inspect via `tx_preview` or cancel via `tx_abort`). "
                "Examples: set_tempo {'tempo': 132}; set_mixer_tracks "
                "{'mixer_tracks': {'1': {'name': 'Strings', 'volume_db': -6.0, 'pan': -0.2}}}; "
                "graft_channel {'patch_id': 7, 'name': 'Lead', 'mixer_track': 3} or "
                "{'patch_path': 'proj.flp', 'channel_index': 2}; set_mixer_routing "
                "{'mixer_track': 1, 'routes': [{'to': 2, 'sidechain': True}]}; "
                "add_automation_clip {'name': 'Duck', 'curve_preset': 'sidechain_duck', 'bars': 4, 'track': 3, 'start_bar': 1, 'target': {'kind': 'mixer_volume', 'track': 2}}."
            )),
        ],
    ) -> dict[str, Any]:
        """Validate and queue one edit in an open FLP transaction (nothing is written until `fl_flp(action='tx_commit')`, flat: `project_tx_commit`; preview with `tx_preview` or cancel with `tx_abort`).

        Unknown fields are rejected with the allowed list. Bars are 1-based for placements and
        Playlist tracks are 1-based; patterns are 1-based; Mixer tracks are 0-based (0 = Master).
        Surgical ops (move/delete/duplicate clips, replace or transpose pattern notes, Mixer
        routing) edit the saved file in place and keep every other event byte-for-byte.
        Returns `{ok, tx_id, op, queued}` with the running op count.
        """
        pkg = _pkg()
        if not isinstance(payload, dict):
            raise ValueError("payload must be an object of op fields")
        if op == "add_channels":
            pkg._guard_channel_specs(payload.get("channels"))
        elif op == "replace_sample":
            sample_path = payload.get("sample_path")
            if sample_path is not None and (not isinstance(sample_path, str) or sample_path != ""):
                pkg._guard_fl_macro_or_path(sample_path, mode="read", purpose="replace_sample sample")
        elif op in ("graft_channel", "graft_mixer_chain"):
            pkg._guard_optional_path(payload.get("patch_path"), mode="read", purpose=f"{op} patch")
            graft = payload.get("patch_graft")
            if isinstance(graft, dict):
                graft_sample = graft.get("sample_path")
                if graft_sample is not None and (not isinstance(graft_sample, str) or graft_sample != ""):
                    pkg._guard_fl_macro_or_path(graft_sample, mode="read", purpose="graft sample")
        return pkg.get_tx_manager().queue(tx_id, op, **payload)

    @tools.read("Preview FLP Transaction")
    def project_tx_preview(
        tx_id: Annotated[
            str,
            Field(description="Transaction id returned by `fl_flp(action='tx_begin')` (flat: `project_tx_begin`)."),
        ],
    ) -> dict[str, Any]:
        """Compile the queued ops of an FLP transaction in a temporary folder and return a structural diff against the current file.

        Read-only: the project file and its version history are untouched. Use it before
        `fl_flp(action='tx_commit')` (flat: `project_tx_commit`) to confirm added channels,
        patterns, clips, markers and tempo, or cancel with `tx_abort`.
        """
        pkg = _pkg()
        pkg._guard_tx_paths(tx_id, mode="read")
        return pkg.get_tx_manager().preview(tx_id)

    @tools.write("Commit FLP Transaction", destructive=True)
    def project_tx_commit(
        tx_id: Annotated[
            str,
            Field(description="Transaction id returned by `fl_flp(action='tx_begin')` (flat: `project_tx_begin`)."),
        ],
        allow_inplace_update: Annotated[
            bool,
            Field(description="If True (default), replace the `.flp` in place after archiving the previous version; False archives the new version, writes a versioned sibling copy `<stem> (fLMCP vXXXX).flp`, and leaves the original project file untouched."),
        ] = True,
        reopen: Annotated[
            bool,
            Field(description="If True, ask FL Studio to reload the committed file when that helper is available and wait up to 15 s for FL to confirm the load; otherwise the result tells you to reopen it manually."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Write an FLP transaction's queued ops to disk as a new archived version (copy-on-write; previous versions stay restorable).

        Refuses with `error='concurrent_edit'` when a running FL Studio reports unsaved changes
        (or its changed-flag is unknown or its bridge can't answer), so FL's in-memory edits are
        never silently lost. FL keeps the old project in memory until the file is reopened.
        `reloaded` is True only when FL confirmed loading the file, None when a reload was only
        requested (`reload_requested`) and False when none happened; `reload_note` says what to do.
        Clients that support elicitation are asked to confirm first; a declined commit returns
        `error='not_confirmed'` and leaves the transaction open.
        """
        pkg = _pkg()
        mgr = pkg.get_tx_manager()
        # Snapshot exactly what is being confirmed. Release the lock before
        # elicitation, then check those same ops through the final store claim.
        summary = None
        expected_op_ids = None
        if ctx is not None:
            with mgr._lock:
                summary = mgr.summary(tx_id, validate_for_commit=lambda: pkg._guard_tx_paths(tx_id, mode="write"))
                expected_op_ids = pkg.flp_transaction._tx_op_ids(mgr._get_tx(tx_id).ops)
        else:
            pkg._guard_tx_paths(tx_id, mode="write")
        tx_path: Any = None
        tx_label = ""
        tx_op_count = 0
        try:
            with mgr._lock:
                tx_obj = mgr._txs.get(tx_id)
                if tx_obj is not None:
                    tx_path = getattr(tx_obj, "path", None)
                    tx_label = str(getattr(tx_obj, "label", "") or "")
                    tx_op_count = len(getattr(tx_obj, "ops", ()) or ())
        except Exception:  # noqa: BLE001 - best-effort sync metadata lookup
            pass
        if summary is not None:
            summary["allow_inplace_update"] = bool(allow_inplace_update)
            summary["reopen"] = bool(reopen)
            answer = pkg._confirm(
                ctx,
                message=(
                    f"Commit {summary['op_count']} queued edit(s) to {summary['project_path']}? "
                    "The current file is archived first and can be restored."
                ),
                summary=summary,
            )
            if answer is not None and not answer.get("approved"):
                return pkg._not_confirmed(
                    answer,
                    tx_id=tx_id,
                    hint="The transaction is still open: call `fl_flp(action='tx_commit')` (`project_tx_commit`) again or `fl_flp(action='tx_abort')` (`project_tx_abort`).",
                )
            # Permissions may have narrowed while waiting for confirmation.
            pkg._guard_tx_paths(tx_id, mode="write")
        res = mgr.commit(
            tx_id,
            expected_op_ids=expected_op_ids,
            check_changed_fn=pkg._changed_flag_check(),
            reopen_fn=pkg._reopen_fn(reopen),
            allow_inplace_update=allow_inplace_update,
        )
        if isinstance(res, dict) and res.get("ok"):
            committed_path = res.get("path") or res.get("output_path") or tx_path
            if res.get("reloaded") is True:
                pkg._safe_record_reloaded(committed_path)
            else:
                commit_summary = tx_label or (f"Committed {tx_op_count} transaction op(s)" if tx_op_count else "Committed FLP transaction")
                pkg._safe_record_disk_commit(
                    committed_path,
                    version_id=res.get("version_id"),
                    summary=commit_summary,
                    op_count=tx_op_count,
                    source="tx_commit",
                )
        return res

    @tools.write("Abort FLP Transaction", destructive=False)
    def project_tx_abort(
        tx_id: Annotated[
            str,
            Field(description="Open transaction id returned by `fl_flp(action='tx_begin')` (flat: `project_tx_begin`) to discard."),
        ],
    ) -> dict[str, Any]:
        """Discard an uncommitted FLP transaction and release its queued ops without modifying any project or version files.

        Use when `fl_flp(action='tx_preview')` (flat: `project_tx_preview`) looks wrong or when
        you want to cancel a pending batch cleanly instead of committing with `tx_commit`.
        Raises a tool error if `tx_id` is unknown or already closed.
        """
        return _pkg().get_tx_manager().abort(tx_id)

    @tools.read("List Project Versions")
    def project_versions(
        project_path: Annotated[
            Optional[str],
            Field(description="Path to the saved `.flp` whose archived version history (hidden `.flmcp` folder next to it) to list. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'`."),
        ] = None,
    ) -> dict[str, Any]:
        """List archived versions of a `.flp` created by FLP transactions and rollbacks (ids like 'v0002', labels, kinds, timestamps, archive paths) plus the current head.

        Read-only. Use the ids with `fl_flp(action='version_diff')` (flat: `project_version_diff`)
        and `fl_flp(action='version_rollback')` (flat: `project_version_rollback`).
        """
        pkg = _pkg()
        project_path = pkg._guard_optional_path(project_path, mode="read", purpose="project")
        path, error = pkg._resolve_project_path(project_path)
        if error:
            return error
        if path is not None:
            pkg.path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        return pkg.get_tx_manager().list_versions(path)

    @tools.read("Diff Project Versions")
    def project_version_diff(
        project_path: Annotated[
            Optional[str],
            Field(description="Path to the saved `.flp` whose version history to compare. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'`."),
        ] = None,
        *,
        version_a: Annotated[
            str,
            Field(description="Baseline version: an id like 'v0002' or '2', 'head' (latest archived) or 'current' (the file on disk)."),
        ],
        version_b: Annotated[
            str,
            Field(description="Comparison version, same forms as `version_a`."),
        ],
    ) -> dict[str, Any]:
        """Structurally diff two archived versions of a `.flp` (tempo, channels, patterns, clips, markers, track names).

        Read-only; archived files are integrity-checked before diffing.
        """
        pkg = _pkg()
        project_path = pkg._guard_optional_path(project_path, mode="read", purpose="project")
        path, error = pkg._resolve_project_path(project_path)
        if error:
            return error
        if path is not None:
            pkg.path_guard.guard_path(path, mode="read", purpose="project", allow_missing=True)
        return pkg.get_tx_manager().diff_versions(path, version_a, version_b)

    @tools.write("Rollback Project Version", destructive=True)
    def project_version_rollback(
        project_path: Annotated[
            Optional[str],
            Field(description="Path to the saved `.flp` to restore. None resolves the project open in FL from its window title and recent-files list; an unsaved or ambiguous project returns `error='unsaved_project'`."),
        ] = None,
        *,
        version_id: Annotated[
            str,
            Field(description="Version to restore: an id like 'v0002' or '2' from `fl_flp(action='versions')` (flat: `project_versions`)."),
        ],
        reopen: Annotated[
            bool,
            Field(description="If True, ask FL Studio to reload the restored file when that helper is available and wait up to 15 s for FL to confirm the load."),
        ] = False,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Restore an archived `.flp` version over the project file; the current file is archived first, so the rollback itself can be undone.

        Refuses with `error='concurrent_edit'` when a running FL Studio reports unsaved changes or
        can't be asked. Reopen the project in FL afterwards (or pass `reopen=True`; `reloaded` is
        True only once FL confirms the load). Clients that support elicitation are asked to
        confirm first; a declined rollback returns `error='not_confirmed'` and changes nothing.
        """
        pkg = _pkg()
        mgr = pkg.get_tx_manager()
        project_path = pkg._guard_optional_path(project_path, mode="write", purpose="project")
        path, error = pkg._resolve_project_path(project_path)
        if error:
            return error
        if path is not None:
            pkg.path_guard.guard_path(path, mode="write", purpose="project", allow_missing=True)
        if ctx is not None:
            summary: dict[str, Any] = {"project_path": str(path), "version_id": version_id, "reopen": bool(reopen)}
            try:
                history = mgr.list_versions(path)
                summary["current_head"] = history.get("head")
                ref = str(version_id).strip()
                if ref.lower() == "head" and history.get("head"):
                    ref = str(history["head"])  # rollback() accepts "head" too: show what it means
                    summary["resolved_version_id"] = ref
                wanted = ref.lower().lstrip("v").lstrip("0") or "0"
                for item in history.get("versions") or []:
                    vid = str(item.get("id") or item.get("version_id") or "")
                    if vid.lower().lstrip("v").lstrip("0") == wanted:
                        summary["target"] = {k: item.get(k) for k in ("label", "kind", "created") if item.get(k) is not None}
                        break
            except Exception:  # noqa: BLE001 - the summary is informational; rollback() validates
                pass
            if version_id.strip().lower() == "head" and "resolved_version_id" not in summary:
                # Never authorize whichever version a peer might create during confirmation.
                raise ValueError(f"Cannot resolve HEAD for {path}. List versions and retry with a version id.")
            answer = pkg._confirm(
                ctx,
                message=f"Restore {version_id} over {path}? The current file is archived first.",
                summary=summary,
            )
            if answer is not None and not answer.get("approved"):
                return pkg._not_confirmed(answer, project_path=str(path), version_id=version_id)
            # A peer can advance HEAD while the confirmation is on screen.
            if "resolved_version_id" in summary:
                version_id = summary["resolved_version_id"]
        res = mgr.rollback(
            path,
            version_id,
            check_changed_fn=pkg._changed_flag_check(),
            reopen_fn=pkg._reopen_fn(reopen),
        )
        if isinstance(res, dict) and res.get("ok"):
            rb_path = res.get("path") or path
            if res.get("reloaded") is True:
                pkg._safe_record_reloaded(rb_path)
            else:
                ver_label = res.get("version_id") or version_id
                pkg._safe_record_disk_commit(
                    rb_path,
                    version_id=res.get("version_id"),
                    summary=f"Rolled back to {ver_label}",
                    source="version_rollback",
                )
        return res
