"""Live FL Studio <-> Offline `.flp` sync status and handoff tools."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field

from ._helpers import _mod, _pkg

_SYNC_HANDOFF_MODES = frozenset({"status", "save_and_prepare", "reload_after_edit", "mark_reloaded"})


def register(tools: Any) -> None:
    """Register the 2 Live <-> Offline sync coordination tools."""

    @tools.read("Project Live vs Disk Sync Status")
    def project_sync_status(
        project_path: Annotated[
            str | None,
            Field(description="Path to the saved `.flp` project file to check. Omit/None to resolve FL Studio's currently open saved project when running."),
        ] = None,
    ) -> dict[str, Any]:
        """Compare the `.flp` revision loaded in live FL Studio against the file on disk and report the sync state (`in_sync`, `disk_ahead`, `fl_dirty`, `fl_closed`, `different_project`, or `missing`).

        Read-only; never modifies files or FL Studio state and updates the Session Console's
        Live Sync banner. Reports SHA-256 hashes, archived version ids, `needs_reload`,
        `safe_to_edit_offline`, `safe_to_render_cli`, and platform-specific reload guidance.
        Pair with `project_sync_handoff` to save before offline edits or reload afterwards.
        """
        pkg = _pkg()
        resolved, err = pkg._resolve_sync_path(project_path, mode="read")
        if err is not None:
            return err
        status = _mod("project_sync").get_sync_status(resolved)
        pkg._safe_record_console_sync(status)
        return status

    @tools.write("Coordinate Live FL & Offline .flp Sync")
    def project_sync_handoff(
        mode: Annotated[
            Literal["status", "save_and_prepare", "reload_after_edit", "mark_reloaded"],
            Field(description="Sync handoff mode: `'status'` (read current live vs disk sync state), `'save_and_prepare'` (trigger FL Studio save, wait for disk flush, and record baseline), `'reload_after_edit'` (reopen the project in FL Studio, or return manual `File > Recent files` steps when FL can't take it, e.g. because it has unsaved changes), or `'mark_reloaded'` (confirm manual reload and clear `disk_ahead`)."),
        ] = "status",
        project_path: Annotated[
            str | None,
            Field(description="Path to the saved `.flp` project file. Omit/None to resolve FL Studio's currently open saved project."),
        ] = None,
        wait_sec: Annotated[
            float,
            Field(ge=0.0, le=60.0, description="Maximum seconds to wait for FL Studio to flush the `.flp` file to disk during `mode='save_and_prepare'` (0.0–60.0, default 5.0)."),
        ] = 5.0,
        allow_restart: Annotated[
            bool,
            Field(description="Windows opt-in for `mode='reload_after_edit'`: when True and a single FL Studio instance is open on the target project with bridge-verified zero unsaved edits and no open dialogs (`TMsgForm` or `#32770`), gracefully closes FL Studio (`WM_CLOSE`) and relaunches its exact executable on the updated `.flp` (waiting for confirmation before clearing `disk_ahead`). False (default) never closes FL Studio: it opens the project in the running FL. Try that first."),
        ] = False,
    ) -> dict[str, Any]:
        """Coordinate clean Live FL Studio <-> Offline `.flp` handoffs without losing unsaved edits.

        Use `mode='save_and_prepare'` before offline `fl_flp` edits so FL flushes its current
        state and records a baseline hash; use `mode='reload_after_edit'` after offline commits
        or builds: it reopens the project in FL Studio, which replaces the project that is open
        there. With unsaved changes in FL it changes nothing on Windows and returns manual
        steps (`manual_reload_required`); use `mode='mark_reloaded'` once the user has reopened
        the file to clear `disk_ahead` and refresh the Session Console banner.
        """
        norm_mode = str(mode or "").strip().lower()
        if norm_mode not in _SYNC_HANDOFF_MODES:
            raise ValueError(
                f"Unknown sync handoff mode {mode!r}. "
                "Choose one of: 'status', 'save_and_prepare', 'reload_after_edit', 'mark_reloaded'."
            )
        pkg = _pkg()
        guard_mode = "write" if norm_mode == "save_and_prepare" else "read"
        resolved, err = pkg._resolve_sync_path(project_path, mode=guard_mode)
        if err is not None:
            return err

        ps = _mod("project_sync")
        if norm_mode == "status":
            status = ps.get_sync_status(resolved)
            pkg._safe_record_console_sync(status)
            return status

        if norm_mode == "save_and_prepare":
            has_unsaved: bool | None = None
            try:
                client = _pkg().get_client()
                if callable(getattr(client, "is_connected", None)) and client.is_connected():
                    changed_resp = client.call("project.changedFlag")
                    if isinstance(changed_resp, dict) and isinstance(changed_resp.get("changed"), bool):
                        has_unsaved = changed_resp["changed"]
            except Exception:  # noqa: BLE001 - best-effort live dirty probe
                has_unsaved = None

            def _save() -> Any:
                try:
                    return _pkg().get_client().call("project.save")
                except Exception as exc:  # noqa: BLE001 - report structured bridge error
                    return {
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "hint": "Ensure FL Studio is running with the fLMCP Bridge enabled, or save manually (Ctrl+S / Cmd+S).",
                    }

            res = ps.prepare_save_handoff(
                resolved,
                save_fn=_save,
                wait_sec=wait_sec,
                has_unsaved_edits=has_unsaved,
            )
            pkg._safe_record_console_sync(res.get("sync"))
            return res

        if norm_mode == "reload_after_edit":
            res = ps.execute_reload_handoff(resolved, allow_restart=allow_restart)
            pkg._safe_record_console_sync(res.get("sync"))
            return res

        # norm_mode == "mark_reloaded"
        ps.mark_reloaded(resolved)
        status = ps.get_sync_status(resolved)
        pkg._safe_record_console_sync(status)
        return {"ok": True, "reloaded": True, "sync": status}
