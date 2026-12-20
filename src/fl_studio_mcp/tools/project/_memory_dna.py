"""Per-project memory and Producer Style DNA tools (`project_memory_get`,
`project_memory_update`, `project_style_dna`)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from pydantic import Field

from ._helpers import _mod, _pkg

log = logging.getLogger(__name__)


def _live_snapshot_for_memory() -> dict[str, Any] | None:
    """A live `project.snapshot`, or None when FL isn't running or its bridge can't answer."""
    pkg = _pkg()
    try:
        if pkg._fl_closed():
            return None
        snapshot = pkg.get_client().call("project.snapshot")
    except Exception as exc:  # noqa: BLE001 - offline memory reads must never fail
        log.debug("no live snapshot for project memory: %s", exc)
        return None
    if not isinstance(snapshot, dict) or snapshot.get("ok") is False:
        return None
    return snapshot


def _same_file(a: Any, b: Any) -> bool:
    try:
        return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()
    except (OSError, ValueError):
        return False


def _auto_populate_memory(memory: dict[str, Any], flp_path: str | None) -> tuple[bool, str | None]:
    """Fill empty role tables from the live project, in place. `(changed, why_not)`; never raises.

    For a saved `flp_path` the live project must be that file (window title / recent files),
    so roles of another open project never leak into this memory.
    """
    pkg = _pkg()
    project_memory = _mod("project_memory")

    try:
        if pkg._fl_closed():
            return False, None
        if flp_path:
            live_path, _error = pkg._resolve_project_path(None)
            if not live_path or not pkg._same_file(live_path, flp_path):
                return False, "FL has a different project open; roles were not inferred."
    except Exception as exc:  # noqa: BLE001 - offline reads must never fail
        log.debug("auto-populate skipped: %s", exc)
        return False, None
    snapshot = pkg._live_snapshot_for_memory()
    if snapshot is None:
        return False, "The FL bridge did not answer; roles were not inferred."
    try:
        _memory, changed = project_memory.auto_populate_memory(memory, snapshot=snapshot)
    except Exception as exc:  # noqa: BLE001
        log.debug("auto_populate_memory failed", exc_info=True)
        return False, f"Role inference failed: {type(exc).__name__}"
    return bool(changed), None


def register(tools: Any, *, journal: Any = None) -> None:
    """Register the 3 project memory and Producer Style DNA tools."""
    active_journal = journal

    @tools.read("Get Project Memory")
    def project_memory_get(
        flp_path: Annotated[
            Optional[str],
            Field(description="Saved `.flp` path; its memory lives next to it as `<name>.flmcp.json`. Takes precedence over `project_name`."),
        ] = None,
        project_name: Annotated[
            Optional[str],
            Field(description="Project name for unsaved projects; memory lives in the bridge folder under `project_memory/`. None with no `flp_path` uses 'untitled'."),
        ] = None,
        auto_populate: Annotated[
            bool,
            Field(description="If True (default) and the memory has no channel or mixer roles yet, infer them (plus BPM) from the live FL project when FL is running and it is this project. The result is returned, not saved: record it with `project_memory_update`. Offline this does nothing."),
        ] = True,
    ) -> dict[str, Any]:
        """Read the persistent per-project memory: channel and mixer roles, producer preferences (target LUFS, ceiling), musical context (key, BPM) and recent decisions.

        Read-only; returns a fresh default memory when none exists yet. Use
        `project_memory_update` to record roles, preferences and decisions. With
        `auto_populate`, empty role tables are filled from the open FL project
        (`auto_populated: True`); nothing is written to disk.
        """
        pkg = _pkg()
        project_memory = _mod("project_memory")

        flp_path = pkg._guard_optional_path(flp_path, mode="read", purpose="project memory")
        memory = project_memory.load_memory(flp_path, project_name=project_name)
        path = project_memory.memory_path(flp_path, project_name=project_name)
        result: dict[str, Any] = {"ok": True, "path": str(path), "exists": path.is_file(), "memory": memory}
        if auto_populate and not memory.get(project_memory.READ_ERROR_KEY) and not (
            memory.get("channel_roles") or memory.get("mixer_roles")
        ):
            filled, reason = pkg._auto_populate_memory(memory, flp_path)
            result["auto_populated"] = filled
            if not filled and reason:
                result["auto_populate_note"] = reason
        return result

    @tools.write("Update Project Memory", destructive=False)
    def project_memory_update(
        flp_path: Annotated[
            Optional[str],
            Field(description="Saved `.flp` path whose sidecar memory to update. Takes precedence over `project_name`."),
        ] = None,
        project_name: Annotated[
            Optional[str],
            Field(description="Project name for unsaved projects (memory stored in the bridge folder)."),
        ] = None,
        channel_roles: Annotated[
            Optional[dict[str, Any]],
            Field(description="Map of 0-based channel index (or name) to a role ('kick', 'bass', 'lead'...) or a dict {role, mixer_track, name, notes, locked}; null removes an entry. User entries are locked."),
        ] = None,
        mixer_roles: Annotated[
            Optional[dict[str, Any]],
            Field(description="Map of mixer track (0 = Master) to a role or role dict, same shape as `channel_roles`."),
        ] = None,
        preferences: Annotated[
            Optional[dict[str, Any]],
            Field(description="Producer preferences to merge: target_lufs (-30..-3), ceiling_dbtp (-6..0), favorite_plugins, favorite_patches, genre, style_notes."),
        ] = None,
        musical_context: Annotated[
            Optional[dict[str, Any]],
            Field(description="Musical context to merge: key, scale, bpm (10..522), time_signature ('4/4'), sections."),
        ] = None,
        decision: Annotated[
            Optional[dict[str, Any]],
            Field(description="Optional decision to log: {kind: 'mix'|'composition'|..., summary: str, details?: object}. The last 200 are kept."),
        ] = None,
    ) -> dict[str, Any]:
        """Merge roles, preferences, musical context and a logged decision into the persistent per-project memory and save it atomically.

        Writes only the memory sidecar file (never the `.flp`). Read it back with
        `project_memory_get`; future sessions use it to remember what each channel is.
        """
        pkg = _pkg()
        project_memory = _mod("project_memory")

        flp_path = pkg._guard_optional_path(flp_path, mode="write", purpose="project memory")
        if decision is not None and not isinstance(decision, dict):
            raise ValueError("decision must be an object with kind and summary")

        def _apply(memory: dict[str, Any]) -> None:
            if channel_roles:
                project_memory.update_roles(memory, channel_roles, kind="channel")
            if mixer_roles:
                project_memory.update_roles(memory, mixer_roles, kind="mixer")
            if preferences:
                project_memory.set_preferences(memory, **preferences)
            if musical_context:
                project_memory.set_musical_context(memory, **musical_context)
            if decision:
                project_memory.record_decision(
                    memory, str(decision.get("kind") or ""), str(decision.get("summary") or ""),
                    details=decision.get("details"),
                )

        path = project_memory.memory_path(flp_path, project_name=project_name)
        memory = project_memory.update_project_memory(
            flp_path,
            _apply,
            project_name=project_name,
            raise_on_read_error=False,
        )
        if memory.get(project_memory.READ_ERROR_KEY):
            # Saving now would replace the unreadable (but maybe intact) file with a fresh memory.
            return {
                "ok": False,
                "error": "memory_read_failed",
                "path": str(path),
                "detail": memory[project_memory.READ_ERROR_KEY],
                "hint": "Project memory could not be read due to a transient I/O error; existing file was "
                        "left untouched. Retry when accessible.",
            }
        return {"ok": True, "path": str(path), "memory": memory}

    @tools.write("Producer Style DNA and Profile", idempotent=False)
    def project_style_dna(
        action: Annotated[
            Literal["mine", "profile_get", "profile_update", "learn_journal"],
            Field(description=(
                "'profile_get' (default) reads the global producer profile; 'profile_update' merges "
                "`updates` into it; 'mine' scans saved `.flp` projects offline for the producer's "
                "Style DNA (BPM, meters, genres, favourite generators/FX per role); 'learn_journal' "
                "learns preferred chains, plugins and loudness targets from kept vs rolled-back "
                "Action Journal entries and saves them."
            )),
        ] = "profile_get",
        flp_paths: Annotated[
            list[str] | None,
            Field(description="For 'mine': explicit `.flp` files to scan."),
        ] = None,
        roots: Annotated[
            list[str] | None,
            Field(description="For 'mine': folders to search recursively for `.flp` files. With neither `flp_paths` nor `roots`, scans FL's user Projects folder."),
        ] = None,
        max_files: Annotated[
            int,
            Field(description="For 'mine': most projects to scan (>= 1, default 100)."),
        ] = 100,
        updates: Annotated[
            dict[str, Any] | None,
            Field(description="For 'profile_update': fields to merge, e.g. {defaults: {target_lufs -30..-3, ceiling_dbtp -6..0, genre, bpm_range {min,max}, time_signature '4/4', style_notes}, preferred_plugins: {generators, effects, by_role}, favorite_plugins, preferred_fx_chains, avoided_fx_chains, preferred_intents, avoided_intents, loudness_targets}."),
        ] = None,
        save_to_profile: Annotated[
            bool,
            Field(description="For 'mine': also merge the recommended defaults, preferred plugins and a Style DNA summary into the producer profile. Default False (report only)."),
        ] = False,
    ) -> dict[str, Any]:
        """Read, update or learn the global producer profile and mine Style DNA from saved projects.

        The profile (defaults such as target LUFS and genre, preferred plugins per role, FX
        chains and intents) lives in `~/.flmcp/profile.json` (or `FLMCP_PROFILE_PATH`) and
        applies to every project; per-project roles stay in `project_memory_get`. 'mine' runs
        offline and only reads `.flp` files; 'learn_journal' and 'profile_update' write the
        profile file (never a project).
        """
        pkg = _pkg()
        project_memory = _mod("project_memory")

        pkg._guard_path_list(flp_paths, mode="read", purpose="project")
        pkg._guard_path_list(roots, mode="read", purpose="projects directory")
        if action == "profile_get":
            profile = project_memory.load_producer_profile()
            out: dict[str, Any] = {"ok": True, "action": action, "profile": profile}
            if profile.get(project_memory.READ_ERROR_KEY):
                out["warning"] = "The profile file could not be read right now; showing defaults."
            return out

        if action == "profile_update":
            if not isinstance(updates, dict) or not updates:
                raise ValueError("profile_update needs `updates`, an object of profile fields to merge")
            return {"ok": True, "action": action, "profile": project_memory.update_producer_profile(updates)}

        if action == "learn_journal":
            entries = pkg._journal_entries() if active_journal is None else pkg._journal_entries(journal=active_journal)
            learned = project_memory.learn_from_journal(entries)
            return {"ok": True, "action": action, "entries_considered": len(entries), "profile": learned}

        if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files < 1:
            raise ValueError("max_files must be an integer >= 1")
        dna = project_memory.mine_style_dna(flp_paths, roots=roots, max_files=max_files)
        out = {"ok": bool(dna.get("ok", True)), "action": action, "style_dna": dna, "saved": False}
        if save_to_profile and dna.get("ok", True) and int(dna.get("files_parsed") or 0) > 0:
            recommended = dna.get("recommended_profile") if isinstance(dna.get("recommended_profile"), dict) else {}
            summary = {
                k: dna.get(k)
                for k in (
                    "files_scanned",
                    "files_parsed",
                    "bpm",
                    "dominant_time_signature",
                    "time_signatures",
                    "genres",
                    "generators_by_role",
                    "fx_by_role",
                    "averages",
                )
                if k in dna
            }
            payload: dict[str, Any] = {"style_dna": summary}
            for key in ("defaults", "preferred_plugins"):
                if isinstance(recommended.get(key), dict):
                    # Unknown values (no genre tag, no tempo) must not erase what the user set.
                    known = {k: v for k, v in recommended[key].items() if v not in (None, "", [], {})}
                    if known:
                        payload[key] = known
            out["profile"] = project_memory.update_producer_profile(payload)
            out["saved"] = True
        elif save_to_profile:
            out["save_note"] = "No project was parsed, so the profile was left unchanged."
        return out
