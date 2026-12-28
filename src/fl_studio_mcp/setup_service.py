"""Setup, repair and capability discovery as JSON, for chat tools.

The structured counterpart of `flmcp install` and `flmcp doctor [--fix]`. It
reuses the CLI helpers (and calls them through the `cli` module, so tests can
patch them) and never prints: stdout is the MCP channel.

Optional extras are only located with `importlib.util.find_spec`, never
imported, so a capability report costs no numpy/librosa import.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import re
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from . import __version__, cli, paths

log = logging.getLogger(__name__)

BRIDGE_FOLDER = "fLMCP Bridge"
FL_SECURITY_MIN = (26, 2, 0)
FL_SECURITY_NOTICE = ("Image-Line fixed a security issue in FL Studio 2026.2 (ans=1020). "
                      "Update FL Studio to 2026.2 or later.")
POLYPHONIC_EXTRA_MODULES = ("onnxruntime", "librosa", "soundfile", "numpy", "scipy", "sklearn",
                            "pretty_midi", "mir_eval", "mido", "basic_pitch")
POLYPHONIC_EXTRA_HINT = 'pip install "flmcp-studio[polyphonic]"; pip install basic-pitch --no-deps'
FL_RUNNING_HINT = ("FL Studio rewrites its MIDI settings when it exits, so a controller "
                   "assignment written while it runs is lost. Save and close FL, then run this again.")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _version_str(version: tuple[int, ...] | None) -> str | None:
    return ".".join(map(str, version)) if version else None


def _module_status(modules: tuple[str, ...], install_command: str) -> dict[str, Any]:
    found = cli.audio_extra_status(modules)  # find_spec only, nothing is imported
    missing = [name for name, ok in found.items() if not ok]
    return {"installed": not missing, "modules": found, "missing": missing,
            "install_command": install_command}


def _script_pairs() -> list[dict[str, Any]]:
    """The two FL-side scripts: bundled source, installed destination and their state."""
    try:
        src = cli.bundled_bridge_dir()
    except FileNotFoundError:
        src = None
    rows = []
    for name, sub, dest_dir in ((cli.BRIDGE_SCRIPT, None, paths.bridge_dir()),
                                (cli.PIANO_ROLL_SCRIPT, "piano_roll", paths.piano_roll_dir())):
        source = None if src is None else (src / sub / name if sub else src / name)
        dest = dest_dir / name
        installed = dest.is_file()
        src_sha = cli._sha(source) if source is not None else None
        if not installed:
            state = "missing"
        elif src_sha is None:
            state = "unknown"  # no bundled copy to compare with
        else:
            state = "up_to_date" if cli._sha(dest) == src_sha else "outdated"
        rows.append({"name": name, "source": str(source) if source else None, "path": str(dest),
                     "state": state, "installed": installed})
    bridge = rows[0]
    bridge["installed_version"] = cli.script_version(Path(bridge["path"])) if bridge["installed"] else None
    bridge["bundled_version"] = cli.script_version(Path(bridge["source"])) if bridge["source"] else None
    return rows


def _wake_port() -> tuple[str | None, list[str]]:
    """(name of the MIDI output the server wakes the bridge through, every output name)."""
    try:
        outs = cli.midi_output_names()
    except Exception as exc:  # noqa: BLE001 - MIDI enumeration is best-effort
        log.debug("MIDI output enumeration failed: %s", exc)
        outs = []
    return cli.wake_port_name(outs), outs


def _controller_port(wake: str | None) -> str:
    """The MIDI input name the bridge should be assigned to, as `doctor --fix` picks it."""
    env_port = (os.environ.get("FLMCP_MIDI_PORT") or "").strip()
    if sys.platform == "darwin":
        if env_port.lower() == "virtual":
            return cli.virtual_wake_port_name()
        return env_port or wake or cli.virtual_wake_port_name()
    return env_port or wake or cli.DEFAULT_MIDI_PORT


def _row_val(row: dict[str, Any], key: str, default: str = "") -> str:
    want = key.casefold()
    return next((str(v) for k, v in row.items() if k.casefold() == want), default)


def _fl_major(fl_name: Any) -> int | None:
    m = re.search(r"(\d+)", str(fl_name or ""))
    if not m:
        return None
    val = int(m.group(1))
    return val - 2000 if 2000 <= val < 2100 else val


def _loopmidi_port_succeeded(status: str, port: str) -> bool:
    # A failure or a pending registration can contain "exists" in the port name.
    return status in (f"MIDI port '{port}' exists", f"loopMIDI port '{port}' is available")


def _controller_rows() -> tuple[list[dict[str, Any]], str | None]:
    try:
        rows = cli.fl_midi_inputs()
    except Exception as exc:  # noqa: BLE001 - registry / reg.xml read is best-effort
        log.debug("reading FL MIDI inputs failed: %s", exc)
        return [], str(exc) or type(exc).__name__
    out = []
    for r in rows:
        if _row_val(r, "ScriptFolder") != BRIDGE_FOLDER:
            continue
        ctype = _row_val(r, "Type", cli.SCRIPT_CONTROLLER_TYPE)
        out.append({"fl": r.get("fl"), "port": r.get("port"),
                    "script_type": ctype == cli.SCRIPT_CONTROLLER_TYPE,
                    "enabled": _row_val(r, "Enabled") == "1"})
    return out, None


def _settings_ready() -> bool:
    return bool(os.environ.get("FLMCP_BRIDGE_DIR")) or paths.settings_dir().is_dir()


def _issue(issue_id: str, severity: str, message: str, *, fixable: bool, fix: str) -> dict[str, Any]:
    return {"id": issue_id, "severity": severity, "message": message, "fixable": fixable, "fix": fix}


def is_loopmidi_running() -> bool | None:
    """Return True/False if `loopMIDI.exe` is running on Windows, or None off Windows / on failure."""
    if sys.platform != "win32":
        return None
    processes = None
    try:
        from . import win_process_loopback as wpl

        try:
            processes = wpl._toolhelp_processes()
        except Exception as exc:  # noqa: BLE001
            log.debug("loopMIDI Toolhelp probe failed: %s", exc)
            processes = None
        if processes is None:
            try:
                processes = wpl._tasklist_processes()
            except Exception as exc:  # noqa: BLE001
                log.debug("loopMIDI tasklist probe failed: %s", exc)
                processes = None
    except Exception as exc:  # noqa: BLE001
        log.debug("loopMIDI process check failed: %s", exc)
        return None
    if processes is None:
        return None
    return any(str(name).strip().casefold() == "loopmidi.exe" for _pid, _ppid, name in processes)


def _require_setup_write_allowed(action: str, target: Path | str | None = None) -> None:
    """Respect optional `path_guard.require_setup_write_allowed(...)` when present."""
    try:
        from . import path_guard
    except ImportError:
        return
    guard = getattr(path_guard, "require_setup_write_allowed", None)
    if not callable(guard):
        return
    try:
        sig = inspect.signature(guard)
    except (TypeError, ValueError):
        guard(action)
        return
    params = list(sig.parameters.values())
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        guard(action=action, target=str(target) if target is not None else None)
        return
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params):
        if target is not None:
            guard(action, target)
        else:
            guard(action)
        return
    kw: dict[str, Any] = {}
    pos_only: list[Any] = []
    for p in params:
        pname = p.name.casefold()
        if p.kind is inspect.Parameter.POSITIONAL_ONLY:
            pos_only.append(target if pname in ("path", "target", "dest", "destination") else action)
        elif pname in ("action", "operation", "op", "name", "reason"):
            kw[p.name] = action
        elif pname in ("path", "target", "dest", "destination"):
            kw[p.name] = target
    if pos_only or kw:
        guard(*pos_only, **kw)
    elif len(params) == 0:
        guard()
    elif len(params) == 1:
        guard(action)
    else:
        guard(action, target)


def _bootstrap_factory_patches() -> dict[str, Any]:
    """Optionally bootstrap FL Studio factory presets into Patch Mine via `factory_patches`."""
    try:
        from . import factory_patches
    except ImportError:
        return {
            "action": "index_factory_patches",
            "done": False,
            "skipped": "module_unavailable",
            "hint": "Factory patch bootstrap module is not available in this build.",
        }
    bootstrap = getattr(factory_patches, "bootstrap_factory_patch_mine", None)
    if not callable(bootstrap):
        return {
            "action": "index_factory_patches",
            "done": False,
            "skipped": "function_unavailable",
            "hint": "factory_patches.bootstrap_factory_patch_mine is unavailable.",
        }
    try:
        res = bootstrap()
    except FileNotFoundError as exc:
        return {
            "action": "index_factory_patches",
            "done": False,
            "skipped": "presets_not_found",
            "reason": str(exc) or "FL Studio factory presets folder was not found.",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "action": "index_factory_patches",
            "done": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    if not isinstance(res, dict):
        return {"action": "index_factory_patches", "done": bool(res)}
    payload = dict(res)
    raw_skipped = payload.get("skipped")
    action_skipped = (isinstance(raw_skipped, str) and bool(raw_skipped.strip())) or raw_skipped is True
    if isinstance(raw_skipped, int) and not isinstance(raw_skipped, bool):
        payload.pop("skipped", None)
        payload["skipped_files"] = int(raw_skipped)
    elif not action_skipped:
        payload.pop("skipped", None)
    done = bool(payload.get("ok", True)) and not action_skipped
    return {"action": "index_factory_patches", "done": done, **payload}


# ---------------------------------------------------------------------------
# Capability report
# ---------------------------------------------------------------------------

def capture_backends() -> dict[str, Any]:
    """Live-capture backends on this machine (availability probes only, nothing is recorded)."""
    out: dict[str, Any] = {"platform": sys.platform}
    if sys.platform == "win32":
        try:
            from . import win_process_loopback as wpl

            build = wpl.windows_build_number()
            out["wasapi_process"] = {
                "available": bool(wpl.process_loopback_available()), "windows_build": build,
                "min_build": wpl.MIN_PROCESS_LOOPBACK_BUILD,
                "note": "Captures FL Studio's audio only (Windows 10 2004+).",
            }
        except Exception as exc:  # noqa: BLE001
            out["wasapi_process"] = {"available": False, "error": str(exc)}
        out["wasapi_loopback"] = {"available": True,
                                  "note": "Endpoint loopback: also records other desktop audio."}
    elif sys.platform == "darwin":
        try:
            from .mac_audio_tap import coreaudio_tap_available

            tap = bool(coreaudio_tap_available())
        except Exception as exc:  # noqa: BLE001
            out["coreaudio_tap"] = {"available": False, "error": str(exc)}
        else:
            out["coreaudio_tap"] = {"available": tap,
                                    "note": "Needs macOS 14.2+ and the Xcode command line tools."}
        out["input"] = {"available": True,
                        "note": "Record a loopback input device such as BlackHole (backend='input')."}
    return out


def capability_report(*, bridge_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """What this install can do: versions, optional extras, capture backends, FL and Patch Mine.

    `bridge_info` is the running bridge's answer to `bridge.info`/ping when the
    caller has one; without it the installed bridge script's version is used.
    """
    live = (bridge_info or {}).get("bridge_version")
    scripts = _script_pairs()
    installed_version = scripts[0].get("installed_version")
    bridge_version = live or installed_version
    report: dict[str, Any] = {
        "server_version": __version__,
        "bridge_version": bridge_version,
        "bridge_version_source": "running" if live else ("installed_script" if installed_version else None),
        "bundled_bridge_version": scripts[0].get("bundled_version"),
        "bridge_version_mismatch": bool(bridge_version) and bridge_version != __version__,
        "audio_extra": _module_status(cli.AUDIO_EXTRA_MODULES, cli.AUDIO_EXTRA_HINT),
        "polyphonic_extra": _module_status(POLYPHONIC_EXTRA_MODULES, POLYPHONIC_EXTRA_HINT),
        "capture_backends": capture_backends(),
    }
    if report["bridge_version_mismatch"]:
        report["bridge_hint"] = (
            "Run fl_project(action='setup', args={'action': 'update_bridge'}) "
            "(flat: fl_setup(action='update_bridge')), then restart "
            "FL Studio (or reload the MIDI script) so FL runs the matching bridge."
        )

    version = cli.installed_fl_version()
    report["fl_installed_version"] = _version_str(version)
    if version and version > (0, 0, 0) and version < FL_SECURITY_MIN:
        report["fl_security_notice"] = FL_SECURITY_NOTICE
    report["fl_running_instances"] = cli.fl_instance_count()

    try:
        pm = cli.patch_mine_status()
    except Exception as exc:  # noqa: BLE001
        report["patch_mine_indexed"] = False
        report["patch_mine"] = {"error": str(exc)}
    else:
        report["patch_mine_indexed"] = bool(pm.get("exists")) and not pm.get("error")
        report["patch_mine"] = pm
    return report


# ---------------------------------------------------------------------------
# Check
# ---------------------------------------------------------------------------

def setup_check() -> dict[str, Any]:
    """`flmcp doctor` as JSON: every link of the chain, issues to fix and the next steps.

    Read-only. It does not ping the bridge (a chat client that reached this
    tool can call `fl_ping` itself) but reports the last heartbeat.
    """
    issues: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}

    settings = paths.settings_dir()
    checks["user_data_dir"] = {"path": str(paths.user_data_dir()), "settings_dir": str(settings),
                               "exists": _settings_ready()}
    if not checks["user_data_dir"]["exists"]:
        issues.append(_issue(
            "user_data_dir_missing", "error", f"FL Studio's settings folder was not found: {settings}",
            fixable=False, fix="Start FL Studio once so it creates the folder, or set FLMCP_USER_DATA_DIR "
                               "/ FLMCP_BRIDGE_DIR to the folder set in FL's File settings."))

    scripts = _script_pairs()
    bridge, piano = scripts
    checks["bridge_script"] = bridge
    checks["piano_roll_script"] = piano
    can_copy = checks["user_data_dir"]["exists"] and bridge["source"] is not None
    if bridge["state"] == "missing":
        issues.append(_issue("bridge_script_missing", "error", f"Bridge script missing: {bridge['path']}",
                             fixable=can_copy, fix="fl_setup(action='install_bridge')"))
    elif bridge["state"] == "outdated":
        inst_ver = bridge["installed_version"]
        bund_ver = bridge["bundled_version"]
        if inst_ver and bund_ver and inst_ver == bund_ver:
            outdated_msg = f"Bridge script content differs from bundled {bund_ver} (SHA mismatch)"
        else:
            outdated_msg = (
                f"Bridge script is outdated ({inst_ver} installed, "
                f"{bund_ver} bundled)."
            )
        issues.append(_issue(
            "bridge_script_outdated", "error",
            outdated_msg,
            fixable=can_copy,
            fix="fl_project(action='setup', args={'action': 'update_bridge'}), then restart FL Studio"))
    if piano["state"] in ("missing", "outdated"):
        issues.append(_issue(f"piano_roll_script_{piano['state']}", "warning",
                             f"Piano-roll script {piano['state']}: {piano['path']}",
                             fixable=can_copy, fix="fl_setup(action='update_bridge')"))

    wake, outs = _wake_port()
    midi: dict[str, Any] = {"outputs": outs, "wake_port": wake}
    if sys.platform in ("win32", "darwin"):
        if sys.platform == "win32":
            midi["loopmidi_running"] = is_loopmidi_running()
        if wake is None and sys.platform == "darwin" and cli.virtual_wake_available():
            midi["virtual_source"] = cli.virtual_wake_port_name()
        elif wake is None:
            loopmidi = sys.platform == "win32" and cli.loopmidi_exe() is not None
            midi["loopmidi_installed"] = loopmidi
            issues.append(_issue(
                "midi_wake_port_missing", "error",
                "No fLMCP/loopMIDI MIDI port: the server cannot wake the bridge, so calls time out.",
                fixable=loopmidi,
                fix=("fl_setup(action='fix') creates the 'fLMCP' loopMIDI port" if loopmidi else
                     f"Install loopMIDI ({cli.LOOPMIDI_URL}) or run `flmcp install --install-loopmidi`, "
                     "then create a port named 'fLMCP'" if sys.platform == "win32" else
                     "Check MIDI Studio in Audio MIDI Setup, or enable an IAC Driver bus.")))
            if sys.platform == "win32" and midi.get("loopmidi_running") is False:
                issues.append(_issue(
                    "loopmidi_not_running", "warning",
                    "loopMIDI.exe is not running, so virtual MIDI ports (including 'fLMCP') are unavailable.",
                    fixable=loopmidi,
                    fix=("Run fl_setup(action='fix') or start loopMIDI.exe so the 'fLMCP' port comes online."
                         if loopmidi else
                         f"Install and start loopMIDI ({cli.LOOPMIDI_URL}), then create a port named 'fLMCP'.")))
    checks["midi"] = midi

    instances = cli.fl_instance_count()
    checks["fl_running_instances"] = instances
    if instances > 1:
        issues.append(_issue(
            "fl_multiple_instances", "error",
            f"{instances} FL Studio instances are running; they race for bridge commands.",
            fixable=False, fix="Close all FL Studio windows but one."))

    if sys.platform in ("win32", "darwin"):
        rows, controller_error = _controller_rows()
        port = _controller_port(wake)
        store = "reg.xml" if sys.platform == "darwin" else "registry"
        checks["controller"] = {"assignments": rows, "expected_port": port, "store": store}
        if controller_error is not None:
            checks["controller"]["error"] = controller_error
            issues.append(_issue(
                "controller_settings_unreadable", "error",
                f"Could not read FL Studio MIDI settings ({store}): {controller_error}",
                fixable=False,
                fix=f"Check read access to FL Studio's {store}, or verify 'fLMCP Bridge' in Options > MIDI settings."))
        else:
            good_any = [r for r in rows if r["script_type"] and r["enabled"]]
            good = [r for r in good_any if str(r.get("port") or "").casefold() == port.casefold()]
            if not good:
                if good_any:
                    other_ports = ", ".join(sorted({str(r.get("port") or "?") for r in good_any}))
                    msg = f"fLMCP Bridge is assigned to {other_ports}, not the expected wake port '{port}'."
                elif rows and not any(r["script_type"] for r in rows):
                    msg = "A MIDI input names fLMCP Bridge but its controller type is not a script."
                elif rows:
                    msg = "fLMCP Bridge is assigned but disabled."
                else:
                    msg = "No MIDI input has controller type 'fLMCP Bridge'."
                issues.append(_issue(
                    "controller_not_assigned", "error", msg, fixable=instances == 0,
                    fix=("fl_setup(action='fix') (FL is closed)" if instances == 0 else
                         "Close FL Studio and run fl_setup(action='fix'), or pick Controller type 'fLMCP Bridge' "
                         "for the port in Options > MIDI settings and enable it.")))
            else:
                installed_ver = cli.installed_fl_version()
                candidate_majors = [_fl_major(r.get("fl")) for r in rows]
                if installed_ver and installed_ver > (0, 0, 0):
                    candidate_majors.append(installed_ver[0])
                valid_majors = [m for m in candidate_majors if m is not None]
                newest_major = max(valid_majors) if valid_majors else None
                good_majors = {_fl_major(r.get("fl")) for r in good if _fl_major(r.get("fl")) is not None}
                if (newest_major is not None and good_majors
                        and newest_major not in good_majors
                        and any(m < newest_major for m in good_majors)):
                    older = ", ".join(sorted({str(r.get("fl") or "") for r in good if r.get("fl")}))
                    issues.append(_issue(
                        "controller_missing_in_newest_fl", "warning",
                        f"fLMCP Bridge is assigned in an older FL Studio version ({older}), "
                        f"but not in FL Studio {newest_major}.",
                        fixable=instances == 0,
                        fix=("fl_setup(action='fix') (FL is closed)" if instances == 0 else
                             "Close FL Studio and run fl_setup(action='fix'), or assign 'fLMCP Bridge' in "
                             f"FL Studio {newest_major}'s Options > MIDI settings.")))

    hb = cli._read_heartbeat(paths.bridge_dir() / "mcp_heartbeat.json")
    raw_ts = hb.get("ts")
    ts: float | None = None
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        cand = float(raw_ts)
        if math.isfinite(cand):
            ts = cand
    checks["heartbeat"] = {"found": bool(hb), "age_sec": round(time.time() - ts, 1) if ts else None,
                           "bridge_version": hb.get("bridge_version"), "fl_version": hb.get("fl_version"),
                           "stopped_cleanly": bool(hb) and (raw_ts is None or ts == 0.0)}
    hb_version = hb.get("bridge_version")
    if hb_version and hb_version != __version__ and bridge["state"] == "up_to_date":
        issues.append(_issue(
            "bridge_reload_needed", "warning",
            f"FL last ran bridge {hb_version}; the installed script is {bridge['installed_version']}.",
            fixable=False, fix="Restart FL Studio or reload the MIDI script."))
    if not hb:
        issues.append(_issue(
            "bridge_never_ran", "warning", "No heartbeat: FL has never run the bridge script.",
            fixable=False, fix="Start FL Studio with the fLMCP Bridge controller enabled."))

    checks["audio_extra"] = _module_status(cli.AUDIO_EXTRA_MODULES, cli.AUDIO_EXTRA_HINT)
    if not checks["audio_extra"]["installed"]:
        issues.append(_issue(
            "audio_extra_missing", "info",
            "Audio analysis, stems, EQ2 fitting and live capture need the [audio] extra "
            f"(missing: {', '.join(checks['audio_extra']['missing'])}).",
            fixable=False, fix=cli.AUDIO_EXTRA_HINT))

    ok = not any(i["severity"] == "error" for i in issues)
    return {"ok": ok, "server_version": __version__, "platform": sys.platform, "checks": checks,
            "issues": issues, "next_steps": _next_steps(issues, instances)}


def _next_steps(issues: list[dict[str, Any]], instances: int) -> list[str]:
    if not any(i["severity"] in ("error", "warning") for i in issues):
        return ["Everything is set up. Ask the assistant to ping FL Studio."]
    steps = []
    if any(i["fixable"] for i in issues):
        steps.append(
            "Run fl_project(action='setup', args={'action': 'fix'}) "
            "(flat: fl_setup(action='fix')) to repair: "
            + ", ".join(i["id"] for i in issues if i["fixable"]) + "."
        )
    for i in issues:
        if not i["fixable"] and i["severity"] in ("error", "warning"):
            steps.append(i["fix"])
    if instances and any(i["id"].startswith("bridge_script") for i in issues):
        steps.append("Restart FL Studio after the scripts are updated so it loads the new bridge.")
    return list(dict.fromkeys(steps))


# ---------------------------------------------------------------------------
# Install / update / fix
# ---------------------------------------------------------------------------

def _copy_plan(scripts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    action = {"missing": "create", "outdated": "update", "up_to_date": "keep", "unknown": "keep"}
    return [{"name": s["name"], "path": s["path"], "state": s["state"], "action": action[s["state"]]}
            for s in scripts]


def _assign_controller(port: str, *, dry_run: bool, fl_running: int, force: bool) -> dict[str, Any]:
    store = "reg.xml" if sys.platform == "darwin" else "registry"
    if sys.platform not in ("win32", "darwin"):
        return {"assigned": False, "skipped": "unsupported_platform", "port": port}
    if fl_running and not force:
        return {"assigned": False, "skipped": "fl_running", "port": port, "store": store,
                "hint": FL_RUNNING_HINT}
    out: dict[str, Any] = {"port": port, "store": store}
    if fl_running:
        out["warning"] = ("Written while FL Studio runs: FL rewrites its MIDI settings on exit and "
                          "will probably undo this. Prefer closing FL first.")
    if dry_run:
        return {**out, "assigned": False, "would_assign": True}
    try:
        keys = cli.enable_fl_controller(port)
    except OSError as exc:
        if isinstance(exc, cli.ControllerAssignmentError):
            out.update(keys=exc.changed, failed_keys=exc.failures)
        return {
            **out,
            "assigned": False,
            "error": str(exc),
            "hint": (f"Could not write FL Studio controller settings ({store}): {exc}. "
                     "Check permissions or assign 'fLMCP Bridge' in Options > MIDI settings."),
        }
    out.update(assigned=bool(keys), keys=keys)
    if not keys:
        out["hint"] = ("FL has not saved MIDI settings yet. Start FL once, close it, then run this "
                       "again, or assign 'fLMCP Bridge' in Options > MIDI settings.")
    return out


def setup_install_bridge(*, dry_run: bool = False, force_while_running: bool = False) -> dict[str, Any]:
    """Copy both FL scripts into FL's settings folder and assign the bridge controller.

    The scripts are copied even while FL runs (FL picks them up on restart).
    The controller assignment is skipped while FL runs, because FL rewrites
    its MIDI settings on exit; `force_while_running=True` writes it anyway.
    """
    if not _settings_ready():
        return {"ok": False, "dry_run": dry_run,
                "error": f"FL Studio's settings folder was not found: {paths.settings_dir()}",
                "hint": "Start FL Studio once so it creates the folder, or set FLMCP_BRIDGE_DIR."}
    scripts = _script_pairs()
    if scripts[0]["source"] is None:
        return {"ok": False, "dry_run": dry_run, "error": "Bundled FL bridge scripts not found",
                "hint": "Reinstall flmcp-studio; the wheel ships them as package data."}
    instances = cli.fl_instance_count()
    files = _copy_plan(scripts)
    result: dict[str, Any] = {"ok": True, "dry_run": dry_run, "files": files, "fl_running_instances": instances}
    if not dry_run:
        _require_setup_write_allowed("install_bridge", paths.bridge_dir())
        try:
            cli.install_fl_files()
        except OSError as exc:
            return {**result, "ok": False, "error": f"Copying the scripts failed: {exc}",
                    "hint": "Check write access to FL Studio's settings folder."}
        for f in files:
            f["done"] = f["action"] != "keep"

    wake, _outs = _wake_port()
    port = _controller_port(wake)
    problems = []
    if sys.platform == "win32" and not dry_run:
        try:
            result["midi_port"] = cli.ensure_loopmidi_port(port)
        except OSError as exc:
            result["midi_port"] = f"Could not prepare MIDI port {port!r}: {exc}"
            result["controller"] = {"port": port, "assigned": False, "skipped": "port_error"}
        if not _loopmidi_port_succeeded(result["midi_port"], port):
            problems.append(f"{result['midi_port']}. Check MIDI output {port!r} before retrying.")
    if "controller" not in result:
        result["controller"] = _assign_controller(port, dry_run=dry_run, fl_running=instances,
                                                  force=force_while_running)
    controller = result["controller"]
    if not dry_run and not controller["assigned"] and not controller.get("skipped"):
        problems.append(controller["hint"])
    if problems:
        result.update(ok=False, error="midi_setup_incomplete", hint=" ".join(problems))
    changed = any(f["action"] != "keep" for f in files)
    result["restart_required"] = bool(instances) and changed
    steps = list(problems)
    if dry_run:
        if result["controller"].get("skipped") == "fl_running":
            steps.append("Dry run: nothing was changed. Save and close FL Studio, then run "
                         "fl_setup(action='install_bridge', dry_run=False) to copy the scripts and assign the controller.")
        else:
            steps.append("Dry run: nothing was changed. Run fl_setup(action='install_bridge', dry_run=False) "
                         "to apply these changes.")
    elif result["controller"].get("skipped") == "fl_running":
        steps.append("Save and close FL Studio, then run fl_setup(action='install_bridge') again to assign the controller.")
    elif instances and changed:
        steps.append("Restart FL Studio so it loads the new bridge script.")
    elif not problems:
        steps.append("Start FL Studio, then ask the assistant to ping it.")
    result["next_steps"] = steps
    return result


def setup_update_bridge(*, dry_run: bool = False) -> dict[str, Any]:
    """Bring both installed FL scripts in line with this server's bundled copies.

    Touches only the two script files, never the controller assignment.
    """
    scripts = _script_pairs()
    bridge = scripts[0]
    before = {"installed_version": bridge["installed_version"], "bundled_version": bridge["bundled_version"]}
    if bridge["source"] is None:
        return {"ok": False, "dry_run": dry_run, "error": "Bundled FL bridge scripts not found",
                "hint": "Reinstall flmcp-studio; the wheel ships them as package data."}
    if not _settings_ready():
        return {"ok": False, "dry_run": dry_run,
                "error": f"FL Studio's settings folder was not found: {paths.settings_dir()}",
                "hint": "Start FL Studio once so it creates the folder, or set FLMCP_BRIDGE_DIR."}
    files = _copy_plan(scripts)
    needed = any(f["action"] != "keep" for f in files)
    result: dict[str, Any] = {"ok": True, "dry_run": dry_run, "up_to_date": not needed,
                              "updated": False, "files": files, "before": before,
                              "server_version": __version__}
    if not needed:
        result["next_steps"] = ["The installed scripts already match this server."]
        return result
    if dry_run:
        result["next_steps"] = ["Run fl_setup(action='update_bridge', dry_run=False) to copy the scripts."]
        return result
    _require_setup_write_allowed("update_bridge", paths.bridge_dir())
    try:
        cli.install_fl_files()
    except OSError as exc:
        return {**result, "ok": False, "error": f"Copying the scripts failed: {exc}",
                "hint": "Check write access to FL Studio's settings folder."}
    for f in files:
        f["done"] = f["action"] != "keep"
    result["updated"] = True
    result["after"] = {"installed_version": cli.script_version(Path(bridge["path"]))}
    instances = cli.fl_instance_count()
    result["restart_required"] = bool(instances)
    steps = ["Restart FL Studio (or reload the MIDI script) so it runs the new bridge."
             if instances else "Start FL Studio; it loads the new bridge."]
    if bridge["state"] == "missing":
        steps.append("The bridge was not installed before: run fl_setup(action='fix') or "
                     "fl_setup(action='install_bridge') to assign the controller.")
    result["next_steps"] = steps
    return result


_SCRIPT_ISSUES = {"bridge_script_missing", "bridge_script_outdated", "piano_roll_script_missing",
                  "piano_roll_script_outdated"}
_MIDI_ISSUES = {"midi_wake_port_missing", "loopmidi_not_running"}
_CONTROLLER_ISSUES = {"controller_not_assigned", "controller_missing_in_newest_fl"}


def setup_fix(*, dry_run: bool = False, index_factory_patches: bool = False) -> dict[str, Any]:
    """Run `setup_check`, repair what can be repaired automatically, then check again.

    Repairs: missing or stale FL scripts, the loopMIDI wake port (Windows, when
    loopMIDI is installed) and the controller assignment (only while FL is
    closed). When `index_factory_patches=True` (and not `dry_run`), also
    bootstraps the Patch Mine index with FL Studio's factory presets via
    `factory_patches.bootstrap_factory_patch_mine()` when available.
    With `dry_run` it lists the actions without doing them.
    """
    before = setup_check()
    fixable = {i["id"] for i in before["issues"] if i["fixable"]}
    actions: list[dict[str, Any]] = []

    needs_write = bool(fixable & (_SCRIPT_ISSUES | _MIDI_ISSUES | _CONTROLLER_ISSUES)) or index_factory_patches
    if not dry_run and needs_write:
        _require_setup_write_allowed("setup_fix", paths.bridge_dir())

    if fixable & _SCRIPT_ISSUES:
        if dry_run:
            actions.append({"action": "copy_scripts", "done": False, "would_do": True})
        else:
            try:
                cli.install_fl_files()
                actions.append({"action": "copy_scripts", "done": True})
            except OSError as exc:
                actions.append({"action": "copy_scripts", "done": False, "error": str(exc)})

    if fixable & _MIDI_ISSUES:
        if dry_run:
            actions.append({"action": "create_loopmidi_port", "done": False, "would_do": True})
        else:
            port = _controller_port(None)
            try:
                status = cli.ensure_loopmidi_port(port)
            except OSError as exc:
                actions.append({"action": "create_loopmidi_port", "done": False, "port": port,
                                "error": str(exc)})
            else:
                actions.append({"action": "create_loopmidi_port", "done": _loopmidi_port_succeeded(status, port),
                                "port": port, "status": status})

    if fixable & _CONTROLLER_ISSUES:
        wake, _outs = _wake_port()
        port = _controller_port(wake)
        assignment = _assign_controller(port, dry_run=dry_run, fl_running=cli.fl_instance_count(),
                                        force=False)
        actions.append({"action": "assign_controller", "done": bool(assignment.get("assigned")),
                        **({"would_do": True} if dry_run and assignment.get("would_assign") else {}),
                        **assignment})

    if index_factory_patches:
        if dry_run:
            try:
                from . import factory_patches
            except ImportError:
                factory_patches = None
            if callable(getattr(factory_patches, "bootstrap_factory_patch_mine", None)):
                actions.append({"action": "index_factory_patches", "done": False, "would_do": True})
            else:
                actions.append({"action": "index_factory_patches", "done": False,
                                "skipped": "module_unavailable"})
        else:
            actions.append(_bootstrap_factory_patches())

    after = before if dry_run else setup_check()
    remaining = [i for i in after["issues"] if i["severity"] in ("error", "warning")]
    if dry_run:
        planned = [a["action"] for a in actions if a.get("would_do")]
        if planned:
            next_steps = [
                "Dry run: nothing was changed. Run fl_setup(action='fix', dry_run=False) to run: "
                + ", ".join(planned) + "."
            ]
            for i in remaining:
                if not i["fixable"]:
                    next_steps.append(i["fix"])
            next_steps = list(dict.fromkeys(next_steps))
        elif before["ok"]:
            next_steps = ["Dry run: nothing to fix."]
        else:
            next_steps = list(dict.fromkeys([
                "Dry run: nothing could be planned automatically.",
                *before["next_steps"],
            ]))
    else:
        next_steps = after["next_steps"]
    actions_failed = any(a.get("error") or a.get("ok") is False for a in actions)
    ok = bool(after["ok"]) and not actions_failed
    return {"ok": ok, "dry_run": dry_run, "actions": actions,
            "fixed": sorted(fixable - {i["id"] for i in after["issues"]}) if not dry_run else [],
            "remaining_issues": remaining, "next_steps": next_steps,
            "before": before, "after": after}


# ---------------------------------------------------------------------------
# Live end-to-end self-test
# ---------------------------------------------------------------------------

def _step(
    name: str,
    status: str,
    summary: str,
    *,
    details: dict[str, Any] | None = None,
    hint: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": name,
        "status": status,
        "summary": summary,
        "details": details or {},
    }
    if hint:
        out["hint"] = hint
    return out


def _classify_audio_loopback_error(exc: Exception) -> tuple[str, str]:
    """Return `(classification, hint)` for a live audio loopback capture exception."""
    msg = str(exc) or type(exc).__name__
    low = msg.casefold()
    perm_markers = (
        "permission",
        "screen recording",
        "screen & system audio",
        "system audio recording",
        "privacy_audiocapture",
        "not authorized",
        "access denied",
        "tcc",
    )
    if isinstance(exc, PermissionError) or any(m in low for m in perm_markers):
        if sys.platform == "darwin":
            return (
                "permission_needed",
                "Grant Screen & System Audio Recording permission in System Settings -> Privacy & Security -> "
                "Screen & System Audio Recording (or route FL output through BlackHole with backend='input').",
            )
        return (
            "permission_needed",
            "Grant audio capture permission to your terminal/MCP host and ensure no security policy blocks "
            "WASAPI loopback capture.",
        )
    if sys.platform == "win32" and any(k in low for k in ("wasapi", "asio", "loopback")):
        return (
            "capture_error",
            "Switch FL Studio's Options -> Audio Settings -> Device to 'FL Studio ASIO' (or Primary Sound Driver) "
            "instead of an exclusive ASIO driver, and ensure only one FL Studio instance is running.",
        )
    if sys.platform == "darwin" and any(k in low for k in ("coreaudio", "tap")):
        return (
            "capture_error",
            "Check macOS System Settings -> Privacy & Security -> Screen & System Audio Recording and "
            "Xcode Command Line Tools (`xcode-select --install`), or route FL output to BlackHole.",
        )
    if sys.platform == "win32":
        return (
            "capture_error",
            "Ensure FL Studio is playing through a shared driver ('FL Studio ASIO' in Options -> Audio Settings -> Device) "
            "and re-run with test_audio_loopback=True / --audio.",
        )
    if sys.platform == "darwin":
        return (
            "capture_error",
            "Ensure FL Studio is playing and macOS System Settings -> Privacy & Security -> "
            "Screen & System Audio Recording is granted (or use BlackHole), then re-run.",
        )
    return (
        "capture_error",
        "Check audio capture backend and driver configuration, then re-run the loopback check.",
    )


def _audio_loopback_step(
    *,
    test_audio_loopback: bool,
    instances: int,
    bridge_live: bool,
    backends: dict[str, Any],
) -> dict[str, Any]:
    """Step 7 (`audio_loopback`): non-destructive passive FL audio loopback & ASIO diagnostic."""
    if not test_audio_loopback:
        return _step(
            "audio_loopback",
            "skipped",
            "Skipped (pass test_audio_loopback=True / --audio to verify live FL audio loopback)",
            details={"classification": "skipped", "tested": False},
        )

    required_audio = ("numpy", "soundfile")
    try:
        found_audio = cli.audio_extra_status(required_audio)
    except Exception:  # noqa: BLE001
        found_audio = {m: False for m in required_audio}
    missing_audio = [m for m in required_audio if not (isinstance(found_audio, dict) and found_audio.get(m))]
    if missing_audio:
        return _step(
            "audio_loopback",
            "warn",
            f"Skipped live audio loopback check: [audio] extra missing ({', '.join(missing_audio)})",
            details={
                "classification": "missing_audio_extra",
                "tested": False,
                "missing": missing_audio,
                "install_command": cli.AUDIO_EXTRA_HINT,
            },
            hint=(
                f"Install the [audio] extra ({cli.AUDIO_EXTRA_HINT}) or use the flmcp-audio.mcpb bundle, "
                "then re-run with test_audio_loopback=True / --audio."
            ),
        )

    fl_running = instances > 0
    if sys.platform in ("win32", "darwin") and not fl_running:
        return _step(
            "audio_loopback",
            "warn",
            "FL Studio is not running — skipped live audio loopback check",
            details={
                "classification": "fl_not_running",
                "tested": False,
                "fl_running": False,
                "bridge_live": bridge_live,
            },
            hint=(
                "Open FL Studio and press Play, then re-run with test_audio_loopback=True / --audio "
                "for a quick capture check."
            ),
        )
    # CoreAudio Process Tap on macOS isolates OsxFL directly without needing the MIDI bridge,
    # so allow Step 7 to run whenever FL is running on darwin even when virtual CoreMIDI ping warned.
    if sys.platform != "darwin" and not bridge_live:
        classification = "bridge_offline" if fl_running else "fl_not_running"
        summary = (
            "Live FL Studio bridge ping failed — skipped audio loopback check"
            if fl_running
            else "FL Studio is not running — skipped live audio loopback check"
        )
        hint = (
            "Ensure 'fLMCP Bridge' is enabled in FL Studio's Options -> MIDI Settings (and no modal "
            "dialog is blocking FL), then re-run with test_audio_loopback=True / --audio."
            if fl_running
            else "Open FL Studio and press Play, then re-run with test_audio_loopback=True / --audio "
                 "for a quick capture check."
        )
        return _step(
            "audio_loopback",
            "warn",
            summary,
            details={
                "classification": classification,
                "tested": False,
                "fl_running": fl_running,
                "bridge_live": bridge_live,
            },
            hint=hint,
        )

    backends_dict = backends if isinstance(backends, dict) else {}
    if sys.platform == "win32":
        wp = backends_dict.get("wasapi_process")
        has_backend = isinstance(wp, dict) and bool(wp.get("available"))
        no_backend_hint = (
            "FL-only WASAPI process loopback requires Windows 10 2004+ (build 19041+)."
        )
    elif sys.platform == "darwin":
        tap = backends_dict.get("coreaudio_tap")
        has_backend = isinstance(tap, dict) and bool(tap.get("available"))
        no_backend_hint = (
            "FL-only live audio capture requires macOS 14.2+ CoreAudio Process Tap "
            "(`xcode-select --install`), or route FL Studio output through BlackHole (backend='input')."
        )
    else:
        has_backend = False
        no_backend_hint = (
            "FL-only live audio loopback requires Windows 10 2004+ (WASAPI process loopback) "
            "or macOS 14.2+ (CoreAudio Process Tap or BlackHole)."
        )

    if not has_backend:
        return _step(
            "audio_loopback",
            "warn",
            f"No FL-only live audio loopback/tap backend available on {sys.platform}",
            details={
                "classification": "no_backend",
                "tested": False,
                "platform": sys.platform,
                "backends": backends_dict,
            },
            hint=no_backend_hint,
        )

    cap: Any = None
    try:
        from . import live_audio

        cap = live_audio.capture_live(0.6, strict_fl_only=True)
    except Exception as exc:  # noqa: BLE001
        classification, hint = _classify_audio_loopback_error(exc)
        err_text = str(exc) or type(exc).__name__
        return _step(
            "audio_loopback",
            "warn",
            f"Live audio loopback capture failed ({classification}): {err_text}",
            details={
                "classification": classification,
                "tested": True,
                "platform": sys.platform,
                "error": err_text,
            },
            hint=hint,
        )
    finally:
        if isinstance(cap, dict) and cap.get("temporary") and cap.get("path"):
            try:
                Path(str(cap["path"])).unlink(missing_ok=True)
            except OSError:
                pass

    if not isinstance(cap, dict):
        return _step(
            "audio_loopback",
            "warn",
            "Live audio loopback capture returned an unexpected response",
            details={"classification": "capture_error", "tested": True, "platform": sys.platform},
            hint="Ensure FL Studio is playing through a supported shared audio driver and re-run.",
        )

    prov = cap.get("capture_provenance") if isinstance(cap.get("capture_provenance"), dict) else {}
    sig = prov.get("signal_quality") if isinstance(prov.get("signal_quality"), dict) else {}

    raw_peak = sig.get("peak_db") if sig.get("peak_db") is not None else cap.get("peak_db")
    peak_db: float | None = None
    if isinstance(raw_peak, (int, float)) and not isinstance(raw_peak, bool) and math.isfinite(float(raw_peak)):
        peak_db = round(float(raw_peak), 2)

    raw_rms = sig.get("rms_db") if sig.get("rms_db") is not None else cap.get("rms_db")
    rms_db: float | None = None
    if isinstance(raw_rms, (int, float)) and not isinstance(raw_rms, bool) and math.isfinite(float(raw_rms)):
        rms_db = round(float(raw_rms), 2)

    backend_name = str(prov.get("backend") or cap.get("backend") or "unknown")
    if "isolated_to_fl" in prov:
        source_isolated = bool(prov["isolated_to_fl"])
    elif "source_isolated" in cap:
        source_isolated = bool(cap["source_isolated"])
    elif "isolated" in cap:
        source_isolated = bool(cap["isolated"])
    else:
        source_isolated = False

    base_details: dict[str, Any] = {
        "tested": True,
        "backend": backend_name,
        "peak_db": peak_db,
        "rms_db": rms_db,
        "source_isolated": source_isolated,
    }

    if peak_db is not None and peak_db > -60.0:
        return _step(
            "audio_loopback",
            "pass",
            f"Captured live FL audio via {backend_name} (peak {peak_db:.1f} dBFS, isolated={source_isolated})",
            details={"classification": "audible", **base_details},
        )

    peak_txt = f"peak {peak_db:.1f} dBFS" if peak_db is not None else "digital silence"
    if sys.platform == "win32":
        return _step(
            "audio_loopback",
            "warn",
            f"Captured silence via {backend_name} ({peak_txt}) — FL may be stopped or using exclusive ASIO",
            details={"classification": "silent_possible_asio", **base_details},
            hint=(
                "1) Ensure FL Studio is playing audio (or unmuted). "
                "2) If using an exclusive ASIO driver (Focusrite / UAD / ASIO4ALL), switch FL's "
                "Options -> Audio Settings -> Device to 'FL Studio ASIO' so WASAPI process loopback can hear FL."
            ),
        )
    if sys.platform == "darwin":
        return _step(
            "audio_loopback",
            "warn",
            f"Captured silence via {backend_name} ({peak_txt}) — check playback or macOS recording permission",
            details={"classification": "silent_or_permission", **base_details},
            hint=(
                "1) Ensure FL Studio is playing audio (or unmuted). "
                "2) Check macOS System Settings -> Privacy & Security -> Screen & System Audio Recording "
                "(or route FL output through BlackHole with backend='input')."
            ),
        )
    return _step(
        "audio_loopback",
        "warn",
        f"Captured silence via {backend_name} ({peak_txt})",
        details={"classification": "silent", **base_details},
        hint="Ensure FL Studio is playing audio and routed to a supported loopback backend.",
    )


def setup_self_test(
    *,
    test_piano_roll: bool = False,
    test_audio_loopback: bool = False,
    timeout_sec: float = 5.0,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Non-destructive end-to-end live verification of the fLMCP <-> FL Studio chain.

    Checks:
      1. `bridge_files`: FL scripts installed and version matches `__version__`.
      2. `midi_wake`: wake MIDI port present (`loopmidi_running` on Windows / CoreMIDI on macOS).
      3. `bridge_ping`: live `meta.ping` round-trip latency (ms), FL/API version, and version match.
      4. `capture_backend`: FL-only loopback/tap availability (`wasapi_process` / `coreaudio_tap`).
      5. `patch_mine`: Patch Mine index existence and indexed preset count.
      6. `piano_roll_diagnostics`: structured Piano Roll trigger diagnostics (and when
         `test_piano_roll=True` and the bridge is live, runs a read-only `export_only` check
         without modifying any notes).
      7. `audio_loopback`: optional passive FL audio loopback check (`test_audio_loopback=True`
         / `flmcp doctor --self-test --audio`) that diagnoses exclusive ASIO silence on Windows
         and Screen & System Audio Recording permission on macOS without touching FL transport.

    Never raises when FL Studio is closed — returns structured step statuses
    (`pass` / `warn` / `fail` / `skipped`) and actionable `next_steps`.
    """
    eff_timeout = timeout_sec if timeout is None else timeout
    if (isinstance(eff_timeout, bool) or not isinstance(eff_timeout, (int, float))
            or not math.isfinite(eff_timeout) or eff_timeout <= 0):
        raise ValueError("timeout_sec must be a positive finite number of seconds")
    timeout = min(max(0.2, float(eff_timeout)), 60.0)
    steps: list[dict[str, Any]] = []

    # 1. bridge_files
    try:
        settings_dir = paths.settings_dir()
        settings_ok = _settings_ready()
        scripts = _script_pairs()
    except OSError as exc:
        steps.append(_step(
            "bridge_files", "fail",
            f"Could not inspect FL Studio bridge scripts: {exc}",
            details={"server_version": __version__, "error": str(exc)},
            hint="Check filesystem permissions or FLMCP_USER_DATA_DIR / FLMCP_BRIDGE_DIR.",
        ))
    else:
        bridge, piano = scripts
        installed_ver = bridge.get("installed_version")
        version_matches = bool(installed_ver) and installed_ver == __version__
        bf_details = {
            "settings_dir": str(settings_dir),
            "settings_ready": settings_ok,
            "server_version": __version__,
            "bridge": bridge,
            "piano_roll": piano,
            "version_matches": version_matches,
        }
        if not settings_ok:
            steps.append(_step(
                "bridge_files", "fail",
                f"FL Studio settings folder not found: {settings_dir}",
                details=bf_details,
                hint="Start FL Studio once so it creates the settings folder, or set FLMCP_USER_DATA_DIR / FLMCP_BRIDGE_DIR.",
            ))
        elif bridge["state"] == "missing":
            steps.append(_step(
                "bridge_files", "fail",
                f"Bridge script missing at {bridge['path']}",
                details=bf_details,
                hint="Run `flmcp install` or fl_setup(action='fix') to install the FL Studio bridge scripts.",
            ))
        elif bridge["state"] == "outdated" or (installed_ver is not None and not version_matches):
            steps.append(_step(
                "bridge_files", "fail",
                f"Bridge script version mismatch ({installed_ver} installed vs {__version__} server)",
                details=bf_details,
                hint="Run `flmcp install` or fl_setup(action='update_bridge'), then restart FL Studio.",
            ))
        elif piano["state"] in ("missing", "outdated"):
            steps.append(_step(
                "bridge_files", "warn",
                f"Bridge script {installed_ver or __version__} is up to date, but Piano Roll script is {piano['state']}",
                details=bf_details,
                hint="Run `flmcp doctor --fix` or fl_setup(action='update_bridge') to update ComposeWithLLM.pyscript.",
            ))
        else:
            steps.append(_step(
                "bridge_files", "pass",
                f"Bridge ({installed_ver or __version__}) and Piano Roll scripts installed and up to date",
                details=bf_details,
            ))

    # 2. midi_wake
    wake, outs = _wake_port()
    lm_running = is_loopmidi_running() if sys.platform == "win32" else None
    lm_installed = (cli.loopmidi_exe() is not None) if sys.platform == "win32" else None
    mac_virtual_port: str | None = None
    mw_details: dict[str, Any] = {
        "platform": sys.platform,
        "wake_port": wake,
        "outputs": outs,
        "loopmidi_running": lm_running,
        "loopmidi_installed": lm_installed,
        "virtual_source": None,
    }
    if sys.platform == "win32":
        if wake:
            steps.append(_step(
                "midi_wake", "pass",
                f"Wake MIDI port '{wake}' is available",
                details=mw_details,
            ))
        else:
            if lm_running is False:
                summary = "No fLMCP/loopMIDI wake port found and loopMIDI.exe is not running"
                hint = ("Run `flmcp doctor --fix` or start loopMIDI.exe so the 'fLMCP' port comes online."
                        if lm_installed else
                        f"Install loopMIDI ({cli.LOOPMIDI_URL}) or run `flmcp install --install-loopmidi`, "
                        "start it, and create a port named 'fLMCP'.")
            else:
                summary = "No fLMCP/loopMIDI wake port found"
                hint = ("Run `flmcp doctor --fix` to create the 'fLMCP' port in loopMIDI."
                        if lm_installed else
                        f"Install loopMIDI ({cli.LOOPMIDI_URL}) and create a port named 'fLMCP'.")
            steps.append(_step("midi_wake", "fail", summary, details=mw_details, hint=hint))
    elif sys.platform == "darwin":
        if wake:
            steps.append(_step("midi_wake", "pass", f"Wake MIDI port '{wake}' is available", details=mw_details))
        elif cli.virtual_wake_available():
            mac_virtual_port = cli.virtual_wake_port_name()
            mw_details["virtual_source"] = mac_virtual_port
            steps.append(_step(
                "midi_wake", "pass",
                f"CoreMIDI virtual wake source '{mac_virtual_port}' is available",
                details=mw_details,
            ))
        else:
            steps.append(_step(
                "midi_wake", "fail",
                "No wake MIDI port and CoreMIDI virtual source is unavailable",
                details=mw_details,
                hint="Check MIDI Studio in Audio MIDI Setup, or enable an IAC Driver bus.",
            ))
    else:
        if wake:
            steps.append(_step("midi_wake", "pass", f"Wake MIDI port '{wake}' is available", details=mw_details))
        else:
            steps.append(_step(
                "midi_wake", "skipped",
                f"MIDI wake port check is not applicable on {sys.platform}",
                details=mw_details,
            ))

    # 3. bridge_ping
    instances = cli.fl_instance_count()
    hb = cli._read_heartbeat(paths.bridge_dir() / "mcp_heartbeat.json")
    bridge_live = False
    ping_details: dict[str, Any] = {
        "online": False,
        "fl_running": instances > 0,
        "fl_running_instances": instances,
        "latency_ms": None,
        "fl_version": None,
        "api_version": None,
        "bridge_version": None,
        "server_version": __version__,
        "version_matches": False,
    }
    if sys.platform in ("win32", "darwin") and instances == 0:
        steps.append(_step(
            "bridge_ping", "fail",
            "FL Studio is not running — cannot ping live bridge",
            details=ping_details,
            hint="Start FL Studio with the fLMCP Bridge controller enabled, then re-run the self-test.",
        ))
    elif sys.platform == "darwin" and mac_virtual_port is not None:
        raw_ts = hb.get("ts")
        ts_val = float(raw_ts) if (isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool)
                                   and math.isfinite(float(raw_ts))) else None
        age = time.time() - ts_val if ts_val else None
        wakes = hb.get("midi_wakes")
        hb_ver = hb.get("bridge_version")
        hb_fl = hb.get("fl_version")
        hb_api = hb.get("api_version")
        ping_details.update({
            "virtual_source": mac_virtual_port,
            "fl_version": hb_fl,
            "api_version": hb_api,
            "bridge_version": hb_ver,
            "version_matches": bool(hb_ver) and hb_ver == __version__,
            "heartbeat_age_sec": round(age, 1) if age is not None else None,
        })
        fresh = (hb.get("protocol") == cli.PROTOCOL and type(wakes) is int and wakes > 0
                 and age is not None and -cli.HEARTBEAT_MAX_AGE <= age <= cli.HEARTBEAT_MAX_AGE)
        if fresh:
            bridge_live = True
            ping_details["online"] = True
            if hb_ver and hb_ver != __version__:
                steps.append(_step(
                    "bridge_ping", "warn",
                    f"Virtual CoreMIDI heartbeat active, but bridge is {hb_ver} vs server {__version__}",
                    details=ping_details,
                    hint="Run `flmcp install` and restart FL Studio (or reload the MIDI script).",
                ))
            else:
                steps.append(_step(
                    "bridge_ping", "pass",
                    f"Virtual CoreMIDI bridge {hb_ver or __version__} heartbeat verified (FL {hb_fl}, API {hb_api})",
                    details=ping_details,
                ))
        else:
            steps.append(_step(
                "bridge_ping", "warn",
                "Virtual CoreMIDI delivery is unverified (no fresh MIDI-wake heartbeat)",
                details=ping_details,
                hint="Run fl_ping from your AI app while FL Studio is open to verify virtual CoreMIDI delivery.",
            ))
    else:
        from . import bridge_client

        try:
            with closing(bridge_client.BridgeClient(timeout=timeout)) as client:
                t0 = time.perf_counter()
                info = client.ping()
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        except Exception as exc:  # noqa: BLE001
            ping_details["error"] = str(exc)
            steps.append(_step(
                "bridge_ping", "fail",
                f"Bridge ping failed: {exc}",
                details=ping_details,
                hint="Ensure 'fLMCP Bridge' is enabled in FL Studio's Options > MIDI Settings and no modal dialog is blocking FL.",
            ))
        else:
            info = info if isinstance(info, dict) else {}
            fl_ver = info.get("fl_version") or hb.get("fl_version")
            api_ver = info.get("api_version") if info.get("api_version") is not None else hb.get("api_version")
            b_ver = info.get("bridge_version") or hb.get("bridge_version")
            v_match = bool(b_ver) and b_ver == __version__
            bridge_live = True
            ping_details.update({
                "online": True,
                "latency_ms": latency_ms,
                "fl_version": fl_ver,
                "api_version": api_ver,
                "bridge_version": b_ver,
                "version_matches": v_match,
            })
            if b_ver and not v_match:
                steps.append(_step(
                    "bridge_ping", "warn",
                    f"Bridge {b_ver} answered in {latency_ms:.1f} ms (FL {fl_ver}, API {api_ver}), "
                    f"but server is {__version__}",
                    details=ping_details,
                    hint="Run `flmcp install` (or fl_setup(action='update_bridge')) and restart FL Studio.",
                ))
            elif instances > 1:
                steps.append(_step(
                    "bridge_ping", "warn",
                    f"Bridge {b_ver or __version__} answered in {latency_ms:.1f} ms (FL {fl_ver}, API {api_ver}), "
                    f"but {instances} FL instances are running",
                    details=ping_details,
                    hint="Close extra FL Studio windows so only one instance shares the bridge.",
                ))
            else:
                steps.append(_step(
                    "bridge_ping", "pass",
                    f"Bridge {b_ver or __version__} answered in {latency_ms:.1f} ms (FL {fl_ver}, API {api_ver})",
                    details=ping_details,
                ))

    # 4. capture_backend
    try:
        backends = capture_backends()
    except Exception as exc:  # noqa: BLE001
        backends = {"platform": sys.platform, "error": str(exc)}
    if sys.platform == "win32":
        wp = backends.get("wasapi_process") if isinstance(backends, dict) else None
        if isinstance(wp, dict) and wp.get("available"):
            steps.append(_step(
                "capture_backend", "pass",
                f"FL-only WASAPI process loopback available (Windows build {wp.get('windows_build')})",
                details=backends,
            ))
        else:
            build = wp.get("windows_build") if isinstance(wp, dict) else None
            min_build = wp.get("min_build", 19041) if isinstance(wp, dict) else 19041
            steps.append(_step(
                "capture_backend", "warn",
                f"FL-only WASAPI process loopback unavailable (build {build}); endpoint loopback fallback only",
                details=backends,
                hint=f"Requires Windows 10 2004+ (build {min_build}+) for FL-only audio capture.",
            ))
    elif sys.platform == "darwin":
        tap = backends.get("coreaudio_tap") if isinstance(backends, dict) else None
        if isinstance(tap, dict) and tap.get("available"):
            steps.append(_step(
                "capture_backend", "pass",
                "CoreAudio Process Tap available for FL-only audio capture",
                details=backends,
            ))
        else:
            steps.append(_step(
                "capture_backend", "warn",
                "CoreAudio Process Tap unavailable; loopback input device (e.g. BlackHole) fallback only",
                details=backends,
                hint="Requires macOS 14.2+ and Xcode Command Line Tools (`xcode-select --install`), or BlackHole.",
            ))
    else:
        steps.append(_step(
            "capture_backend", "skipped",
            f"FL-only audio capture backend is not supported on {sys.platform}",
            details=backends,
        ))

    # 5. patch_mine
    try:
        pm = cli.patch_mine_status()
    except Exception as exc:  # noqa: BLE001
        steps.append(_step(
            "patch_mine", "warn",
            f"Patch Mine status check failed: {exc}",
            details={"error": str(exc)},
            hint="Rebuild the index with `flmcp install --index-patches` or fl_plugins(action='patch_mine_index').",
        ))
    else:
        if pm.get("error"):
            steps.append(_step(
                "patch_mine", "warn",
                f"Patch Mine index at {pm.get('path')} could not be read: {pm['error']}",
                details=pm,
                hint="Rebuild the index with `flmcp install --index-patches` or fl_plugins(action='patch_mine_index').",
            ))
        elif pm.get("exists") and isinstance(pm.get("patches"), int) and pm["patches"] > 0:
            steps.append(_step(
                "patch_mine", "pass",
                f"Patch Mine index ready with {pm['patches']} preset(s)",
                details=pm,
            ))
        else:
            summary = ("Patch Mine index exists with 0 presets"
                       if pm.get("exists") else "Patch Mine index not built yet")
            steps.append(_step(
                "patch_mine", "warn",
                summary,
                details=pm,
                hint="Index FL Studio's factory presets with `flmcp install --index-patches`, "
                     "fl_setup(action='fix', index_factory_patches=True), or fl_plugins(action='patch_mine_index').",
            ))

    # 6. piano_roll_diagnostics (+ optional read-only trigger test)
    from . import fl_windows

    try:
        pr_diag = fl_windows.piano_roll_trigger_diagnostics()
    except Exception as exc:  # noqa: BLE001
        pr_diag = {"platform": sys.platform, "fl_window_found": False, "piano_roll_visible": False,
                   "open_dialogs": [], "can_trigger": False, "error": f"{type(exc).__name__}: {exc}"}

    pr_details: dict[str, Any] = {"diagnostics": pr_diag, "live_trigger_tested": False}
    if sys.platform not in ("win32", "darwin"):
        steps.append(_step(
            "piano_roll_diagnostics", "skipped",
            f"Automatic Piano Roll trigger diagnostics unavailable on {sys.platform}",
            details=pr_details,
        ))
    elif not bridge_live and not pr_diag.get("fl_window_found"):
        steps.append(_step(
            "piano_roll_diagnostics", "skipped",
            "FL Studio window not found (skipped Piano Roll trigger diagnostics)",
            details=pr_details,
            hint="Open FL Studio and a Piano Roll window to verify automated Piano Roll triggering.",
        ))
    elif test_piano_roll and bridge_live:
        dialogs = pr_diag.get("open_dialogs") or []
        if dialogs:
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                f"Skipped live Piano Roll trigger check: modal dialog(s) open ({', '.join(dialogs)})",
                details=pr_details,
                hint="Close open modal dialogs in FL Studio, then re-run the Piano Roll check.",
            ))
        elif sys.platform == "darwin" and not pr_diag.get("accessibility_trusted"):
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                "macOS Accessibility permission not granted — skipped live Piano Roll trigger check",
                details=pr_details,
                hint=pr_diag.get("hint") or f"Allow Accessibility in System Settings ({fl_windows.MAC_ACCESSIBILITY_SETTINGS_URL}).",
            ))
        elif sys.platform == "darwin" and not pr_diag.get("fl_frontmost"):
            front = pr_diag.get("frontmost_app") or "another app"
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                f"FL Studio is not frontmost ({front}) — skipped live Piano Roll trigger check",
                details=pr_details,
                hint="Bring FL Studio to the front and open a Piano Roll, then re-run with test_piano_roll=True.",
            ))
        elif not pr_diag.get("piano_roll_visible"):
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                "Piano Roll window is not open — skipped live read-only trigger check",
                details=pr_details,
                hint="Open a Piano Roll window in FL Studio (F7), then re-run with test_piano_roll=True.",
            ))
        else:
            from . import file_bridge

            pr_details["live_trigger_tested"] = True
            try:
                pr_res = file_bridge.stage_and_run(
                    [{"action": "export_only"}],
                    wait_sec=min(timeout, 5.0),
                    clear_on_trigger_failure=True,
                    allow_hotkey_fallback=False,
                )
            except Exception as exc:  # noqa: BLE001
                try:
                    file_bridge.clear_request_queue()
                except Exception:  # noqa: BLE001
                    log.debug("Could not clear Piano Roll request queue after self_test error", exc_info=True)
                pr_details["live_trigger_result"] = {"ok": False, "error": str(exc)}
                steps.append(_step(
                    "piano_roll_diagnostics", "fail",
                    f"Live Piano Roll read-only trigger raised an error: {exc}",
                    details=pr_details,
                    hint="Ensure ComposeWithLLM.pyscript is installed and no modal dialog blocks FL Studio.",
                ))
            else:
                state = pr_res.get("state") if isinstance(pr_res, dict) else None
                note_count = state.get("noteCount") if isinstance(state, dict) else None
                pr_details["live_trigger_result"] = {
                    "ok": bool(pr_res.get("ok")),
                    "trigger": pr_res.get("trigger"),
                    "note_count": note_count,
                    **({"error": pr_res["error"]} if pr_res.get("error") else {}),
                    **({"note": pr_res["note"]} if pr_res.get("note") else {}),
                }
                if pr_res.get("ok"):
                    count_txt = f" ({note_count} note(s) read)" if note_count is not None else ""
                    steps.append(_step(
                        "piano_roll_diagnostics", "pass",
                        f"Live Piano Roll read-only trigger succeeded via {pr_res.get('trigger')}{count_txt}",
                        details=pr_details,
                    ))
                else:
                    reason = pr_res.get("error") or pr_res.get("note") or "no state received"
                    steps.append(_step(
                        "piano_roll_diagnostics", "fail",
                        f"Live Piano Roll read-only trigger failed: {reason}",
                        details=pr_details,
                        hint=pr_res.get("note") or pr_res.get("hint")
                             or "Check that ComposeWithLLM.pyscript is installed and the Piano Roll is open.",
                    ))
    else:
        dialogs = pr_diag.get("open_dialogs") or []
        if pr_diag.get("error"):
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                f"Piano Roll diagnostics error: {pr_diag['error']}",
                details=pr_details,
            ))
        elif dialogs:
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                f"FL Studio has open modal dialog(s): {', '.join(dialogs)}",
                details=pr_details,
                hint="Dismiss open modal dialogs in FL Studio before running automated tools.",
            ))
        elif sys.platform == "darwin" and not pr_diag.get("accessibility_trusted"):
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                "macOS Accessibility permission not granted for hands-free Piano Roll triggering",
                details=pr_details,
                hint=pr_diag.get("hint") or f"Allow Accessibility in System Settings ({fl_windows.MAC_ACCESSIBILITY_SETTINGS_URL}).",
            ))
        elif sys.platform == "darwin" and pr_diag.get("screen_locked"):
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                "macOS display session is locked — cannot focus FL Studio for Piano Roll shortcuts",
                details=pr_details,
                hint=pr_diag.get("hint") or "Unlock macOS and bring FL Studio to the front for Piano Roll shortcuts.",
            ))
        elif pr_diag.get("can_trigger"):
            if sys.platform == "win32":
                cap_h = pr_diag.get("caption_height")
                dpi = pr_diag.get("dpi")
                dpi_txt = f", DPI {dpi}" if dpi else ""
                summary = f"Piano Roll ready (caption height {cap_h}px{dpi_txt}, no blocking dialogs)"
            else:
                summary = "Piano Roll ready (visible, FL Studio frontmost, Accessibility granted)"
            steps.append(_step("piano_roll_diagnostics", "pass", summary, details=pr_details))
        elif sys.platform == "darwin" and pr_diag.get("piano_roll_visible") and not pr_diag.get("fl_frontmost"):
            front = pr_diag.get("frontmost_app") or "another app"
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                f"Piano Roll visible, but FL Studio is not frontmost (frontmost: {front})",
                details=pr_details,
                hint="Bring FL Studio to the front when triggering Piano Roll scripts on macOS.",
            ))
        elif (sys.platform == "win32" or "caption_found" in pr_diag) and pr_diag.get("piano_roll_visible") and not pr_diag.get("caption_found"):
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                "Piano Roll window is open, but its caption bar (TNewCaption) was not found",
                details=pr_details,
                hint="Ensure the Piano Roll is not minimized or collapsed, then re-run diagnostics.",
            ))
        elif not pr_diag.get("fl_window_found"):
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                "FL Studio bridge is live, but OS window inspection did not see an FL Studio window",
                details=pr_details,
                hint="Ensure FL Studio is visible on screen (not hidden or on a locked desktop), then re-run diagnostics.",
            ))
        else:
            steps.append(_step(
                "piano_roll_diagnostics", "warn",
                "FL Studio window found, but Piano Roll is not currently open",
                details=pr_details,
                hint="Open a Piano Roll window (F7) or pass a `channel` to Piano Roll tools to auto-open it.",
            ))

    # 7. audio_loopback (optional passive live loopback / exclusive ASIO check)
    steps.append(_audio_loopback_step(
        test_audio_loopback=bool(test_audio_loopback),
        instances=instances,
        bridge_live=bridge_live,
        backends=backends,
    ))

    ok = not any(s["status"] == "fail" for s in steps)
    counts = {st: sum(1 for s in steps if s["status"] == st) for st in ("pass", "warn", "fail", "skipped")}
    if ok:
        summary = (f"Self-test passed ({counts['pass']} pass, {counts['warn']} warn, "
                   f"{counts['skipped']} skipped)")
    else:
        summary = (f"Self-test failed ({counts['fail']} fail, {counts['pass']} pass, "
                   f"{counts['warn']} warn, {counts['skipped']} skipped)")

    next_steps = list(dict.fromkeys(
        s["hint"]
        for severity in ("fail", "warn", "skipped")
        for s in steps
        if s["status"] == severity and s.get("hint")
    ))
    if ok and not next_steps:
        next_steps = ["All live checks passed. FL Studio and fLMCP are ready."]

    return {
        "ok": ok,
        "summary": summary,
        "server_version": __version__,
        "platform": sys.platform,
        "counts": counts,
        "steps": steps,
        "next_steps": next_steps,
    }
