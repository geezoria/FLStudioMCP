"""Setup, repair and capability discovery as JSON, for chat tools.

The structured counterpart of `flmcp install` and `flmcp doctor [--fix]`. It
reuses the CLI helpers (and calls them through the `cli` module, so tests can
patch them) and never prints: stdout is the MCP channel.

Optional extras are only located with `importlib.util.find_spec`, never
imported, so a capability report costs no numpy/librosa import.
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
import time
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
POLYPHONIC_EXTRA_HINT = 'pip install "flmcp-studio[polyphonic]" && pip install basic-pitch --no-deps'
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


def _loopmidi_port_succeeded(status: str) -> bool:
    low = str(status or "").casefold()
    return "is available" in low or "exists" in low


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
        report["bridge_hint"] = ("Run fl_setup(action='update_bridge') (setup_update_bridge), then restart "
                                 "FL Studio (or reload the MIDI script) so FL runs the matching bridge.")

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
        issues.append(_issue(
            "bridge_script_outdated", "error",
            f"Bridge script is outdated ({bridge['installed_version']} installed, "
            f"{bridge['bundled_version']} bundled).",
            fixable=can_copy, fix="fl_setup(action='update_bridge'), then restart FL Studio"))
    if piano["state"] in ("missing", "outdated"):
        issues.append(_issue(f"piano_roll_script_{piano['state']}", "warning",
                             f"Piano-roll script {piano['state']}: {piano['path']}",
                             fixable=can_copy, fix="fl_setup(action='update_bridge')"))

    wake, outs = _wake_port()
    midi: dict[str, Any] = {"outputs": outs, "wake_port": wake}
    if sys.platform in ("win32", "darwin"):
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
        steps.append("Run fl_setup(action='fix') (setup_fix) to repair: "
                     + ", ".join(i["id"] for i in issues if i["fixable"]) + ".")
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
        try:
            cli.install_fl_files()
        except OSError as exc:
            return {**result, "ok": False, "error": f"Copying the scripts failed: {exc}",
                    "hint": "Check write access to FL Studio's settings folder."}
        for f in files:
            f["done"] = f["action"] != "keep"

    wake, _outs = _wake_port()
    port = _controller_port(wake)
    if sys.platform == "win32" and not dry_run:
        result["midi_port"] = cli.ensure_loopmidi_port(port)
    result["controller"] = _assign_controller(port, dry_run=dry_run, fl_running=instances,
                                              force=force_while_running)
    changed = any(f["action"] != "keep" for f in files)
    result["restart_required"] = bool(instances) and changed
    steps = []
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
    else:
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
_CONTROLLER_ISSUES = {"controller_not_assigned", "controller_missing_in_newest_fl"}


def setup_fix(*, dry_run: bool = False) -> dict[str, Any]:
    """Run `setup_check`, repair what can be repaired automatically, then check again.

    Repairs: missing or stale FL scripts, the loopMIDI wake port (Windows, when
    loopMIDI is installed) and the controller assignment (only while FL is
    closed). With `dry_run` it lists the actions without doing them.
    """
    before = setup_check()
    fixable = {i["id"] for i in before["issues"] if i["fixable"]}
    actions: list[dict[str, Any]] = []

    if fixable & _SCRIPT_ISSUES:
        if dry_run:
            actions.append({"action": "copy_scripts", "done": False, "would_do": True})
        else:
            try:
                cli.install_fl_files()
                actions.append({"action": "copy_scripts", "done": True})
            except OSError as exc:
                actions.append({"action": "copy_scripts", "done": False, "error": str(exc)})

    if "midi_wake_port_missing" in fixable:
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
                actions.append({"action": "create_loopmidi_port", "done": _loopmidi_port_succeeded(status),
                                "port": port, "status": status})

    if fixable & _CONTROLLER_ISSUES:
        wake, _outs = _wake_port()
        port = _controller_port(wake)
        assignment = _assign_controller(port, dry_run=dry_run, fl_running=cli.fl_instance_count(),
                                        force=False)
        actions.append({"action": "assign_controller", "done": bool(assignment.get("assigned")),
                        **({"would_do": True} if dry_run and assignment.get("would_assign") else {}),
                        **assignment})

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
    return {"ok": after["ok"], "dry_run": dry_run, "actions": actions,
            "fixed": sorted(fixable - {i["id"] for i in after["issues"]}) if not dry_run else [],
            "remaining_issues": remaining, "next_steps": next_steps,
            "before": before, "after": after}
